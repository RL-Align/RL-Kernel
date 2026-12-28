// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// DSv4 MoE router (SM90): sqrt-softplus scores, top-6 / hash routing, weights,
// and the dX backward through the frozen gate. Byte-equal to the golden
// rl_engine.kernels.ops.pytorch.router.dsv4_router (see its docstring for the
// arithmetic contract). Every FP32 step is spelled with __f*_rn so nothing is
// contracted into an FMA; expf / log1pf are libdevice, like PyTorch's CUDA ops.
//
// dsv4_router_topk: one warp per token. Each lane holds experts lane + 32 j;
//   six rounds of a warp arg-max over (key descending, id ascending).
// dsv4_router_backward_dx: one block per token. Warp 0 turns dL/dweights into
//   the six logit gradients; then every thread sums six gate rows (BF16) for
//   its columns in slot order.
//
// The same kernels are instantiated for Kimi-K3.1 (RFC #924 item 20) by a Policy
// that supplies K, the score function, the weight denominator and the score
// derivative: k31_router_topk / k31_router_backward_dx, 896 experts, top-16,
// sigmoid scores, renormalised with S + 1e-20, FP32 or BF16 gate rows. The DSv4
// Policy spells exactly the instructions the pre-template kernel did; the
// selection, the slot-order sums and the gather-dgrad are shared code. Contract:
// docs/contracts/k31_router.md.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>


#include <climits>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr float kNanKey = -1e30f;

__device__ __forceinline__ float sqrt_softplus(float x) {
  const float sp = __fadd_rn(fmaxf(x, 0.f), log1pf(expf(-fabsf(x))));
  return __fsqrt_rn(sp);
}

__device__ __forceinline__ float sigmoid_fixed(float x) {
  if (x >= 0.f) return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));
  const float e = expf(x);
  return __fdiv_rn(e, __fadd_rn(1.f, e));
}

// DSv4: top-6, s = sqrt(softplus(x)), f = c / (S > 0 ? S : 1).
struct DSv4Policy {
  static constexpr int kTopK = 6;
  static constexpr bool kFastSelect = false;
  static __device__ __forceinline__ float score(float x) { return sqrt_softplus(x); }
  // The denominator of f = c / den.
  static __device__ __forceinline__ float denom(float total) { return total > 0.f ? total : 1.f; }
  // dL/dscore_k from c * d_k, g = sum_j d_j out_j and S.
  static __device__ __forceinline__ float dscore(float cd, float g, float total) {
    return total > 0.f ? __fdiv_rn(__fsub_rn(cd, g), total) : cd;
  }
  // dL/dlogit from dL/dscore, the logit and its score.
  static __device__ __forceinline__ float dlogit(float dw, float x, float s) {
    const bool live = !isnan(s) && s > 0.f && !isinf(s);
    return live ? __fdiv_rn(__fmul_rn(dw, sigmoid_fixed(x)), __fmul_rn(s, 2.f)) : 0.f;
  }
};

// Kimi-K3.1: top-16, s = sigmoid(x), f = c / (S + 1e-20) (NeMo's renormalisation).
struct K31Policy {
  static constexpr int kTopK = 16;
  static constexpr bool kFastSelect = true;
  static constexpr float kEps = 1e-20f;
  static __device__ __forceinline__ float score(float x) { return sigmoid_fixed(x); }
  static __device__ __forceinline__ float denom(float total) { return __fadd_rn(total, kEps); }
  static __device__ __forceinline__ float dscore(float cd, float g, float total) {
    return __fdiv_rn(__fsub_rn(cd, g), denom(total));
  }
  // sigmoid'(x) = e / (1 + e)^2 with e = expf(-|x|): no cancellation near s = 1.
  static __device__ __forceinline__ float dlogit(float dw, float x, float s) {
    if (isnan(s)) return 0.f;
    const float e = expf(-fabsf(x));
    const float opp = __fadd_rn(1.f, e);
    return __fmul_rn(dw, __fdiv_rn(e, __fmul_rn(opp, opp)));
  }
};

__device__ __forceinline__ uint64_t umax64(uint64_t a, uint64_t b) { return a > b ? a : b; }

__device__ __forceinline__ bool better(float ka, int ia, float kb, int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// Weights from the selected logits' scores: every lane ends with the same S,
// lane k < K returns out_k (others return 0).
template <typename Policy>
__device__ __forceinline__ float slot_weights(float s_mine, int lane, float c, float* total) {
  float w = isnan(s_mine) ? 0.f : s_mine;
  float sum = __shfl_sync(0xffffffffu, w, 0);
#pragma unroll
  for (int k = 1; k < Policy::kTopK; ++k) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, w, k));
  *total = sum;
  const float f = __fdiv_rn(c, Policy::denom(sum));
  return lane < Policy::kTopK ? __fmul_rn(w, f) : 0.f;
}

template <typename Policy, int kPerLane, typename HashT>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_topk_kernel(
    const float* __restrict__ logits, int64_t logits_stride, const float* __restrict__ bias,
    const HashT* __restrict__ input_ids, const HashT* __restrict__ tid2eid, int64_t rows,
    float c, float* __restrict__ weights, int32_t* __restrict__ ids) {
  constexpr int kTopK = Policy::kTopK;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const float* x = logits + row * logits_stride;

  int my_id = 0;  // lane k < K ends with slot k's expert
  if (tid2eid != nullptr) {
    if (lane < kTopK) {
      const int64_t token = static_cast<int64_t>(input_ids[row]);
      my_id = static_cast<int>(tid2eid[token * kTopK + lane]);
    }
  } else {
    if constexpr (Policy::kFastSelect) {
      // Same selection (key descending, id ascending) with packed 64-bit keys: the high word is
      // the order-preserving bits of the key (-0 folded into +0), the low word is 1023 - id, so a
      // plain integer max is the (key desc, id asc) arg-max. A lane's best comes from a local
      // max tree; the warp's best from two redux.sync (key, then id among lanes tied on key).
      uint64_t pk[kPerLane];
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        float k = __fadd_rn(Policy::score(x[e]), bias[e]);
        k = isnan(k) ? kNanKey : (k == 0.f ? 0.f : k);
        const uint32_t u = __float_as_uint(k);
        const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        pk[j] = (static_cast<uint64_t>(ord) << 32) | static_cast<uint32_t>(1023 - e);
      }
#pragma unroll
      for (int r = 0; r < kTopK; ++r) {
        uint64_t b0 = pk[0], b1 = pk[1], b2 = pk[2], b3 = pk[3];
#pragma unroll
        for (int j = 4; j + 3 < kPerLane; j += 4) {
          b0 = umax64(b0, pk[j]);
          b1 = umax64(b1, pk[j + 1]);
          b2 = umax64(b2, pk[j + 2]);
          b3 = umax64(b3, pk[j + 3]);
        }
#pragma unroll
        for (int j = kPerLane - kPerLane % 4; j < kPerLane; ++j) b0 = umax64(b0, pk[j]);
        const uint64_t best = umax64(umax64(b0, b1), umax64(b2, b3));
        const uint32_t hi = static_cast<uint32_t>(best >> 32);
        const uint32_t kmax = __reduce_max_sync(0xffffffffu, hi);
        const uint32_t lo = __reduce_max_sync(
            0xffffffffu, hi == kmax ? static_cast<uint32_t>(best) : 0u);
        const int e = 1023 - static_cast<int>(lo);
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          if (e == lane + 32 * j) pk[j] = 0;
        }
        if (lane == r) my_id = e;
      }
    } else {
      float key[kPerLane];
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        const float k = __fadd_rn(Policy::score(x[e]), bias[e]);
        key[j] = isnan(k) ? kNanKey : k;
      }
      unsigned removed = 0;
#pragma unroll
      for (int r = 0; r < kTopK; ++r) {
        float bk = -INFINITY;
        int bi = INT_MAX;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          const int e = lane + 32 * j;
          if (!((removed >> j) & 1u) && better(key[j], e, bk, bi)) {
            bk = key[j];
            bi = e;
          }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
          const float ok = __shfl_xor_sync(0xffffffffu, bk, m);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
          if (better(ok, oi, bk, bi)) {
            bk = ok;
            bi = oi;
          }
        }
        if ((bi & 31) == lane) removed |= 1u << (bi >> 5);
        if (lane == r) my_id = bi;
      }
    }
  }
  const float s = lane < kTopK ? Policy::score(x[my_id]) : 0.f;
  float total;
  const float out = slot_weights<Policy>(s, lane, c, &total);
  if (lane < kTopK) {
    weights[row * kTopK + lane] = out;
    ids[row * kTopK + lane] = my_id;
  }
}

template <typename OutT>
__device__ __forceinline__ void store8(OutT* dst, const float (&v)[8]);

template <>
__device__ __forceinline__ void store8<float>(float* dst, const float (&v)[8]) {
  reinterpret_cast<float4*>(dst)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(dst)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

template <>
__device__ __forceinline__ void store8<__nv_bfloat16>(__nv_bfloat16* dst, const float (&v)[8]) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i]));
    const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i + 1]));
    o[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Eight consecutive gate elements (BF16 gate rows widen exactly; FP32 rows load as is).
template <typename GateT>
__device__ __forceinline__ void load8(const GateT* src, float (&v)[8]);

template <>
__device__ __forceinline__ void load8<__nv_bfloat16>(const __nv_bfloat16* src, float (&v)[8]) {
  const uint4 q = __ldg(reinterpret_cast<const uint4*>(src));
  const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(words[i] << 16);
    v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

template <>
__device__ __forceinline__ void load8<float>(const float* src, float (&v)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(src));
  const float4 b = __ldg(reinterpret_cast<const float4*>(src) + 1);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <typename Policy, typename GateT, typename OutT>
__global__ void __launch_bounds__(256) router_backward_dx_kernel(
    const float* __restrict__ logits, int64_t logits_stride, const int32_t* __restrict__ ids,
    const float* __restrict__ d_weights, const GateT* __restrict__ gate, int hidden, float c,
    OutT* __restrict__ dx, int64_t dx_stride) {
  constexpr int kTopK = Policy::kTopK;
  __shared__ float dsel[kTopK];
  __shared__ int sel[kTopK];
  const int64_t row = blockIdx.x;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int id = 0;
    float x = 0.f, s = 0.f, d = 0.f;
    if (lane < kTopK) {
      id = ids[row * kTopK + lane];
      x = logits[row * logits_stride + id];
      s = Policy::score(x);
      d = d_weights[row * kTopK + lane];
    }
    float total;
    const float out = slot_weights<Policy>(s, lane, c, &total);
    const float p = __fmul_rn(d, out);
    float g = __shfl_sync(0xffffffffu, p, 0);
#pragma unroll
    for (int k = 1; k < kTopK; ++k) g = __fadd_rn(g, __shfl_sync(0xffffffffu, p, k));
    if (lane < kTopK) {
      const float cd = __fmul_rn(c, d);
      dsel[lane] = Policy::dlogit(Policy::dscore(cd, g, total), x, s);
      sel[lane] = id;
    }
  }
  __syncthreads();
  float dk[kTopK];
  const GateT* rows[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    dk[k] = dsel[k];
    rows[k] = gate + static_cast<int64_t>(sel[k]) * hidden;
  }
  for (int col = threadIdx.x * 8; col < hidden; col += blockDim.x * 8) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      float v[8];
      load8<GateT>(rows[k] + col, v);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fadd_rn(acc[i], __fmul_rn(dk[k], v[i]));
    }
    store8<OutT>(dx + row * dx_stride + col, acc);
  }
}

template <typename Policy, int kPerLane>
void launch_topk(const torch::Tensor& logits, const float* bias,
                 const std::optional<torch::Tensor>& input_ids,
                 const std::optional<torch::Tensor>& tid2eid, float c, torch::Tensor& weights,
                 torch::Tensor& ids, cudaStream_t stream) {
  const int64_t rows = logits.size(0);
  const unsigned grid = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const float* x = logits.data_ptr<float>();
  float* w = weights.data_ptr<float>();
  int32_t* i = ids.data_ptr<int32_t>();
  if (tid2eid.has_value() && tid2eid->scalar_type() == torch::kInt64) {
    router_topk_kernel<Policy, kPerLane, int64_t><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        x, logits.stride(0), bias, input_ids->data_ptr<int64_t>(), tid2eid->data_ptr<int64_t>(),
        rows, c, w, i);
  } else if (tid2eid.has_value()) {
    router_topk_kernel<Policy, kPerLane, int32_t><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        x, logits.stride(0), bias, input_ids->data_ptr<int32_t>(), tid2eid->data_ptr<int32_t>(),
        rows, c, w, i);
  } else {
    router_topk_kernel<Policy, kPerLane, int32_t><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        x, logits.stride(0), bias, nullptr, nullptr, rows, c, w, i);
  }
}

template <typename Policy, typename GateT>
void launch_backward_dx(const torch::Tensor& logits, const torch::Tensor& ids,
                        const torch::Tensor& d_weights, const GateT* gate, int hidden, float c,
                        torch::Tensor& dx, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(logits.size(0));
  if (dx.scalar_type() == torch::kFloat32) {
    router_backward_dx_kernel<Policy, GateT, float><<<grid, 256, 0, stream>>>(
        logits.data_ptr<float>(), logits.stride(0), ids.data_ptr<int32_t>(),
        d_weights.data_ptr<float>(), gate, hidden, c, dx.data_ptr<float>(), dx.stride(0));
  } else {
    router_backward_dx_kernel<Policy, GateT, __nv_bfloat16><<<grid, 256, 0, stream>>>(
        logits.data_ptr<float>(), logits.stride(0), ids.data_ptr<int32_t>(),
        d_weights.data_ptr<float>(), gate, hidden, c,
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), dx.stride(0));
  }
}

// Shared argument checks: Policy::kTopK slots, scored routing only for K3.1.
void check_topk_args(const torch::Tensor& logits, const torch::Tensor& weights,
                     const torch::Tensor& ids, int top_k, const char* who) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
                  logits.stride(1) == 1,
              who, ": logits must be FP32 [T, E] with unit column stride");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(weights.device() == logits.device() && ids.device() == logits.device(),
              who, ": weights and ids must be on the logits device");
  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == rows && weights.size(1) == top_k,
              who, ": weights must be contiguous FP32 [T, ", top_k, "]");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.dim() == 2 &&
                  ids.size(0) == rows && ids.size(1) == top_k,
              who, ": ids must be contiguous int32 [T, ", top_k, "]");
}

void check_backward_args(const torch::Tensor& logits, const torch::Tensor& ids,
                         const torch::Tensor& d_weights, const torch::Tensor& gate_weight,
                         const torch::Tensor& dx, int top_k, const char* who) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
                  logits.stride(1) == 1,
              who, ": logits must be FP32 [T, E] with unit column stride");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.dim() == 2 &&
                  ids.size(0) == rows && ids.size(1) == top_k,
              who, ": ids must be contiguous int32 [T, ", top_k, "]");
  TORCH_CHECK(ids.device() == logits.device() && d_weights.device() == logits.device() &&
                  gate_weight.device() == logits.device() && dx.device() == logits.device(),
              who, ": backward tensors must be on the logits device");
  TORCH_CHECK(d_weights.scalar_type() == torch::kFloat32 && d_weights.is_contiguous() &&
                  d_weights.dim() == 2 && d_weights.size(0) == rows &&
                  d_weights.size(1) == top_k,
              who, ": d_weights must be contiguous FP32 [T, ", top_k, "]");
  TORCH_CHECK(gate_weight.is_cuda() && gate_weight.is_contiguous() && gate_weight.dim() == 2 &&
                  gate_weight.size(0) == logits.size(1) && gate_weight.size(1) % 8 == 0,
              who, ": gate_weight must be contiguous [E, H] on CUDA, H % 8 == 0");
  const int64_t hidden = gate_weight.size(1);
  TORCH_CHECK((dx.scalar_type() == torch::kFloat32 || dx.scalar_type() == torch::kBFloat16) &&
                  dx.dim() == 2 && dx.size(0) == rows && dx.size(1) == hidden &&
                  dx.stride(1) == 1 && dx.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(dx.data_ptr()) % 16 == 0,
              who, ": dx must be FP32/BF16 [T, H] with 16-byte aligned rows");
}

}  // namespace

void dsv4_router_topk(torch::Tensor logits, std::optional<torch::Tensor> bias,
                      std::optional<torch::Tensor> input_ids, std::optional<torch::Tensor> tid2eid,
                      double routed_scaling_factor, torch::Tensor weights, torch::Tensor ids) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
                  logits.stride(1) == 1,
              "router_topk: logits must be FP32 [T, E] with unit column stride");
  const int64_t rows = logits.size(0);
  const int64_t experts = logits.size(1);
  TORCH_CHECK(experts == 256 || experts == 384, "router_topk: E must be 256 or 384");
  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == rows && weights.size(1) == DSv4Policy::kTopK,
              "router_topk: weights must be contiguous FP32 [T, 6]");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.dim() == 2 &&
                  ids.size(0) == rows && ids.size(1) == DSv4Policy::kTopK,
              "router_topk: ids must be contiguous int32 [T, 6]");
  const float* bias_ptr = nullptr;
  if (tid2eid.has_value()) {
    TORCH_CHECK(input_ids.has_value(), "router_topk: hash routing requires input_ids");
    TORCH_CHECK(tid2eid->is_cuda() && tid2eid->is_contiguous() && tid2eid->dim() == 2 &&
                    tid2eid->size(1) == DSv4Policy::kTopK &&
                    (tid2eid->scalar_type() == torch::kInt32 ||
                     tid2eid->scalar_type() == torch::kInt64),
                "router_topk: tid2eid must be contiguous int32/int64 [vocab, 6]");
    TORCH_CHECK(input_ids->is_cuda() && input_ids->is_contiguous() && input_ids->dim() == 1 &&
                    input_ids->size(0) == rows &&
                    input_ids->scalar_type() == tid2eid->scalar_type(),
                "router_topk: input_ids must be contiguous [T] with tid2eid's dtype");
  } else {
    TORCH_CHECK(bias.has_value() && bias->is_cuda() && bias->scalar_type() == torch::kFloat32 &&
                    bias->is_contiguous() && bias->numel() == experts,
                "router_topk: scored routing requires a contiguous FP32 bias [E]");
    bias_ptr = bias->data_ptr<float>();
  }
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float c = static_cast<float>(routed_scaling_factor);
  if (experts == 256) {
    launch_topk<DSv4Policy, 8>(logits, bias_ptr, input_ids, tid2eid, c, weights, ids, stream);
  } else {
    launch_topk<DSv4Policy, 12>(logits, bias_ptr, input_ids, tid2eid, c, weights, ids, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dsv4_router_backward_dx(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                             torch::Tensor gate_weight, double routed_scaling_factor,
                             torch::Tensor dx) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
                  logits.stride(1) == 1,
              "router_backward_dx: logits must be FP32 [T, E] with unit column stride");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.dim() == 2 &&
                  ids.size(0) == rows && ids.size(1) == DSv4Policy::kTopK,
              "router_backward_dx: ids must be contiguous int32 [T, 6]");
  TORCH_CHECK(d_weights.scalar_type() == torch::kFloat32 && d_weights.is_contiguous() &&
                  d_weights.dim() == 2 && d_weights.size(0) == rows &&
                  d_weights.size(1) == DSv4Policy::kTopK,
              "router_backward_dx: d_weights must be contiguous FP32 [T, 6]");
  TORCH_CHECK(gate_weight.scalar_type() == torch::kBFloat16 && gate_weight.is_contiguous() &&
                  gate_weight.dim() == 2 && gate_weight.size(0) == logits.size(1) &&
                  gate_weight.size(1) % 8 == 0,
              "router_backward_dx: gate_weight must be contiguous BF16 [E, H], H % 8 == 0");
  const int64_t hidden = gate_weight.size(1);
  TORCH_CHECK((dx.scalar_type() == torch::kFloat32 || dx.scalar_type() == torch::kBFloat16) &&
                  dx.dim() == 2 && dx.size(0) == rows && dx.size(1) == hidden &&
                  dx.stride(1) == 1 && dx.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(dx.data_ptr()) % 16 == 0,
              "router_backward_dx: dx must be FP32/BF16 [T, H] with 16-byte aligned rows");
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float c = static_cast<float>(routed_scaling_factor);
  const auto* gate = reinterpret_cast<const __nv_bfloat16*>(gate_weight.data_ptr());
  launch_backward_dx<DSv4Policy, __nv_bfloat16>(logits, ids, d_weights, gate,
                                                static_cast<int>(hidden), c, dx, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- Kimi-K3.1 (item 20): 896 experts, top-16, sigmoid scores, renormalised ----

void k31_router_topk(torch::Tensor logits, torch::Tensor bias, double routed_scaling_factor,
                     torch::Tensor weights, torch::Tensor ids) {
  constexpr int kK = K31Policy::kTopK;
  check_topk_args(logits, weights, ids, kK, "k31_router_topk");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(logits.size(1) == 896, "k31_router_topk: E must be 896");
  TORCH_CHECK(bias.device() == logits.device() && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous() &&
                  bias.numel() == logits.size(1),
              "k31_router_topk: bias must be a contiguous FP32 [896] on the logits device");
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_topk<K31Policy, 28>(logits, bias.data_ptr<float>(), std::nullopt, std::nullopt,
                             static_cast<float>(routed_scaling_factor), weights, ids, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_router_backward_dx(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                            torch::Tensor gate_weight, double routed_scaling_factor,
                            torch::Tensor dx) {
  check_backward_args(logits, ids, d_weights, gate_weight, dx, K31Policy::kTopK,
                      "k31_router_backward_dx");
  TORCH_CHECK(logits.size(1) == 896, "k31_router_backward_dx: E must be 896");
  TORCH_CHECK(gate_weight.scalar_type() == torch::kFloat32 ||
                  gate_weight.scalar_type() == torch::kBFloat16,
              "k31_router_backward_dx: gate_weight must be FP32 or BF16");
  const int64_t rows = logits.size(0);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float c = static_cast<float>(routed_scaling_factor);
  const int hidden = static_cast<int>(gate_weight.size(1));
  if (gate_weight.scalar_type() == torch::kFloat32) {
    launch_backward_dx<K31Policy, float>(logits, ids, d_weights, gate_weight.data_ptr<float>(),
                                         hidden, c, dx, stream);
  } else {
    launch_backward_dx<K31Policy, __nv_bfloat16>(
        logits, ids, d_weights, reinterpret_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
        hidden, c, dx, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- Kimi-K3.1 gate GEMM (profile k31-gate-gemm-fp32-v1) -------------------------------------
//
// logits[t, e] = sum_k hidden[t, k] * W[e, k] in FP32 with an arithmetic that does not depend on
// T, on the tile shape or on the split: K is cut into 32 contiguous chunks; inside a chunk every
// output accumulates fmaf(a_k, w_k, acc) sequentially in ascending k from 0; the 32 chunk results
// are then added in ascending chunk order with __fadd_rn. Tiles only decide which thread owns
// which output, so every config below returns identical bits (tests force each one), and a token
// alone equals the same token in any batch. Hidden may be FP32 or BF16 (widened exactly).

namespace {

constexpr int kGemmBK = 32;  // the widest tile K step; a chunk (K / 32) must be a multiple of it
constexpr int kGemmChunks = 32;

template <typename AT>
__device__ __forceinline__ void ld4(const AT* p, float (&v)[4]);

template <>
__device__ __forceinline__ void ld4<float>(const float* p, float (&v)[4]) {
  const float4 q = *reinterpret_cast<const float4*>(p);
  v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
}

template <>
__device__ __forceinline__ void ld4<__nv_bfloat16>(const __nv_bfloat16* p, float (&v)[4]) {
  const uint2 q = *reinterpret_cast<const uint2*>(p);
  v[0] = __uint_as_float(q.x << 16);
  v[1] = __uint_as_float(q.x & 0xffff0000u);
  v[2] = __uint_as_float(q.y << 16);
  v[3] = __uint_as_float(q.y & 0xffff0000u);
}

template <typename AT, int BM, int BN, int TM, int TN, int BK, bool kSplit>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) gate_gemm_kernel(
    const AT* __restrict__ A, const float* __restrict__ W, float* __restrict__ dst, int T, int E,
    int K) {
  constexpr int TY = BM / TM, TX = BN / TN, NT = TY * TX;
  constexpr int A_F4 = BM * BK / 4, W_F4 = BN * BK / 4;
  constexpr int A_IT = (A_F4 + NT - 1) / NT, W_IT = (W_F4 + NT - 1) / NT;
  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Ws[BK][BN];
  const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int chunk_len = K / kGemmChunks;
  const int c_begin = kSplit ? static_cast<int>(blockIdx.z) : 0;
  const int c_end = kSplit ? c_begin + 1 : kGemmChunks;
  float tot[TM][TN];
  float ra[A_IT][4], rw[W_IT][4];

  auto gload = [&](int k0) {
#pragma unroll
    for (int it = 0; it < A_IT; ++it) {
      const int idx = tid + it * NT;
      const int row = idx / (BK / 4), kq = idx % (BK / 4), gm = m0 + row;
      if (idx < A_F4 && gm < T) {
        ld4<AT>(A + static_cast<int64_t>(gm) * K + k0 + kq * 4, ra[it]);
      } else {
        ra[it][0] = ra[it][1] = ra[it][2] = ra[it][3] = 0.f;
      }
    }
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
      const int idx = tid + it * NT;
      const int row = idx / (BK / 4), kq = idx % (BK / 4);
      if (idx < W_F4) {
        ld4<float>(W + static_cast<int64_t>(n0 + row) * K + k0 + kq * 4, rw[it]);
      }
    }
  };
  auto sstore = [&]() {
#pragma unroll
    for (int it = 0; it < A_IT; ++it) {
      const int idx = tid + it * NT;
      if (idx < A_F4) {
        const int row = idx / (BK / 4), kq = idx % (BK / 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) As[kq * 4 + j][row] = ra[it][j];
      }
    }
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
      const int idx = tid + it * NT;
      if (idx < W_F4) {
        const int row = idx / (BK / 4), kq = idx % (BK / 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) Ws[kq * 4 + j][row] = rw[it][j];
      }
    }
  };

  for (int c = c_begin; c < c_end; ++c) {
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
    const int kbase = c * chunk_len;
    gload(kbase);
    for (int ks = 0; ks < chunk_len; ks += BK) {
      __syncthreads();
      sstore();
      __syncthreads();
      if (ks + BK < chunk_len) gload(kbase + ks + BK);
#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        float a[TM], b[TN];
#pragma unroll
        for (int g = 0; g < TM / 4; ++g) {
          const float4 v = *reinterpret_cast<const float4*>(&As[kk][g * TY * 4 + ty * 4]);
          a[4 * g] = v.x; a[4 * g + 1] = v.y; a[4 * g + 2] = v.z; a[4 * g + 3] = v.w;
        }
#pragma unroll
        for (int g = 0; g < TN / 4; ++g) {
          const float4 v = *reinterpret_cast<const float4*>(&Ws[kk][g * TX * 4 + tx * 4]);
          b[4 * g] = v.x; b[4 * g + 1] = v.y; b[4 * g + 2] = v.z; b[4 * g + 3] = v.w;
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
      }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        if (c == c_begin) tot[i][j] = acc[i][j];
        else tot[i][j] = __fadd_rn(tot[i][j], acc[i][j]);
      }
  }
  float* out = dst + (kSplit ? static_cast<int64_t>(c_begin) * T * E : 0);
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + (i / 4) * TY * 4 + ty * 4 + (i % 4);
    if (m >= T) continue;
#pragma unroll
    for (int g = 0; g < TN / 4; ++g) {
      const int n = n0 + g * TX * 4 + tx * 4;
      *reinterpret_cast<float4*>(out + static_cast<int64_t>(m) * E + n) =
          make_float4(tot[i][4 * g], tot[i][4 * g + 1], tot[i][4 * g + 2], tot[i][4 * g + 3]);
    }
  }
}

__global__ void gate_gemm_reduce_kernel(const float* __restrict__ part, float* __restrict__ out,
                                        int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float t = part[i];
#pragma unroll
  for (int c = 1; c < kGemmChunks; ++c) t = __fadd_rn(t, part[c * n + i]);
  out[i] = t;
}

template <typename AT>
void launch_gate_gemm(const torch::Tensor& hidden, const torch::Tensor& weight,
                      torch::Tensor& out, int config, cudaStream_t stream) {
  const int T = static_cast<int>(hidden.size(0)), K = static_cast<int>(hidden.size(1));
  const int E = static_cast<int>(weight.size(0));
  const AT* a = reinterpret_cast<const AT*>(hidden.data_ptr());
  const float* w = weight.data_ptr<float>();
  const bool split = config <= 1;
  torch::Tensor part;
  float* dst = out.data_ptr<float>();
  if (split) {
    part = torch::empty({kGemmChunks, T, E}, out.options());
    dst = part.data_ptr<float>();
  }
  if (config == 0) {
    gate_gemm_kernel<AT, 16, 64, 4, 4, 32, true>
        <<<dim3(E / 64, (T + 15) / 16, kGemmChunks), 64, 0, stream>>>(a, w, dst, T, E, K);
  } else if (config == 1) {
    gate_gemm_kernel<AT, 64, 64, 4, 4, 16, true>
        <<<dim3(E / 64, (T + 63) / 64, kGemmChunks), 256, 0, stream>>>(a, w, dst, T, E, K);
  } else if (config == 2) {
    gate_gemm_kernel<AT, 64, 64, 4, 4, 16, false>
        <<<dim3(E / 64, (T + 63) / 64, 1), 256, 0, stream>>>(a, w, dst, T, E, K);
  } else {
    gate_gemm_kernel<AT, 128, 128, 8, 8, 16, false>
        <<<dim3(E / 128, (T + 127) / 128, 1), 256, 0, stream>>>(a, w, dst, T, E, K);
  }
  if (split) {
    const int64_t n = static_cast<int64_t>(T) * E;
    gate_gemm_reduce_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        dst, out.data_ptr<float>(), n);
  }
}

}  // namespace

// config: -1 auto by T (<= 16: 0, <= 1024: 1, else 3); 0 / 1 split-chunk tiles 16x64 / 64x64,
// 2 direct 64x64, 3 direct 128x128. Every config returns identical bits.
torch::Tensor k31_gate_gemm(torch::Tensor hidden, torch::Tensor weight, int64_t config) {
  TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && hidden.is_contiguous() &&
                  (hidden.scalar_type() == torch::kFloat32 ||
                   hidden.scalar_type() == torch::kBFloat16),
              "k31_gate_gemm: hidden must be a contiguous FP32/BF16 [T, K]");
  TORCH_CHECK(weight.is_cuda() && weight.dim() == 2 && weight.is_contiguous() &&
                  weight.scalar_type() == torch::kFloat32 && weight.device() == hidden.device(),
              "k31_gate_gemm: weight must be a contiguous FP32 [E, K] on the hidden's device");
  const int64_t T = hidden.size(0), K = hidden.size(1), E = weight.size(0);
  TORCH_CHECK(config >= -1 && config <= 3, "k31_gate_gemm: config must be in [-1, 3]");
  TORCH_CHECK(weight.size(1) == K && K % (kGemmChunks * kGemmBK) == 0 && E % 128 == 0 &&
                  T * E < (int64_t{1} << 31),
              "k31_gate_gemm: need K % 1024 == 0, E % 128 == 0, T * E < 2^31");
  auto out = torch::empty({T, E}, weight.options());
  if (T == 0) return out;
  const c10::cuda::CUDAGuard guard(hidden.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int cfg = static_cast<int>(config);
  if (config == -1) cfg = T <= 16 ? 0 : (T <= 1024 ? 1 : 3);
  if (hidden.scalar_type() == torch::kBFloat16) {
    launch_gate_gemm<__nv_bfloat16>(hidden, weight, out, cfg, stream);
  } else {
    launch_gate_gemm<float>(hidden, weight, out, cfg, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
