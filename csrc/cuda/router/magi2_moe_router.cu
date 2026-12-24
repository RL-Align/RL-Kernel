// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MAGI-2 Preview per-head sigmoid MoE router (RFC #1114 row 14).
// Byte-equal golden: rl_engine.kernels.ops.pytorch.router.magi2_moe_router.
//
//   topk:      one warp per (head, token) row. Each lane holds experts
//              lane + 32*j; six warp arg-max rounds select top-6 with the
//              contract tie rule (higher key, then smaller expert id). Selected
//              unbiased sigmoid scores are summed in slot order (0..5) with
//              __fadd_rn, divided by max(sum, eps) with __fdiv_rn, then scaled
//              with __fmul_rn (separate rounds matching F.normalize then *4.9).
//   backward:  one warp per row computes dL/dscores from dL/dweights with the
//              L1-normalization coupling, multiplies by sigmoid'(z) = s * (1 - s),
//              and writes only the six selected logit positions (d_logits is
//              zero-initialized first).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kTopK = 6;
constexpr int kWarpsPerBlock = 4;
constexpr float kNanKey = -1e30f;

__device__ __forceinline__ float magi2_sigmoid(float x) {
  if (x >= 0.f) return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));
  const float e = expf(x);
  return __fdiv_rn(e, __fadd_rn(1.f, e));
}

__device__ __forceinline__ bool better(float ka, int ia, float kb, int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

template <int kPerLane>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int64_t rows,
    int64_t seq_len, int experts, float route_scale, float norm_eps, bool route_norm,
    float* __restrict__ weights, int32_t* __restrict__ ids) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t head = row / seq_len;
  const float* x = logits + row * experts;
  const float* b = bias + head * experts;

  float key[kPerLane];
#pragma unroll
  for (int j = 0; j < kPerLane; ++j) {
    const int e = lane + 32 * j;
    if (e < experts) {
      const float score = magi2_sigmoid(x[e]);
      const float k = __fadd_rn(score, b[e]);
      key[j] = isnan(k) ? kNanKey : k;
    } else {
      key[j] = -INFINITY;
    }
  }

  unsigned removed = 0;
  int my_id = 0;
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    float bk = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int e = lane + 32 * j;
      if (e < experts && !((removed >> j) & 1u) && better(key[j], e, bk, bi)) {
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
    if (bi < experts && (bi & 31) == lane) {
      removed |= 1u << (bi >> 5);
    }
    if (lane == r) my_id = bi;
  }

  const int id = lane < kTopK ? my_id : 0;
  const float s = lane < kTopK ? magi2_sigmoid(x[id]) : 0.f;
  float total = __shfl_sync(0xffffffffu, s, 0);
#pragma unroll
  for (int k = 1; k < kTopK; ++k) {
    total = __fadd_rn(total, __shfl_sync(0xffffffffu, s, k));
  }
  const float denom = route_norm ? (total >= norm_eps ? total : norm_eps) : 1.f;
  if (lane < kTopK) {
    const float p = route_norm ? __fdiv_rn(s, denom) : s;
    weights[row * kTopK + lane] = __fmul_rn(p, route_scale);
    ids[row * kTopK + lane] = my_id;
  }
}

__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_backward_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ ids,
    const float* __restrict__ d_weights, int64_t rows, int experts, float route_scale,
    float norm_eps, bool route_norm, float* __restrict__ d_logits) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t base = row * kTopK;
  const float* x = logits + row * experts;

  int id = 0;
  float s = 0.f;
  float d = 0.f;
  if (lane < kTopK) {
    id = ids[base + lane];
    s = magi2_sigmoid(x[id]);
    d = d_weights[base + lane];
  }
  float total = __shfl_sync(0xffffffffu, s, 0);
#pragma unroll
  for (int k = 1; k < kTopK; ++k) {
    total = __fadd_rn(total, __shfl_sync(0xffffffffu, s, k));
  }
  const float denom = route_norm ? (total >= norm_eps ? total : norm_eps) : 1.f;
  const float d_out = __fmul_rn(d, route_scale);
  const float p = route_norm ? __fdiv_rn(s, denom) : s;
  const float prod = __fmul_rn(d_out, p);
  float dot = __shfl_sync(0xffffffffu, prod, 0);
#pragma unroll
  for (int k = 1; k < kTopK; ++k) {
    dot = __fadd_rn(dot, __shfl_sync(0xffffffffu, prod, k));
  }
  float dv;
  if (route_norm) {
    dv = total >= norm_eps ? __fdiv_rn(__fsub_rn(d_out, dot), denom)
                           : __fdiv_rn(d_out, denom);
  } else {
    dv = d_out;
  }
  const float ds = __fmul_rn(s, __fsub_rn(1.f, s));
  const float dz = __fmul_rn(dv, ds);
  if (lane < kTopK) {
    d_logits[row * experts + id] = dz;
  }
}

template <int kPerLane>
void launch_topk(const torch::Tensor& logits, const torch::Tensor& bias, int64_t rows,
                 int64_t seq_len, int experts, float route_scale, float norm_eps,
                 bool route_norm, torch::Tensor& weights, torch::Tensor& ids,
                 cudaStream_t stream) {
  const int blocks = static_cast<int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  router_topk_kernel<kPerLane><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      logits.data_ptr<float>(), bias.data_ptr<float>(), rows, seq_len, experts, route_scale,
      norm_eps, route_norm, weights.data_ptr<float>(), ids.data_ptr<int32_t>());
}

void launch_topk_by_experts(const torch::Tensor& logits, const torch::Tensor& bias, int64_t rows,
                            int64_t seq_len, int experts, float route_scale, float norm_eps,
                            bool route_norm, torch::Tensor& weights, torch::Tensor& ids,
                            cudaStream_t stream) {
  const int per_lane = (experts + 31) / 32;
  switch (per_lane) {
    case 1:
      launch_topk<1>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 2:
      launch_topk<2>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 3:
      launch_topk<3>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 4:
      launch_topk<4>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 5:
      launch_topk<5>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 6:
      launch_topk<6>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 7:
      launch_topk<7>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 8:
      launch_topk<8>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 9:
      launch_topk<9>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                     weights, ids, stream);
      break;
    case 10:
      launch_topk<10>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                      weights, ids, stream);
      break;
    case 11:
      launch_topk<11>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                      weights, ids, stream);
      break;
    case 12:
      launch_topk<12>(logits, bias, rows, seq_len, experts, route_scale, norm_eps, route_norm,
                      weights, ids, stream);
      break;
    default:
      TORCH_CHECK(false, "magi2_moe_router: num_experts must be <= 384, got ", experts);
  }
}

}  // namespace

void magi2_moe_router_topk(torch::Tensor logits, torch::Tensor bias, double route_scale,
                           double norm_eps, bool route_norm, torch::Tensor weights,
                           torch::Tensor ids) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 3 &&
                  logits.is_contiguous(),
              "magi2_moe_router_topk: logits must be contiguous CUDA FP32 [H, S, E]");
  const int64_t heads = logits.size(0);
  const int64_t seq_len = logits.size(1);
  const int64_t experts = logits.size(2);
  TORCH_CHECK(experts >= kTopK && experts <= 384,
              "magi2_moe_router_topk: num_experts must be in [6, 384], got ", experts);
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 &&
                  bias.is_contiguous() && bias.dim() == 2 && bias.size(0) == heads &&
                  bias.size(1) == experts,
              "magi2_moe_router_topk: bias must be contiguous CUDA FP32 [H, E]");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kFloat32 &&
                  weights.is_contiguous() && weights.dim() == 3 &&
                  weights.size(0) == heads && weights.size(1) == seq_len &&
                  weights.size(2) == kTopK,
              "magi2_moe_router_topk: weights must be contiguous CUDA FP32 [H, S, 6]");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
                  ids.dim() == 3 && ids.size(0) == heads && ids.size(1) == seq_len &&
                  ids.size(2) == kTopK,
              "magi2_moe_router_topk: ids must be contiguous CUDA int32 [H, S, 6]");
  TORCH_CHECK(bias.device() == logits.device() && weights.device() == logits.device() &&
                  ids.device() == logits.device(),
              "magi2_moe_router_topk: logits, bias, weights and ids must share a device");
  const int64_t rows = heads * seq_len;
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_topk_by_experts(logits, bias, rows, seq_len, static_cast<int>(experts),
                         static_cast<float>(route_scale), static_cast<float>(norm_eps),
                         route_norm, weights, ids, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void magi2_moe_router_backward_logits(torch::Tensor logits, torch::Tensor ids,
                                      torch::Tensor d_weights, double route_scale,
                                      double norm_eps, bool route_norm, torch::Tensor d_logits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 3 &&
                  logits.is_contiguous(),
              "magi2_moe_router_backward_logits: logits must be contiguous CUDA FP32 [H, S, E]");
  const int64_t heads = logits.size(0);
  const int64_t seq_len = logits.size(1);
  const int64_t experts = logits.size(2);
  TORCH_CHECK(experts >= kTopK && experts <= 384,
              "magi2_moe_router_backward_logits: num_experts must be in [6, 384], got ",
              experts);
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
                  ids.dim() == 3 && ids.size(0) == heads && ids.size(1) == seq_len &&
                  ids.size(2) == kTopK,
              "magi2_moe_router_backward_logits: ids must be contiguous CUDA int32 [H, S, 6]");
  TORCH_CHECK(d_weights.is_cuda() && d_weights.scalar_type() == torch::kFloat32 &&
                  d_weights.is_contiguous() && d_weights.dim() == 3 &&
                  d_weights.size(0) == heads && d_weights.size(1) == seq_len &&
                  d_weights.size(2) == kTopK,
              "magi2_moe_router_backward_logits: d_weights must be contiguous CUDA FP32 "
              "[H, S, 6]");
  TORCH_CHECK(d_logits.is_cuda() && d_logits.scalar_type() == torch::kFloat32 &&
                  d_logits.is_contiguous() && d_logits.dim() == 3 &&
                  d_logits.size(0) == heads && d_logits.size(1) == seq_len &&
                  d_logits.size(2) == experts,
              "magi2_moe_router_backward_logits: d_logits must be contiguous CUDA FP32 "
              "[H, S, E]");
  TORCH_CHECK(ids.device() == logits.device() && d_weights.device() == logits.device() &&
                  d_logits.device() == logits.device(),
              "magi2_moe_router_backward_logits: all tensors must share a device");
  const int64_t rows = heads * seq_len;
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  d_logits.zero_();
  const int blocks = static_cast<int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  router_backward_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      logits.data_ptr<float>(), ids.data_ptr<int32_t>(), d_weights.data_ptr<float>(), rows,
      static_cast<int>(experts), static_cast<float>(route_scale), static_cast<float>(norm_eps),
      route_norm, d_logits.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
