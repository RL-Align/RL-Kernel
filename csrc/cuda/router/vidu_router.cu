// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Vidu S3 MoE router selection (RFC #1015 row 18), byte-equal to the golden
// rl_engine.reference.vidu_s3.ops.route_from_logits / route_replay / route_backward:
//
//   s       = 1 / (1 + expf(-logit))                 ATen's CUDA sigmoid, op for op
//   key     = s + expert_bias                        selection only
//   ids     = top-K of key: key descending, NaN largest, ties -> lower expert id
//   S       = sum of the K selected s                (order: slot_sum below)
//   w_k     = s_k / S                                no eps
//   margin  = key_K - key_{K+1}                      near-tie provenance (FP32)
//
// Replay (R3): ids are given; s, S and w are recomputed from the logits exactly as above.
// Backward (frozen selection): with g = dL/dw,
//   dot = sum_k g_k * w_k (slot order),  ds_k = (g_k - dot) / S,
//   dL/dlogit_k = (ds_k * (1 - s_k)) * s_k   (ATen sigmoid_backward order), 0 elsewhere.
// Every FP32 step is spelled with __f*_rn so nothing is contracted into an FMA; expf is
// libdevice, like PyTorch's CUDA ops (the build rejects fast math).
//
// topk: one warp per token; lane l holds experts l + 32 j; K + 1 rounds of a warp arg-max over
// (key descending, id ascending). Plain CUDA, no arch-specific instructions.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#ifdef __USE_FAST_MATH__
#error "vidu_router.cu requires precise FP32 math"
#endif

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kMaxTopK = 16;

__device__ __forceinline__ float sigmoid_aten(float x) {
  return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));
}

// Total order used for selection: larger first, NaN largest; -0 is canonicalized to +0.
__device__ __forceinline__ uint32_t order_key(float k) {
  if (isnan(k)) return 0xffffffffu;
  if (k == 0.f) k = 0.f;
  const uint32_t b = __float_as_uint(k);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ bool better(uint32_t ka, int ia, uint32_t kb, int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// The selected-score sum S. For K = 8 this is the order torch.sum uses over a contiguous
// [T, 8] FP32 row on CUDA, ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)), measured
// identical at T = 1 .. 262144 on B200 (torch 2.13); the released router sums that way.
// Other K fold left in slot order. Every lane passes its slot value (lanes >= K: 0).
__device__ __forceinline__ float slot_sum(float mine, int top_k) {
  float v[kMaxTopK];
#pragma unroll
  for (int k = 0; k < kMaxTopK; ++k) v[k] = __shfl_sync(0xffffffffu, mine, k);
  if (top_k == 8) {
    const float a0 = __fadd_rn(v[0], v[4]), a1 = __fadd_rn(v[1], v[5]);
    const float a2 = __fadd_rn(v[2], v[6]), a3 = __fadd_rn(v[3], v[7]);
    return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
  }
  float s = v[0];
#pragma unroll
  for (int k = 1; k < kMaxTopK; ++k)
    if (k < top_k) s = __fadd_rn(s, v[k]);
  return s;
}

template <int kPerLane>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) vidu_router_topk_kernel(
    const float* __restrict__ logits, int64_t logits_stride, const float* __restrict__ bias,
    int64_t rows, int top_k, float* __restrict__ weights, int64_t* __restrict__ ids,
    float* __restrict__ margin) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const float* x = logits + row * logits_stride;
  constexpr int kExperts = kPerLane * 32;
  float s[kPerLane];
  uint32_t key[kPerLane];
  float fkey[kPerLane];
#pragma unroll
  for (int j = 0; j < kPerLane; ++j) {
    const int e = lane + 32 * j;
    s[j] = sigmoid_aten(x[e]);
    fkey[j] = __fadd_rn(s[j], bias[e]);
    key[j] = order_key(fkey[j]);
  }
  uint32_t taken = 0;
  int my_id = 0;
  float my_s = 0.f, kth_key = 0.f, next_key = 0.f;
  const int rounds = top_k < kExperts ? top_k + 1 : top_k;
  for (int r = 0; r < rounds; ++r) {
    uint32_t bk = 0;
    int bi = INT32_MAX;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int e = lane + 32 * j;
      if (!((taken >> j) & 1u) && better(key[j], e, bk, bi)) {
        bk = key[j];
        bi = e;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint32_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ok, oi, bk, bi)) {
        bk = ok;
        bi = oi;
      }
    }
    // Owner lane publishes the winner's unbiased score and FP32 key.
    float ws = 0.f, wk = 0.f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      if (lane + 32 * j == bi) {
        ws = s[j];
        wk = fkey[j];
        if (r < top_k) taken |= 1u << j;
      }
    }
    ws = __shfl_sync(0xffffffffu, ws, bi & 31);
    wk = __shfl_sync(0xffffffffu, wk, bi & 31);
    if (r < top_k) {
      if (lane == r) {
        my_id = bi;
        my_s = ws;
      }
      if (r == top_k - 1) kth_key = wk;
    } else {
      next_key = wk;
    }
  }
  const float total = slot_sum(lane < top_k ? my_s : 0.f, top_k);
  if (lane < top_k) {
    weights[row * top_k + lane] = __fdiv_rn(my_s, total);
    ids[row * top_k + lane] = my_id;
  }
  if (margin != nullptr && lane == 0)
    margin[row] = rounds > top_k ? __fsub_rn(kth_key, next_key) : INFINITY;
}

// Replay / backward: one warp per token, lane k < K owns slot k.
__global__ void __launch_bounds__(kWarpsPerBlock * 32) vidu_router_replay_kernel(
    const float* __restrict__ logits, int64_t logits_stride, const int64_t* __restrict__ ids,
    int64_t rows, int top_k, float* __restrict__ weights) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float s = 0.f;
  if (lane < top_k) s = sigmoid_aten(logits[row * logits_stride + ids[row * top_k + lane]]);
  const float total = slot_sum(s, top_k);
  if (lane < top_k) weights[row * top_k + lane] = __fdiv_rn(s, total);
}

__global__ void __launch_bounds__(kWarpsPerBlock * 32) vidu_router_backward_kernel(
    const float* __restrict__ logits, int64_t logits_stride, const int64_t* __restrict__ ids,
    const float* __restrict__ d_weights, int64_t rows, int top_k,
    float* __restrict__ d_logits, int64_t d_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float s = 0.f, g = 0.f;
  int64_t e = 0;
  if (lane < top_k) {
    e = ids[row * top_k + lane];
    s = sigmoid_aten(logits[row * logits_stride + e]);
    g = d_weights[row * top_k + lane];
  }
  const float total = slot_sum(s, top_k);
  const float w = lane < top_k ? __fdiv_rn(s, total) : 0.f;
  float dot = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const float p = __fmul_rn(__shfl_sync(0xffffffffu, g, k), __shfl_sync(0xffffffffu, w, k));
    dot = k == 0 ? p : __fadd_rn(dot, p);
  }
  if (lane < top_k) {
    const float ds = __fdiv_rn(__fsub_rn(g, dot), total);
    d_logits[row * d_stride + e] = __fmul_rn(__fmul_rn(ds, __fsub_rn(1.f, s)), s);
  }
}

void check_logits(const torch::Tensor& logits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
                  logits.stride(1) == 1,
              "vidu_router: logits must be FP32 CUDA [T, E] with unit column stride");
}

void check_device(const torch::Tensor& t, const torch::Tensor& logits, const char* name) {
  TORCH_CHECK(t.device() == logits.device(), "vidu_router: ", name, " must be on ",
              logits.device(), " like the logits, got ", t.device());
}

void check_out(const torch::Tensor& t, const torch::Tensor& logits, int64_t top_k,
               torch::ScalarType dtype, const char* name) {
  check_device(t, logits, name);
  TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous() && t.dim() == 2 &&
                  t.size(0) == logits.size(0) && t.size(1) == top_k,
              "vidu_router: ", name, " has the wrong dtype or shape");
}

unsigned blocks_for(int64_t rows) {
  return static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
}

}  // namespace

// Writes weights FP32 [T, K], ids int64 [T, K] (slot order) and optionally margin FP32 [T].
void vidu_router_topk(torch::Tensor logits, torch::Tensor bias, int64_t top_k,
                      torch::Tensor weights, torch::Tensor ids,
                      std::optional<torch::Tensor> margin) {
  check_logits(logits);
  const int64_t experts = logits.size(1);
  TORCH_CHECK(experts % 32 == 0 && experts >= 32 && experts <= 512 &&
                  ((experts / 32) & (experts / 32 - 1)) == 0,
              "vidu_router_topk: E must be 32, 64, 128, 256 or 512");
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && top_k <= experts,
              "vidu_router_topk: 1 <= K <= min(16, E)");
  check_device(bias, logits, "expert_bias");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && bias.is_contiguous() &&
                  bias.numel() == experts,
              "vidu_router_topk: expert_bias must be contiguous FP32 [E]");
  check_out(weights, logits, top_k, torch::kFloat32, "weights");
  check_out(ids, logits, top_k, torch::kInt64, "ids");
  float* margin_ptr = nullptr;
  if (margin.has_value()) {
    check_device(*margin, logits, "margin");
    TORCH_CHECK(margin->scalar_type() == torch::kFloat32 &&
                    margin->is_contiguous() && margin->numel() == logits.size(0),
                "vidu_router_topk: margin must be contiguous FP32 [T]");
    margin_ptr = margin->data_ptr<float>();
  }
  const int64_t rows = logits.size(0);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int k = static_cast<int>(top_k);
  auto launch = [&](auto kernel) {
    kernel<<<blocks_for(rows), kWarpsPerBlock * 32, 0, stream>>>(
        logits.data_ptr<float>(), logits.stride(0), bias.data_ptr<float>(), rows, k,
        weights.data_ptr<float>(), ids.data_ptr<int64_t>(), margin_ptr);
  };
  switch (experts / 32) {
    case 1: launch(vidu_router_topk_kernel<1>); break;
    case 2: launch(vidu_router_topk_kernel<2>); break;
    case 4: launch(vidu_router_topk_kernel<4>); break;
    case 8: launch(vidu_router_topk_kernel<8>); break;
    default: launch(vidu_router_topk_kernel<16>); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// R3 replay: weights for the given ids (ids must lie in [0, E); checked by the caller).
void vidu_router_replay(torch::Tensor logits, torch::Tensor ids, torch::Tensor weights) {
  check_logits(logits);
  check_device(ids, logits, "ids");
  TORCH_CHECK(ids.scalar_type() == torch::kInt64 && ids.is_contiguous() &&
                  ids.dim() == 2 && ids.size(0) == logits.size(0) && ids.size(1) >= 1 &&
                  ids.size(1) <= kMaxTopK,
              "vidu_router_replay: ids must be contiguous int64 [T, K], K <= 16");
  check_out(weights, logits, ids.size(1), torch::kFloat32, "weights");
  const int64_t rows = logits.size(0);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  vidu_router_replay_kernel<<<blocks_for(rows), kWarpsPerBlock * 32, 0,
                              at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), logits.stride(0), ids.data_ptr<int64_t>(), rows,
      static_cast<int>(ids.size(1)), weights.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// dL/dlogits FP32 [T, E]: written at the selected experts only (the caller zero-fills).
void vidu_router_backward(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                          torch::Tensor d_logits) {
  check_logits(logits);
  check_device(ids, logits, "ids");
  TORCH_CHECK(ids.scalar_type() == torch::kInt64 && ids.is_contiguous() &&
                  ids.dim() == 2 && ids.size(0) == logits.size(0) && ids.size(1) >= 1 &&
                  ids.size(1) <= kMaxTopK,
              "vidu_router_backward: ids must be contiguous int64 [T, K], K <= 16");
  check_out(d_weights, logits, ids.size(1), torch::kFloat32, "d_weights");
  check_device(d_logits, logits, "d_logits");
  TORCH_CHECK(d_logits.scalar_type() == torch::kFloat32 &&
                  d_logits.dim() == 2 && d_logits.stride(1) == 1 &&
                  d_logits.sizes() == logits.sizes(),
              "vidu_router_backward: d_logits must be FP32 [T, E] with unit column stride");
  const int64_t rows = logits.size(0);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  vidu_router_backward_kernel<<<blocks_for(rows), kWarpsPerBlock * 32, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), logits.stride(0), ids.data_ptr<int64_t>(),
      d_weights.data_ptr<float>(), rows, static_cast<int>(ids.size(1)),
      d_logits.data_ptr<float>(), d_logits.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
