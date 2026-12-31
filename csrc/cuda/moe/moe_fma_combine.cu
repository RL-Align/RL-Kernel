// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Weighted MoE combine in top-k slot order (Vidu S3, RFC #1015 row 19), byte-equal to the
// golden rl_engine.reference.vidu_s3.ops.combine / combine_backward:
//
//   forward   acc = +0;  acc = fmaf(float(v[inv[t,s]]), w[t,s], acc)  for s = 0..K-1
//             out[t] = cast(acc)                                         (one RNE cast)
//   backward  d_values[inv[t,s]] = cast(float(dout[t]) * w[t,s])        (one product, one cast)
//             d_weights[t,s]    = sum_h float(dout[t,h]) * float(v[inv[t,s],h])
//
// The d_weights sum has one pinned order (kThreads = 256 threads per token, 8 columns each):
// thread c owns columns j * 2048 + 8 c + i; it adds its products for j = 0.., i = 0..7 in that
// order, then the 256 partials meet in a halving tree (c += c + 128, + 64, ..., + 1). Every
// product and sum is spelled __fmul_rn / __fadd_rn, so nothing is contracted.
//
// A token's bytes depend only on its own rows and weights: no atomics, no reduction across
// tokens, so the result is batch- and order-invariant. Plain CUDA, no arch-specific
// instructions.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kVec = 8;
constexpr int kSpan = kThreads * kVec;  // columns covered by one pass of the block
constexpr int kMaxTopK = 16;

__device__ __forceinline__ void load8(const float* p, float (&v)[kVec]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[kVec]) {
  const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ void store8(float* p, const float (&v)[kVec]) {
  reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void store8(__nv_bfloat16* p, const float (&v)[kVec]) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i]));
    const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i + 1]));
    o[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint4*>(p) = make_uint4(o[0], o[1], o[2], o[3]);
}

template <typename OutT>
__global__ void __launch_bounds__(kThreads)
    fma_combine_kernel(const __nv_bfloat16* __restrict__ values, int64_t value_stride,
                       const int64_t* __restrict__ inv, const float* __restrict__ weights,
                       int top_k, int hidden, OutT* __restrict__ out, int64_t out_stride) {
  const int64_t t = blockIdx.x;
  const int col = (blockIdx.y * kThreads + threadIdx.x) * kVec;
  if (col >= hidden) return;
  float acc[kVec], v[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) acc[i] = 0.f;
  for (int s = 0; s < top_k; ++s) {
    const float w = weights[t * top_k + s];
    load8(values + inv[t * top_k + s] * value_stride + col, v);
#pragma unroll
    for (int i = 0; i < kVec; ++i) acc[i] = __fmaf_rn(v[i], w, acc[i]);
  }
  store8(out + t * out_stride + col, acc);
}

// One block per token: d_values rows for every slot, then the pinned d_weights tree.
template <typename GradT, typename DValT>
__global__ void __launch_bounds__(kThreads) fma_combine_backward_kernel(
    const GradT* __restrict__ dout, int64_t dout_stride, const __nv_bfloat16* __restrict__ values,
    int64_t value_stride, const int64_t* __restrict__ inv, const float* __restrict__ weights,
    int top_k, int hidden, DValT* __restrict__ d_values, int64_t dval_stride,
    float* __restrict__ d_weights) {
  __shared__ float partial[kThreads];
  const int64_t t = blockIdx.x;
  const int c = threadIdx.x;
  const GradT* g = dout + t * dout_stride;
  for (int s = 0; s < top_k; ++s) {
    const int64_t row = inv[t * top_k + s];
    const float w = weights[t * top_k + s];
    const __nv_bfloat16* vrow = values + row * value_stride;
    DValT* drow = d_values + row * dval_stride;
    float acc = 0.f;
    bool first = true;
    for (int base = 0; base < hidden; base += kSpan) {
      const int col = base + c * kVec;
      float gv[kVec], vv[kVec], dv[kVec];
      load8(g + col, gv);
      load8(vrow + col, vv);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dv[i] = __fmul_rn(gv[i], w);
        const float p = __fmul_rn(gv[i], vv[i]);
        acc = first ? p : __fadd_rn(acc, p);
        first = false;
      }
      store8(drow + col, dv);
    }
    partial[c] = acc;
    __syncthreads();
#pragma unroll
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
      if (c < stride) partial[c] = __fadd_rn(partial[c], partial[c + stride]);
      __syncthreads();
    }
    if (c == 0) d_weights[t * top_k + s] = partial[0];
    __syncthreads();
  }
}

void check_rows(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.stride(1) == 1 &&
                  (t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kBFloat16),
              "moe_fma_combine: ", name, " must be FP32/BF16 [n, H] with unit column stride");
  const int64_t align = t.scalar_type() == torch::kFloat32 ? 4 : 8;
  TORCH_CHECK(t.size(0) == 0 || (t.stride(0) % align == 0 &&
                                 reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0),
              "moe_fma_combine: ", name, " rows must be 16-byte aligned");
}

void check_device(const torch::Device& want, std::initializer_list<const torch::Tensor*> tensors) {
  for (const auto* t : tensors) {
    TORCH_CHECK(t->device() == want, "moe_fma_combine: all tensors must be on ", want, ", got ",
                t->device());
  }
}

void check_routes(const torch::Tensor& inv, const torch::Tensor& weights) {
  TORCH_CHECK(inv.is_cuda() && inv.scalar_type() == torch::kInt64 && inv.is_contiguous() &&
                  inv.dim() == 2 && inv.size(1) >= 1 && inv.size(1) <= kMaxTopK,
              "moe_fma_combine: inv must be contiguous int64 [T, K], 1 <= K <= 16");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kFloat32 &&
                  weights.is_contiguous() && weights.sizes() == inv.sizes(),
              "moe_fma_combine: weights must be contiguous FP32 [T, K] like inv");
}

}  // namespace

// out[t] = cast(fma chain over slots of values[inv[t, s]] * weights[t, s]).
void moe_fma_combine(torch::Tensor values, torch::Tensor inv, torch::Tensor weights,
                     torch::Tensor out) {
  check_rows(values, "values");
  check_rows(out, "out");
  check_routes(inv, weights);
  check_device(out.device(), {&values, &inv, &weights});
  TORCH_CHECK(values.scalar_type() == torch::kBFloat16, "moe_fma_combine: values must be BF16");
  const int64_t tokens = inv.size(0);
  TORCH_CHECK(out.size(0) == tokens && out.size(1) == values.size(1) && out.size(1) % kVec == 0,
              "moe_fma_combine: out must be [T, H] with H % 8 == 0 and H equal to values'");
  if (tokens == 0) return;
  const c10::cuda::CUDAGuard guard(out.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int hidden = static_cast<int>(out.size(1));
  const int top_k = static_cast<int>(inv.size(1));
  const dim3 grid(static_cast<unsigned>(tokens),
                  static_cast<unsigned>((hidden + kSpan - 1) / kSpan));
  const auto* v = reinterpret_cast<const __nv_bfloat16*>(values.data_ptr());
  if (out.scalar_type() == torch::kFloat32) {
    fma_combine_kernel<float><<<grid, kThreads, 0, stream>>>(
        v, values.stride(0), inv.data_ptr<int64_t>(), weights.data_ptr<float>(), top_k, hidden,
        out.data_ptr<float>(), out.stride(0));
  } else {
    fma_combine_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
        v, values.stride(0), inv.data_ptr<int64_t>(), weights.data_ptr<float>(), top_k, hidden,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Writes d_values (every dispatched row named by inv) and d_weights FP32 [T, K].
void moe_fma_combine_backward(torch::Tensor dout, torch::Tensor values, torch::Tensor inv,
                              torch::Tensor weights, torch::Tensor d_values,
                              torch::Tensor d_weights) {
  check_rows(dout, "dout");
  check_rows(values, "values");
  check_rows(d_values, "d_values");
  check_routes(inv, weights);
  check_device(dout.device(), {&values, &inv, &weights, &d_values, &d_weights});
  TORCH_CHECK(values.scalar_type() == torch::kBFloat16, "moe_fma_combine: values must be BF16");
  TORCH_CHECK(d_weights.is_cuda() && d_weights.scalar_type() == torch::kFloat32 &&
                  d_weights.is_contiguous() && d_weights.sizes() == inv.sizes(),
              "moe_fma_combine_backward: d_weights must be contiguous FP32 [T, K]");
  const int64_t tokens = inv.size(0);
  const int64_t hidden = values.size(1);
  TORCH_CHECK(dout.size(0) == tokens && dout.size(1) == hidden && d_values.size(1) == hidden &&
                  d_values.size(0) == values.size(0),
              "moe_fma_combine_backward: shape mismatch");
  TORCH_CHECK(hidden % kSpan == 0, "moe_fma_combine_backward: H must be a multiple of 2048");
  if (tokens == 0) return;
  const c10::cuda::CUDAGuard guard(dout.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int top_k = static_cast<int>(inv.size(1));
  const auto* v = reinterpret_cast<const __nv_bfloat16*>(values.data_ptr());
  auto launch = [&](auto* g, auto* dv) {
    using G = std::remove_cv_t<std::remove_pointer_t<decltype(g)>>;
    using D = std::remove_pointer_t<decltype(dv)>;
    fma_combine_backward_kernel<G, D><<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
        g, dout.stride(0), v, values.stride(0), inv.data_ptr<int64_t>(),
        weights.data_ptr<float>(), top_k, static_cast<int>(hidden), dv, d_values.stride(0),
        d_weights.data_ptr<float>());
  };
  const bool g32 = dout.scalar_type() == torch::kFloat32;
  const bool d32 = d_values.scalar_type() == torch::kFloat32;
  const auto* g_bf = reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr());
  auto* d_bf = reinterpret_cast<__nv_bfloat16*>(d_values.data_ptr());
  if (g32 && d32) {
    launch(static_cast<const float*>(dout.data_ptr<float>()), d_values.data_ptr<float>());
  } else if (g32) {
    launch(static_cast<const float*>(dout.data_ptr<float>()), d_bf);
  } else if (d32) {
    launch(g_bf, d_values.data_ptr<float>());
  } else {
    launch(g_bf, d_bf);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
