// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MiniMax-H3 parallel projections (RFC #420): the FP32 elementwise passes around the GEMMs, each
// as one kernel with the roundings of the eager expression it replaces.
//
//   h3_fp32_unit_sum(parts, groups):
//     out = tree over the groups j of (((p[j][0] + p[j][1]) + ...) + p[j][W - 1])
//     the canonical-unit sum of h3-parallel-v2: within a unit the pieces are added in order,
//     the units by the balanced tree ((u0 + u1) + (u2 + u3)) + ...  (`tree_add`).
//
//   h3_fp32_scaled_add_cast(base, low, scale, dtype):
//     out = cast(base + scale * low)
//     the LoRA epilogue `(base + scale * low).to(dtype)`.
//
// Every addition and the product are single FP32 operations rounded to nearest (__fadd_rn /
// __fmul_rn are never contracted into an FMA), in the order of the eager code, and the cast is
// the one of `Tensor.to`, so the results are bitwise the eager ones. Elementwise: an output
// depends only on its own inputs.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxGroups = 8;
constexpr int kMaxWidth = 4;
constexpr int kThreads = 256;
constexpr int64_t kPerThread = 4;  // elements per thread, one 16-byte load per input

struct Parts {
  const float* p[kMaxGroups * kMaxWidth];
};

// G groups of W pieces each; `vec`: every pointer is 16-byte aligned.
template <int G, int W>
__global__ void unit_sum_kernel(Parts parts, float* out, int64_t n, bool vec) {
  const int64_t first =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * kPerThread;
  if (first >= n) return;
  if (vec && first + kPerThread <= n) {
    float4 acc[G];
    for (int j = 0; j < G; ++j) {
      float4 s = *reinterpret_cast<const float4*>(parts.p[j * W] + first);
      for (int k = 1; k < W; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(parts.p[j * W + k] + first);
        s.x = __fadd_rn(s.x, v.x);
        s.y = __fadd_rn(s.y, v.y);
        s.z = __fadd_rn(s.z, v.z);
        s.w = __fadd_rn(s.w, v.w);
      }
      acc[j] = s;
    }
    for (int m = G; m > 1; m >>= 1) {
      for (int i = 0; i < m / 2; ++i) {
        acc[i].x = __fadd_rn(acc[2 * i].x, acc[2 * i + 1].x);
        acc[i].y = __fadd_rn(acc[2 * i].y, acc[2 * i + 1].y);
        acc[i].z = __fadd_rn(acc[2 * i].z, acc[2 * i + 1].z);
        acc[i].w = __fadd_rn(acc[2 * i].w, acc[2 * i + 1].w);
      }
    }
    *reinterpret_cast<float4*>(out + first) = acc[0];
    return;
  }
  const int64_t last = first + kPerThread < n ? first + kPerThread : n;
  for (int64_t e = first; e < last; ++e) {
    float acc[G];
    for (int j = 0; j < G; ++j) {
      float s = parts.p[j * W][e];
      for (int k = 1; k < W; ++k) s = __fadd_rn(s, parts.p[j * W + k][e]);
      acc[j] = s;
    }
    for (int m = G; m > 1; m >>= 1) {
      for (int i = 0; i < m / 2; ++i) acc[i] = __fadd_rn(acc[2 * i], acc[2 * i + 1]);
    }
    out[e] = acc[0];
  }
}

// `Tensor.to`'s casts from FP32 on CUDA: c10::BFloat16 and c10::Half construct with these.
template <typename T>
__device__ __forceinline__ T cast_from_f32(float v);
template <>
__device__ __forceinline__ float cast_from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half cast_from_f32<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 cast_from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <typename T>
__global__ void scaled_add_cast_kernel(const float* base, const float* low, T* out, int64_t n,
                                       float scale, bool vec) {
  const int64_t first =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * kPerThread;
  if (first >= n) return;
  float b[kPerThread];
  float l[kPerThread];
  int count = static_cast<int>(first + kPerThread <= n ? kPerThread : n - first);
  if (vec && count == kPerThread) {
    const float4 bv = *reinterpret_cast<const float4*>(base + first);
    const float4 lv = *reinterpret_cast<const float4*>(low + first);
    b[0] = bv.x; b[1] = bv.y; b[2] = bv.z; b[3] = bv.w;
    l[0] = lv.x; l[1] = lv.y; l[2] = lv.z; l[3] = lv.w;
  } else {
    for (int i = 0; i < count; ++i) {
      b[i] = base[first + i];
      l[i] = low[first + i];
    }
  }
  for (int i = 0; i < count; ++i) {
    out[first + i] = cast_from_f32<T>(__fadd_rn(b[i], __fmul_rn(scale, l[i])));
  }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

unsigned blocks_for(int64_t n) {
  const int64_t threads = (n + kPerThread - 1) / kPerThread;
  return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
}

template <int G, int W>
void launch_unit_sum(const Parts& parts, float* out, int64_t n, bool vec) {
  unit_sum_kernel<G, W><<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      parts, out, n, vec);
}

template <int G>
void launch_unit_sum_width(int width, const Parts& parts, float* out, int64_t n, bool vec) {
  switch (width) {
    case 1: launch_unit_sum<G, 1>(parts, out, n, vec); break;
    case 2: launch_unit_sum<G, 2>(parts, out, n, vec); break;
    case 3: launch_unit_sum<G, 3>(parts, out, n, vec); break;
    case 4: launch_unit_sum<G, 4>(parts, out, n, vec); break;
    default: TORCH_CHECK(false, "h3_fp32_unit_sum: unsupported unit width ", width);
  }
}

}  // namespace

// parts: groups * W contiguous FP32 CUDA tensors of one shape, group-major (unit 0's pieces
// first). groups in {1, 2, 4, 8}, W in 1..4.
torch::Tensor h3_fp32_unit_sum(std::vector<torch::Tensor> parts, int64_t groups) {
  TORCH_CHECK(groups == 1 || groups == 2 || groups == 4 || groups == 8,
              "h3_fp32_unit_sum: groups must be 1, 2, 4 or 8, got ", groups);
  const int64_t count = static_cast<int64_t>(parts.size());
  TORCH_CHECK(count > 0 && count % groups == 0 && count / groups <= kMaxWidth,
              "h3_fp32_unit_sum: ", count, " parts do not make ", groups, " units of 1..",
              kMaxWidth, " pieces");
  const torch::Tensor& first = parts[0];
  TORCH_CHECK(first.is_cuda(), "h3_fp32_unit_sum: parts must be CUDA tensors");
  Parts pointers{};
  bool vec = true;
  for (int64_t i = 0; i < count; ++i) {
    const torch::Tensor& t = parts[i];
    TORCH_CHECK(t.is_cuda() && t.device() == first.device() && t.scalar_type() == at::kFloat &&
                    t.is_contiguous() && t.sizes() == first.sizes(),
                "h3_fp32_unit_sum: part ", i,
                " must be a contiguous FP32 tensor of the first part's shape and device");
    pointers.p[i] = t.data_ptr<float>();
    vec = vec && aligned16(pointers.p[i]);
  }
  const c10::cuda::CUDAGuard guard(first.device());
  auto out = torch::empty_like(first);
  const int64_t n = first.numel();
  if (n == 0) return out;
  vec = vec && aligned16(out.data_ptr<float>());
  const int width = static_cast<int>(count / groups);
  switch (groups) {
    case 1: launch_unit_sum_width<1>(width, pointers, out.data_ptr<float>(), n, vec); break;
    case 2: launch_unit_sum_width<2>(width, pointers, out.data_ptr<float>(), n, vec); break;
    case 4: launch_unit_sum_width<4>(width, pointers, out.data_ptr<float>(), n, vec); break;
    default: launch_unit_sum_width<8>(width, pointers, out.data_ptr<float>(), n, vec); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// base, low: contiguous FP32 CUDA tensors of one shape; out = cast(base + scale * low).
torch::Tensor h3_fp32_scaled_add_cast(torch::Tensor base, torch::Tensor low, double scale,
                                      c10::ScalarType dtype) {
  TORCH_CHECK(base.is_cuda() && low.is_cuda() && base.device() == low.device(),
              "h3_fp32_scaled_add_cast: base and low must be on one CUDA device");
  TORCH_CHECK(base.scalar_type() == at::kFloat && low.scalar_type() == at::kFloat &&
                  base.is_contiguous() && low.is_contiguous() && base.sizes() == low.sizes(),
              "h3_fp32_scaled_add_cast: base and low must be contiguous FP32 tensors of one shape");
  const c10::cuda::CUDAGuard guard(base.device());
  auto out = torch::empty(base.sizes(), base.options().dtype(dtype));
  const int64_t n = base.numel();
  if (n == 0) return out;
  const bool vec = aligned16(base.data_ptr<float>()) && aligned16(low.data_ptr<float>());
  const float s = static_cast<float>(scale);
  const auto stream = at::cuda::getCurrentCUDAStream();
  switch (dtype) {
    case at::kFloat:
      scaled_add_cast_kernel<float><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(), out.data_ptr<float>(), n, s, vec);
      break;
    case at::kHalf:
      scaled_add_cast_kernel<__half><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(),
          reinterpret_cast<__half*>(out.data_ptr()), n, s, vec);
      break;
    case at::kBFloat16:
      scaled_add_cast_kernel<__nv_bfloat16><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n, s, vec);
      break;
    default:
      TORCH_CHECK(false, "h3_fp32_scaled_add_cast: unsupported dtype ", dtype);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
