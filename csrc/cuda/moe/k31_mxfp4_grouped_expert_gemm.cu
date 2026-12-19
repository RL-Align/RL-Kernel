// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi K3.1 canonical LoRA backward. The shared K31 LoRA kernels own the
// forward. Keep d and du in FP32 until the input and parameter gradients
// have incorporated every contribution in canonical order.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <limits>

#if defined(__USE_FAST_MATH__) || defined(__FAST_MATH__)
#error "K31 grouped experts require precise FP32 math"
#endif

namespace {
using at::Tensor;
using BF = __nv_bfloat16;
constexpr int kThreads = 128;
constexpr int64_t kMax = std::numeric_limits<int>::max();

void check(const Tensor& x, const Tensor& t, at::ScalarType dtype, int dim) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.scalar_type() == dtype &&
              t.dim() == dim && t.is_contiguous() && !t.is_neg() && t.layout() == at::kStrided,
              "K31 requires contiguous, resolved CUDA tensors of the specified type and rank");
}

void matrix(const Tensor& x, at::ScalarType dtype = at::kBFloat16) {
  check(x, x, dtype, 2);
  const auto* prop = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(prop->major == 9 && prop->minor == 0, "K31 requires Hopper SM90");
  TORCH_CHECK(x.size(0) <= kMax && x.size(1) > 0 && x.size(1) <= kMax, "invalid K31 shape");
}

int blocks(int64_t num, int threads = kThreads) {
  TORCH_CHECK(num > 0 && num <= kMax * threads, "K31 grid.x limit exceeded");
  return static_cast<int>((num - 1) / threads + 1);
}

const BF* bf(const Tensor& x) {
  return reinterpret_cast<const BF*>(x.const_data_ptr<at::BFloat16>());
}
BF* dest(Tensor& x) {
  return reinterpret_cast<BF*>(x.mutable_data_ptr<at::BFloat16>());
}
__device__ __forceinline__ int64_t tid() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// ids is the device-resident expansion of the expert offsets. Guard the
// descriptor value before doing any pointer arithmetic, also on graph replay.
__device__ __forceinline__ int expert(const int* ids, int row, int count) {
  const int id = ids[row];
  CUDA_KERNEL_ASSERT(id >= 0 && id < count);
  return id >= 0 && id < count ? id : 0;
}

__global__ void lora_vjp(const float* d, const BF* w, const int* ids, float* out,
                         int64_t size, int banks, int cols, int inner) {
  const int64_t index = tid();
  if (index >= size) return;
  const int row = index / cols;
  const int j = index % cols;
  const int64_t bank = banks == 1 ? 0 : expert(ids, row, banks);
  const int64_t start = static_cast<int64_t>(row) * inner;
  w += bank * cols * inner;
  float acc = 0.f;
  for (int64_t i = 0; i < inner; ++i) {
    acc = __fadd_rn(acc, __fmul_rn(d[start + i], __bfloat162float(w[i * cols + j])));
  }
  out[index] = acc;
}

// Rows are in canonical key order for each segment. One accumulator owns a
// complete parameter gradient across all microbatches, including empty banks.
__global__ void param_grad(const BF* x, const float* d, const int* offsets, BF* out,
                           int64_t size, int m, int n, int k) {
  const int64_t i = tid();
  if (i >= size) return;
  const int e = i / k / n;
  const int begin = offsets[e], end = offsets[e + 1];
  CUDA_KERNEL_ASSERT(0 <= begin && begin <= end && end <= m);
  if (begin < 0 || end > m) return;
  float sum = 0.f;
  for (int64_t row = begin; row < end; ++row) {
    sum = __fadd_rn(sum, __fmul_rn(d[row * n + i / k % n], __bfloat162float(x[row * k + i % k])));
  }
  out[i] = __float2bfloat16_rn(sum);
}
}  // namespace

const char* k31_mxfp4_grouped_gemm_kernel_id() {
  return "k31-mxfp4-triton-sm90-v3";
}

Tensor k31_mxfp4_lora_vjp(const Tensor& d, const Tensor& w, const Tensor& ids) {
  matrix(d, at::kFloat);
  check(d, w, at::kBFloat16, 3);
  check(d, ids, at::kInt, 1);
  const int64_t cols = w.size(2);
  TORCH_CHECK(w.size(0) > 0 && w.size(0) <= 896 && cols > 0 && cols <= kMax &&
              w.size(1) == d.size(1) && ids.numel() == d.size(0), "invalid K31 adapter");
  const c10::cuda::CUDAGuard guard(d.device());
  auto y = at::empty({d.size(0), cols}, d.options());
  if (!d.size(0)) return y;
  lora_vjp<<<blocks(y.numel()), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      d.data_ptr<float>(), bf(w), ids.data_ptr<int>(), y.data_ptr<float>(),
      y.numel(), w.size(0), cols, d.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

Tensor k31_mxfp4_lora_grad(const Tensor& x, const Tensor& d, const Tensor& offsets) {
  matrix(x);
  check(x, d, at::kFloat, 2);
  check(x, offsets, at::kInt, 1);
  TORCH_CHECK(d.size(0) == x.size(0) && d.size(1) > 0 && d.size(1) <= kMax &&
              offsets.numel() >= 2 && offsets.numel() <= 897, "invalid K31 adapter reduction");
  const c10::cuda::CUDAGuard guard(x.device());
  auto result = at::empty({offsets.numel() - 1, d.size(1), x.size(1)}, x.options());
  param_grad<<<blocks(result.numel()), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), d.data_ptr<float>(), offsets.data_ptr<int>(), dest(result),
      result.numel(), x.size(0), d.size(1), x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}
