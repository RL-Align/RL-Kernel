// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 elementwise tails of the strict LoRA and routed-expert paths, each in one launch:
//
//   k31_lora_add_rows      base[r, c] = bf16(fp32(base) + fp32(delta) * scale)   where mask[r]
//   k31_combine_slots      acc = o[t, 0, c] * w[t, 0];  acc = acc + o[t, s, c] * w[t, s], s = 1 ..
//                          out[t, c] = bf16(acc), o = the slot outputs, after the line above when
//                          an adapter is given
//
// They have the bits of ``lora_add_rows`` / ``combine_slots`` in
// rl_engine/integrations/common/kimi_k31_strict_math.py: every product and every sum rounds to FP32
// on its own (no fused multiply-add). An output value depends on its own row only. ``scale`` and
// ``mask`` are read by the kernel, so a CUDA graph sees their values at replay.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_lora_combine.cu needs IEEE FP32 math; do not build with --use_fast_math"
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kPerThread = 8;
constexpr int64_t kCols = kThreads * kPerThread;  // columns of one row a CTA works on

__device__ __forceinline__ float lora_add(float base, float delta, float scale) {
  return __bfloat162float(__float2bfloat16_rn(__fadd_rn(base, __fmul_rn(delta, scale))));
}

// The delta's columns are those of d0 followed by those of d1 (n0 columns in d0).
__global__ void __launch_bounds__(kThreads)
k31_lora_add_rows_kernel(__nv_bfloat16* base, int64_t stride, const __nv_bfloat16* d0, int64_t n0,
                         const __nv_bfloat16* d1, int64_t n1, const float* scale, const bool* mask,
                         int64_t cols, int64_t segs) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) / segs;
  if (!mask[row]) return;
  const int64_t first = (static_cast<int64_t>(blockIdx.x) - row * segs) * kCols + threadIdx.x;
  const float s = *scale;
  for (int j = 0; j < kPerThread; ++j) {
    const int64_t c = first + static_cast<int64_t>(j) * kThreads;
    if (c >= cols) return;
    const __nv_bfloat16 d = c < n0 ? d0[row * n0 + c] : d1[row * n1 + (c - n0)];
    __nv_bfloat16* p = base + row * stride + c;
    *p = __float2bfloat16_rn(lora_add(__bfloat162float(*p), __bfloat162float(d), s));
  }
}

__global__ void __launch_bounds__(kThreads)
k31_combine_slots_kernel(const __nv_bfloat16* __restrict__ slots, const float* __restrict__ w,
                         const __nv_bfloat16* __restrict__ delta, const float* scale,
                         const bool* mask, __nv_bfloat16* __restrict__ out, int64_t k, int64_t cols,
                         int64_t segs) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) / segs;
  const int64_t first = (static_cast<int64_t>(blockIdx.x) - row * segs) * kCols + threadIdx.x;
  const bool add = delta != nullptr && mask[row];
  const float s = add ? *scale : 0.0f;
  float acc[kPerThread];
  for (int64_t q = 0; q < k; ++q) {
    const float weight = w[row * k + q];
    const int64_t at = (row * k + q) * cols;
    for (int j = 0; j < kPerThread; ++j) {
      const int64_t c = first + static_cast<int64_t>(j) * kThreads;
      if (c >= cols) break;
      float v = __bfloat162float(slots[at + c]);
      if (add) v = lora_add(v, __bfloat162float(delta[at + c]), s);
      const float term = __fmul_rn(v, weight);
      acc[j] = q == 0 ? term : __fadd_rn(acc[j], term);
    }
  }
  for (int j = 0; j < kPerThread; ++j) {
    const int64_t c = first + static_cast<int64_t>(j) * kThreads;
    if (c >= cols) return;
    out[row * cols + c] = __float2bfloat16_rn(acc[j]);
  }
}

const __nv_bfloat16* bf16(const torch::Tensor& t) {
  return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}

void check_adapter(const char* name, const torch::Tensor& like, const torch::Tensor& scale,
                   const torch::Tensor& mask) {
  TORCH_CHECK(scale.device() == like.device() && scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == 1,
              name, ": scale must be one FP32 value on the device of the rows");
  TORCH_CHECK(mask.device() == like.device() && mask.scalar_type() == torch::kBool &&
                  mask.dim() == 1 && mask.size(0) == like.size(0) && mask.is_contiguous(),
              name, ": mask must be a contiguous bool tensor with one value per row");
}

unsigned int grid(const char* name, int64_t rows, int64_t segs) {
  TORCH_CHECK(rows * segs <= INT32_MAX, name, ": launch grid is too large");
  return static_cast<unsigned int>(rows * segs);
}

}  // namespace

void k31_lora_add_rows_cuda(torch::Tensor base, std::vector<torch::Tensor> deltas,
                            torch::Tensor scale, torch::Tensor mask) {
  constexpr const char* kName = "k31_lora_add_rows";
  TORCH_CHECK(base.is_cuda() && base.scalar_type() == torch::kBFloat16 && base.dim() == 2,
              kName, ": base must be a CUDA BF16 matrix");
  TORCH_CHECK(base.size(1) <= 1 || base.stride(1) == 1, kName, ": base columns must be adjacent");
  TORCH_CHECK(base.size(0) <= 1 || base.stride(0) >= base.size(1), kName, ": base rows overlap");
  TORCH_CHECK(deltas.size() == 1 || deltas.size() == 2, kName, ": 1 or 2 deltas, got ",
              deltas.size());
  int64_t cols = 0;
  for (auto& d : deltas) {
    TORCH_CHECK(d.device() == base.device() && d.scalar_type() == torch::kBFloat16 &&
                    d.dim() == 2 && d.size(0) == base.size(0),
                kName, ": deltas must be BF16 matrices with the rows of base, on its device");
    d = d.contiguous();
    cols += d.size(1);
  }
  TORCH_CHECK(cols == base.size(1), kName, ": deltas have ", cols, " columns, base has ",
              base.size(1));
  check_adapter(kName, base, scale, mask);
  if (base.numel() == 0) return;
  const int64_t segs = (cols + kCols - 1) / kCols;
  const bool two = deltas.size() == 2;
  k31_lora_add_rows_kernel<<<grid(kName, base.size(0), segs), kThreads, 0,
                             at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(base.data_ptr<at::BFloat16>()), base.stride(0),
      bf16(deltas[0]), deltas[0].size(1), two ? bf16(deltas[1]) : nullptr,
      two ? deltas[1].size(1) : 0, scale.data_ptr<float>(), mask.data_ptr<bool>(), cols, segs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor k31_combine_slots_cuda(torch::Tensor slots, torch::Tensor w,
                                     std::optional<torch::Tensor> delta,
                                     std::optional<torch::Tensor> scale,
                                     std::optional<torch::Tensor> mask) {
  constexpr const char* kName = "k31_combine_slots";
  TORCH_CHECK(slots.is_cuda() && slots.scalar_type() == torch::kBFloat16 && slots.dim() == 3 &&
                  slots.size(1) > 0,
              kName, ": slots must be a CUDA BF16 tensor [rows, slots, columns]");
  TORCH_CHECK(w.device() == slots.device() && w.scalar_type() == torch::kFloat32 && w.dim() == 2 &&
                  w.size(0) == slots.size(0) && w.size(1) == slots.size(1),
              kName, ": w must be FP32 [rows, slots] on the device of slots");
  TORCH_CHECK(delta.has_value() == scale.has_value() && delta.has_value() == mask.has_value(),
              kName, ": delta, scale and mask come together");
  slots = slots.contiguous();
  w = w.contiguous();
  torch::Tensor d;
  if (delta.has_value()) {
    d = delta->contiguous();
    TORCH_CHECK(d.device() == slots.device() && d.scalar_type() == torch::kBFloat16 &&
                    d.sizes() == slots.sizes(),
                kName, ": delta must match slots");
    check_adapter(kName, slots, *scale, *mask);
  }
  const int64_t rows = slots.size(0), k = slots.size(1), cols = slots.size(2);
  auto out = torch::empty({rows, cols}, slots.options());
  if (out.numel() == 0) return out;
  const int64_t segs = (cols + kCols - 1) / kCols;
  k31_combine_slots_kernel<<<grid(kName, rows, segs), kThreads, 0,
                             at::cuda::getCurrentCUDAStream()>>>(
      bf16(slots), w.data_ptr<float>(), d.defined() ? bf16(d) : nullptr,
      d.defined() ? scale->data_ptr<float>() : nullptr,
      d.defined() ? mask->data_ptr<bool>() : nullptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), k, cols, segs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
