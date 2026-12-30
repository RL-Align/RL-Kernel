// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant CUDA partial rotary / interleaved mRoPE kernel (QW4-20).
//
// Applies GPT-NeoX rotate-half on the leading `rotary_dim` dimensions of each
// head vector of width `D` (`half = rotary_dim / 2`) while copying the trailing
// `[rotary_dim, D)` passthrough dimensions bit-for-bit without float conversion.
//
// Each warp (32 lanes) owns whole rows of `[n_rows, D]` via a grid-stride loop
// with no cross-row or cross-warp state, guaranteeing Axis-A bitwise batch
// invariance across arbitrary batch sizes, padding, and packed layouts.
//
// Both head-major `[B, H, S, D]` and token-major `[T, H, D]` layouts are
// indexed directly in the kernel without intermediate transpose copies.
// Rotation arithmetic uses explicit IEEE-754 round-to-nearest-even FP32
// intrinsics (`__fmul_rn`, `__fsub_rn`, `__fadd_rn`) so forward and orthogonal
// backward (`sin_sign = -1`) match the PyTorch FP32 golden bit-for-bit across
// SM80/SM86/SM89/SM90/SM100.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "mrope_cuda requires precise FP32 math; disable --use_fast_math"
#endif

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;  // 256
constexpr int64_t kMaxGridBlocks = 65535;

template <typename scalar_t, bool kVecPassthrough>
__global__ void __launch_bounds__(kThreadsPerBlock) mrope_apply_cuda_kernel(
    const scalar_t* __restrict__ x,    // [n_rows, D]
    const float* __restrict__ cos,     // [table_len, half]
    const float* __restrict__ sin,     // [table_len, half]
    scalar_t* __restrict__ out,        // [n_rows, D]
    const int64_t n_rows,
    const int64_t head_dim,
    const int64_t half,
    const int64_t num_heads,
    const int64_t seq_len,
    const int64_t table_batch,
    const bool token_major,
    const float sin_sign) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x >> 5;
  const int64_t start_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
  const int64_t grid_rows = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  const int64_t rotary_dim = half * 2;
  const int64_t pass_bytes = (head_dim - rotary_dim) * static_cast<int64_t>(sizeof(scalar_t));
  const int64_t pass_u32 = pass_bytes >> 2;

  for (int64_t row = start_row; row < n_rows; row += grid_rows) {
    int64_t table_idx = 0;
    if (token_major) {
      table_idx = row / num_heads;
    } else {
      const int64_t s = row % seq_len;
      const int64_t b = row / (num_heads * seq_len);
      table_idx = (table_batch == 1 ? 0 : b) * seq_len + s;
    }

    const int64_t x_base = row * head_dim;
    const int64_t cs_base = table_idx * half;

    for (int64_t i = lane; i < half; i += kWarpSize) {
      const float c = cos[cs_base + i];
      const float sn = __fmul_rn(sin[cs_base + i], sin_sign);
      const float x1 = static_cast<float>(x[x_base + i]);
      const float x2 = static_cast<float>(x[x_base + i + half]);

      const float out1 = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, sn));
      const float out2 = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, sn));

      out[x_base + i] = static_cast<scalar_t>(out1);
      out[x_base + i + half] = static_cast<scalar_t>(out2);
    }

    if constexpr (kVecPassthrough) {
      // 32 lanes * 4 B = 128 B cache-line-aligned bitwise passthrough copy.
      const auto* src_u32 = reinterpret_cast<const uint32_t*>(x + x_base + rotary_dim);
      auto* dst_u32 = reinterpret_cast<uint32_t*>(out + x_base + rotary_dim);
      for (int64_t j = lane; j < pass_u32; j += kWarpSize) {
        dst_u32[j] = src_u32[j];
      }
    } else {
      for (int64_t d = rotary_dim + lane; d < head_dim; d += kWarpSize) {
        out[x_base + d] = x[x_base + d];
      }
    }
  }
}

template <typename scalar_t>
void launch_mrope_kernel(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& out,
    int64_t n_rows,
    int64_t head_dim,
    int64_t half,
    int64_t num_heads,
    int64_t seq_len,
    int64_t table_batch,
    bool token_major,
    float sin_sign,
    cudaStream_t stream) {
  const int64_t blocks_needed = (n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int grid = static_cast<int>(std::min(blocks_needed, kMaxGridBlocks));

  const auto* x_ptr = x.data_ptr<scalar_t>();
  auto* out_ptr = out.data_ptr<scalar_t>();
  const int64_t rotary_dim = half * 2;
  const bool can_vec_pass =
      ((rotary_dim * static_cast<int64_t>(sizeof(scalar_t))) % 4 == 0) &&
      ((head_dim * static_cast<int64_t>(sizeof(scalar_t))) % 4 == 0) &&
      ((reinterpret_cast<uintptr_t>(x_ptr) % 4) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_ptr) % 4) == 0);

  if (can_vec_pass) {
    mrope_apply_cuda_kernel<scalar_t, true><<<grid, kThreadsPerBlock, 0, stream>>>(
        x_ptr,
        cos.data_ptr<float>(),
        sin.data_ptr<float>(),
        out_ptr,
        n_rows,
        head_dim,
        half,
        num_heads,
        seq_len,
        table_batch,
        token_major,
        sin_sign);
  } else {
    mrope_apply_cuda_kernel<scalar_t, false><<<grid, kThreadsPerBlock, 0, stream>>>(
        x_ptr,
        cos.data_ptr<float>(),
        sin.data_ptr<float>(),
        out_ptr,
        n_rows,
        head_dim,
        half,
        num_heads,
        seq_len,
        table_batch,
        token_major,
        sin_sign);
  }
}

}  // namespace

torch::Tensor mrope_apply_cuda(
    torch::Tensor x,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t num_heads,
    int64_t seq_len,
    int64_t table_batch,
    bool token_major,
    double sin_sign) {
  TORCH_CHECK(x.is_cuda(), "mrope_apply_cuda: x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "mrope_apply_cuda: x must be 2-D [n_rows, head_dim]");
  TORCH_CHECK(x.is_contiguous(), "mrope_apply_cuda: x must be contiguous");
  TORCH_CHECK(cos.is_cuda() && sin.is_cuda(), "mrope_apply_cuda: cos and sin must be CUDA tensors");
  TORCH_CHECK(cos.device() == x.device() && sin.device() == x.device(),
              "mrope_apply_cuda: cos and sin must be on the same device as x");
  TORCH_CHECK(cos.scalar_type() == torch::kFloat32 && sin.scalar_type() == torch::kFloat32,
              "mrope_apply_cuda: cos and sin must be fp32");
  TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2,
              "mrope_apply_cuda: cos and sin must be 2-D [table_len, half]");
  TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(),
              "mrope_apply_cuda: cos and sin must be contiguous");
  TORCH_CHECK(cos.sizes() == sin.sizes(), "mrope_apply_cuda: cos and sin shapes must match");

  const int64_t n_rows = x.size(0);
  const int64_t head_dim = x.size(1);
  const int64_t table_len = cos.size(0);
  const int64_t half = cos.size(1);
  const int64_t rotary_dim = half * 2;

  TORCH_CHECK(half > 0, "mrope_apply_cuda: rotary_dim must be positive");
  TORCH_CHECK(rotary_dim <= head_dim,
              "mrope_apply_cuda: rotary_dim (", rotary_dim, ") exceeds head_dim (", head_dim, ")");
  TORCH_CHECK(num_heads > 0, "mrope_apply_cuda: num_heads must be positive");

  if (token_major) {
    TORCH_CHECK(n_rows == table_len * num_heads,
                "mrope_apply_cuda: token-major n_rows (", n_rows,
                ") must equal table_len * num_heads (", table_len * num_heads, ")");
  } else {
    TORCH_CHECK(seq_len >= 0 && table_batch >= 0,
                "mrope_apply_cuda: seq_len and table_batch must be non-negative");
    TORCH_CHECK(table_len == table_batch * seq_len,
                "mrope_apply_cuda: head-major table_len (", table_len,
                ") must equal table_batch * seq_len (", table_batch * seq_len, ")");
    if (n_rows > 0) {
      TORCH_CHECK(seq_len > 0 && table_batch > 0,
                  "mrope_apply_cuda: seq_len and table_batch must be positive when n_rows > 0");
      TORCH_CHECK(n_rows % (num_heads * seq_len) == 0,
                  "mrope_apply_cuda: head-major n_rows must be divisible by num_heads * seq_len");
      const int64_t batch = n_rows / (num_heads * seq_len);
      TORCH_CHECK(table_batch == 1 || table_batch == batch,
                  "mrope_apply_cuda: table_batch (", table_batch,
                  ") must be 1 or match batch (", batch, ")");
    }
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto out = torch::empty_like(x);
  if (n_rows == 0) {
    return out;
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  const float sign_f32 = static_cast<float>(sin_sign);

  AT_DISPATCH_SWITCH(
      x.scalar_type(),
      "mrope_apply_cuda",
      AT_DISPATCH_CASE(
          at::ScalarType::Float,
          [&] {
            launch_mrope_kernel<float>(
                x, cos, sin, out, n_rows, head_dim, half, num_heads, seq_len, table_batch,
                token_major, sign_f32, stream);
          })
      AT_DISPATCH_CASE(
          at::ScalarType::BFloat16,
          [&] {
            launch_mrope_kernel<at::BFloat16>(
                x, cos, sin, out, n_rows, head_dim, half, num_heads, seq_len, table_batch,
                token_major, sign_f32, stream);
          })
      AT_DISPATCH_CASE(
          at::ScalarType::Half,
          [&] {
            launch_mrope_kernel<at::Half>(
                x, cos, sin, out, n_rows, head_dim, half, num_heads, seq_len, table_batch,
                token_major, sign_f32, stream);
          }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
