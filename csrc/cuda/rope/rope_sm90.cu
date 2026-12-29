// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// CUDA RoPE kernel for SM90 (GPT-NeoX / HF rotate-half), matching NativeRoPEOp.
//
// For a row (one [B, H, S] token vector of width D, half = D / 2) at sequence
// index s = row % S and pair index i in [0, half):
//
//   c = cos[s, i]              (fp32, precomputed to match the reference math)
//   sn = sin[s, i] * sin_sign  (sin_sign = +1 forward, -1 backward)
//   out[i]        = x[i] * c - x[i + half] * sn
//   out[i + half] = x[i + half] * c + x[i] * sn
//
// The elementwise rotation is done in fp32 and rounded back to the input dtype.
// Backward reuses the same kernel with sin_sign = -1 (RoPE is an orthogonal
// per-position rotation, so grad_x = grad_out * cos - rotate_half(grad_out) * sin).
//
// rope_apply_token_major_sm90 runs the same rotation on the frameworks' own
// layout, [tokens, heads * D], for Q and optionally K in one launch. It reads
// row positions[token] of the cos/sin table, so the caller needs neither the
// transposes nor a table per call. Both kernels share rotate_pair().
//
// qk_norm_rope_token_major_sm90 puts Qwen3's per-head RMSNorm of Q and K in
// front of that rotation, still in one launch. It gives the bits of
// torch.nn.functional.rms_norm followed by rope_apply_token_major_sm90.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <tuple>

namespace {

// (x1, x2) is one column pair of a head. The compiler may fuse either product of
// a rotation, and the choice changes the last bit, so the rounding is written out:
// every kernel here fuses the product with x1.
__device__ __forceinline__ float rotate_low(float x1, float x2, float c, float sn) {
  return __fmaf_rn(x1, c, -__fmul_rn(x2, sn));
}

__device__ __forceinline__ float rotate_high(float x1, float x2, float c, float sn) {
  return __fmaf_rn(x1, sn, __fmul_rn(x2, c));
}

template <typename scalar_t>
__device__ __forceinline__ void rotate_pair(
    const scalar_t* __restrict__ x, scalar_t* __restrict__ out, int half, float c, float sn) {
  const float x1 = static_cast<float>(x[0]);
  const float x2 = static_cast<float>(x[half]);
  out[0] = static_cast<scalar_t>(rotate_low(x1, x2, c, sn));
  out[half] = static_cast<scalar_t>(rotate_high(x1, x2, c, sn));
}

template <typename scalar_t>
__global__ void rope_apply_sm90_kernel(
    const scalar_t* __restrict__ x,   // [n_rows, D]
    const float* __restrict__ cos,    // [S, half]
    const float* __restrict__ sin,    // [S, half]
    scalar_t* __restrict__ out,       // [n_rows, D]
    const int64_t n_rows,
    const int S,
    const int half,
    const float sin_sign) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t total = n_rows * static_cast<int64_t>(half);
  if (idx >= total) {
    return;
  }

  const int64_t row = idx / half;
  const int i = static_cast<int>(idx % half);
  const int seq = static_cast<int>(row % S);

  const float c = cos[seq * half + i];
  const float sn = sin[seq * half + i] * sin_sign;

  const int64_t base = row * (2LL * half);
  rotate_pair(x + base + i, out + base + i, half, c, sn);
}

template <typename scalar_t>
__global__ void rope_token_major_kernel(
    const scalar_t* __restrict__ q,         // [tokens, q_heads * D], row stride q_stride
    const scalar_t* __restrict__ k,         // [tokens, k_heads * D], row stride k_stride
    const int64_t* __restrict__ positions,  // [tokens], row of the cos/sin table
    const float* __restrict__ cos,          // [table_rows, half]
    const float* __restrict__ sin,          // [table_rows, half]
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    const int64_t tokens,
    const int64_t q_stride,
    const int64_t k_stride,
    const int q_heads,
    const int k_heads,
    const int half,
    const int64_t table_rows,
    const float sin_sign) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t pairs_per_token = static_cast<int64_t>(q_heads + k_heads) * half;
  if (idx >= tokens * pairs_per_token) {
    return;
  }

  const int64_t token = idx / pairs_per_token;
  const int in_token = static_cast<int>(idx - token * pairs_per_token);
  const int head = in_token / half;
  const int i = in_token - head * half;

  // A position outside the table gives NaN: the caller cannot check it without
  // a host sync, and it must not pass as a rotation.
  const int64_t position = positions[token];
  const bool known = position >= 0 && position < table_rows;
  const float c = known ? cos[position * half + i] : NAN;
  const float sn = known ? sin[position * half + i] * sin_sign : NAN;

  if (head < q_heads) {
    const int64_t offset = static_cast<int64_t>(head) * 2 * half + i;
    rotate_pair(q + token * q_stride + offset,
                q_out + token * q_heads * 2 * half + offset, half, c, sn);
  } else {
    const int64_t offset = static_cast<int64_t>(head - q_heads) * 2 * half + i;
    rotate_pair(k + token * k_stride + offset,
                k_out + token * k_heads * 2 * half + offset, half, c, sn);
  }
}

// Bits of F.rms_norm for one 128-wide head per warp. PyTorch 2.10 runs
// vectorized_layer_norm_kernel (ATen/native/cuda/layer_norm_kernel.cu): each of
// 32 threads adds the squares of four neighbours with FMAs, the warp folds with
// offsets 16, 8, 4, 2, 1, and the norm is (x * rsqrt(sum / 128 + eps)) * weight.
// The order does not depend on the number of rows. Rounding is spelled out here
// because these steps must match another library; the caller compares the result
// with the installed PyTorch before it uses this kernel.
constexpr int kNormHeadDim = 128;
constexpr int kNormWarp = 32;
constexpr int kNormPerLane = kNormHeadDim / kNormWarp;
constexpr unsigned kFullWarp = 0xffffffffu;

template <typename scalar_t>
__global__ void qk_norm_rope_token_major_kernel(
    const scalar_t* __restrict__ q,         // [tokens, q_heads * 128], row stride q_stride
    const scalar_t* __restrict__ k,         // [tokens, k_heads * 128], row stride k_stride
    const scalar_t* __restrict__ q_weight,  // [128]
    const scalar_t* __restrict__ k_weight,  // [128]
    const int64_t* __restrict__ positions,  // [tokens], row of the cos/sin table
    const float* __restrict__ cos,          // [table_rows, 64]
    const float* __restrict__ sin,          // [table_rows, 64]
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    const int64_t tokens,
    const int64_t q_stride,
    const int64_t k_stride,
    const int q_heads,
    const int k_heads,
    const int64_t table_rows,
    const float q_eps,
    const float k_eps) {
  constexpr int half = kNormHeadDim / 2;
  const int lane = threadIdx.x % kNormWarp;
  const int64_t row =
      blockIdx.x * static_cast<int64_t>(blockDim.x / kNormWarp) + threadIdx.x / kNormWarp;
  if (row >= tokens * (q_heads + k_heads)) {
    return;  // the whole warp leaves
  }
  const int64_t token = row / (q_heads + k_heads);
  const int in_token = static_cast<int>(row - token * (q_heads + k_heads));
  const bool is_query = in_token < q_heads;
  const int head = is_query ? in_token : in_token - q_heads;
  const scalar_t* x =
      (is_query ? q + token * q_stride : k + token * k_stride) + head * kNormHeadDim;
  const scalar_t* weight = is_query ? q_weight : k_weight;
  scalar_t* out = is_query ? q_out + (token * q_heads + head) * kNormHeadDim
                           : k_out + (token * k_heads + head) * kNormHeadDim;

  float value[kNormPerLane];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kNormPerLane; ++j) {
    value[j] = static_cast<float>(x[lane * kNormPerLane + j]);
    sum = __fmaf_rn(value[j], value[j], sum);
  }
#pragma unroll
  for (int offset = kNormWarp / 2; offset > 0; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(kFullWarp, sum, offset));
  }
  sum = __shfl_sync(kFullWarp, sum, 0);
  const float rstd = rsqrtf(
      __fadd_rn(__fmul_rn(sum, 1.0f / kNormHeadDim), is_query ? q_eps : k_eps));

  const int64_t position = positions[token];
  const bool known = position >= 0 && position < table_rows;
#pragma unroll
  for (int j = 0; j < kNormPerLane; ++j) {
    const int column = lane * kNormPerLane + j;
    const int i = column % half;
    // The separate operators store the norm in the input dtype before the rotation.
    const float own = static_cast<float>(static_cast<scalar_t>(
        __fmul_rn(__fmul_rn(value[j], rstd), static_cast<float>(weight[column]))));
    const float other = __shfl_xor_sync(kFullWarp, own, kNormWarp / 2);
    const float c = known ? cos[position * half + i] : NAN;
    const float sn = known ? sin[position * half + i] : NAN;
    out[column] = static_cast<scalar_t>(
        column < half ? rotate_low(own, other, c, sn) : rotate_high(other, own, c, sn));
  }
}

void check_positions_and_table(
    const torch::Tensor& positions, const torch::Tensor& cos, const torch::Tensor& sin,
    int64_t head_dim) {
  TORCH_CHECK(head_dim > 0 && head_dim % 2 == 0, "token-major rope: head_dim must be even");
  TORCH_CHECK(positions.is_cuda() && positions.dim() == 1 && positions.is_contiguous() &&
                  positions.scalar_type() == torch::kInt64,
              "token-major rope: positions must be contiguous int64 [tokens] on CUDA");
  TORCH_CHECK(cos.dim() == 2 && cos.size(0) > 0 && cos.size(1) == head_dim / 2 &&
                  sin.sizes() == cos.sizes(),
              "token-major rope: cos/sin must be [rows, head_dim / 2]");
  for (const auto& table : {cos, sin}) {
    TORCH_CHECK(table.is_cuda() && table.device() == positions.device() &&
                    table.scalar_type() == torch::kFloat32 && table.is_contiguous(),
                "token-major rope: cos/sin must be contiguous fp32 on the input's device");
  }
}

void check_token_major(const torch::Tensor& x, const torch::Tensor& positions, int64_t head_dim) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) > 0 && x.size(1) % head_dim == 0 &&
                  x.stride(1) == 1 && x.size(0) == positions.size(0) &&
                  x.device() == positions.device(),
              "token-major rope: x must be CUDA [tokens, heads * head_dim] with unit inner stride");
}

}  // namespace

// x: [n_rows, D] contiguous (any float dtype); cos/sin: [S, half] fp32 contiguous.
torch::Tensor rope_apply_sm90(
    torch::Tensor x,
    torch::Tensor cos,
    torch::Tensor sin,
    double sin_sign) {
  TORCH_CHECK(x.is_cuda(), "rope: x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "rope: x must be 2-D [n_rows, D]");
  TORCH_CHECK(x.is_contiguous(), "rope: x must be contiguous");
  TORCH_CHECK(cos.is_cuda() && sin.is_cuda(), "rope: cos/sin must be CUDA tensors");
  TORCH_CHECK(cos.scalar_type() == torch::kFloat32 && sin.scalar_type() == torch::kFloat32,
              "rope: cos/sin must be fp32");
  TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(), "rope: cos/sin must be contiguous");

  const int64_t n_rows = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK(D % 2 == 0, "rope: head_dim must be even");
  const int half = static_cast<int>(D / 2);
  const int S = static_cast<int>(cos.size(0));
  TORCH_CHECK(cos.size(1) == half && sin.size(1) == half,
              "rope: cos/sin last dim must equal head_dim/2");
  TORCH_CHECK(S > 0 && n_rows % S == 0,
              "rope: n_rows must be divisible by seq length S");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto out = torch::empty_like(x);

  const int64_t total = n_rows * static_cast<int64_t>(half);
  const int threads = 256;
  const int64_t blocks = (total + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "rope_apply_sm90", [&] {
        rope_apply_sm90_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(),
            cos.data_ptr<float>(),
            sin.data_ptr<float>(),
            out.data_ptr<scalar_t>(),
            n_rows,
            S,
            half,
            static_cast<float>(sin_sign));
      });
  return out;
}

// q (and k): [tokens, heads * head_dim]; positions: int64 [tokens]; cos/sin: [rows, head_dim / 2]
// fp32 contiguous. Without k the second result is an undefined tensor.
std::tuple<torch::Tensor, torch::Tensor> rope_apply_token_major_sm90(
    torch::Tensor q,
    torch::optional<torch::Tensor> k,
    torch::Tensor positions,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t head_dim,
    double sin_sign) {
  check_positions_and_table(positions, cos, sin, head_dim);
  check_token_major(q, positions, head_dim);
  const bool with_k = k.has_value();
  if (with_k) {
    check_token_major(*k, positions, head_dim);
    TORCH_CHECK(k->scalar_type() == q.scalar_type(), "token-major rope: Q and K dtypes differ");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  auto q_out = torch::empty(q.sizes(), q.options());
  auto k_out = with_k ? torch::empty(k->sizes(), k->options()) : torch::Tensor();
  const int64_t tokens = q.size(0);
  if (tokens == 0) {
    return {q_out, k_out};
  }

  const int half = static_cast<int>(head_dim / 2);
  const int q_heads = static_cast<int>(q.size(1) / head_dim);
  const int k_heads = with_k ? static_cast<int>(k->size(1) / head_dim) : 0;
  const int threads = 256;
  const int64_t total = tokens * static_cast<int64_t>(q_heads + k_heads) * half;
  const int64_t blocks = (total + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "rope_apply_token_major_sm90", [&] {
        rope_token_major_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            q.data_ptr<scalar_t>(),
            with_k ? k->data_ptr<scalar_t>() : nullptr,
            positions.data_ptr<int64_t>(),
            cos.data_ptr<float>(),
            sin.data_ptr<float>(),
            q_out.data_ptr<scalar_t>(),
            with_k ? k_out.data_ptr<scalar_t>() : nullptr,
            tokens,
            q.stride(0),
            with_k ? k->stride(0) : 0,
            q_heads,
            k_heads,
            half,
            cos.size(0),
            static_cast<float>(sin_sign));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_out, k_out};
}

// q and k: [tokens, heads * 128]; q_weight and k_weight: [128] in the same dtype; the rest as in
// rope_apply_token_major_sm90. Forward only.
std::tuple<torch::Tensor, torch::Tensor> qk_norm_rope_token_major_sm90(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor positions,
    torch::Tensor cos,
    torch::Tensor sin,
    double q_eps,
    double k_eps) {
  check_positions_and_table(positions, cos, sin, kNormHeadDim);
  check_token_major(q, positions, kNormHeadDim);
  check_token_major(k, positions, kNormHeadDim);
  TORCH_CHECK(k.scalar_type() == q.scalar_type(), "qk-norm rope: Q and K dtypes differ");
  // The arithmetic is FP32, while F.rms_norm would use FP64 for FP64 rows.
  TORCH_CHECK(q.scalar_type() != torch::kFloat64, "qk-norm rope: FP64 is not supported");
  for (const auto& weight : {q_weight, k_weight}) {
    TORCH_CHECK(weight.is_cuda() && weight.device() == q.device() && weight.dim() == 1 &&
                    weight.size(0) == kNormHeadDim && weight.is_contiguous() &&
                    weight.scalar_type() == q.scalar_type(),
                "qk-norm rope: weights must be contiguous [128] in the dtype of Q and K");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  auto q_out = torch::empty(q.sizes(), q.options());
  auto k_out = torch::empty(k.sizes(), k.options());
  const int64_t tokens = q.size(0);
  if (tokens == 0) {
    return {q_out, k_out};
  }

  const int q_heads = static_cast<int>(q.size(1) / kNormHeadDim);
  const int k_heads = static_cast<int>(k.size(1) / kNormHeadDim);
  const int threads = 256;
  const int64_t rows_per_block = threads / kNormWarp;
  const int64_t blocks = (tokens * (q_heads + k_heads) + rows_per_block - 1) / rows_per_block;
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "qk_norm_rope_token_major_sm90", [&] {
        qk_norm_rope_token_major_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            q.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            q_weight.data_ptr<scalar_t>(),
            k_weight.data_ptr<scalar_t>(),
            positions.data_ptr<int64_t>(),
            cos.data_ptr<float>(),
            sin.data_ptr<float>(),
            q_out.data_ptr<scalar_t>(),
            k_out.data_ptr<scalar_t>(),
            tokens,
            q.stride(0),
            k.stride(0),
            q_heads,
            k_heads,
            cos.size(0),
            static_cast<float>(q_eps),
            static_cast<float>(k_eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_out, k_out};
}
