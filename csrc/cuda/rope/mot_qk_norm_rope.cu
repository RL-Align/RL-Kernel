// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// BAGEL MoT routed per-head Q/K RMSNorm followed by GPT-NeoX RoPE.
//
// Strict profile rlkernel.bagel.mot_qk_norm_rope.bf16_rope.v1. For one row x
// (one token, one head, D = 128, BF16 in), with route r (0 = und, else gen) and
// the per-token BF16 tables c[j], s[j] (j < 64):
//
//   ss   = fixed-tree sum of x_i * x_i                  (FP32)
//   rstd = rsqrt_rn(ss * (1 / 128) + eps)                (FP32)
//   n_i  = bf16(x_i * rstd)                              (BAGEL casts before weight)
//   y_i  = bf16(w[r]_i * n_i)
//   o_j      = bf16(bf16(y_j * c_j) + bf16(-y_{j+64} * s_j))
//   o_{j+64} = bf16(bf16(y_{j+64} * c_j) + bf16(y_j * s_j))
//
// Every FP32 operation uses an explicit round-to-nearest intrinsic, so nvcc
// cannot contract it into an FMA. Each warp owns a row: lane l holds elements
// 2l, 2l + 1, 64 + 2l and 65 + 2l, and the lane partials are combined with the
// xor butterfly 16, 8, 4, 2, 1. Row results depend only on that row's data, so
// they do not change with the number of tokens, the pack order, or the other
// modality.
//
// Backward treats the BF16 casts as identity (straight-through, the same as
// autograd through .to(bfloat16)) and evaluates the FP32 math once:
//
//   gy_j = g_j c_j + g_{j+64} s_j, gy_{j+64} = g_{j+64} c_j - g_j s_j
//   gn   = gy * w[r]
//   dx   = rstd * gn - x * (rstd^3 * dot(gn, x) / 128)      -> bf16
//   dw[r] += gy * n
//
// The weight gradient is reduced in a fixed order: heads within a token (warp
// w takes heads w, w + 4, ... in ascending order and the four warps are added
// in order 0..3), then tokens in ascending chunks of 64, then chunks in
// ascending order. No atomics are used.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

constexpr int kHeadDim = 128;
constexpr int kHalf = 64;
constexpr int kWarp = 32;
constexpr int kRowsPerBlock = 4;
constexpr int kTokenChunk = 64;
constexpr float kInvHeadDim = 1.0f / 128.0f;  // exact power of two

// Any nonzero route byte selects the gen weights, so a route tensor built
// outside validate_mot_qk_norm_rope cannot index past the [2, 128] weights or
// the two dw partial sums.
__device__ __forceinline__ int route_of(const uint8_t* route, int64_t token) {
  return route[token] != 0;
}

__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  return value;
}

struct RowValues {
  float lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ RowValues load_row(const __nv_bfloat16* row, int lane) {
  const __nv_bfloat162 lo = reinterpret_cast<const __nv_bfloat162*>(row)[lane];
  const __nv_bfloat162 hi = reinterpret_cast<const __nv_bfloat162*>(row + kHalf)[lane];
  return {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
}

__device__ __forceinline__ void store_row(__nv_bfloat16* row, int lane, const RowValues& v) {
  reinterpret_cast<__nv_bfloat162*>(row)[lane] = __floats2bfloat162_rn(v.lo0, v.lo1);
  reinterpret_cast<__nv_bfloat162*>(row + kHalf)[lane] = __floats2bfloat162_rn(v.hi0, v.hi1);
}

__device__ __forceinline__ float sum_of_products(const RowValues& a, const RowValues& b) {
  float acc = __fmul_rn(a.lo0, b.lo0);
  acc = __fadd_rn(acc, __fmul_rn(a.lo1, b.lo1));
  acc = __fadd_rn(acc, __fmul_rn(a.hi0, b.hi0));
  acc = __fadd_rn(acc, __fmul_rn(a.hi1, b.hi1));
  return warp_sum(acc);
}

__device__ __forceinline__ float row_rstd(const RowValues& x, float eps) {
  const float ss = sum_of_products(x, x);
  return __frsqrt_rn(__fadd_rn(__fmul_rn(ss, kInvHeadDim), eps));
}

__device__ __forceinline__ RowValues normalized(const RowValues& x, float rstd) {
  return {bf16_round(__fmul_rn(x.lo0, rstd)), bf16_round(__fmul_rn(x.lo1, rstd)),
          bf16_round(__fmul_rn(x.hi0, rstd)), bf16_round(__fmul_rn(x.hi1, rstd))};
}

__device__ __forceinline__ float rope_low(float low, float high, float c, float s) {
  return __fadd_rn(bf16_round(__fmul_rn(low, c)), bf16_round(__fmul_rn(-high, s)));
}

__device__ __forceinline__ float rope_high(float low, float high, float c, float s) {
  return __fadd_rn(bf16_round(__fmul_rn(high, c)), bf16_round(__fmul_rn(low, s)));
}

// grid.x covers T * (Hq + Hk) rows, kRowsPerBlock warps per block.
__global__ void mot_qk_norm_rope_fwd_kernel(
    const __nv_bfloat16* __restrict__ query,     // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ key,       // [T, Hk, 128]
    const __nv_bfloat16* __restrict__ q_weight,  // [2, 128], row 0 und, row 1 gen
    const __nv_bfloat16* __restrict__ k_weight,  // [2, 128]
    const uint8_t* __restrict__ route,           // [T]
    const __nv_bfloat16* __restrict__ cos_table, // [T, 64]
    const __nv_bfloat16* __restrict__ sin_table, // [T, 64]
    __nv_bfloat16* __restrict__ out_query,
    __nv_bfloat16* __restrict__ out_key,
    int64_t tokens,
    int q_heads,
    int k_heads,
    float eps) {
  const int lane = threadIdx.x % kWarp;
  const int heads = q_heads + k_heads;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / kWarp;
  if (row >= tokens * heads) {
    return;
  }
  const int64_t token = row / heads;
  const int head = static_cast<int>(row % heads);
  const bool is_query = head < q_heads;
  const int64_t offset = is_query ? (token * q_heads + head) * kHeadDim
                                  : (token * k_heads + head - q_heads) * kHeadDim;
  const __nv_bfloat16* input = (is_query ? query : key) + offset;
  __nv_bfloat16* output = (is_query ? out_query : out_key) + offset;
  const __nv_bfloat16* weight = (is_query ? q_weight : k_weight) + route_of(route, token) * kHeadDim;

  const RowValues x = load_row(input, lane);
  const RowValues w = load_row(weight, lane);
  const RowValues n = normalized(x, row_rstd(x, eps));
  const RowValues y = {bf16_round(__fmul_rn(w.lo0, n.lo0)), bf16_round(__fmul_rn(w.lo1, n.lo1)),
                       bf16_round(__fmul_rn(w.hi0, n.hi0)), bf16_round(__fmul_rn(w.hi1, n.hi1))};

  const __nv_bfloat162 c2 = reinterpret_cast<const __nv_bfloat162*>(cos_table + token * kHalf)[lane];
  const __nv_bfloat162 s2 = reinterpret_cast<const __nv_bfloat162*>(sin_table + token * kHalf)[lane];
  const float c0 = __low2float(c2), c1 = __high2float(c2);
  const float s0 = __low2float(s2), s1 = __high2float(s2);

  store_row(output, lane,
            {rope_low(y.lo0, y.hi0, c0, s0), rope_low(y.lo1, y.hi1, c1, s1),
             rope_high(y.lo0, y.hi0, c0, s0), rope_high(y.lo1, y.hi1, c1, s1)});
}

// One block per token, kRowsPerBlock warps. Writes dx for every head of the
// token and the token's FP32 weight-gradient partial for Q and for K.
__global__ void mot_qk_norm_rope_bwd_rows_kernel(
    const __nv_bfloat16* __restrict__ grad_query,
    const __nv_bfloat16* __restrict__ grad_key,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const uint8_t* __restrict__ route,
    const __nv_bfloat16* __restrict__ cos_table,
    const __nv_bfloat16* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ dquery,
    __nv_bfloat16* __restrict__ dkey,
    float* __restrict__ q_partial,  // [T, 128]
    float* __restrict__ k_partial,  // [T, 128]
    int q_heads,
    int k_heads,
    float eps) {
  __shared__ float warp_partials[kRowsPerBlock][kHeadDim];
  const int64_t token = blockIdx.x;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int r = route_of(route, token);

  const __nv_bfloat162 c2 = reinterpret_cast<const __nv_bfloat162*>(cos_table + token * kHalf)[lane];
  const __nv_bfloat162 s2 = reinterpret_cast<const __nv_bfloat162*>(sin_table + token * kHalf)[lane];
  const float c0 = __low2float(c2), c1 = __high2float(c2);
  const float s0 = __low2float(s2), s1 = __high2float(s2);

  for (int tensor = 0; tensor < 2; ++tensor) {
    const bool is_query = tensor == 0;
    const int heads = is_query ? q_heads : k_heads;
    const __nv_bfloat16* grad = is_query ? grad_query : grad_key;
    const __nv_bfloat16* input = is_query ? query : key;
    __nv_bfloat16* dinput = is_query ? dquery : dkey;
    const RowValues w = load_row((is_query ? q_weight : k_weight) + r * kHeadDim, lane);

    RowValues acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int head = warp; head < heads; head += kRowsPerBlock) {
      const int64_t offset = (token * heads + head) * kHeadDim;
      const RowValues g = load_row(grad + offset, lane);
      const RowValues x = load_row(input + offset, lane);
      const RowValues gy = {
          __fadd_rn(__fmul_rn(g.lo0, c0), __fmul_rn(g.hi0, s0)),
          __fadd_rn(__fmul_rn(g.lo1, c1), __fmul_rn(g.hi1, s1)),
          __fsub_rn(__fmul_rn(g.hi0, c0), __fmul_rn(g.lo0, s0)),
          __fsub_rn(__fmul_rn(g.hi1, c1), __fmul_rn(g.lo1, s1))};
      const float rstd = row_rstd(x, eps);
      const RowValues n = normalized(x, rstd);
      acc = {__fadd_rn(acc.lo0, __fmul_rn(gy.lo0, n.lo0)),
             __fadd_rn(acc.lo1, __fmul_rn(gy.lo1, n.lo1)),
             __fadd_rn(acc.hi0, __fmul_rn(gy.hi0, n.hi0)),
             __fadd_rn(acc.hi1, __fmul_rn(gy.hi1, n.hi1))};
      const RowValues gn = {__fmul_rn(gy.lo0, w.lo0), __fmul_rn(gy.lo1, w.lo1),
                            __fmul_rn(gy.hi0, w.hi0), __fmul_rn(gy.hi1, w.hi1)};
      const float dot = sum_of_products(gn, x);
      const float coef = __fmul_rn(__fmul_rn(__fmul_rn(rstd, rstd), rstd),
                                   __fmul_rn(dot, kInvHeadDim));
      store_row(dinput + offset, lane,
                {__fsub_rn(__fmul_rn(rstd, gn.lo0), __fmul_rn(x.lo0, coef)),
                 __fsub_rn(__fmul_rn(rstd, gn.lo1), __fmul_rn(x.lo1, coef)),
                 __fsub_rn(__fmul_rn(rstd, gn.hi0), __fmul_rn(x.hi0, coef)),
                 __fsub_rn(__fmul_rn(rstd, gn.hi1), __fmul_rn(x.hi1, coef))});
    }

    warp_partials[warp][2 * lane] = acc.lo0;
    warp_partials[warp][2 * lane + 1] = acc.lo1;
    warp_partials[warp][kHalf + 2 * lane] = acc.hi0;
    warp_partials[warp][kHalf + 2 * lane + 1] = acc.hi1;
    __syncthreads();
    if (threadIdx.x < kHeadDim) {
      float total = warp_partials[0][threadIdx.x];
#pragma unroll
      for (int w_index = 1; w_index < kRowsPerBlock; ++w_index) {
        total = __fadd_rn(total, warp_partials[w_index][threadIdx.x]);
      }
      (is_query ? q_partial : k_partial)[token * kHeadDim + threadIdx.x] = total;
    }
    __syncthreads();
  }
}

// grid (chunks, 2): y = 0 for Q partials, 1 for K. Output [2, chunks, 2, 128].
__global__ void mot_qk_norm_rope_dw_chunk_kernel(
    const float* __restrict__ q_partial,
    const float* __restrict__ k_partial,
    const uint8_t* __restrict__ route,
    float* __restrict__ chunk_out,
    int64_t tokens,
    int64_t chunks) {
  const int column = threadIdx.x;
  const int tensor = blockIdx.y;
  const int64_t chunk = blockIdx.x;
  const float* partial = tensor == 0 ? q_partial : k_partial;
  float sums[2] = {0.0f, 0.0f};
  const int64_t end = min(tokens, (chunk + 1) * kTokenChunk);
#pragma unroll 1
  for (int64_t token = chunk * kTokenChunk; token < end; ++token) {
    const int r = route_of(route, token);
    sums[r] = __fadd_rn(sums[r], partial[token * kHeadDim + column]);
  }
  float* out = chunk_out + ((tensor * chunks + chunk) * 2) * kHeadDim;
  out[column] = sums[0];
  out[kHeadDim + column] = sums[1];
}

// grid 2 (Q, K). Output [2, 2, 128]: tensor, route, column.
__global__ void mot_qk_norm_rope_dw_final_kernel(
    const float* __restrict__ chunk_out, float* __restrict__ dw, int64_t chunks) {
  const int column = threadIdx.x;
  const int tensor = blockIdx.x;
  float sums[2] = {0.0f, 0.0f};
#pragma unroll 1
  for (int64_t chunk = 0; chunk < chunks; ++chunk) {
    const float* in = chunk_out + ((tensor * chunks + chunk) * 2) * kHeadDim;
    sums[0] = __fadd_rn(sums[0], in[column]);
    sums[1] = __fadd_rn(sums[1], in[kHeadDim + column]);
  }
  dw[(tensor * 2) * kHeadDim + column] = sums[0];
  dw[(tensor * 2 + 1) * kHeadDim + column] = sums[1];
}

void check_inputs(const torch::Tensor& query,
                  const torch::Tensor& key,
                  const torch::Tensor& q_weight,
                  const torch::Tensor& k_weight,
                  const torch::Tensor& route,
                  const torch::Tensor& cos_table,
                  const torch::Tensor& sin_table) {
  for (const auto* t : {&query, &key, &q_weight, &k_weight, &route, &cos_table, &sin_table}) {
    TORCH_CHECK(t->is_cuda(), "mot_qk_norm_rope: all tensors must be CUDA tensors");
    TORCH_CHECK(t->is_contiguous(), "mot_qk_norm_rope: all tensors must be contiguous");
    TORCH_CHECK(t->device() == query.device(), "mot_qk_norm_rope: tensors must share a device");
  }
  for (const auto* t : {&query, &key, &q_weight, &k_weight, &cos_table, &sin_table}) {
    TORCH_CHECK(t->scalar_type() == torch::kBFloat16, "mot_qk_norm_rope: expected bfloat16");
  }
  TORCH_CHECK(route.scalar_type() == torch::kUInt8, "mot_qk_norm_rope: route must be uint8");
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3, "query/key must be [T, H, 128]");
  TORCH_CHECK(query.size(2) == kHeadDim && key.size(2) == kHeadDim, "head_dim must be 128");
  TORCH_CHECK(query.size(0) == key.size(0), "query and key must have the same token count");
  const int64_t tokens = query.size(0);
  TORCH_CHECK(q_weight.sizes() == torch::IntArrayRef({2, kHeadDim}), "q_weight must be [2, 128]");
  TORCH_CHECK(k_weight.sizes() == torch::IntArrayRef({2, kHeadDim}), "k_weight must be [2, 128]");
  TORCH_CHECK(route.dim() == 1 && route.size(0) == tokens, "route must be [T]");
  TORCH_CHECK(cos_table.sizes() == torch::IntArrayRef({tokens, kHalf}), "cos must be [T, 64]");
  TORCH_CHECK(sin_table.sizes() == torch::IntArrayRef({tokens, kHalf}), "sin must be [T, 64]");
}

}  // namespace

std::vector<torch::Tensor> mot_qk_norm_rope_forward(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor route,
    torch::Tensor cos_table,
    torch::Tensor sin_table,
    double eps) {
  check_inputs(query, key, q_weight, k_weight, route, cos_table, sin_table);
  const c10::cuda::CUDAGuard device_guard(query.device());
  auto out_query = torch::empty_like(query);
  auto out_key = torch::empty_like(key);
  const int64_t tokens = query.size(0);
  const int q_heads = static_cast<int>(query.size(1));
  const int k_heads = static_cast<int>(key.size(1));
  const int64_t rows = tokens * (q_heads + k_heads);
  if (rows == 0) {
    return {out_query, out_key};
  }
  const int64_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  TORCH_CHECK(blocks <= INT32_MAX, "mot_qk_norm_rope: too many rows");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  mot_qk_norm_rope_fwd_kernel<<<static_cast<unsigned>(blocks), kRowsPerBlock * kWarp, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(query.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr<at::BFloat16>()),
      route.data_ptr<uint8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(cos_table.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(sin_table.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out_query.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out_key.data_ptr<at::BFloat16>()),
      tokens, q_heads, k_heads, static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_query, out_key};
}

// Returns dquery, dkey (bf16) and dw [2, 2, 128] FP32 (tensor Q/K, route und/gen).
std::vector<torch::Tensor> mot_qk_norm_rope_backward(
    torch::Tensor grad_query,
    torch::Tensor grad_key,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor route,
    torch::Tensor cos_table,
    torch::Tensor sin_table,
    double eps) {
  check_inputs(query, key, q_weight, k_weight, route, cos_table, sin_table);
  TORCH_CHECK(grad_query.sizes() == query.sizes() && grad_key.sizes() == key.sizes(),
              "mot_qk_norm_rope: gradient shapes must match the inputs");
  TORCH_CHECK(grad_query.is_contiguous() && grad_key.is_contiguous(),
              "mot_qk_norm_rope: gradients must be contiguous");
  TORCH_CHECK(grad_query.scalar_type() == torch::kBFloat16 &&
                  grad_key.scalar_type() == torch::kBFloat16,
              "mot_qk_norm_rope: gradients must be bfloat16");
  TORCH_CHECK(grad_query.device() == query.device() && grad_key.device() == query.device(),
              "mot_qk_norm_rope: gradients must be on the input device");
  const c10::cuda::CUDAGuard device_guard(query.device());
  const int64_t tokens = query.size(0);
  const int q_heads = static_cast<int>(query.size(1));
  const int k_heads = static_cast<int>(key.size(1));
  auto dquery = torch::empty_like(query);
  auto dkey = torch::empty_like(key);
  auto f32 = query.options().dtype(torch::kFloat32);
  auto dw = torch::zeros({2, 2, kHeadDim}, f32);
  if (tokens == 0) {
    return {dquery, dkey, dw};
  }
  TORCH_CHECK(tokens <= INT32_MAX, "mot_qk_norm_rope: too many tokens");
  auto q_partial = torch::empty({tokens, kHeadDim}, f32);
  auto k_partial = torch::empty({tokens, kHeadDim}, f32);
  const int64_t chunks = (tokens + kTokenChunk - 1) / kTokenChunk;
  auto chunk_out = torch::empty({2, chunks, 2, kHeadDim}, f32);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  mot_qk_norm_rope_bwd_rows_kernel<<<static_cast<unsigned>(tokens), kRowsPerBlock * kWarp, 0,
                                     stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(grad_query.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(grad_key.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(query.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr<at::BFloat16>()),
      route.data_ptr<uint8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(cos_table.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(sin_table.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dquery.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dkey.data_ptr<at::BFloat16>()),
      q_partial.data_ptr<float>(), k_partial.data_ptr<float>(), q_heads, k_heads,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  TORCH_CHECK(chunks <= INT32_MAX, "mot_qk_norm_rope: too many token chunks");
  mot_qk_norm_rope_dw_chunk_kernel<<<dim3(static_cast<unsigned>(chunks), 2), kHeadDim, 0,
                                     stream>>>(
      q_partial.data_ptr<float>(), k_partial.data_ptr<float>(), route.data_ptr<uint8_t>(),
      chunk_out.data_ptr<float>(), tokens, chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  mot_qk_norm_rope_dw_final_kernel<<<2, kHeadDim, 0, stream>>>(
      chunk_out.data_ptr<float>(), dw.data_ptr<float>(), chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dquery, dkey, dw};
}
