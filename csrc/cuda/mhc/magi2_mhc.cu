// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MAGI-2 Preview four-stream mHC transforms and Sinkhorn reduction (RFC #1114 row 11).
// Numeric contract: rl_engine/kernels/ops/pytorch/mhc/magi2_mhc.py, byte-equal to the
// golden on CUDA. All short FP32 steps use __f*_rn, and the H-long backward reductions use
// the same 128-slice / 8-run FMA scheme as the golden (dsv4_mhc.slice_dot).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "magi2_mhc.cu must not be built with --use_fast_math (MAGI-2 mHC is bitwise)"
#endif

namespace {

constexpr int kHc = 4;
constexpr int kSlices = 128;
constexpr int kRun = 8;
constexpr int kSpan = kSlices * kRun;
constexpr int kMaxSteps = 40;  // 2 steps per Sinkhorn iteration, iters <= 20
constexpr int kMaxIters = kMaxSteps / 2;

__device__ __forceinline__ float tree4(float a0, float a1, float a2, float a3) {
  return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

__device__ __forceinline__ float sigmoid_rn(float x) {
  return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));
}

__device__ __forceinline__ float warp_halve(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

template <typename T>
struct Dtype;

template <>
struct Dtype<__nv_bfloat16> {
  static __device__ __forceinline__ float load(const __nv_bfloat16* p) {
    return __bfloat162float(__ldg(p));
  }
  static __device__ __forceinline__ void store(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
  }
};

template <>
struct Dtype<float> {
  static __device__ __forceinline__ float load(const float* p) { return __ldg(p); }
  static __device__ __forceinline__ void store(float* p, float v) { *p = v; }
};

__device__ __forceinline__ float unpack_bf16_lo(uint32_t u) {
  return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(u & 0xffffu)));
}

__device__ __forceinline__ float unpack_bf16_hi(uint32_t u) {
  return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(u >> 16)));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const uint32_t lo =
      static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a)));
  const uint32_t hi =
      static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b)));
  return lo | (hi << 16);
}

template <typename T>
struct Vec4;

template <>
struct Vec4<__nv_bfloat16> {
  static __device__ __forceinline__ void load(const __nv_bfloat16* p, float* v) {
    const uint2 r = *reinterpret_cast<const uint2*>(p);
    v[0] = unpack_bf16_lo(r.x);
    v[1] = unpack_bf16_hi(r.x);
    v[2] = unpack_bf16_lo(r.y);
    v[3] = unpack_bf16_hi(r.y);
  }
};

template <>
struct Vec4<float> {
  static __device__ __forceinline__ void load(const float* p, float* v) {
    const float4 r = *reinterpret_cast<const float4*>(p);
    v[0] = r.x;
    v[1] = r.y;
    v[2] = r.z;
    v[3] = r.w;
  }
};

template <typename T>
struct Vec8;

template <>
struct Vec8<__nv_bfloat16> {
  static __device__ __forceinline__ void load(const __nv_bfloat16* p, float* v) {
    const uint4 r = *reinterpret_cast<const uint4*>(p);
    v[0] = unpack_bf16_lo(r.x);
    v[1] = unpack_bf16_hi(r.x);
    v[2] = unpack_bf16_lo(r.y);
    v[3] = unpack_bf16_hi(r.y);
    v[4] = unpack_bf16_lo(r.z);
    v[5] = unpack_bf16_hi(r.z);
    v[6] = unpack_bf16_lo(r.w);
    v[7] = unpack_bf16_hi(r.w);
  }
  static __device__ __forceinline__ void store(__nv_bfloat16* p, const float* v) {
    uint4 r;
    r.x = pack_bf16x2(v[0], v[1]);
    r.y = pack_bf16x2(v[2], v[3]);
    r.z = pack_bf16x2(v[4], v[5]);
    r.w = pack_bf16x2(v[6], v[7]);
    *reinterpret_cast<uint4*>(p) = r;
  }
};

template <>
struct Vec8<float> {
  static __device__ __forceinline__ void load(const float* p, float* v) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
  }
  static __device__ __forceinline__ void store(float* p, const float* v) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
  }
};

// ------------------------------------------------------------------ forward kernels

template <typename T_OUT, bool kPost>
__global__ void affine_fwd_kernel(const float* __restrict__ raw, const float* __restrict__ alpha,
                                  const float* __restrict__ bias, int64_t n, int cols, float scale,
                                  T_OUT* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float as = __fmul_rn(__ldg(alpha), scale);
  const float z = __fadd_rn(__fmul_rn(as, __ldg(raw + idx)), __ldg(bias + (idx % cols)));
  const float sig = sigmoid_rn(z);
  Dtype<T_OUT>::store(out + idx, kPost ? __fmul_rn(2.f, sig) : sig);
}

template <typename T_G, bool kPost>
__global__ void affine_bwd_kernel(const T_G* __restrict__ d_out, const float* __restrict__ raw,
                                  const float* __restrict__ alpha, const float* __restrict__ bias,
                                  int64_t n, int cols, float scale, float* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float as = __fmul_rn(__ldg(alpha), scale);
  const float z = __fadd_rn(__fmul_rn(as, __ldg(raw + idx)), __ldg(bias + (idx % cols)));
  const float sig = sigmoid_rn(z);
  const float inner = __fmul_rn(sig, __fsub_rn(1.f, sig));
  const float dsig = kPost ? __fmul_rn(2.f, inner) : inner;
  const float dz = __fmul_rn(Dtype<T_G>::load(d_out + idx), dsig);
  out[idx] = __fmul_rn(dz, as);
}

template <typename T>
__global__ void apply_pre_fwd_kernel(const T* __restrict__ h_pre, const T* __restrict__ streams,
                                     int64_t t, int64_t h, T* __restrict__ out) {
  const int64_t vecs_per_token = h >> 3;
  const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec_idx >= t * vecs_per_token) return;
  const int64_t token = vec_idx / vecs_per_token;
  const int64_t c = (vec_idx - token * vecs_per_token) << 3;
  float p[kHc];
  Vec4<T>::load(h_pre + token * kHc, p);
  float r0[8], r1[8], r2[8], r3[8], y[8];
  const T* r = streams + token * kHc * h + c;
  Vec8<T>::load(r + 0 * h, r0);
  Vec8<T>::load(r + 1 * h, r1);
  Vec8<T>::load(r + 2 * h, r2);
  Vec8<T>::load(r + 3 * h, r3);
#pragma unroll
  for (int e = 0; e < 8; ++e)
    y[e] = tree4(__fmul_rn(p[0], r0[e]), __fmul_rn(p[1], r1[e]), __fmul_rn(p[2], r2[e]),
                 __fmul_rn(p[3], r3[e]));
  Vec8<T>::store(out + token * h + c, y);
}

template <typename T>
__global__ void apply_post_fwd_kernel(const T* __restrict__ streams, const T* __restrict__ sub,
                                      const T* __restrict__ h_post, const T* __restrict__ h_res,
                                      int64_t t, int64_t h, T* __restrict__ out) {
  const int64_t vecs_per_token = h >> 3;
  const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec_idx >= t * vecs_per_token) return;
  const int64_t token = vec_idx / vecs_per_token;
  const int64_t c = (vec_idx - token * vecs_per_token) << 3;
  float hp[4], hr[16];
  Vec4<T>::load(h_post + token * kHc, hp);
#pragma unroll
  for (int i = 0; i < kHc; ++i)
    Vec4<T>::load(h_res + token * kHc * kHc + i * kHc, hr + i * kHc);
  float r0[8], r1[8], r2[8], r3[8], o[8], y[8];
  const T* r = streams + token * kHc * h + c;
  Vec8<T>::load(r + 0 * h, r0);
  Vec8<T>::load(r + 1 * h, r1);
  Vec8<T>::load(r + 2 * h, r2);
  Vec8<T>::load(r + 3 * h, r3);
  Vec8<T>::load(sub + token * h + c, o);
#pragma unroll
  for (int i = 0; i < kHc; ++i) {
    const float* hri = hr + i * kHc;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mix = tree4(__fmul_rn(hri[0], r0[e]), __fmul_rn(hri[1], r1[e]),
                              __fmul_rn(hri[2], r2[e]), __fmul_rn(hri[3], r3[e]));
      y[e] = __fadd_rn(mix, __fmul_rn(hp[i], o[e]));
    }
    Vec8<T>::store(out + (token * kHc + i) * h + c, y);
  }
}

// ------------------------------------------------------------------ backward kernels

template <int NV>
__device__ __forceinline__ void slice_reduce(float (&v)[NV], float (&out)[NV], float (*sh)[4]) {
  const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
#pragma unroll
  for (int q = 0; q < NV; ++q) {
    const float r = warp_halve(v[q]);
    if (lane == 0) sh[q][w] = r;
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < NV; ++q) out[q] = tree4(sh[q][0], sh[q][1], sh[q][2], sh[q][3]);
  __syncthreads();
}

template <typename T, typename T_G>
__global__ void __launch_bounds__(kSlices)
apply_pre_bwd_kernel(const T_G* __restrict__ dy, const T* __restrict__ h_pre,
                     const T* __restrict__ streams, int64_t t, int64_t h,
                     float* __restrict__ d_streams, float* __restrict__ d_hpre) {
  __shared__ float sh[kHc][4];
  const int64_t token = blockIdx.x;
  const int s = threadIdx.x;
  float p[kHc];
  Vec4<T>::load(h_pre + token * kHc, p);
  float acc[kHc] = {0.f, 0.f, 0.f, 0.f};
  for (int64_t chunk = 0; chunk * kSpan < h; ++chunk) {
    const int64_t base = chunk * kSpan + static_cast<int64_t>(s) * kRun;
    if (base >= h) continue;
    float dyv[kRun], xv[kRun], sv[kRun];
    Vec8<T_G>::load(dy + token * h + base, dyv);
#pragma unroll
    for (int i = 0; i < kHc; ++i) {
      Vec8<T>::load(streams + (token * kHc + i) * h + base, xv);
#pragma unroll
      for (int e = 0; e < kRun; ++e) {
        sv[e] = __fmul_rn(p[i], dyv[e]);
        acc[i] = fmaf(xv[e], dyv[e], acc[i]);
      }
      Vec8<float>::store(d_streams + (token * kHc + i) * h + base, sv);
    }
  }
  float out[kHc];
  slice_reduce<kHc>(acc, out, sh);
  if (s < kHc) d_hpre[token * kHc + s] = out[s];
}

template <typename T, typename T_G>
__global__ void __launch_bounds__(kSlices)
apply_post_bwd_kernel(const T_G* __restrict__ d_new, const T* __restrict__ streams,
                      const T* __restrict__ sub, const T* __restrict__ h_post,
                      const T* __restrict__ h_res, int64_t t, int64_t h,
                      float* __restrict__ d_out, float* __restrict__ d_streams,
                      float* __restrict__ d_hpost, float* __restrict__ d_hres) {
  constexpr int kDots = kHc + kHc * kHc;
  __shared__ float sh[kDots][4];
  const int64_t token = blockIdx.x;
  const int s = threadIdx.x;
  float hp[kHc], hr[kHc * kHc];
  Vec4<T>::load(h_post + token * kHc, hp);
#pragma unroll
  for (int i = 0; i < kHc; ++i) Vec4<T>::load(h_res + token * kHc * kHc + i * kHc, hr + i * kHc);
  float acc[kDots];
#pragma unroll
  for (int q = 0; q < kDots; ++q) acc[q] = 0.f;
  for (int64_t chunk = 0; chunk * kSpan < h; ++chunk) {
    const int64_t base = chunk * kSpan + static_cast<int64_t>(s) * kRun;
    if (base >= h) continue;
    float dv[kHc][kRun], rv[kHc][kRun], ov[kRun], sv[kRun];
#pragma unroll
    for (int i = 0; i < kHc; ++i) {
      Vec8<T_G>::load(d_new + (token * kHc + i) * h + base, dv[i]);
      Vec8<T>::load(streams + (token * kHc + i) * h + base, rv[i]);
    }
    Vec8<T>::load(sub + token * h + base, ov);
#pragma unroll
    for (int e = 0; e < kRun; ++e) {
      sv[e] = tree4(__fmul_rn(hp[0], dv[0][e]), __fmul_rn(hp[1], dv[1][e]),
                    __fmul_rn(hp[2], dv[2][e]), __fmul_rn(hp[3], dv[3][e]));
    }
    Vec8<float>::store(d_out + token * h + base, sv);
#pragma unroll
    for (int j = 0; j < kHc; ++j) {
#pragma unroll
      for (int e = 0; e < kRun; ++e) {
        sv[e] = tree4(__fmul_rn(hr[0 * kHc + j], dv[0][e]),
                      __fmul_rn(hr[1 * kHc + j], dv[1][e]),
                      __fmul_rn(hr[2 * kHc + j], dv[2][e]),
                      __fmul_rn(hr[3 * kHc + j], dv[3][e]));
      }
      Vec8<float>::store(d_streams + (token * kHc + j) * h + base, sv);
    }
#pragma unroll
    for (int e = 0; e < kRun; ++e) {
#pragma unroll
      for (int i = 0; i < kHc; ++i) {
        acc[i] = fmaf(dv[i][e], ov[e], acc[i]);
#pragma unroll
        for (int j = 0; j < kHc; ++j)
          acc[kHc + i * kHc + j] = fmaf(dv[i][e], rv[j][e], acc[kHc + i * kHc + j]);
      }
    }
  }
  float out[kDots];
  slice_reduce<kDots>(acc, out, sh);
  if (s < kHc) d_hpost[token * kHc + s] = out[s];
  if (s < kHc * kHc) d_hres[token * kHc * kHc + s] = out[kHc + s];
}

// Sinkhorn operates on one 4x4 matrix per token spread over 16 lanes (one element per lane).
// Lane bits: bit0..1 = column, bit2..3 = row; lanes 0..15 and 16..31 are independent tokens.
__device__ __forceinline__ float group_col_sum(float v) {
  const float a = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  return __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 8));
}

__device__ __forceinline__ float group_row_sum(float v) {
  const float a = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 2));
}

__device__ __forceinline__ float group_max16(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, off);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ int group_count16(bool pred) {
  int cnt = pred ? 1 : 0;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1)
    cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
  return cnt;
}

template <typename T_OUT>
__global__ void __launch_bounds__(32) sinkhorn_fwd_kernel(
    const float* __restrict__ raw, const float* __restrict__ alpha, const float* __restrict__ bias,
    int64_t t, int iters, float eps, float scale, T_OUT* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int64_t token_raw = static_cast<int64_t>(blockIdx.x) * 2 + (tid >> 4);
  const bool valid = token_raw < t;
  const int64_t token = valid ? token_raw : (t - 1);
  const float as = __fmul_rn(__ldg(alpha), scale);
  const float h =
      __fadd_rn(__fmul_rn(as, __ldg(raw + token * 16 + lane)), __ldg(bias + lane));
  const float mx = group_max16(h);
  float m = expf(__fsub_rn(h, mx));
  for (int it = 0; it < iters; ++it) {
    float den = __fadd_rn(group_col_sum(m), eps);
    m = __fdiv_rn(m, den);
    den = __fadd_rn(group_row_sum(m), eps);
    m = __fdiv_rn(m, den);
  }
  if (valid) Dtype<T_OUT>::store(out + token * 16 + lane, m);
}

template <typename T_G>
__global__ void __launch_bounds__(32) sinkhorn_bwd_kernel(
    const T_G* __restrict__ d_hres, const float* __restrict__ raw, const float* __restrict__ alpha,
    const float* __restrict__ bias, int64_t t, int iters, float eps, float scale,
    float* __restrict__ out) {
  __shared__ float steps_m[kMaxSteps * 32];
  __shared__ float steps_d[kMaxSteps * 32];
  const int tid = threadIdx.x;
  const int64_t token_raw = static_cast<int64_t>(blockIdx.x) * 2 + (tid >> 4);
  const bool valid = token_raw < t;
  const int64_t token = valid ? token_raw : (t - 1);
  const int lane = tid & 15;
  const float as = __fmul_rn(__ldg(alpha), scale);
  const float h =
      __fadd_rn(__fmul_rn(as, __ldg(raw + token * 16 + lane)), __ldg(bias + lane));
  const float mx = group_max16(h);
  const int cnt = group_count16(h == mx);
  const float inv_cnt = __fdiv_rn(1.f, static_cast<float>(cnt));
  const float m0 = expf(__fsub_rn(h, mx));
  const float maxw = (h == mx) ? inv_cnt : 0.f;
  float m = m0;
  int step = 0;
  for (int it = 0; it < iters; ++it) {
    steps_m[step * 32 + tid] = m;
    float den = __fadd_rn(group_col_sum(m), eps);
    steps_d[step * 32 + tid] = den;
    m = __fdiv_rn(m, den);
    ++step;
    steps_m[step * 32 + tid] = m;
    den = __fadd_rn(group_row_sum(m), eps);
    steps_d[step * 32 + tid] = den;
    m = __fdiv_rn(m, den);
    ++step;
  }
  float g = Dtype<T_G>::load(d_hres + token * 16 + lane);
  for (step = 2 * iters - 1; step >= 0; --step) {
    const float mpre = steps_m[step * 32 + tid];
    const float den = steps_d[step * 32 + tid];
    const float prod = __fmul_rn(g, mpre);
    const float sums = ((step & 1) == 0) ? group_col_sum(prod) : group_row_sum(prod);
    const float den2 = __fmul_rn(den, den);
    g = __fsub_rn(__fdiv_rn(g, den), __fdiv_rn(sums, den2));
  }
  const float gh = __fmul_rn(g, m0);
  const float row_s = group_row_sum(gh);
  const float total = group_col_sum(row_s);
  if (valid) out[token * 16 + lane] = __fmul_rn(__fsub_rn(gh, __fmul_rn(maxw, total)), as);
}

// ------------------------------------------------------------------ host helpers

inline unsigned ceil_div_u(int64_t n, unsigned block) {
  return static_cast<unsigned>((n + block - 1) / block);
}

void check_f32_contig(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32, name,
              " must be contiguous FP32 on CUDA");
}

void check_affine(const torch::Tensor& raw, const torch::Tensor& alpha, const torch::Tensor& bias,
                  int64_t rank, int64_t& t) {
  TORCH_CHECK(raw.is_cuda() && raw.is_contiguous() && raw.scalar_type() == torch::kFloat32 &&
                  raw.dim() == rank,
              "raw must be contiguous FP32 with rank ", rank, " on CUDA");
  TORCH_CHECK(raw.size(1) == kHc && (rank == 2 || raw.size(2) == kHc),
              "raw has invalid tail shape ", raw.sizes());
  check_f32_contig(alpha, "alpha");
  check_f32_contig(bias, "bias");
  TORCH_CHECK(alpha.numel() == 1 && alpha.dim() <= 1, "alpha must be a scalar or [1]");
  if (rank == 2) {
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == kHc,
                "bias must have shape [4], got ", bias.sizes());
  } else {
    TORCH_CHECK(bias.dim() == 2 && bias.size(0) == kHc && bias.size(1) == kHc,
                "bias must have shape [4, 4], got ", bias.sizes());
  }
  TORCH_CHECK(alpha.device() == raw.device() && bias.device() == raw.device(),
              "raw, alpha and bias must be on the same device");
  t = raw.size(0);
}

void check_streams(const torch::Tensor& x, const char* name, int64_t& t, int64_t& h) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() &&
                  (x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16) &&
                  x.dim() == 3 && x.size(1) == kHc,
              name, " must be contiguous BF16 or FP32 [T, 4, H] on CUDA");
  t = x.size(0);
  h = x.size(2);
  TORCH_CHECK(h > 0 && h % 8 == 0, name, " hidden size must be a positive multiple of 8, got ", h);
}

void check_transform(const torch::Tensor& x, int64_t rank, const torch::Tensor& like, int64_t t,
                     const char* name) {
  const bool shape_ok =
      x.dim() == rank && x.size(0) == t && x.size(1) == kHc && (rank == 2 || x.size(2) == kHc);
  TORCH_CHECK(shape_ok, name, " has invalid shape ", x.sizes());
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == like.scalar_type() &&
                  x.device() == like.device(),
              name, " must be contiguous with the stream dtype on the same CUDA device");
}

void check_grad(const torch::Tensor& g, int64_t rank, const char* name, const int64_t* shape) {
  TORCH_CHECK(g.is_cuda() && g.is_contiguous() &&
                  (g.scalar_type() == torch::kFloat32 || g.scalar_type() == torch::kBFloat16) &&
                  g.dim() == rank,
              name, " must be contiguous BF16 or FP32 on CUDA");
  for (int64_t d = 0; d < rank; ++d)
    TORCH_CHECK(g.size(d) == shape[d], name, " has shape ", g.sizes(), ", expected ",
                torch::IntArrayRef(shape, rank));
}

template <typename F>
void dispatch_grad(const torch::Tensor& g, F&& f) {
  if (g.scalar_type() == torch::kBFloat16)
    f(reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()));
  else
    f(g.data_ptr<float>());
}

template <typename F>
void dispatch_stream(const torch::Tensor& x, F&& f) {
  if (x.scalar_type() == torch::kBFloat16)
    f(reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>()));
  else
    f(x.data_ptr<float>());
}

template <typename F>
void dispatch_stream_const(const torch::Tensor& x, F&& f) {
  if (x.scalar_type() == torch::kBFloat16)
    f(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()));
  else
    f(x.data_ptr<float>());
}

torch::Tensor affine_fwd_impl(torch::Tensor raw, torch::Tensor alpha, torch::Tensor bias,
                              double matmul_scale, bool bf16, bool post, int64_t rank) {
  int64_t t;
  check_affine(raw, alpha, bias, rank, t);
  const c10::cuda::OptionalCUDAGuard guard(device_of(raw));
  auto out = torch::empty(raw.sizes(), raw.options().dtype(bf16 ? torch::kBFloat16 :
                                                                      torch::kFloat32));
  const int64_t n = raw.numel();
  if (n == 0) return out;
  const int cols = (rank == 2) ? kHc : kHc * kHc;
  const float scale = static_cast<float>(matmul_scale);
  const unsigned block = 256;
  const unsigned grid = ceil_div_u(n, block);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (bf16) {
    auto o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (post)
      affine_fwd_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
          raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols, scale,
          o);
    else
      affine_fwd_kernel<__nv_bfloat16, false><<<grid, block, 0, stream>>>(
          raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols, scale,
          o);
  } else {
    auto o = out.data_ptr<float>();
    if (post)
      affine_fwd_kernel<float, true><<<grid, block, 0, stream>>>(
          raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols, scale,
          o);
    else
      affine_fwd_kernel<float, false><<<grid, block, 0, stream>>>(
          raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols, scale,
          o);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor affine_bwd_impl(torch::Tensor d_out, torch::Tensor raw, torch::Tensor alpha,
                              torch::Tensor bias, double matmul_scale, bool post) {
  int64_t t;
  const int64_t rank = raw.dim();
  TORCH_CHECK(rank == 2 || rank == 3, "raw must have rank 2 or 3");
  check_affine(raw, alpha, bias, rank, t);
  const int64_t shape[3] = {t, kHc, kHc};
  check_grad(d_out, rank, "d_h", shape);
  const c10::cuda::OptionalCUDAGuard guard(device_of(raw));
  auto out = torch::empty(raw.sizes(), raw.options().dtype(torch::kFloat32));
  const int64_t n = raw.numel();
  if (n == 0) return out;
  const int cols = (rank == 2) ? kHc : kHc * kHc;
  const float scale = static_cast<float>(matmul_scale);
  const unsigned block = 256;
  const unsigned grid = ceil_div_u(n, block);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dispatch_grad(d_out, [&](auto* dp) {
    using G = typename std::remove_cv< typename std::remove_pointer<decltype(dp)>::type >::type;
    if (post)
      affine_bwd_kernel<G, true><<<grid, block, 0, stream>>>(
          dp, raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols,
          scale, out.data_ptr<float>());
    else
      affine_bwd_kernel<G, false><<<grid, block, 0, stream>>>(
          dp, raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), n, cols,
          scale, out.data_ptr<float>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor apply_pre_impl(torch::Tensor h_pre, torch::Tensor streams) {
  int64_t t, h;
  check_streams(streams, "streams", t, h);
  check_transform(h_pre, 2, streams, t, "h_pre");
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  auto out = torch::empty({t, h}, streams.options());
  if (t == 0) return out;
  const unsigned block = 256;
  const unsigned grid = ceil_div_u(t * (h >> 3), block);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dispatch_stream_const(h_pre, [&](auto* hp) {
    using T = typename std::remove_cv< typename std::remove_pointer<decltype(hp)>::type >::type;
    const T* hpp = reinterpret_cast<const T*>(hp);
    dispatch_stream_const(streams, [&](auto* sp) {
      const T* spp = reinterpret_cast<const T*>(sp);
      dispatch_stream(out, [&](auto* op) {
        T* opp = reinterpret_cast<T*>(op);
        apply_pre_fwd_kernel<T><<<grid, block, 0, stream>>>(hpp, spp, t, h, opp);
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor apply_post_impl(torch::Tensor streams, torch::Tensor sub, torch::Tensor h_post,
                              torch::Tensor h_res) {
  int64_t t, h;
  check_streams(streams, "streams", t, h);
  TORCH_CHECK(sub.is_cuda() && sub.is_contiguous() && sub.scalar_type() == streams.scalar_type() &&
                  sub.device() == streams.device() && sub.dim() == 2 && sub.size(0) == t &&
                  sub.size(1) == h,
              "sublayer_out must match streams dtype and shape [T, H]");
  check_transform(h_post, 2, streams, t, "h_post");
  check_transform(h_res, 3, streams, t, "h_res");
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  auto out = torch::empty({t, kHc, h}, streams.options());
  if (t == 0) return out;
  const unsigned block = 256;
  const unsigned grid = ceil_div_u(t * (h >> 3), block);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dispatch_stream_const(streams, [&](auto* sp) {
    using T = typename std::remove_cv< typename std::remove_pointer<decltype(sp)>::type >::type;
    const T* spp = reinterpret_cast<const T*>(sp);
    dispatch_stream_const(sub, [&](auto* bp) {
      const T* bpp = reinterpret_cast<const T*>(bp);
      dispatch_stream_const(h_post, [&](auto* pp) {
        const T* ppp = reinterpret_cast<const T*>(pp);
        dispatch_stream_const(h_res, [&](auto* rp) {
          const T* rpp = reinterpret_cast<const T*>(rp);
          dispatch_stream(out, [&](auto* op) {
            T* opp = reinterpret_cast<T*>(op);
            apply_post_fwd_kernel<T><<<grid, block, 0, stream>>>(spp, bpp, ppp, rpp, t, h, opp);
          });
        });
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> apply_pre_bwd_impl(torch::Tensor dy, torch::Tensor h_pre,
                                              torch::Tensor streams) {
  int64_t t, h;
  check_streams(streams, "streams", t, h);
  check_transform(h_pre, 2, streams, t, "h_pre");
  const int64_t gshape[2] = {t, h};
  check_grad(dy, 2, "dy", gshape);
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  auto f32 = streams.options().dtype(torch::kFloat32);
  auto d_streams = torch::empty({t, kHc, h}, f32);
  auto d_hpre = torch::empty({t, kHc}, f32);
  if (t == 0) return {d_streams, d_hpre};
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dispatch_stream_const(streams, [&](auto* sp) {
    using T = typename std::remove_cv< typename std::remove_pointer<decltype(sp)>::type >::type;
    const T* spp = reinterpret_cast<const T*>(sp);
    dispatch_stream_const(h_pre, [&](auto* hp) {
      const T* hpp = reinterpret_cast<const T*>(hp);
      dispatch_grad(dy, [&](auto* dp) {
        using G = typename std::remove_cv< typename std::remove_pointer<decltype(dp)>::type >::type;
        apply_pre_bwd_kernel<T, G><<<static_cast<unsigned>(t), kSlices, 0, stream>>>(
            reinterpret_cast<const G*>(dp), hpp, spp, t, h, d_streams.data_ptr<float>(),
            d_hpre.data_ptr<float>());
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_streams, d_hpre};
}

std::vector<torch::Tensor> apply_post_bwd_impl(torch::Tensor d_new, torch::Tensor streams,
                                               torch::Tensor sub, torch::Tensor h_post,
                                               torch::Tensor h_res) {
  int64_t t, h;
  check_streams(streams, "streams", t, h);
  TORCH_CHECK(sub.is_cuda() && sub.is_contiguous() && sub.scalar_type() == streams.scalar_type() &&
                  sub.device() == streams.device() && sub.dim() == 2 && sub.size(0) == t &&
                  sub.size(1) == h,
              "sublayer_out must match streams dtype and shape [T, H]");
  check_transform(h_post, 2, streams, t, "h_post");
  check_transform(h_res, 3, streams, t, "h_res");
  const int64_t gshape[3] = {t, kHc, h};
  check_grad(d_new, 3, "d_new", gshape);
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  auto f32 = streams.options().dtype(torch::kFloat32);
  auto d_out = torch::empty({t, h}, f32);
  auto d_streams = torch::empty({t, kHc, h}, f32);
  auto d_hpost = torch::empty({t, kHc}, f32);
  auto d_hres = torch::empty({t, kHc, kHc}, f32);
  if (t == 0) return {d_out, d_streams, d_hpost, d_hres};
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dispatch_stream_const(streams, [&](auto* sp) {
    using T = typename std::remove_cv< typename std::remove_pointer<decltype(sp)>::type >::type;
    const T* spp = reinterpret_cast<const T*>(sp);
    dispatch_stream_const(sub, [&](auto* bp) {
      const T* bpp = reinterpret_cast<const T*>(bp);
      dispatch_stream_const(h_post, [&](auto* pp) {
        const T* ppp = reinterpret_cast<const T*>(pp);
        dispatch_stream_const(h_res, [&](auto* rp) {
          const T* rpp = reinterpret_cast<const T*>(rp);
          dispatch_grad(d_new, [&](auto* dp) {
            using G =
                typename std::remove_cv< typename std::remove_pointer<decltype(dp)>::type >::type;
            apply_post_bwd_kernel<T, G><<<static_cast<unsigned>(t), kSlices, 0, stream>>>(
                reinterpret_cast<const G*>(dp), spp, bpp, ppp, rpp, t, h,
                d_out.data_ptr<float>(), d_streams.data_ptr<float>(), d_hpost.data_ptr<float>(),
                d_hres.data_ptr<float>());
          });
        });
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_out, d_streams, d_hpost, d_hres};
}

torch::Tensor sinkhorn_fwd_impl(torch::Tensor raw, torch::Tensor alpha, torch::Tensor bias,
                                double matmul_scale, int64_t iters, double eps, bool bf16) {
  int64_t t;
  check_affine(raw, alpha, bias, 3, t);
  TORCH_CHECK(iters >= 1 && iters <= kMaxIters, "iters must be in [1, ", kMaxIters, "], got ",
              iters);
  TORCH_CHECK(eps > 0.0 && std::isfinite(eps), "eps must be a positive finite number, got ", eps);
  const c10::cuda::OptionalCUDAGuard guard(device_of(raw));
  auto out = torch::empty({t, kHc, kHc}, raw.options().dtype(bf16 ? torch::kBFloat16 :
                                                                      torch::kFloat32));
  if (t == 0) return out;
  const unsigned block = 32;
  const unsigned grid = static_cast<unsigned>((t + 1) / 2);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float scale = static_cast<float>(matmul_scale);
  const float epsf = static_cast<float>(eps);
  if (bf16)
    sinkhorn_fwd_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), t,
        static_cast<int>(iters), epsf, scale,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  else
    sinkhorn_fwd_kernel<float><<<grid, block, 0, stream>>>(
        raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), t,
        static_cast<int>(iters), epsf, scale, out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor sinkhorn_bwd_impl(torch::Tensor d_hres, torch::Tensor raw, torch::Tensor alpha,
                                torch::Tensor bias, double matmul_scale, int64_t iters,
                                double eps) {
  int64_t t;
  check_affine(raw, alpha, bias, 3, t);
  const int64_t shape[3] = {t, kHc, kHc};
  check_grad(d_hres, 3, "d_hres", shape);
  TORCH_CHECK(iters >= 1 && iters <= kMaxIters, "iters must be in [1, ", kMaxIters, "], got ",
              iters);
  TORCH_CHECK(eps > 0.0 && std::isfinite(eps), "eps must be a positive finite number, got ", eps);
  const c10::cuda::OptionalCUDAGuard guard(device_of(raw));
  auto out = torch::empty({t, kHc, kHc}, raw.options().dtype(torch::kFloat32));
  if (t == 0) return out;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float scale = static_cast<float>(matmul_scale);
  const float epsf = static_cast<float>(eps);
  const unsigned grid = static_cast<unsigned>((t + 1) / 2);
  dispatch_grad(d_hres, [&](auto* dp) {
    using G = typename std::remove_cv< typename std::remove_pointer<decltype(dp)>::type >::type;
    sinkhorn_bwd_kernel<G><<<grid, 32, 0, stream>>>(
        dp, raw.data_ptr<float>(), alpha.data_ptr<float>(), bias.data_ptr<float>(), t,
        static_cast<int>(iters), epsf, scale, out.data_ptr<float>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

torch::Tensor magi2_mhc_pre_affine(torch::Tensor raw, torch::Tensor alpha, torch::Tensor bias,
                                   double matmul_scale, bool bf16) {
  TORCH_CHECK(raw.dim() == 2, "raw_pre must have shape [T, 4]");
  return affine_fwd_impl(raw, alpha, bias, matmul_scale, bf16, false, 2);
}

torch::Tensor magi2_mhc_post_affine(torch::Tensor raw, torch::Tensor alpha, torch::Tensor bias,
                                    double matmul_scale, bool bf16) {
  TORCH_CHECK(raw.dim() == 2, "raw_post must have shape [T, 4]");
  return affine_fwd_impl(raw, alpha, bias, matmul_scale, bf16, true, 2);
}

torch::Tensor magi2_mhc_res_sinkhorn(torch::Tensor raw, torch::Tensor alpha, torch::Tensor bias,
                                     double matmul_scale, int64_t iters, double eps, bool bf16) {
  TORCH_CHECK(raw.dim() == 3, "raw_res must have shape [T, 4, 4]");
  return sinkhorn_fwd_impl(raw, alpha, bias, matmul_scale, iters, eps, bf16);
}

torch::Tensor magi2_mhc_apply_pre(torch::Tensor h_pre, torch::Tensor streams) {
  return apply_pre_impl(h_pre, streams);
}

torch::Tensor magi2_mhc_apply_post(torch::Tensor streams, torch::Tensor sublayer_out,
                                   torch::Tensor h_post, torch::Tensor h_res) {
  return apply_post_impl(streams, sublayer_out, h_post, h_res);
}

std::vector<torch::Tensor> magi2_mhc_apply_pre_backward(torch::Tensor dy, torch::Tensor h_pre,
                                                        torch::Tensor streams) {
  return apply_pre_bwd_impl(dy, h_pre, streams);
}

std::vector<torch::Tensor> magi2_mhc_apply_post_backward(torch::Tensor d_new,
                                                         torch::Tensor streams,
                                                         torch::Tensor sublayer_out,
                                                         torch::Tensor h_post,
                                                         torch::Tensor h_res) {
  return apply_post_bwd_impl(d_new, streams, sublayer_out, h_post, h_res);
}

torch::Tensor magi2_mhc_pre_affine_backward(torch::Tensor d_hpre, torch::Tensor raw_pre,
                                            torch::Tensor alpha_pre, torch::Tensor bias_pre,
                                            double matmul_scale) {
  TORCH_CHECK(raw_pre.dim() == 2, "raw_pre must have shape [T, 4]");
  return affine_bwd_impl(d_hpre, raw_pre, alpha_pre, bias_pre, matmul_scale, false);
}

torch::Tensor magi2_mhc_post_affine_backward(torch::Tensor d_hpost, torch::Tensor raw_post,
                                             torch::Tensor alpha_post, torch::Tensor bias_post,
                                             double matmul_scale) {
  TORCH_CHECK(raw_post.dim() == 2, "raw_post must have shape [T, 4]");
  return affine_bwd_impl(d_hpost, raw_post, alpha_post, bias_post, matmul_scale, true);
}

torch::Tensor magi2_mhc_res_sinkhorn_backward(torch::Tensor d_hres, torch::Tensor raw_res,
                                              torch::Tensor alpha_res, torch::Tensor bias_res,
                                              double matmul_scale, int64_t iters, double eps) {
  TORCH_CHECK(raw_res.dim() == 3, "raw_res must have shape [T, 4, 4]");
  return sinkhorn_bwd_impl(d_hres, raw_res, alpha_res, bias_res, matmul_scale, iters, eps);
}
