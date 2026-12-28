// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict attention-residual (AttnRes) mix, numeric profile ``attn-res-cuda-v1``
// (Kimi-K3.1-Pro, RFC #924 work item 24 ``attnres_residual``).
//
// Per token the mix scores the k block-start residuals b_0..b_{k-1} and the current prefix sum
// p (entry k, last) and returns their softmax-weighted sum. Entries are never concatenated:
// entry e of token t is block[t, e, :] for e < k and prefix[t, :] for e == k.
//
//     r_e   = rsqrt(mean_h(v_e^2) + eps)            (RMS inverse of the entry)
//     a_e   = sum_h v_e[h] * sw[h]                  (sw = norm_weight * proj_weight, FP32)
//     s_e   = r_e * a_e                             (= sum_h (v_e * r_e) * sw: see below)
//     p_e   = softmax_e(s_e)
//     out   = sum_e p_e * v_e                        (cast to the dtype of the inputs, RN)
//
// Frozen arithmetic (FP32 throughout, every rounding explicit: no FMA contraction, no fast math)
// ---------------------------------------------------------------------------------------------
// The scoring factors the NeMo/PyTorch chain sum_h((v * r) * sw) into r * sum_h(v * sw). That is
// a different rounding order from the reference (which is itself an "allclose, not bitwise"
// family: eager, torch.compile and the NeMo Triton kernel all round differently); it is frozen
// here and the FP64 reference is the accuracy yardstick.
//
// H-reductions (ss_e = sum v^2, a_e = sum v*sw, dp_e = sum g*v) use one block of kThreads = 512
// threads per token. VEC = 8 if H % 8 == 0 else 1. Thread t owns the column groups
// v = t, t + 512, t + 1024, ... < H / VEC, each the VEC consecutive columns
// [v * VEC, (v + 1) * VEC), and keeps a running sum
//     acc = 0; for each owned group in ascending v, for j = 0..VEC-1:
//         acc = __fadd_rn(acc, __fmul_rn(x, y))
// then a warp butterfly acc += shfl_xor(acc, o) for o = 16, 8, 4, 2, 1 (__fadd_rn; every lane
// ends with the same bits), then the 16 warp sums are combined by the balanced tree
//     tree16(w) = tree8(w0..w7) + tree8(w8..w15),
//     tree8     = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)).
// The order depends on (H, VEC) only: not on T, k, the other tokens, the kernel variant or
// pointer alignment. Two variants implement the same order bit for bit: a register-staged fast
// kernel (H % 8 == 0, aligned, 16-byte accesses, k <= 8, H <= 8192, BF16/FP32) that reads every
// entry from HBM once, and a generic kernel (any H, k <= 16, FP16, misaligned) that re-reads.
//
// Forward scalar chain (ascending e):
//     var = ss_e / H (__fdiv_rn);  r_e = __frsqrt_rn(var + eps);  s_e = r_e * a_e
//     m = max_e s_e;  ex_e = expf(s_e - m);  den = ((ex_0 + ex_1) + ...) ascending
//     p_e = ex_e / den (__fdiv_rn)
// Weighted sum per column, ascending e:  acc = p_0 * v_0;  acc = acc + p_e * v_e  (e >= 1).
// expf is the accurate CUDA libm routine; fast math is rejected below.
//
// Backward (recomputes nothing but dp; p, r, a are the forward's saved FP32 statistics):
//     dp_e  = sum_h g[h] * v_e[h]                      (same reduction order as above)
//     S     = sum_e p_e * dp_e (ascending);  ds_e = p_e * (dp_e - S)
//     c_sw_e = ds_e * r_e;   c_x_e = -((((ds_e * a_e) * r_e) * r_e) * r_e) / H
//     dv_e[h] = ((p_e * g[h]) + (c_sw_e * sw[h])) + (c_x_e * v_e[h])   (rounded to the dtype)
//     dsw_row[t, h] = sum_e c_sw_e * v_e[h]   ascending e, FP32, one row per token
// The cross-token parameter reduction is a separate kernel, attn_res_reduce_rows: the left fold
// over tokens in row order (acc = 0; acc = acc + row[t] for t = 0..T-1), bit-identical to the
// repo's ``reduce_rows_fp32`` but with a deep cp.async ring. There are no atomics anywhere, so
// every per-token result is bitwise independent of the rest of the batch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>

#if defined(__USE_FAST_MATH__)
#error "attn_res.cu requires precise FP32 math (expf); do not build with --use_fast_math"
#endif

namespace rl_attnres {

constexpr int kThreads = 512;  // part of the reduction order
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlockEntries = 16;
constexpr int kMaxEntries = kMaxBlockEntries + 1;  // + the prefix sum
constexpr int kFastMaxEntries = 9;                 // fast path: k <= 8 (Kimi-K3.1 maximum)
constexpr int kFastMaxGroups = 2;                  // fast path: H / 8 <= 2 * kThreads
constexpr int kFastRegBudget = 20;                 // E * G * (16-byte words per group) cap
constexpr unsigned kFull = 0xffffffffu;
constexpr int kRedU = 32;      // rows per cp.async group in attn_res_reduce_rows
constexpr int kRedGroups = 4;  // groups in flight per column

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }

// VEC consecutive elements, as 16-byte transactions when ALIGNED (VEC * sizeof(T) is then a
// multiple of 16), else element by element. Values and order are identical either way.
template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void load_vec(const T* __restrict__ p, float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    uint4 raw[N];
#pragma unroll
    for (int i = 0; i < N; ++i) raw[i] = reinterpret_cast<const uint4*>(p)[i];
    const T* e = reinterpret_cast<const T*>(raw);
#pragma unroll
    for (int j = 0; j < VEC; ++j) f[j] = to_f32<T>(e[j]);
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) f[j] = to_f32<T>(p[j]);
  }
}

template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void store_vec(T* __restrict__ p, const float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    uint4 raw[N];
    T* e = reinterpret_cast<T*>(raw);
#pragma unroll
    for (int j = 0; j < VEC; ++j) e[j] = from_f32<T>(f[j]);
#pragma unroll
    for (int i = 0; i < N; ++i) reinterpret_cast<uint4*>(p)[i] = raw[i];
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) p[j] = from_f32<T>(f[j]);
  }
}

__device__ __forceinline__ float warp_allsum(float p) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) p = __fadd_rn(p, __shfl_xor_sync(kFull, p, off));
  return p;
}

__device__ __forceinline__ float tree8(const float* w) {
  return __fadd_rn(__fadd_rn(__fadd_rn(w[0], w[1]), __fadd_rn(w[2], w[3])),
                   __fadd_rn(__fadd_rn(w[4], w[5]), __fadd_rn(w[6], w[7])));
}
static_assert(kWarps == 16, "tree16 assumes 16 warps");
__device__ __forceinline__ float tree16(const float* w) {
  return __fadd_rn(tree8(w), tree8(w + 8));
}

// Entry e of token t: block[t, e, :] for e < k, prefix[t, :] for e == k.
template <typename T>
__device__ __forceinline__ const T* entry_row(const T* prefix, const T* block, int64_t t, int k,
                                              int e, int64_t H) {
  return e < k ? block + (t * k + e) * H : prefix + t * H;
}

// ------------------------------------------------------------------------- generic kernels
// grid: tokens; block: kThreads. Any H, k <= 16, any alignment.
template <typename T, int VEC, bool ALIGNED>
__global__ void __launch_bounds__(kThreads)
    attn_res_fwd_kernel(const T* __restrict__ prefix, const T* __restrict__ block,
                        const float* __restrict__ sw, T* __restrict__ out,
                        float* __restrict__ stats, int64_t tokens, int k, int64_t H, float eps) {
  __shared__ float s_ss[kMaxEntries][kWarps];
  __shared__ float s_dot[kMaxEntries][kWarps];
  __shared__ float s_p[kMaxEntries];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = k + 1;
  const int64_t ngroups = H / VEC;

  for (int e = 0; e < E; ++e) {
    const T* row = entry_row(prefix, block, t, k, e, H);
    float ss = 0.0f, dt = 0.0f;
    for (int64_t v = tid; v < ngroups; v += kThreads) {
      float x[VEC], w[VEC];
      load_vec<T, VEC, ALIGNED>(row + v * VEC, x);
      load_vec<float, VEC, ALIGNED>(sw + v * VEC, w);
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        ss = __fadd_rn(ss, __fmul_rn(x[j], x[j]));
        dt = __fadd_rn(dt, __fmul_rn(x[j], w[j]));
      }
    }
    ss = warp_allsum(ss);
    dt = warp_allsum(dt);
    if (lane == 0) {
      s_ss[e][warp] = ss;
      s_dot[e][warp] = dt;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float sc[kMaxEntries], rr[kMaxEntries], aa[kMaxEntries];
    const float Hf = static_cast<float>(H);
    for (int e = 0; e < E; ++e) {
      const float var = __fdiv_rn(tree16(s_ss[e]), Hf);
      rr[e] = __frsqrt_rn(__fadd_rn(var, eps));
      aa[e] = tree16(s_dot[e]);
      sc[e] = __fmul_rn(rr[e], aa[e]);
    }
    float mx = sc[0];
    for (int e = 1; e < E; ++e) mx = fmaxf(mx, sc[e]);
    float ex[kMaxEntries];
    float den = 0.0f;
    for (int e = 0; e < E; ++e) {
      ex[e] = expf(__fsub_rn(sc[e], mx));
      den = __fadd_rn(den, ex[e]);
    }
    const int64_t plane = tokens * E;
    for (int e = 0; e < E; ++e) {
      const float p = __fdiv_rn(ex[e], den);
      s_p[e] = p;
      stats[t * E + e] = p;
      stats[plane + t * E + e] = rr[e];
      stats[2 * plane + t * E + e] = aa[e];
    }
  }
  __syncthreads();
  for (int64_t v = tid; v < ngroups; v += kThreads) {
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.0f;
    for (int e = 0; e < E; ++e) {
      float x[VEC];
      load_vec<T, VEC, ALIGNED>(entry_row(prefix, block, t, k, e, H) + v * VEC, x);
      const float p = s_p[e];
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float m = __fmul_rn(p, x[j]);
        acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
      }
    }
    store_vec<T, VEC, ALIGNED>(out + t * H + v * VEC, acc);
  }
}

template <typename T, int VEC, bool ALIGNED>
__global__ void __launch_bounds__(kThreads)
    attn_res_bwd_kernel(const T* __restrict__ prefix, const T* __restrict__ block,
                        const float* __restrict__ sw, const T* __restrict__ dout,
                        const float* __restrict__ stats, T* __restrict__ d_prefix,
                        T* __restrict__ d_block, float* __restrict__ dsw_rows, int64_t tokens,
                        int k, int64_t H) {
  __shared__ float s_dp[kMaxEntries][kWarps];
  __shared__ float s_p[kMaxEntries], s_csw[kMaxEntries], s_cx[kMaxEntries];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = k + 1;
  const int64_t ngroups = H / VEC;
  const T* grow = dout + t * H;

  for (int e = 0; e < E; ++e) {
    const T* row = entry_row(prefix, block, t, k, e, H);
    float dp = 0.0f;
    for (int64_t v = tid; v < ngroups; v += kThreads) {
      float x[VEC], g[VEC];
      load_vec<T, VEC, ALIGNED>(row + v * VEC, x);
      load_vec<T, VEC, ALIGNED>(grow + v * VEC, g);
#pragma unroll
      for (int j = 0; j < VEC; ++j) dp = __fadd_rn(dp, __fmul_rn(g[j], x[j]));
    }
    dp = warp_allsum(dp);
    if (lane == 0) s_dp[e][warp] = dp;
  }
  __syncthreads();
  if (tid == 0) {
    const int64_t plane = tokens * E;
    const float Hf = static_cast<float>(H);
    float dpe[kMaxEntries], p[kMaxEntries];
    float S = 0.0f;
    for (int e = 0; e < E; ++e) {
      dpe[e] = tree16(s_dp[e]);
      p[e] = stats[t * E + e];
      S = __fadd_rn(S, __fmul_rn(p[e], dpe[e]));
    }
    for (int e = 0; e < E; ++e) {
      const float r = stats[plane + t * E + e];
      const float a = stats[2 * plane + t * E + e];
      const float ds = __fmul_rn(p[e], __fsub_rn(dpe[e], S));
      float c = __fmul_rn(ds, a);
      c = __fmul_rn(c, r);
      c = __fmul_rn(c, r);
      c = __fmul_rn(c, r);
      s_p[e] = p[e];
      s_csw[e] = __fmul_rn(ds, r);
      s_cx[e] = -__fdiv_rn(c, Hf);
    }
  }
  __syncthreads();
  for (int64_t v = tid; v < ngroups; v += kThreads) {
    float g[VEC], w[VEC], acc[VEC];
    load_vec<T, VEC, ALIGNED>(grow + v * VEC, g);
    load_vec<float, VEC, ALIGNED>(sw + v * VEC, w);
    for (int e = 0; e < E; ++e) {
      float x[VEC], dv[VEC];
      load_vec<T, VEC, ALIGNED>(entry_row(prefix, block, t, k, e, H) + v * VEC, x);
      const float p = s_p[e], csw = s_csw[e], cx = s_cx[e];
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        dv[j] = __fadd_rn(__fadd_rn(__fmul_rn(p, g[j]), __fmul_rn(csw, w[j])),
                          __fmul_rn(cx, x[j]));
        const float m = __fmul_rn(csw, x[j]);
        acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
      }
      T* dst = e < k ? d_block + (t * k + e) * H : d_prefix + t * H;
      store_vec<T, VEC, ALIGNED>(dst + v * VEC, dv);
    }
    if (dsw_rows != nullptr) store_vec<float, VEC, ALIGNED>(dsw_rows + t * H + v * VEC, acc);
  }
}

// ------------------------------------------------------------------ register-staged kernels
// Same arithmetic order as the generic kernels (VEC = 8, 16-byte accesses, all pointers
// 16-byte aligned). Every entry of the token is issued to HBM up front and kept in registers
// for both passes, so values are read once. E = k + 1 and G = ceil(H / 8 / kThreads) are
// compile-time; group slot g of thread t is the generic loop's v = t + g * kThreads.
template <typename T>
__device__ __forceinline__ void unpack8(const uint4* raw, float (&f)[8]) {
  const T* e = reinterpret_cast<const T*>(raw);
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = to_f32<T>(e[j]);
}

// Issues the 16-byte cp.async copies of every (entry, group, word) of token t into this
// thread's own slots of the shared staging buffer: slot (e * G + g) * N16 + i, lane tid.
template <typename T, int E, int G>
__device__ __forceinline__ void stage_issue(uint4* stage, const T* prefix, const T* block,
                                            const T* grad, int64_t t, int64_t H, int tid) {
  constexpr int N16 = 8 * sizeof(T) / 16;
  constexpr int K = E - 1;
  const int64_t ngroups = H / 8;
  // with grad != nullptr the gradient row is staged as an extra entry E
#pragma unroll
  for (int e = 0; e < E + 1; ++e) {
    if (e == E && grad == nullptr) break;
    const T* row = e == E ? grad + t * H : (e < K ? block + (t * K + e) * H : prefix + t * H);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
      if (v < ngroups) {
#pragma unroll
        for (int i = 0; i < N16; ++i) {
          const unsigned sa = static_cast<unsigned>(
              __cvta_generic_to_shared(&stage[((e * G + g) * N16 + i) * kThreads + tid]));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa),
                       "l"(reinterpret_cast<const uint4*>(row + v * 8) + i));
        }
      }
    }
  }
  asm volatile("cp.async.commit_group;");
}

template <typename T, int E, int G>
__global__ void __launch_bounds__(kThreads, 1)
    attn_res_fwd_fast(const T* __restrict__ prefix, const T* __restrict__ block,
                      const float* __restrict__ sw, T* __restrict__ out,
                      float* __restrict__ stats, int64_t tokens, int64_t H, float eps) {
  constexpr int N16 = 8 * sizeof(T) / 16;
  constexpr int K = E - 1;
  extern __shared__ uint4 stage[];
  __shared__ float s_ss[E][kWarps];
  __shared__ float s_dot[E][kWarps];
  __shared__ float s_p[E];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t ngroups = H / 8;
  // Persistent: block b handles tokens b, b + grid, ...; the next token's loads are in flight
  // (cp.async into shared memory) while the current one is reduced, so HBM never idles.
  stage_issue<T, E, G>(stage, prefix, block, nullptr, blockIdx.x, H, tid);
  for (int64_t t = blockIdx.x; t < tokens; t += gridDim.x) {
  asm volatile("cp.async.wait_group 0;");
  uint4 raw[E][G][N16];
#pragma unroll
  for (int e = 0; e < E; ++e)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < N16; ++i)
        raw[e][g][i] = tid + static_cast<int64_t>(g) * kThreads < ngroups
                           ? stage[((e * G + g) * N16 + i) * kThreads + tid]
                           : make_uint4(0, 0, 0, 0);
  if (t + gridDim.x < tokens) stage_issue<T, E, G>(stage, prefix, block, nullptr, t + gridDim.x, H, tid);
  float w[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
    if (v < ngroups) {
      load_vec<float, 8, true>(sw + v * 8, w[g]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) w[g][j] = 0.0f;
    }
  }
#pragma unroll
  for (int e = 0; e < E; ++e) {
    float ss = 0.0f, dt = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (tid + static_cast<int64_t>(g) * kThreads < ngroups) {
        float x[8];
        unpack8<T>(raw[e][g], x);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ss = __fadd_rn(ss, __fmul_rn(x[j], x[j]));
          dt = __fadd_rn(dt, __fmul_rn(x[j], w[g][j]));
        }
      }
    }
    ss = warp_allsum(ss);
    dt = warp_allsum(dt);
    if (lane == 0) {
      s_ss[e][warp] = ss;
      s_dot[e][warp] = dt;
    }
  }
  __syncthreads();
  if (warp == 0) {
    float sc = 0.0f, rr = 0.0f, aa = 0.0f;
    if (lane < E) {
      const float var = __fdiv_rn(tree16(s_ss[lane]), static_cast<float>(H));
      rr = __frsqrt_rn(__fadd_rn(var, eps));
      aa = tree16(s_dot[lane]);
      sc = __fmul_rn(rr, aa);
    }
    float mx = __shfl_sync(kFull, sc, 0);
#pragma unroll
    for (int e = 1; e < E; ++e) mx = fmaxf(mx, __shfl_sync(kFull, sc, e));
    float den = 0.0f, myex = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float ex = expf(__fsub_rn(__shfl_sync(kFull, sc, e), mx));
      den = __fadd_rn(den, ex);
      if (lane == e) myex = ex;
    }
    if (lane < E) {
      const float p = __fdiv_rn(myex, den);
      s_p[lane] = p;
      const int64_t plane = tokens * E;
      stats[t * E + lane] = p;
      stats[plane + t * E + lane] = rr;
      stats[2 * plane + t * E + lane] = aa;
    }
  }
  __syncthreads();
  float pe[E];
#pragma unroll
  for (int e = 0; e < E; ++e) pe[e] = s_p[e];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
    if (v < ngroups) {
      float acc[8];
#pragma unroll
      for (int e = 0; e < E; ++e) {
        float x[8];
        unpack8<T>(raw[e][g], x);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float m = __fmul_rn(pe[e], x[j]);
          acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
        }
      }
      store_vec<T, 8, true>(out + t * H + v * 8, acc);
    }
  }
  }
}

template <typename T, int E, int G>
__global__ void __launch_bounds__(kThreads, 1)
    attn_res_bwd_fast(const T* __restrict__ prefix, const T* __restrict__ block,
                      const float* __restrict__ sw, const T* __restrict__ dout,
                      const float* __restrict__ stats, T* __restrict__ d_prefix,
                      T* __restrict__ d_block, float* __restrict__ dsw_rows, int64_t tokens,
                      int64_t H) {
  constexpr int N16 = 8 * sizeof(T) / 16;
  constexpr int K = E - 1;
  __shared__ float s_dp[E][kWarps];
  __shared__ float s_p[E], s_csw[E], s_cx[E];
  extern __shared__ uint4 stage[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t ngroups = H / 8;
  stage_issue<T, E, G>(stage, prefix, block, dout, blockIdx.x, H, tid);
  for (int64_t t = blockIdx.x; t < tokens; t += gridDim.x) {
  asm volatile("cp.async.wait_group 0;");
  uint4 raw[E][G][N16], graw[G][N16];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < N16; ++i) {
      const bool ok = tid + static_cast<int64_t>(g) * kThreads < ngroups;
      graw[g][i] = ok ? stage[((E * G + g) * N16 + i) * kThreads + tid] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int e = 0; e < E; ++e)
        raw[e][g][i] = ok ? stage[((e * G + g) * N16 + i) * kThreads + tid] : make_uint4(0, 0, 0, 0);
    }
  if (t + gridDim.x < tokens)
    stage_issue<T, E, G>(stage, prefix, block, dout, t + gridDim.x, H, tid);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    float dp = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (tid + static_cast<int64_t>(g) * kThreads < ngroups) {
        float x[8], gg[8];
        unpack8<T>(raw[e][g], x);
        unpack8<T>(graw[g], gg);
#pragma unroll
        for (int j = 0; j < 8; ++j) dp = __fadd_rn(dp, __fmul_rn(gg[j], x[j]));
      }
    }
    dp = warp_allsum(dp);
    if (lane == 0) s_dp[e][warp] = dp;
  }
  __syncthreads();
  if (warp == 0) {
    const int64_t plane = tokens * E;
    float dpe = 0.0f, p = 0.0f, r = 0.0f, a = 0.0f;
    if (lane < E) {
      dpe = tree16(s_dp[lane]);
      p = stats[t * E + lane];
      r = stats[plane + t * E + lane];
      a = stats[2 * plane + t * E + lane];
    }
    float S = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e)
      S = __fadd_rn(S, __fmul_rn(__shfl_sync(kFull, p, e), __shfl_sync(kFull, dpe, e)));
    if (lane < E) {
      const float ds = __fmul_rn(p, __fsub_rn(dpe, S));
      float c = __fmul_rn(ds, a);
      c = __fmul_rn(c, r);
      c = __fmul_rn(c, r);
      c = __fmul_rn(c, r);
      s_p[lane] = p;
      s_csw[lane] = __fmul_rn(ds, r);
      s_cx[lane] = -__fdiv_rn(c, static_cast<float>(H));
    }
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
    if (v < ngroups) {
      float gg[8], w[8], acc[8];
      unpack8<T>(graw[g], gg);
      load_vec<float, 8, true>(sw + v * 8, w);
#pragma unroll
      for (int e = 0; e < E; ++e) {
        float x[8], dv[8];
        unpack8<T>(raw[e][g], x);
        const float pe = s_p[e], csw = s_csw[e], cx = s_cx[e];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dv[j] = __fadd_rn(__fadd_rn(__fmul_rn(pe, gg[j]), __fmul_rn(csw, w[j])),
                            __fmul_rn(cx, x[j]));
          const float m = __fmul_rn(csw, x[j]);
          acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
        }
        T* dst = e < K ? d_block + (t * K + e) * H : d_prefix + t * H;
        store_vec<T, 8, true>(dst + v * 8, dv);
      }
      if (dsw_rows != nullptr) store_vec<float, 8, true>(dsw_rows + t * H + v * 8, acc);
    }
  }
  }
}

// out[c] = left fold over rows: acc = 0; acc = acc + rows[r][c], r ascending (bit-identical to
// reduce_rows_fp32). One thread per column, one warp per block. The fold is serial per column,
// so bandwidth needs memory-level parallelism: each thread streams its column through a
// kRedGroups * kRedU-row cp.async ring in shared memory and adds rows strictly in order out of
// it (a thread only reads the slots it copied itself, so no barriers are needed).
__global__ void __launch_bounds__(32)
    attn_res_reduce_rows_kernel(const float* __restrict__ rows, float* __restrict__ out,
                                int64_t T, int64_t H) {
  __shared__ float ring[kRedGroups * kRedU * 32];
  const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
  const bool live = col < H;
  const float* p = rows + (live ? col : 0);
  const int64_t nchunks = T / kRedU;
  auto issue = [&](int64_t c) {
    if (c < nchunks && live) {
      const int slot = static_cast<int>(c % kRedGroups);
#pragma unroll
      for (int i = 0; i < kRedU; ++i) {
        const unsigned sa = static_cast<unsigned>(
            __cvta_generic_to_shared(&ring[(slot * kRedU + i) * 32 + threadIdx.x]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sa),
                     "l"(p + (c * kRedU + i) * H));
      }
    }
    asm volatile("cp.async.commit_group;");
  };
  for (int c = 0; c < kRedGroups; ++c) issue(c);
  float acc = 0.0f;
  for (int64_t c = 0; c < nchunks; ++c) {
    asm volatile("cp.async.wait_group %0;" ::"n"(kRedGroups - 1));
    const int slot = static_cast<int>(c % kRedGroups);
    if (live) {
#pragma unroll
      for (int i = 0; i < kRedU; ++i) acc = __fadd_rn(acc, ring[(slot * kRedU + i) * 32 + threadIdx.x]);
    }
    issue(c + kRedGroups);
  }
  asm volatile("cp.async.wait_group 0;");
  if (!live) return;
  for (int64_t r = nchunks * kRedU; r < T; ++r) acc = __fadd_rn(acc, p[r * H]);
  out[col] = acc;
}

}  // namespace rl_attnres

namespace {

void check_cuda(const torch::Tensor& t, const char* name, const torch::Device& device) {
  TORCH_CHECK(t.is_cuda(), "attn_res: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == device, "attn_res: ", name, " must be on ", device, ", got ",
              t.device());
  TORCH_CHECK(t.is_contiguous(), "attn_res: ", name, " must be contiguous");
}

struct Shape {
  int64_t tokens, k, H;
};

Shape check_inputs(const torch::Tensor& prefix, const torch::Tensor& block,
                   const torch::Tensor& sw) {
  const torch::Device device = prefix.device();
  check_cuda(prefix, "prefix_sum", device);
  check_cuda(block, "block_residual", device);
  check_cuda(sw, "score weight", device);
  const auto st = prefix.scalar_type();
  TORCH_CHECK(st == torch::kBFloat16 || st == torch::kFloat16 || st == torch::kFloat32,
              "attn_res: prefix_sum must be bf16/fp16/fp32");
  TORCH_CHECK(block.scalar_type() == st, "attn_res: block_residual must match prefix_sum dtype");
  TORCH_CHECK(sw.scalar_type() == torch::kFloat32, "attn_res: score weight must be FP32");
  TORCH_CHECK(prefix.dim() == 2 && block.dim() == 3, "attn_res: expected [T,H] and [T,k,H]");
  Shape s{prefix.size(0), block.size(1), prefix.size(1)};
  TORCH_CHECK(block.size(0) == s.tokens && block.size(2) == s.H,
              "attn_res: block_residual shape mismatch");
  TORCH_CHECK(s.k >= 1 && s.k <= rl_attnres::kMaxBlockEntries, "attn_res: k must be in [1, ",
              rl_attnres::kMaxBlockEntries, "]");
  TORCH_CHECK(s.H >= 1 && s.H <= (1 << 24), "attn_res: hidden size out of range");
  TORCH_CHECK(sw.numel() == s.H, "attn_res: score weight must have H entries");
  TORCH_CHECK(s.tokens <= INT32_MAX, "attn_res: too many tokens");
  return s;
}

bool aligned16(std::initializer_list<const torch::Tensor*> ts) {
  for (const torch::Tensor* t : ts)
    if (reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 16 != 0) return false;
  return true;
}

// Calls f(T{}, VEC, ALIGNED). VEC (the reduction grouping) depends on H only.
template <typename F>
void dispatch(const torch::Tensor& x, int64_t H, bool aligned, F&& f) {
  auto by_type = [&](auto tag) {
    using T = decltype(tag);
    if (H % 8 != 0) {
      f(T{}, std::integral_constant<int, 1>{}, std::false_type{});
    } else if (aligned) {
      f(T{}, std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      f(T{}, std::integral_constant<int, 8>{}, std::false_type{});
    }
  };
  switch (x.scalar_type()) {
    case torch::kBFloat16:
      by_type(__nv_bfloat16{});
      break;
    case torch::kFloat16:
      by_type(__half{});
      break;
    default:
      by_type(float{});
  }
}

template <int V>
using IC = std::integral_constant<int, V>;

// Persistent grid: as many resident blocks as the device holds, never more than tokens.
template <typename K>
unsigned persistent_grid(K kern, size_t smem, int64_t tokens) {
  int per_sm = 1;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, rl_attnres::kThreads,
                                                               smem));
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  return static_cast<unsigned>(std::min<int64_t>(tokens, static_cast<int64_t>(std::max(per_sm, 1)) * sms));
}

template <int E, typename F>
bool dispatch_g(int G, F&& f) {
  if (G == 1) { return f(IC<E>{}, IC<1>{}); }
  if (G == 2) { return f(IC<E>{}, IC<2>{}); }
  return false;
}

// Calls f(IC<E>, IC<G>) for the register-staged variants; false when (E, G) has none.
template <typename F>
bool dispatch_eg(int E, int G, F&& f) {
  switch (E) {
    case 2: return dispatch_g<2>(G, f);
    case 3: return dispatch_g<3>(G, f);
    case 4: return dispatch_g<4>(G, f);
    case 5: return dispatch_g<5>(G, f);
    case 6: return dispatch_g<6>(G, f);
    case 7: return dispatch_g<7>(G, f);
    case 8: return dispatch_g<8>(G, f);
    case 9: return dispatch_g<9>(G, f);
    default: return false;
  }
}

constexpr bool fits_shared_memory(size_t dynamic_bytes, size_t static_bytes, size_t limit) {
  return dynamic_bytes + static_bytes <= limit;
}

// E=4, G=2, FP32: staging dout adds 32 KiB to the backward request.
static_assert(fits_shared_memory(128 * 1024, 1024, 129 * 1024));
static_assert(!fits_shared_memory(160 * 1024, 1024, 160 * 1024));

// Whether the register-staged kernels apply: BF16/FP32, 16-byte aligned, H % 8 == 0 and the
// per-thread register budget (E * G * 16-byte words per group) is within kFastRegBudget.
bool fast_ok(const torch::Tensor& x, const Shape& s, bool aligned, int& G) {
  const auto st = x.scalar_type();
  if (!aligned || s.H % 8 != 0 || (st != torch::kBFloat16 && st != torch::kFloat32)) return false;
  const int64_t ngroups = s.H / 8;
  G = static_cast<int>((ngroups + rl_attnres::kThreads - 1) / rl_attnres::kThreads);
  const int n16 = st == torch::kFloat32 ? 2 : 1;
  const int E = static_cast<int>(s.k) + 1;
  return G >= 1 && G <= rl_attnres::kFastMaxGroups && E <= rl_attnres::kFastMaxEntries &&
         E * G * n16 <= rl_attnres::kFastRegBudget;
}

}  // namespace

// Forward. ``out`` is [T, H] in prefix's dtype; ``stats`` is FP32 [3, T, k+1] (p, r, a).
void attn_res_fwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw, double eps,
                       torch::Tensor out, torch::Tensor stats) {
  const at::cuda::CUDAGuard guard(prefix.device());
  const Shape s = check_inputs(prefix, block, sw);
  TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, "attn_res: eps must be finite and >= 0");
  check_cuda(out, "out", prefix.device());
  check_cuda(stats, "stats", prefix.device());
  TORCH_CHECK(out.scalar_type() == prefix.scalar_type() && out.sizes() == prefix.sizes(),
              "attn_res: out must match prefix_sum");
  TORCH_CHECK(stats.scalar_type() == torch::kFloat32 && stats.numel() == 3 * s.tokens * (s.k + 1),
              "attn_res: stats must be FP32 [3, T, k+1]");
  if (s.tokens == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool al = aligned16({&prefix, &block, &sw, &out});
  int G = 0;
  bool done = false;
  if (fast_ok(prefix, s, al, G)) {
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      return dispatch_eg(static_cast<int>(s.k) + 1, G, [&](auto e, auto g) {
        constexpr int kE = decltype(e)::value, kG = decltype(g)::value;
        auto kern = rl_attnres::attn_res_fwd_fast<T, kE, kG>;
        const size_t smem = static_cast<size_t>(kE) * kG * (8 * sizeof(T) / 16) *
                            rl_attnres::kThreads * sizeof(uint4);
        // The opt-in limit includes the kernel's static reduction buffers.
        cudaFuncAttributes attr{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kern));
        if (!fits_shared_memory(smem, attr.sharedSizeBytes,
                                at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin))
          return false;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        kern<<<persistent_grid(kern, smem, s.tokens), rl_attnres::kThreads, smem, stream>>>(
                static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
                sw.data_ptr<float>(), static_cast<T*>(out.data_ptr()), stats.data_ptr<float>(),
                s.tokens, s.H, static_cast<float>(eps));
        return true;
      });
    };
    done = prefix.scalar_type() == torch::kBFloat16 ? launch(__nv_bfloat16{}) : launch(float{});
  }
  if (!done) {
    dispatch(prefix, s.H, al, [&](auto tag, auto vec, auto aligned) {
      using T = decltype(tag);
      rl_attnres::attn_res_fwd_kernel<T, decltype(vec)::value, decltype(aligned)::value>
          <<<static_cast<unsigned>(s.tokens), rl_attnres::kThreads, 0, stream>>>(
              static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
              sw.data_ptr<float>(), static_cast<T*>(out.data_ptr()), stats.data_ptr<float>(),
              s.tokens, static_cast<int>(s.k), s.H, static_cast<float>(eps));
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Backward. d_prefix / d_block are preallocated like the inputs; dsw_rows is FP32 [T, H] or
// absent (no parameter gradient wanted).
void attn_res_bwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw,
                       torch::Tensor dout, torch::Tensor stats, torch::Tensor d_prefix,
                       torch::Tensor d_block, std::optional<torch::Tensor> dsw_rows) {
  const at::cuda::CUDAGuard guard(prefix.device());
  const Shape s = check_inputs(prefix, block, sw);
  check_cuda(dout, "dout", prefix.device());
  check_cuda(stats, "stats", prefix.device());
  check_cuda(d_prefix, "d_prefix", prefix.device());
  check_cuda(d_block, "d_block", prefix.device());
  TORCH_CHECK(dout.scalar_type() == prefix.scalar_type() && dout.sizes() == prefix.sizes(),
              "attn_res: dout must match prefix_sum");
  TORCH_CHECK(stats.scalar_type() == torch::kFloat32 && stats.numel() == 3 * s.tokens * (s.k + 1),
              "attn_res: stats must be FP32 [3, T, k+1]");
  TORCH_CHECK(d_prefix.scalar_type() == prefix.scalar_type() && d_prefix.sizes() == prefix.sizes(),
              "attn_res: d_prefix must match prefix_sum");
  TORCH_CHECK(d_block.scalar_type() == block.scalar_type() && d_block.sizes() == block.sizes(),
              "attn_res: d_block must match block_residual");
  float* dswp = nullptr;
  if (dsw_rows.has_value()) {
    check_cuda(*dsw_rows, "dsw_rows", prefix.device());
    TORCH_CHECK(dsw_rows->scalar_type() == torch::kFloat32 && dsw_rows->dim() == 2 &&
                    dsw_rows->size(0) == s.tokens && dsw_rows->size(1) == s.H,
                "attn_res: dsw_rows must be FP32 [T, H]");
    dswp = dsw_rows->data_ptr<float>();
  }
  if (s.tokens == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool al = aligned16({&prefix, &block, &sw, &dout, &d_prefix, &d_block}) &&
                  (dswp == nullptr || reinterpret_cast<std::uintptr_t>(dswp) % 16 == 0);
  int G = 0;
  bool done = false;
  if (fast_ok(prefix, s, al, G)) {
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      return dispatch_eg(static_cast<int>(s.k) + 1, G, [&](auto e, auto g) {
        constexpr int kE = decltype(e)::value, kG = decltype(g)::value;
        auto kern = rl_attnres::attn_res_bwd_fast<T, kE, kG>;
        const size_t smem = static_cast<size_t>(kE + 1) * kG * (8 * sizeof(T) / 16) *
                            rl_attnres::kThreads * sizeof(uint4);
        // The opt-in limit includes the kernel's static reduction buffers.
        cudaFuncAttributes attr{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kern));
        if (!fits_shared_memory(smem, attr.sharedSizeBytes,
                                at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin))
          return false;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        kern<<<persistent_grid(kern, smem, s.tokens), rl_attnres::kThreads, smem, stream>>>(
                static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
                sw.data_ptr<float>(), static_cast<const T*>(dout.data_ptr()),
                stats.data_ptr<float>(), static_cast<T*>(d_prefix.data_ptr()),
                static_cast<T*>(d_block.data_ptr()), dswp, s.tokens, s.H);
        return true;
      });
    };
    done = prefix.scalar_type() == torch::kBFloat16 ? launch(__nv_bfloat16{}) : launch(float{});
  }
  if (!done) {
    dispatch(prefix, s.H, al, [&](auto tag, auto vec, auto aligned) {
      using T = decltype(tag);
      rl_attnres::attn_res_bwd_kernel<T, decltype(vec)::value, decltype(aligned)::value>
          <<<static_cast<unsigned>(s.tokens), rl_attnres::kThreads, 0, stream>>>(
              static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
              sw.data_ptr<float>(), static_cast<const T*>(dout.data_ptr()),
              stats.data_ptr<float>(), static_cast<T*>(d_prefix.data_ptr()),
              static_cast<T*>(d_block.data_ptr()), dswp, s.tokens, static_cast<int>(s.k), s.H);
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Left fold of the rows of a contiguous FP32 [T, H] tensor over T (bit-identical to
// reduce_rows_fp32); returns FP32 [H].
torch::Tensor attn_res_reduce_rows_cuda(torch::Tensor rows) {
  const at::cuda::CUDAGuard guard(rows.device());
  check_cuda(rows, "rows", rows.device());
  TORCH_CHECK(rows.scalar_type() == torch::kFloat32 && rows.dim() == 2,
              "attn_res: rows must be FP32 [T, H]");
  const int64_t T = rows.size(0), H = rows.size(1);
  auto out = torch::empty({H}, rows.options());
  if (H == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  rl_attnres::attn_res_reduce_rows_kernel<<<static_cast<unsigned>((H + 31) / 32), 32, 0,
                                            stream>>>(rows.data_ptr<float>(),
                                                      out.data_ptr<float>(), T, H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

#ifdef RL_KERNEL_ATTNRES_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_res_fwd", &attn_res_fwd_cuda, "Strict AttnRes mix forward (attn-res-cuda-v1)");
  m.def("attn_res_bwd", &attn_res_bwd_cuda, "Strict AttnRes mix backward (attn-res-cuda-v1)");
  m.def("attn_res_reduce_rows", &attn_res_reduce_rows_cuda, "Left fold of FP32 rows over tokens");
}
#endif
