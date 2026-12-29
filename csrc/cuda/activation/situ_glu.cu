// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict SiTU-GLU activation, numeric profile ``situ-glu-cuda-v1`` (Kimi-K3.1-Pro,
// RFC #924 work item 23 ``situ_glu_activation``).
//
//     out[r, c] = beta * tanh(g / beta) * sigmoid(g) * up(u) * w[r]
//
// x is [rows, 2*I]: gate g = x[:, :I], up u = x[:, I:]. up(u) = lb * tanh(u / lb) when a
// linear beta lb is given, else u. w is an optional FP32 per-row routing weight (MoE).
//
// Frozen arithmetic (FP32 throughout, every rounding explicit, strictly left to right)
// ------------------------------------------------------------------------------------
// Forward (elementwise; no cross-element reduction):
//     a = __fmul_rn(beta, tanhf(__fdiv_rn(g, beta)))
//     s = __fdiv_rn(1, __fadd_rn(1, expf(-g)))
//     p = __fmul_rn(a, s)
//     U = lb ? __fmul_rn(lb, tanhf(__fdiv_rn(u, lb))) : u
//     out = __fmul_rn(p, U);  out = __fmul_rn(out, w[r])   (the last only with w)
//     out is rounded to the dtype of x (RN).
// Backward (recomputes a, s, p, U exactly as the forward; tg = tanhf(g / beta),
// tu = tanhf(u / lb)):
//     omt = __fsub_rn(1, __fmul_rn(tg, tg))
//     dpdg = __fadd_rn(__fmul_rn(omt, s), __fmul_rn(p, __fsub_rn(1, s)))
//     dg = ((dout * w) * U) * dpdg                  (without w: (dout * U) * dpdg)
//     du = ((dout * w) * p) * (1 - tu * tu)         (without lb: (dout * w) * p)
//     dx is rounded to the dtype of x; dout has the dtype of x.
//     dw[r] = sum_c ((dout * p) * U)                (FP32, only with w)
// dw reduction order (a function of I only: independent of the number of rows, of the
// other rows and of pointer alignment):
//     VEC = 8 if I % 8 == 0 else 1. One row owns 256 virtual threads; virtual thread t owns
//     the column groups v = t, t + 256, t + 512, ... < I / VEC, each the VEC consecutive
//     columns [v * VEC, (v + 1) * VEC). It keeps one running sum
//         acc = 0; for each owned group in ascending v, for j = 0..VEC-1:
//             acc = __fadd_rn(acc, (dout * p) * U at column v * VEC + j)
//     and then a tree: for s = 128, 64, ..., 1: acc[t] = acc[t] + acc[t + s] for t < s;
//     dw[r] = acc[0].
// Alignment only selects 16-byte vector or scalar memory instructions, never the order.
// No atomics anywhere, so results are bitwise deterministic and a row's result does not
// depend on the other rows of the batch.
// tanhf/expf are the accurate CUDA libm routines; fast math is rejected below.
//
// Implementation (bit-identical to the plain library calls above)
// ---------------------------------------------------------------
// The library calls are branchy (a divergent branch per tanhf, a slow-path check per IEEE
// division), which leaves the kernels bound by instruction issue instead of HBM. Every
// shortcut below returns exactly the same bits as the call it replaces:
//   * tanh_exact is the instruction sequence of CUDA's tanhf (MUFU.EX2 / MUFU.RCP for
//     |x| >= 0.6, a degree-9 odd polynomial below). Both ranges are computed without a
//     divergent library branch and selected; the MUFU half is skipped when no element of a
//     thread's group needs it (u / lb is almost always below 0.6). Verified against tanhf on
//     all 2^32 inputs.
//   * __fdiv_rn(1, y) and __fdiv_rn(x, d) are the MUFU.RCP + Newton + residual FMA
//     sequence the compiler emits, valid whenever no denormal / overflow can occur
//     (y < 2^100; 2^-40 <= |x| <= 2^40 with 2^-20 <= d <= 2^20). Outside that range, and for
//     x == 0, inf or NaN, the whole thread group is recomputed with the library calls.
//   * A power-of-two beta (2^-99 .. 2^99) turns g / beta into g * (1 / beta): both are the
//     correctly rounded value of the same real number, so they are the same float for every
//     input (subnormals, overflow and inf included).
//   * Backward uses 128 physical threads per row, each folding two virtual threads of the
//     dw order (levels s = 128 stay in registers, the last five levels use warp shuffles);
//     the pairing of the additions is exactly the tree above.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>

#if defined(__USE_FAST_MATH__)
#error "situ_glu.cu requires precise FP32 math (tanhf/expf); do not build with --use_fast_math"
#endif

namespace rl_situ {

constexpr int kThreads = 256;  // virtual threads of one row's dw order: fixed
constexpr int kBwdThreads = kThreads / 2;  // physical backward threads when folded
constexpr int64_t kFoldMinRows = 4096;      // below this the unfolded backward is used
constexpr int kFwdThreads = 128;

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

// 32-bit memory words <-> floats. A word holds one float or two 16-bit values (low half =
// lower address). The bf16 widening is a shift / mask, the narrowing is RN.
template <typename T>
struct Word;
template <>
struct Word<float> {
  static constexpr int kPer = 1;
  static __device__ __forceinline__ void unpack(uint32_t w, float* f) { f[0] = __uint_as_float(w); }
  static __device__ __forceinline__ uint32_t pack(const float* f) { return __float_as_uint(f[0]); }
};
template <>
struct Word<__nv_bfloat16> {
  static constexpr int kPer = 2;
  static __device__ __forceinline__ void unpack(uint32_t w, float* f) {
    f[0] = __uint_as_float(w << 16);
    f[1] = __uint_as_float(w & 0xffff0000u);
  }
  static __device__ __forceinline__ uint32_t pack(const float* f) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(f[0], f[1]);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
};
template <>
struct Word<__half> {
  static constexpr int kPer = 2;
  static __device__ __forceinline__ void unpack(uint32_t w, float* f) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w));
    f[0] = v.x;
    f[1] = v.y;
  }
  static __device__ __forceinline__ uint32_t pack(const float* f) {
    const __half2 h = __floats2half2_rn(f[0], f[1]);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
};

// VEC consecutive elements, as 16-byte transactions when ALIGNED (VEC * sizeof(T) is then
// a multiple of 16), else element by element. Values and order are identical either way.
template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void load_vec(const T* __restrict__ p, float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    constexpr int kPer = Word<T>::kPer;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const uint4 raw = reinterpret_cast<const uint4*>(p)[i];
      const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) Word<T>::unpack(ws[k], &f[(i * 4 + k) * kPer]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) f[j] = to_f32<T>(p[j]);
  }
}

template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void store_vec(T* __restrict__ p, const float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    constexpr int kPer = Word<T>::kPer;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      uint32_t ws[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) ws[k] = Word<T>::pack(&f[(i * 4 + k) * kPer]);
      reinterpret_cast<uint4*>(p)[i] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) p[j] = from_f32<T>(f[j]);
  }
}

// ---------------------------------------------------------------------------------------
// BEGIN-PRIMS (extracted verbatim by the exhaustive bit-identity test; keep self-contained)
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// tanhf(x) is tanh_big(x) when |x| >= 0.6 and tanh_small(x) otherwise (NaN: small). Both are
// bitwise the library's value on their range; tanh_exact is bitwise tanhf(x) for every float
// x (checked exhaustively).
__device__ __forceinline__ float tanh_big(float x) {
  const float t = fabsf(x);
  const float e = ex2_approx(__fmul_rn(t, 2.8853900432586669922f));
  const float rc = rcp_approx(__fadd_rn(e, 1.0f));
  const float ra = __fmaf_rn(rc, -2.0f, 1.0f);
  return __uint_as_float(__float_as_uint(ra) | (__float_as_uint(x) & 0x80000000u));
}

__device__ __forceinline__ float tanh_small(float x) {
  const float x2 = __fmul_rn(x, x);
  float p = __fmaf_rn(x2, __uint_as_float(0x3c80f082u), -0.052303962409496307373f);
  p = __fmaf_rn(x2, p, 0.1331529766321182251f);
  p = __fmaf_rn(x2, p, -0.33332768082618713379f);
  p = __fmaf_rn(x2, p, 0.0f);
  return __fmaf_rn(p, x, x);
}

__device__ __forceinline__ bool tanh_is_big(float x) { return fabsf(x) >= 0.60000002384185791016f; }

__device__ __forceinline__ float tanh_exact(float x) {
  return tanh_is_big(x) ? tanh_big(x) : tanh_small(x);
}

// tanh_exact of VEC values; the two MUFU instructions of tanh_big are only issued when some
// element needs them (the up projection u / lb is almost always below 0.6).
template <int VEC>
__device__ __forceinline__ void tanh_batch(const float (&x)[VEC], float (&r)[VEC]) {
  bool any_big = false;
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
    r[j] = tanh_small(x[j]);
    any_big |= tanh_is_big(x[j]);
  }
  if (any_big) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) r[j] = tanh_is_big(x[j]) ? tanh_big(x[j]) : r[j];
  }
}

// __fdiv_rn(1, y) for 1 <= y < 2^100 (NaN and larger y are rejected by the caller).
__device__ __forceinline__ float recip_fast(float y) {
  const float r1 = rcp_approx(y);
  const float e = __fmaf_rn(-y, r1, 1.0f);
  const float r = __fmaf_rn(r1, e, r1);
  const float res = __fmaf_rn(-y, r, 1.0f);
  return __fmaf_rn(r, res, r);
}

constexpr float kRecipMax = 1267650600228229401496703205376.0f;  // 2^100

// Refined reciprocal of a loop-invariant divisor d, exactly as the compiler builds it for
// __fdiv_rn(x, d).
struct Rcp {
  float d, r;
};

__device__ __forceinline__ Rcp make_rcp(float d) {
  const float r1 = rcp_approx(d);
  const float e = __fmaf_rn(r1, -d, 1.0f);
  return Rcp{d, __fmaf_rn(r1, e, r1)};
}

// __fdiv_rn(x, d) when 2^-40 <= |x| <= 2^40 and 2^-20 <= d <= 2^20.
__device__ __forceinline__ float div_fast(float x, const Rcp& q) {
  const float q0 = __fmul_rn(x, q.r);
  const float res = __fmaf_rn(q0, -q.d, x);
  return __fmaf_rn(q.r, res, q0);
}
// ---------------------------------------------------------------------------------------
// END-PRIMS
// ---------------------------------------------------------------------------------------

struct Terms {
  float tg, s, p, U, tu;
};

// Per-launch constants. *_lo/_hi bound |x| for the fast division; lo = +inf disables it
// (divisor outside [2^-20, 2^20]).
struct Params {
  float beta, beta_inv, lb;
  float bd_lo, bd_hi, ld_lo, ld_hi;
};

// The library formulation: the definition of the arithmetic.
__device__ __forceinline__ Terms situ_terms_ref(float g, float u, float beta, float lb,
                                                bool has_lb) {
  Terms t;
  t.tg = tanhf(__fdiv_rn(g, beta));
  const float a = __fmul_rn(beta, t.tg);
  t.s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
  t.p = __fmul_rn(a, t.s);
  if (has_lb) {
    t.tu = tanhf(__fdiv_rn(u, lb));
    t.U = __fmul_rn(lb, t.tu);
  } else {
    t.tu = 0.0f;
    t.U = u;
  }
  return t;
}

__device__ __forceinline__ bool in_range(float x, float lo, float hi) {
  return (fabsf(x) >= lo) & (fabsf(x) <= hi);
}

// Terms of VEC elements in branch-free stages (fast formulation). Any element outside the
// fast ranges redoes the whole group with the library formulation (rare: denormals, huge
// values, zeros of the up projection).
template <int VEC, bool P2, bool HAS_LB>
__device__ __forceinline__ void situ_terms_batch(const float (&g)[VEC], const float (&u)[VEC],
                                                 const Params& P, Terms (&t)[VEC]) {
  Rcp bd{0.0f, 0.0f}, ld{0.0f, 0.0f};
  if constexpr (!P2) bd = make_rcp(P.beta);
  if constexpr (HAS_LB) ld = make_rcp(P.lb);
  bool ok = true;
  float xg[VEC], tg[VEC];
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
    if constexpr (P2) {
      xg[j] = __fmul_rn(g[j], P.beta_inv);
    } else {
      xg[j] = div_fast(g[j], bd);
      ok &= in_range(g[j], P.bd_lo, P.bd_hi);
    }
  }
  tanh_batch<VEC>(xg, tg);
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
    t[j].tg = tg[j];
    const float a = __fmul_rn(P.beta, tg[j]);
    const float y = __fadd_rn(1.0f, expf(-g[j]));
    ok &= y < kRecipMax;
    t[j].s = recip_fast(y);
    t[j].p = __fmul_rn(a, t[j].s);
  }
  if constexpr (HAS_LB) {
    float xu[VEC], tu[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      xu[j] = div_fast(u[j], ld);
      ok &= in_range(u[j], P.ld_lo, P.ld_hi);
    }
    tanh_batch<VEC>(xu, tu);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      t[j].tu = tu[j];
      t[j].U = __fmul_rn(P.lb, tu[j]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      t[j].tu = 0.0f;
      t[j].U = u[j];
    }
  }
  if (__builtin_expect(!ok, 0)) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) t[j] = situ_terms_ref(g[j], u[j], P.beta, P.lb, HAS_LB);
  }
}

// grid: (rows, ceil(groups / (kFwdThreads * kFwdPer))); block: kFwdThreads. The forward has no
// reduction, so the grouping is free: one group of VEC consecutive columns per thread, or
// (scalar path, VEC == 1) kFwdPer columns strided by kFwdThreads for coalescing.
template <int VEC>
__host__ __device__ constexpr int fwd_per() { return VEC == 1 ? 4 : 1; }

template <typename T, int VEC, bool ALIGNED, bool P2, bool HAS_LB, bool HAS_W>
__global__ void __launch_bounds__(kFwdThreads)
    situ_fwd_kernel(const T* __restrict__ x, const float* __restrict__ w, T* __restrict__ out,
                    int64_t I, Params P, const int32_t* live) {
  constexpr int PER = fwd_per<VEC>();
  constexpr int B = VEC * PER;
  const int64_t r = blockIdx.x;
  if (live != nullptr && r >= *live) return;
  const T* xr = x + r * 2 * I;
  T* orow = out + r * I;
  float g[B], u[B], o[B];
  float wr = 1.0f;
  if constexpr (VEC == 1) {
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * (kFwdThreads * PER) + threadIdx.x;
    bool valid[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int64_t c = c0 + k * kFwdThreads;
      valid[k] = c < I;
      g[k] = valid[k] ? to_f32<T>(xr[c]) : 1.0f;  // inactive lanes: any in-range value
      u[k] = valid[k] ? to_f32<T>(xr[I + c]) : 1.0f;
    }
    if constexpr (HAS_W) wr = w[r];
    Terms t[B];
    situ_terms_batch<B, P2, HAS_LB>(g, u, P, t);
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      float v = __fmul_rn(t[k].p, t[k].U);
      if constexpr (HAS_W) v = __fmul_rn(v, wr);
      if (valid[k]) orow[c0 + k * kFwdThreads] = from_f32<T>(v);
    }
  } else {
    const int64_t c = (static_cast<int64_t>(blockIdx.y) * kFwdThreads + threadIdx.x) * VEC;
    if (c >= I) return;
    load_vec<T, VEC, ALIGNED>(xr + c, g);
    load_vec<T, VEC, ALIGNED>(xr + I + c, u);
    if constexpr (HAS_W) wr = w[r];
    Terms t[B];
    situ_terms_batch<B, P2, HAS_LB>(g, u, P, t);
#pragma unroll
    for (int j = 0; j < B; ++j) {
      o[j] = __fmul_rn(t[j].p, t[j].U);
      if constexpr (HAS_W) o[j] = __fmul_rn(o[j], wr);
    }
    store_vec<T, VEC, ALIGNED>(orow + c, o);
  }
}

// grid: rows; block: FOLD ? kBwdThreads : kThreads. Writes dx [rows, 2I] and (with w) dw [rows].
// FOLD: physical thread i holds virtual threads i (accumulator 0) and i + 128 (accumulator 1) of
// the dw order (fewer, busier threads; better for many rows). Without FOLD one thread is one
// virtual thread (more parallelism per row; better for few rows). Same bits either way.
template <typename T, int VEC, bool ALIGNED, bool P2, bool HAS_LB, bool HAS_W, bool FOLD>
__global__ void __launch_bounds__(FOLD ? kBwdThreads : kThreads, FOLD ? 6 : 3)
    situ_bwd_kernel(const T* __restrict__ x, const float* __restrict__ w,
                    const T* __restrict__ dout, T* __restrict__ dx, float* __restrict__ dw,
                    int64_t I, Params P) {
  constexpr int kH = FOLD ? 2 : 1;
  __shared__ float red[FOLD ? kBwdThreads : kThreads];
  const int64_t r = blockIdx.x;
  const T* xr = x + r * 2 * I;
  const T* dor = dout + r * I;
  T* dxr = dx + r * 2 * I;
  float wr = 1.0f;
  if constexpr (HAS_W) wr = w[r];
  const int64_t groups = I / VEC;
  float acc[2] = {0.0f, 0.0f};
  for (int64_t v0 = threadIdx.x; v0 < groups; v0 += kThreads) {
#pragma unroll
    for (int h = 0; h < kH; ++h) {
      const int64_t v = v0 + h * kBwdThreads;
      if (v < groups) {
        const int64_t c = v * VEC;
        float g[VEC], u[VEC], d[VEC], dg[VEC], du[VEC];
        load_vec<T, VEC, ALIGNED>(xr + c, g);
        load_vec<T, VEC, ALIGNED>(xr + I + c, u);
        load_vec<T, VEC, ALIGNED>(dor + c, d);
        Terms t[VEC];
        situ_terms_batch<VEC, P2, HAS_LB>(g, u, P, t);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          const float omt = __fsub_rn(1.0f, __fmul_rn(t[j].tg, t[j].tg));
          const float dpdg =
              __fadd_rn(__fmul_rn(omt, t[j].s), __fmul_rn(t[j].p, __fsub_rn(1.0f, t[j].s)));
          const float dwt = HAS_W ? __fmul_rn(d[j], wr) : d[j];
          dg[j] = __fmul_rn(__fmul_rn(dwt, t[j].U), dpdg);
          du[j] = __fmul_rn(dwt, t[j].p);
          if constexpr (HAS_LB)
            du[j] = __fmul_rn(du[j], __fsub_rn(1.0f, __fmul_rn(t[j].tu, t[j].tu)));
          if constexpr (HAS_W)
            acc[h] = __fadd_rn(acc[h], __fmul_rn(__fmul_rn(d[j], t[j].p), t[j].U));
        }
        store_vec<T, VEC, ALIGNED>(dxr + c, dg);
        store_vec<T, VEC, ALIGNED>(dxr + I + c, du);
      }
    }
  }
  if constexpr (HAS_W) {
    if constexpr (FOLD) {
      // Tree level s = 128: virtual thread t + virtual thread t + 128, in registers.
      red[threadIdx.x] = __fadd_rn(acc[0], acc[1]);
    } else {
      red[threadIdx.x] = acc[0];
    }
    __syncthreads();
    if constexpr (!FOLD) {
      if (threadIdx.x < 128) red[threadIdx.x] = __fadd_rn(red[threadIdx.x], red[threadIdx.x + 128]);
      __syncthreads();
    }
    if (threadIdx.x < 64) red[threadIdx.x] = __fadd_rn(red[threadIdx.x], red[threadIdx.x + 64]);
    __syncthreads();
    if (threadIdx.x < 32) {
      float s = __fadd_rn(red[threadIdx.x], red[threadIdx.x + 32]);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
      if (threadIdx.x == 0) dw[r] = s;
    }
  }
}

}  // namespace rl_situ

namespace {

void check_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), "situ_glu: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), "situ_glu: ", name, " must be contiguous");
}

struct Cfg {
  rl_situ::Params p;
  bool has_lb;
  bool beta_p2;
};

// 2^e for -99 <= e <= 99 only: its reciprocal is then an exact normal float.
bool pow2_inv(float v, float& inv) {
  int e = 0;
  const float m = std::frexp(v, &e);  // v = m * 2^e, m in [0.5, 1)
  if (m != 0.5f || e - 1 < -99 || e - 1 > 99) return false;
  inv = std::ldexp(1.0f, 1 - e);
  return true;
}

// |x| range of the fast division by d: valid for 2^-20 <= d <= 2^20, else never.
void div_range(float d, float& lo, float& hi) {
  if (d >= std::ldexp(1.0f, -20) && d <= std::ldexp(1.0f, 20)) {
    lo = std::ldexp(1.0f, -40);
    hi = std::ldexp(1.0f, 40);
  } else {
    lo = INFINITY;
    hi = 0.0f;
  }
}

Cfg make_cfg(double beta, double linear_beta) {
  TORCH_CHECK(std::isfinite(beta) && beta > 0.0, "situ_glu: beta must be finite and positive");
  Cfg c;
  c.p.beta = static_cast<float>(beta);
  c.has_lb = !std::isnan(linear_beta) && linear_beta > 0.0;
  TORCH_CHECK(!c.has_lb || std::isfinite(linear_beta), "situ_glu: linear_beta must be finite");
  c.p.lb = c.has_lb ? static_cast<float>(linear_beta) : 1.0f;
  c.beta_p2 = pow2_inv(c.p.beta, c.p.beta_inv);
  if (!c.beta_p2) c.p.beta_inv = 1.0f;
  div_range(c.p.beta, c.p.bd_lo, c.p.bd_hi);
  div_range(c.p.lb, c.p.ld_lo, c.p.ld_hi);
  return c;
}

const float* check_w(const std::optional<torch::Tensor>& w, int64_t rows) {
  if (!w.has_value()) return nullptr;
  check_cuda(*w, "routing weights");
  TORCH_CHECK(w->scalar_type() == torch::kFloat32, "situ_glu: routing weights must be FP32");
  TORCH_CHECK(w->numel() == rows, "situ_glu: routing weights must have one entry per row");
  return w->data_ptr<float>();
}

int64_t check_x(const torch::Tensor& x, int64_t& rows) {
  check_cuda(x, "x");
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) % 2 == 0 && x.size(-1) > 0,
              "situ_glu: x last dim must be positive and even");
  const auto st = x.scalar_type();
  TORCH_CHECK(st == torch::kBFloat16 || st == torch::kFloat16 || st == torch::kFloat32,
              "situ_glu: x must be bf16/fp16/fp32");
  rows = x.numel() / x.size(-1);
  TORCH_CHECK(rows <= INT32_MAX, "situ_glu: too many rows");
  return x.size(-1) / 2;
}

bool aligned16(std::initializer_list<const torch::Tensor*> ts) {
  for (const torch::Tensor* t : ts)
    if (reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 16 != 0) return false;
  return true;
}

// Calls f(T, VEC, ALIGNED, P2, HAS_LB) with the scalar type of x. VEC (the reduction
// grouping) depends on I only; alignment only switches the memory instructions.
template <typename F>
void dispatch(const torch::Tensor& x, int64_t I, bool aligned, const Cfg& cfg, F&& f) {
  auto with_cfg = [&](auto t, auto vec, auto al) {
    auto with_lb = [&](auto p2) {
      if (cfg.has_lb)
        f(t, vec, al, p2, std::true_type{});
      else
        f(t, vec, al, p2, std::false_type{});
    };
    if (cfg.beta_p2)
      with_lb(std::true_type{});
    else
      with_lb(std::false_type{});
  };
  auto by_type = [&](auto tag) {
    using T = decltype(tag);
    if (I % 8 != 0) {
      with_cfg(T{}, std::integral_constant<int, 1>{}, std::false_type{});
    } else if (aligned) {
      with_cfg(T{}, std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      with_cfg(T{}, std::integral_constant<int, 8>{}, std::false_type{});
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

}  // namespace

// Forward. ``out`` is preallocated [..., I] in x's dtype. linear_beta NaN or <= 0 means none.
// ``live`` (one int32 on x's device): only the rows before it are computed, for a CUDA graph whose
// row count is data; the others are left unwritten.
void situ_glu_fwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, double beta,
                       double linear_beta, torch::Tensor out, std::optional<torch::Tensor> live) {
  const at::cuda::CUDAGuard guard(x.device());
  int64_t rows = 0;
  const int64_t I = check_x(x, rows);
  const Cfg cfg = make_cfg(beta, linear_beta);
  const float* wp = check_w(w, rows);
  check_cuda(out, "out");
  TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.numel() == rows * I,
              "situ_glu: out must be [..., I] in x's dtype");
  TORCH_CHECK(!live.has_value() || (live->device() == x.device() && live->numel() == 1 &&
                                    live->scalar_type() == torch::kInt32),
              "situ_glu: live must be one int32 on x's device");
  const int32_t* lp = live.has_value() ? live->data_ptr<int32_t>() : nullptr;
  if (rows == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(x, I, aligned16({&x, &out}), cfg,
           [&](auto tag, auto vec, auto aligned, auto p2, auto has_lb) {
             using T = decltype(tag);
             constexpr int VEC = decltype(vec)::value;
             const int64_t groups = I / VEC;
             constexpr int per = rl_situ::fwd_per<VEC>() * rl_situ::kFwdThreads;
             const int64_t gy = (groups + per - 1) / per;
             TORCH_CHECK(gy <= 65535, "situ_glu: intermediate size too large");
             const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(gy));
             const T* xp = static_cast<const T*>(x.data_ptr());
             T* op = static_cast<T*>(out.data_ptr());
             auto launch = [&](auto has_w) {
               rl_situ::situ_fwd_kernel<T, VEC, decltype(aligned)::value, decltype(p2)::value,
                                        decltype(has_lb)::value, decltype(has_w)::value>
                   <<<grid, rl_situ::kFwdThreads, 0, stream>>>(xp, wp, op, I, cfg.p, lp);
             };
             if (wp != nullptr)
               launch(std::true_type{});
             else
               launch(std::false_type{});
           });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Backward. ``dx`` is preallocated like x (same dtype); ``dw`` is FP32 [rows] and required
// exactly when ``w`` is given.
void situ_glu_bwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, torch::Tensor dout,
                       double beta, double linear_beta, torch::Tensor dx,
                       std::optional<torch::Tensor> dw) {
  const at::cuda::CUDAGuard guard(x.device());
  int64_t rows = 0;
  const int64_t I = check_x(x, rows);
  const Cfg cfg = make_cfg(beta, linear_beta);
  const float* wp = check_w(w, rows);
  check_cuda(dout, "dout");
  check_cuda(dx, "dx");
  TORCH_CHECK(dout.scalar_type() == x.scalar_type() && dout.numel() == rows * I,
              "situ_glu: dout must be [..., I] in x's dtype");
  TORCH_CHECK(dx.scalar_type() == x.scalar_type() && dx.numel() == x.numel(),
              "situ_glu: dx must match x");
  TORCH_CHECK(w.has_value() == dw.has_value(), "situ_glu: dw is required exactly when w is given");
  float* dwp = nullptr;
  if (dw.has_value()) {
    check_cuda(*dw, "dw");
    TORCH_CHECK(dw->scalar_type() == torch::kFloat32 && dw->numel() == rows,
                "situ_glu: dw must be FP32 [rows]");
    dwp = dw->data_ptr<float>();
  }
  if (rows == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(x, I, aligned16({&x, &dout, &dx}), cfg,
           [&](auto tag, auto vec, auto aligned, auto p2, auto has_lb) {
             using T = decltype(tag);
             const T* xp = static_cast<const T*>(x.data_ptr());
             const T* dop = static_cast<const T*>(dout.data_ptr());
             T* dxp = static_cast<T*>(dx.data_ptr());
             // Many rows fill the GPU with one folded 128-thread block per row; few rows need
             // the extra parallelism of 256 threads per row. Identical bits either way.
             const bool fold = rows >= rl_situ::kFoldMinRows;
             auto launch = [&](auto has_w, auto fold_c) {
               constexpr int NT =
                   decltype(fold_c)::value ? rl_situ::kBwdThreads : rl_situ::kThreads;
               rl_situ::situ_bwd_kernel<T, decltype(vec)::value, decltype(aligned)::value,
                                        decltype(p2)::value, decltype(has_lb)::value,
                                        decltype(has_w)::value, decltype(fold_c)::value>
                   <<<static_cast<unsigned>(rows), NT, 0, stream>>>(xp, wp, dop, dxp, dwp, I,
                                                                    cfg.p);
             };
             auto with_fold = [&](auto has_w) {
               if (fold)
                 launch(has_w, std::true_type{});
               else
                 launch(has_w, std::false_type{});
             };
             if (wp != nullptr)
               with_fold(std::true_type{});
             else
               with_fold(std::false_type{});
           });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef RL_KERNEL_SITU_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("situ_glu_fwd", &situ_glu_fwd_cuda, "Strict SiTU-GLU forward (situ-glu-cuda-v1)");
  m.def("situ_glu_bwd", &situ_glu_bwd_cuda, "Strict SiTU-GLU backward (situ-glu-cuda-v1)");
}
#endif
