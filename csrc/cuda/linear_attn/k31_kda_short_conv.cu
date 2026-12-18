// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict Kimi-K3.1 KDA q/k/v short convolution, numeric profile
// ``k31-kda-short-conv-v1`` (RFC #924 item 27, under the KDA items 11-13).
//
// Depthwise causal conv1d (kernel size K <= 8, no bias) + SiLU over a packed
// [T, C] BF16 batch. Frozen arithmetic (FP32, every rounding explicit, no fma
// contraction, no fast math):
//     window[j] = raw inputs x[t-(K-1)+j], j = 0..K-1 (earlier positions come
//                 from the sequence's conv state, zero if absent)
//     acc = 0;  acc = acc + w[j] * window[j]   for j = 0..K-1   (mul_rn, add_rn)
//     y   = bf16_rn( acc / (1 + exp2f(acc * -log2e)) )   (product rounded to FP32 first)
// Prefill, decode and the backward recompute use the same device functions, so
// chunked prefill + decode == one-shot prefill bit for bit, and a sequence's
// bytes never depend on the other sequences in the pack.
//
// Backward (no atomics): with e = exp2f(acc * -log2e), s = 1 / (1 + e),
//     dacc[t] = dy[t] * (s * (1 + acc * (1 - s)))                 (FP32)
//     dx[t]   = sum_k w[k] * dacc[t + K-1-k]     (k ascending; 0 past the end of the sequence)
//     dW[c,k] = sum_t dacc[t] * window_t[k]
// dW is reduced per tile of kBwdTile tokens (tiles start at the beginning of
// every sequence, tokens ascending, mul_rn + add_rn), then over all tiles in
// order by an in-place adjacent-pair tree (n -> ceil(n / 2), an odd last
// element is carried), and rounded once to the weight dtype.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_kda_short_conv.cu requires precise FP32 math (exp2f, division); do not build with --use_fast_math"
#endif

namespace rl_k31sc {

constexpr int kThreads = 128;
constexpr int kFwdTile = 64;
constexpr int kFwdUnroll = 4;  // rows whose loads are issued before they are consumed
constexpr int kBwdTile = 256;
constexpr int kVec = 8;     // channels per thread in the forward / decode (one 16-byte vector)
constexpr int kBwdVec = 4;  // channels per thread in the backward (8-byte vector, fewer registers)
constexpr int kMaxK = 8;

typedef __nv_bfloat16 bf16;

// CH BF16 channels per vector: 16 bytes for 8, 8 bytes for 4.
template <int CH>
struct Vec;
template <>
struct Vec<8> {
  typedef uint4 T;
};
template <>
struct Vec<4> {
  typedef uint2 T;
};

__device__ __forceinline__ float lo_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_f(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ void unpackv(const uint4& v, float* f) {
  f[0] = lo_f(v.x); f[1] = hi_f(v.x); f[2] = lo_f(v.y); f[3] = hi_f(v.y);
  f[4] = lo_f(v.z); f[5] = hi_f(v.z); f[6] = lo_f(v.w); f[7] = hi_f(v.w);
}
__device__ __forceinline__ void unpackv(const uint2& v, float* f) {
  f[0] = lo_f(v.x); f[1] = hi_f(v.x); f[2] = lo_f(v.y); f[3] = hi_f(v.y);
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  uint32_t r;
  memcpy(&r, &b, sizeof(r));
  return r;
}

template <int CH>
__device__ __forceinline__ typename Vec<CH>::T packv(const float* f);
template <>
__device__ __forceinline__ uint4 packv<8>(const float* f) {
  return make_uint4(pack2(f[0], f[1]), pack2(f[2], f[3]), pack2(f[4], f[5]), pack2(f[6], f[7]));
}
template <>
__device__ __forceinline__ uint2 packv<4>(const float* f) {
  return make_uint2(pack2(f[0], f[1]), pack2(f[2], f[3]));
}

__device__ __forceinline__ float wload(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float wload(const float* p) { return *p; }

template <int K, int CH, typename WT>
__device__ __forceinline__ void load_w(const WT* w, int c0, float (&wf)[CH][K]) {
#pragma unroll
  for (int ch = 0; ch < CH; ++ch)
#pragma unroll
    for (int k = 0; k < K; ++k) wf[ch][k] = wload(w + static_cast<int64_t>(c0 + ch) * K + k);
}

// acc = sum_k w[k] * win[k], k ascending. A BF16 weight times a BF16 input is exact in FP32, so
// fmaf equals "round the product, then round the sum"; for FP32 weights both are rounded.
template <int K, typename WT>
__device__ __forceinline__ float conv_acc(const float* win, const float* w) {
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    if constexpr (sizeof(WT) == 2) acc = fmaf(w[k], win[k], acc);
    else acc = __fadd_rn(acc, __fmul_rn(w[k], win[k]));
  }
  return acc;
}

constexpr float kNegLog2e = -1.44269504088896340736f;

// exp(-a) as exp2f(a * -log2(e)): one rounded product, then the CUDA exp2f (cheaper than expf).
__device__ __forceinline__ float exp_neg(float a) { return exp2f(__fmul_rn(a, kNegLog2e)); }

__device__ __forceinline__ float silu_f(float a) {
  const float e = exp_neg(a);
  return __fdiv_rn(a, __fadd_rn(1.f, e));
}

// d silu / d a, written with explicit roundings (mirrored by the torch golden).
__device__ __forceinline__ float silu_grad_f(float a) {
  const float e = exp_neg(a);
  const float s = __fdiv_rn(1.f, __fadd_rn(1.f, e));
  const float om = __fsub_rn(1.f, s);
  return __fmul_rn(s, __fadd_rn(1.f, __fmul_rn(a, om)));
}

// Index s of the sequence containing token t: cu[s] <= t < cu[s + 1] (empty sequences skipped).
__device__ __forceinline__ int find_seq(const int32_t* cu, int n, int64_t t) {
  int lo = 0, hi = n;  // first index with cu[i] > t, searched over cu[0..n)
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (static_cast<int64_t>(cu[mid]) > t) hi = mid;
    else lo = mid + 1;
  }
  return lo - 1;
}

// The (K-1) vectors holding the conv state of CH channels: [CH ch][K-1] bf16.
template <int K, int CH>
__device__ __forceinline__ void load_state_group(const bf16* st, int64_t s, int c0, int C,
                                                 float (&h)[CH][K - 1]) {
  typedef typename Vec<CH>::T V;
  const V* p = reinterpret_cast<const V*>(st + (s * C + c0) * (K - 1));
  float flat[CH * (K - 1)];
#pragma unroll
  for (int q = 0; q < K - 1; ++q) unpackv(p[q], flat + q * CH);
#pragma unroll
  for (int ch = 0; ch < CH; ++ch)
#pragma unroll
    for (int j = 0; j < K - 1; ++j) h[ch][j] = flat[ch * (K - 1) + j];
}

template <int K, int CH>
__device__ __forceinline__ void store_state_group(bf16* st, int64_t s, int c0, int C,
                                                  const float (&h)[CH][K - 1]) {
  typedef typename Vec<CH>::T V;
  V* p = reinterpret_cast<V*>(st + (s * C + c0) * (K - 1));
  float flat[CH * (K - 1)];
#pragma unroll
  for (int ch = 0; ch < CH; ++ch)
#pragma unroll
    for (int j = 0; j < K - 1; ++j) flat[ch * (K - 1) + j] = h[ch][j];
#pragma unroll
  for (int q = 0; q < K - 1; ++q) p[q] = packv<CH>(flat + q * CH);
}

// Raw input of CH channels at packed position p of sequence s (start ss, end se): the token row,
// the sequence's conv state for p < ss (index p - ss + K - 1, zero without state), zero for p >= se.
template <int K, int CH>
__device__ __forceinline__ void fetch_row(const typename Vec<CH>::T* x, const bf16* st, int s,
                                          int64_t ss, int64_t se, int64_t p, int g, int C,
                                          float* out) {
  if (p >= ss && p < se) {
    unpackv(x[p * (C / CH) + g], out);
  } else if (p < ss && st != nullptr) {
    const int idx = static_cast<int>(p - ss) + K - 1;
#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
      out[ch] = __bfloat162float(st[(static_cast<int64_t>(s) * C + g * CH + ch) * (K - 1) + idx]);
  } else {
#pragma unroll
    for (int ch = 0; ch < CH; ++ch) out[ch] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Prefill forward

template <int K, typename WT>
__global__ void __launch_bounds__(kThreads)
    fwd_kernel(const uint4* __restrict__ x, const WT* __restrict__ w, const bf16* __restrict__ st,
               const int32_t* __restrict__ cu, int N, int64_t T, int C, uint4* __restrict__ y) {
  const int g = blockIdx.x * kThreads + threadIdx.x;
  const int c0 = g * kVec;
  if (c0 >= C) return;
  const int64_t rowv = C / kVec;
  float wf[kVec][K];
  load_w<K, kVec, WT>(w, c0, wf);

  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kFwdTile;
  const int64_t t1 = min(t0 + kFwdTile, T);
  int s = find_seq(cu, N + 1, t0);
  int64_t ss = cu[s], se = cu[s + 1];
  float h[kVec][K - 1];
  {
    float row[kVec];
#pragma unroll
    for (int j = 0; j < K - 1; ++j) {
      fetch_row<K, kVec>(x, st, s, ss, se, t0 - (K - 1) + j, g, C, row);
#pragma unroll
      for (int ch = 0; ch < kVec; ++ch) h[ch][j] = row[ch];
    }
  }
  for (int64_t tb = t0; tb < t1; tb += kFwdUnroll) {
    uint4 r[kFwdUnroll];
#pragma unroll
    for (int u = 0; u < kFwdUnroll; ++u)
      r[u] = (tb + u < t1) ? x[(tb + u) * rowv + g] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < kFwdUnroll; ++u) {
      const int64_t t = tb + u;
      if (t >= t1) break;
      if (t >= se) {
        while (t >= se) {
          ++s;
          ss = se;
          se = cu[s + 1];
        }
        ss = cu[s];
        float row[kVec];
#pragma unroll
        for (int j = 0; j < K - 1; ++j) {
          fetch_row<K, kVec>(x, st, s, ss, se, ss - (K - 1) + j, g, C, row);
#pragma unroll
          for (int ch = 0; ch < kVec; ++ch) h[ch][j] = row[ch];
        }
      }
      float xc[kVec], yv[kVec];
      unpackv(r[u], xc);
#pragma unroll
      for (int ch = 0; ch < kVec; ++ch) {
        float win[K];
#pragma unroll
        for (int j = 0; j < K - 1; ++j) win[j] = h[ch][j];
        win[K - 1] = xc[ch];
        yv[ch] = silu_f(conv_acc<K, WT>(win, wf[ch]));
#pragma unroll
        for (int j = 0; j < K - 2; ++j) h[ch][j] = h[ch][j + 1];
        h[ch][K - 2] = xc[ch];
      }
      y[t * rowv + g] = packv<kVec>(yv);
    }
  }
}

// Final state: the last K-1 raw inputs of every sequence (previous state fills a short sequence).
template <int K>
__global__ void __launch_bounds__(kThreads)
    final_state_kernel(const uint4* __restrict__ x, const bf16* __restrict__ st,
                       const int32_t* __restrict__ cu, int C, bf16* __restrict__ out) {
  const int g = blockIdx.y * kThreads + threadIdx.x;
  const int c0 = g * kVec;
  if (c0 >= C) return;
  const int s = blockIdx.x;
  const int64_t ss = cu[s], se = cu[s + 1];
  float h[kVec][K - 1];
  float row[kVec];
#pragma unroll
  for (int j = 0; j < K - 1; ++j) {
    fetch_row<K, kVec>(x, st, s, ss, se, se - (K - 1) + j, g, C, row);
#pragma unroll
    for (int ch = 0; ch < kVec; ++ch) h[ch][j] = row[ch];
  }
  store_state_group<K, kVec>(out, s, c0, C, h);
}

// ---------------------------------------------------------------------------------------------
// Decode: one token per sequence, state pool updated in place.

template <int K, typename WT>
__global__ void __launch_bounds__(kThreads)
    decode_kernel(const uint4* __restrict__ x, const WT* __restrict__ w, bf16* __restrict__ pool,
                  const int64_t* __restrict__ slots, int C, uint4* __restrict__ y) {
  const int g = blockIdx.y * kThreads + threadIdx.x;
  const int c0 = g * kVec;
  if (c0 >= C) return;
  const int n = blockIdx.x;
  const int64_t slot = slots[n];
  float wf[kVec][K];
  load_w<K, kVec, WT>(w, c0, wf);
  float h[kVec][K - 1];
  load_state_group<K, kVec>(pool, slot, c0, C, h);
  float xc[kVec], yv[kVec];
  unpackv(x[static_cast<int64_t>(n) * (C / kVec) + g], xc);
#pragma unroll
  for (int ch = 0; ch < kVec; ++ch) {
    float win[K];
#pragma unroll
    for (int j = 0; j < K - 1; ++j) win[j] = h[ch][j];
    win[K - 1] = xc[ch];
    yv[ch] = silu_f(conv_acc<K, WT>(win, wf[ch]));
#pragma unroll
    for (int j = 0; j < K - 2; ++j) h[ch][j] = h[ch][j + 1];
    h[ch][K - 2] = xc[ch];
  }
  y[static_cast<int64_t>(n) * (C / kVec) + g] = packv<kVec>(yv);
  store_state_group<K, kVec>(pool, slot, c0, C, h);
}

// ---------------------------------------------------------------------------------------------
// Backward

// tile_start[i] = number of tiles of sequences 0..i-1 (single thread: N is small, order is fixed).
__global__ void tile_table_kernel(const int32_t* __restrict__ cu, int N, int32_t* tile_start) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t acc = 0;
  tile_start[0] = 0;
  for (int i = 0; i < N; ++i) {
    const int32_t len = cu[i + 1] - cu[i];
    acc += (len + kBwdTile - 1) / kBwdTile;
    tile_start[i + 1] = acc;
  }
}

template <int K, typename WT>
__global__ void __launch_bounds__(kThreads)
    bwd_kernel(const uint2* __restrict__ x, const WT* __restrict__ w, const bf16* __restrict__ st,
               const int32_t* __restrict__ cu, const int32_t* __restrict__ tile_start, int N, int C,
               const uint2* __restrict__ dy, uint2* __restrict__ dx, float* __restrict__ dwp,
               int need_dx, int need_dw) {
  constexpr int CH = kBwdVec;
  const int g = blockIdx.y * kThreads + threadIdx.x;
  const int c0 = g * CH;
  if (c0 >= C) return;
  const int tile = blockIdx.x;
  if (tile >= tile_start[N]) return;
  const int s = find_seq(tile_start, N + 1, tile);
  const int64_t ss = cu[s], se = cu[s + 1];
  const int64_t t0 = ss + static_cast<int64_t>(tile - tile_start[s]) * kBwdTile;
  const int64_t t1 = min(t0 + kBwdTile, se);
  const int64_t rowv = C / CH;
  float wf[CH][K];
  load_w<K, CH, WT>(w, c0, wf);

  // xb[ch][i] = x[t - (K-1) + i], i = 0 .. 2K-2;  dd[ch][j] = dacc[t + j], j = 0 .. K-1.
  float xb[CH][2 * K - 1];
  float dd[CH][K];
  {
    float row[CH];
#pragma unroll
    for (int i = 0; i < 2 * K - 1; ++i) {
      fetch_row<K, CH>(x, st, s, ss, se, t0 - (K - 1) + i, g, C, row);
#pragma unroll
      for (int ch = 0; ch < CH; ++ch) xb[ch][i] = row[ch];
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
      float dyv[CH];
      const int64_t p = t0 + j;
      if (p < se) unpackv(dy[p * rowv + g], dyv);
      else {
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) dyv[ch] = 0.f;
      }
#pragma unroll
      for (int ch = 0; ch < CH; ++ch) {
        const float a = conv_acc<K, WT>(&xb[ch][j], wf[ch]);
        dd[ch][j] = (p < se) ? __fmul_rn(dyv[ch], silu_grad_f(a)) : 0.f;
      }
    }
  }
  float dwa[CH][K];
#pragma unroll
  for (int ch = 0; ch < CH; ++ch)
#pragma unroll
    for (int k = 0; k < K; ++k) dwa[ch][k] = 0.f;

  for (int64_t t = t0; t < t1; ++t) {
    // Issue the loads of the next step first.
    uint2 xn = make_uint2(0, 0), dn = make_uint2(0, 0);
    const int64_t pn = t + K;
    if (t + 1 < t1 && pn < se) {
      xn = x[pn * rowv + g];
      dn = dy[pn * rowv + g];
    }
    float dxv[CH];
#pragma unroll
    for (int ch = 0; ch < CH; ++ch) {
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) acc = __fadd_rn(acc, __fmul_rn(wf[ch][k], dd[ch][K - 1 - k]));
      dxv[ch] = acc;
      if (need_dw) {
#pragma unroll
        for (int k = 0; k < K; ++k)
          dwa[ch][k] = __fadd_rn(dwa[ch][k], __fmul_rn(dd[ch][0], xb[ch][k]));
      }
    }
    if (need_dx) dx[t * rowv + g] = packv<CH>(dxv);
    if (t + 1 < t1) {
      float xr[CH], dr[CH];
      unpackv(xn, xr);
      unpackv(dn, dr);
#pragma unroll
      for (int ch = 0; ch < CH; ++ch) {
#pragma unroll
        for (int i = 0; i < 2 * K - 2; ++i) xb[ch][i] = xb[ch][i + 1];
        xb[ch][2 * K - 2] = (pn < se) ? xr[ch] : 0.f;
#pragma unroll
        for (int j = 0; j < K - 1; ++j) dd[ch][j] = dd[ch][j + 1];
        const float a = conv_acc<K, WT>(&xb[ch][K - 1], wf[ch]);
        dd[ch][K - 1] = (pn < se) ? __fmul_rn(dr[ch], silu_grad_f(a)) : 0.f;
      }
    }
  }
  if (need_dw) {
    float* out = dwp + (static_cast<int64_t>(tile) * C + c0) * K;
#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
#pragma unroll
      for (int k = 0; k < K; ++k) out[ch * K + k] = dwa[ch][k];
  }
}

// In-place adjacent-pair tree over the tile axis of dwp [n_tiles, M]; one thread per column.
template <typename WT>
__global__ void dw_tree_kernel(float* __restrict__ p, const int32_t* __restrict__ tile_start, int N,
                               int64_t M, WT* __restrict__ out) {
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= M) return;
  int n = tile_start[N];
  if (n == 0) {
    if constexpr (sizeof(WT) == 2) out[col] = __float2bfloat16_rn(0.f);
    else out[col] = 0.f;
    return;
  }
  while (n > 1) {
    const int h = n >> 1;
    for (int i = 0; i < h; ++i) p[i * M + col] = __fadd_rn(p[(2 * i) * M + col], p[(2 * i + 1) * M + col]);
    if (n & 1) p[h * M + col] = p[(n - 1) * M + col];
    n = h + (n & 1);
  }
  const float r = p[col];
  if constexpr (sizeof(WT) == 2) out[col] = __float2bfloat16_rn(r);
  else out[col] = r;
}

// ---------------------------------------------------------------------------------------------
// Host side

void check_x(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), "k31_short_conv: ", name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), "k31_short_conv: ", name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "k31_short_conv: ", name,
              " must be 16-byte aligned");
}

struct Geometry {
  int64_t T;
  int C;
  int K;
  bool w_f32;
};

Geometry check_common(const torch::Tensor& x, const torch::Tensor& w) {
  check_x(x, "x");
  check_x(w, "weight");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "k31_short_conv: x must be BF16");
  TORCH_CHECK(x.dim() == 2, "k31_short_conv: x must be [T, C]");
  TORCH_CHECK(w.scalar_type() == torch::kBFloat16 || w.scalar_type() == torch::kFloat32,
              "k31_short_conv: weight must be BF16 or FP32");
  TORCH_CHECK(w.dim() == 2 && w.size(0) == x.size(1), "k31_short_conv: weight must be [C, K]");
  Geometry g{x.size(0), static_cast<int>(x.size(1)), static_cast<int>(w.size(1)),
             w.scalar_type() == torch::kFloat32};
  TORCH_CHECK(g.C % kVec == 0 && g.C > 0, "k31_short_conv: C must be a positive multiple of 8");
  TORCH_CHECK(g.K >= 2 && g.K <= kMaxK, "k31_short_conv: kernel size must be in [2, 8]");
  TORCH_CHECK(g.T < (int64_t(1) << 31) - 1, "k31_short_conv: T too large");
  return g;
}

void check_cu(const torch::Tensor& cu, const torch::Tensor& x) {
  check_x(cu, "cu_seqlens");
  TORCH_CHECK(cu.scalar_type() == torch::kInt32 && cu.dim() == 1 && cu.numel() >= 2,
              "k31_short_conv: cu_seqlens must be int32 [N + 1]");
  TORCH_CHECK(cu.device() == x.device(), "k31_short_conv: cu_seqlens must be on the input device");
}

void check_state(const torch::Tensor& s, int64_t rows, const Geometry& g, const char* name) {
  check_x(s, name);
  TORCH_CHECK(s.scalar_type() == torch::kBFloat16, "k31_short_conv: ", name, " must be BF16");
  TORCH_CHECK(s.dim() == 3 && s.size(1) == g.C && s.size(2) == g.K - 1 &&
                  (rows < 0 || s.size(0) == rows),
              "k31_short_conv: ", name, " must be [N, C, K-1]");
}

#define K31SC_KSWITCH(K, KK, ...)                                                      \
  switch (K) {                                                                         \
    case 2: { constexpr int KK = 2; __VA_ARGS__; break; }                              \
    case 3: { constexpr int KK = 3; __VA_ARGS__; break; }                              \
    case 4: { constexpr int KK = 4; __VA_ARGS__; break; }                              \
    case 5: { constexpr int KK = 5; __VA_ARGS__; break; }                              \
    case 6: { constexpr int KK = 6; __VA_ARGS__; break; }                              \
    case 7: { constexpr int KK = 7; __VA_ARGS__; break; }                              \
    case 8: { constexpr int KK = 8; __VA_ARGS__; break; }                              \
    default: TORCH_CHECK(false, "k31_short_conv: unsupported kernel size");            \
  }

inline const uint4* v4(const torch::Tensor& t) { return reinterpret_cast<const uint4*>(t.data_ptr()); }
inline const uint2* v2(const torch::Tensor& t) { return reinterpret_cast<const uint2*>(t.data_ptr()); }
inline uint2* v2m(torch::Tensor& t) { return reinterpret_cast<uint2*>(t.data_ptr()); }
inline uint4* v4m(torch::Tensor& t) { return reinterpret_cast<uint4*>(t.data_ptr()); }
inline const bf16* b16(const std::optional<torch::Tensor>& t) {
  return t.has_value() ? reinterpret_cast<const bf16*>(t->data_ptr()) : nullptr;
}

template <int K, typename WT>
void run_fwd(const Geometry& g, int N, const torch::Tensor& x, const torch::Tensor& w,
             const std::optional<torch::Tensor>& st, const torch::Tensor& cu, torch::Tensor& y,
             std::optional<torch::Tensor>& fin, cudaStream_t stream) {
  const int groups = g.C / kVec;
  const dim3 block(kThreads);
  if (g.T > 0) {
    const dim3 grid((groups + kThreads - 1) / kThreads,
                    static_cast<unsigned>((g.T + kFwdTile - 1) / kFwdTile));
    fwd_kernel<K, WT><<<grid, block, 0, stream>>>(v4(x), reinterpret_cast<const WT*>(w.data_ptr()),
                                                  b16(st), cu.data_ptr<int32_t>(), N, g.T, g.C,
                                                  v4m(y));
  }
  if (fin.has_value()) {
    const dim3 grid(N, (groups + kThreads - 1) / kThreads);
    final_state_kernel<K><<<grid, block, 0, stream>>>(
        v4(x), b16(st), cu.data_ptr<int32_t>(), g.C, reinterpret_cast<bf16*>(fin->data_ptr()));
  }
}

}  // namespace rl_k31sc

// y [T, C] = SiLU(causal conv) of the packed x; final_state [N, C, K-1] = last K-1 raw inputs.
void k31_kda_short_conv_fwd_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor cu_seqlens,
                                 std::optional<torch::Tensor> initial_state, torch::Tensor y,
                                 std::optional<torch::Tensor> final_state) {
  using namespace rl_k31sc;
  const at::cuda::CUDAGuard guard(x.device());
  const Geometry g = check_common(x, w);
  check_cu(cu_seqlens, x);
  check_x(y, "y");
  TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(),
              "k31_short_conv: y must be BF16 and shaped like x");
  const int N = static_cast<int>(cu_seqlens.numel() - 1);
  if (initial_state.has_value()) check_state(*initial_state, N, g, "initial_state");
  if (final_state.has_value()) check_state(*final_state, N, g, "final_state");
  auto stream = at::cuda::getCurrentCUDAStream();
  K31SC_KSWITCH(g.K, KK, {
    if (g.w_f32) run_fwd<KK, float>(g, N, x, w, initial_state, cu_seqlens, y, final_state, stream);
    else run_fwd<KK, bf16>(g, N, x, w, initial_state, cu_seqlens, y, final_state, stream);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One token per sequence; state_pool [S, C, K-1] is shifted in place for the given slots.
void k31_kda_short_conv_decode_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor state_pool,
                                    torch::Tensor slots, torch::Tensor y) {
  using namespace rl_k31sc;
  const at::cuda::CUDAGuard guard(x.device());
  const Geometry g = check_common(x, w);
  check_x(y, "y");
  TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(),
              "k31_short_conv: y must be BF16 and shaped like x");
  check_state(state_pool, -1, g, "state_pool");
  check_x(slots, "slots");
  TORCH_CHECK(slots.scalar_type() == torch::kInt64 && slots.dim() == 1 && slots.numel() == g.T,
              "k31_short_conv: slots must be int64 [N]");
  TORCH_CHECK(g.T < 65536 * 1024, "k31_short_conv: too many decode rows");
  if (g.T == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(g.T), (g.C / kVec + kThreads - 1) / kThreads);
  K31SC_KSWITCH(g.K, KK, {
    if (g.w_f32)
      decode_kernel<KK, float><<<grid, kThreads, 0, stream>>>(
          v4(x), reinterpret_cast<const float*>(w.data_ptr()),
          reinterpret_cast<bf16*>(state_pool.data_ptr()), slots.data_ptr<int64_t>(), g.C, v4m(y));
    else
      decode_kernel<KK, bf16><<<grid, kThreads, 0, stream>>>(
          v4(x), reinterpret_cast<const bf16*>(w.data_ptr()),
          reinterpret_cast<bf16*>(state_pool.data_ptr()), slots.data_ptr<int64_t>(), g.C, v4m(y));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Backward of the prefill: returns {dx [T, C] BF16, dw [C, K] (weight dtype)}; an output that is
// not requested comes back empty. The initial state is a constant (no gradient).
std::vector<torch::Tensor> k31_kda_short_conv_bwd_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor cu_seqlens,
    std::optional<torch::Tensor> initial_state, torch::Tensor dy, bool need_dx, bool need_dw) {
  using namespace rl_k31sc;
  const at::cuda::CUDAGuard guard(x.device());
  const Geometry g = check_common(x, w);
  check_cu(cu_seqlens, x);
  check_x(dy, "dy");
  TORCH_CHECK(dy.scalar_type() == torch::kBFloat16 && dy.sizes() == x.sizes(),
              "k31_short_conv: dy must be BF16 and shaped like x");
  const int N = static_cast<int>(cu_seqlens.numel() - 1);
  if (initial_state.has_value()) check_state(*initial_state, N, g, "initial_state");
  auto stream = at::cuda::getCurrentCUDAStream();
  torch::Tensor dx, dw;
  if (need_dx) dx = torch::empty_like(x);
  if (need_dw) dw = torch::empty_like(w);
  if (g.T == 0) {
    if (need_dw) dw.zero_();
    return {dx, dw};
  }
  const int64_t max_tiles = g.T / kBwdTile + N + 1;
  auto i32 = x.options().dtype(torch::kInt32);
  auto tile_start = torch::empty({N + 1}, i32);
  torch::Tensor dwp;
  if (need_dw)
    dwp = torch::empty({max_tiles, static_cast<int64_t>(g.C) * g.K}, x.options().dtype(torch::kFloat32));
  tile_table_kernel<<<1, 1, 0, stream>>>(cu_seqlens.data_ptr<int32_t>(), N,
                                         tile_start.data_ptr<int32_t>());
  const dim3 grid(static_cast<unsigned>(max_tiles), (g.C / kBwdVec + kThreads - 1) / kThreads);
  float* dwp_ptr = need_dw ? dwp.data_ptr<float>() : nullptr;
  uint2* dx_ptr = need_dx ? v2m(dx) : nullptr;
  const int64_t M = static_cast<int64_t>(g.C) * g.K;
  K31SC_KSWITCH(g.K, KK, {
    if (g.w_f32) {
      bwd_kernel<KK, float><<<grid, kThreads, 0, stream>>>(
          v2(x), reinterpret_cast<const float*>(w.data_ptr()), b16(initial_state),
          cu_seqlens.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), N, g.C, v2(dy), dx_ptr,
          dwp_ptr, need_dx, need_dw);
      if (need_dw)
        dw_tree_kernel<float><<<(M + 127) / 128, 128, 0, stream>>>(
            dwp_ptr, tile_start.data_ptr<int32_t>(), N, M, reinterpret_cast<float*>(dw.data_ptr()));
    } else {
      bwd_kernel<KK, bf16><<<grid, kThreads, 0, stream>>>(
          v2(x), reinterpret_cast<const bf16*>(w.data_ptr()), b16(initial_state),
          cu_seqlens.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), N, g.C, v2(dy), dx_ptr,
          dwp_ptr, need_dx, need_dw);
      if (need_dw)
        dw_tree_kernel<bf16><<<(M + 127) / 128, 128, 0, stream>>>(
            dwp_ptr, tile_start.data_ptr<int32_t>(), N, M, reinterpret_cast<bf16*>(dw.data_ptr()));
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dw};
}
