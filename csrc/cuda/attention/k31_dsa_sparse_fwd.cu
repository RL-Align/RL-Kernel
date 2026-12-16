// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro strict DSA sparse attention forward, numeric profile
// ``k31-sparse-attn-tree-fp32-v1`` (RFC #924 work item 17 ``dsa_sparse_attention_fwd``).
//
//   q   [T, H, Dq]     bf16 / fp16 / fp32, last dim contiguous, any T/H strides
//   k   [S, Hkv, Dq]   same dtype, last dim contiguous, any S/Hkv strides
//   v   [S, Hkv, Dv]   same dtype, last dim contiguous (a view of the MLA latent is fine)
//   idx [T, K]         int32 selected key ids in top-k slot order; ids outside [0, S) are
//                      padding slots and are never read
//   o   [T, H, Dv]     fp32 (pre-gate attention output)
//   lse [T, H]         fp32 (m + log(denom), the value the item 18 backward consumes)
//
// Head h reads kv head h / (H / Hkv). For Hkv == H, one CTA computes one (t, h) row. When
// heads share a kv head (the absorbed latent layout has Hkv = 1), a head-shared two-kernel
// path reads each gathered row once per head block (see below). Neither path uses atomics,
// and both evaluate the same trees, so a row's bits depend only on its own query row, index
// row and the selected key/value rows, whichever path runs.
//
// Frozen arithmetic (fold-halves tree: x[i] + x[i + m/2] per level, m a power of two)
// -----------------------------------------------------------------------------------
//  1. s[slot] = __fmul_rn(tree_Dpad(__fmul_rn(q[d], k[id, d])), scale)
//     Dpad = max(32, next_pow2(Dq)), elements d >= Dq are +0. Lane l of the slot's warp owns
//     d = l + 32 j; the top levels of the tree (partners in the same lane) are folded in
//     registers, the last five levels are __shfl_xor 16, 8, 4, 2, 1.
//  2. m = max over valid slots (exact); padding slots are -inf.
//  3. p[slot] = valid ? expf(__fsub_rn(s, m)) : +0        (accurate expf, no fast math)
//  4. denom = tree_Kpad(p), num[d] = tree_Kpad(valid ? __fmul_rn(p, v[id, d]) : +0),
//     Kpad = next_pow2(K). The denominator tree is folded in shared memory. Each numerator
//     tree is split as slot = g + G c: a thread streams its C = Kpad / G leaves in
//     bit-reversed c order through a pairwise stack (that order turns the fold-halves tree
//     over c into an adjacent-pair tree), then the G partials are folded in shared memory.
//     Both are exactly the fold-halves tree over the slot axis.
//  5. o[d] = __fdiv_rn(num[d], denom); lse = __fadd_rn(m, logf(denom)).
//     A row with no valid slot writes o = 0 and lse = -inf.
// With BF16 inputs every product is exact, so on the same GPU these bits equal the PyTorch
// golden ``rl_engine/reference/attention/dsa_sparse_attention.py`` evaluated with CUDA
// tensors (elementwise IEEE ops, the same expf / logf).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_dsa_sparse_fwd.cu requires precise FP32 math (expf/logf); do not build with --use_fast_math"
#endif

namespace rl_k31_dsa_fwd {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxSlots = 8192;     // Kpad limit (shared memory: ~12 bytes per slot)
constexpr int kMaxDq = 1024;        // Dpad limit (32 registers per lane)
constexpr int kStackDepth = 16;     // log2(kMaxSlots) + 1 + margin

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }

// NaN-propagating max (torch.amax semantics).
__device__ __forceinline__ float max_nan(float a, float b) {
  if (a != a) return a;
  if (b != b) return b;
  return fmaxf(a, b);
}

__device__ __forceinline__ int bitrev(int x, int bits) {
  return bits == 0 ? 0 : static_cast<int>(__brev(static_cast<unsigned>(x)) >> (32 - bits));
}

struct Params {
  int64_t T, H, Hkv, S, K, Dq, Dv;
  int64_t q_st, q_sh;
  int64_t k_ss, k_sh;
  int64_t v_ss, v_sh;
  int kpad, log_kpad;
  int groups, log_groups;  // numerator slot groups G (power of two, <= kpad)
  float scale;
};

// Shared layout: float p[kpad] | float fold[kpad] | float qs[Dpad] | float part[G * Dv] |
//                int ids[kpad]
template <typename T, int J>
__global__ void __launch_bounds__(kThreads)
k31_dsa_sparse_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k,
                          const T* __restrict__ v, const int32_t* __restrict__ idx,
                          float* __restrict__ o, float* __restrict__ lse, Params P) {
  constexpr int Dpad = 32 * J;
  extern __shared__ float smem[];
  float* p_s = smem;
  float* fold = p_s + P.kpad;
  float* qs = fold + P.kpad;
  float* part = qs + Dpad;
  int* ids = reinterpret_cast<int*>(part + static_cast<int64_t>(P.groups) * P.Dv);
  __shared__ float red[kWarps];

  const int64_t row = blockIdx.x;  // t * H + h
  const int64_t t = row / P.H;
  const int64_t h = row % P.H;
  const int64_t hk = h / (P.H / P.Hkv);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const T* qrow = q + t * P.q_st + h * P.q_sh;
  for (int d = tid; d < Dpad; d += kThreads) qs[d] = d < P.Dq ? to_f32(qrow[d]) : 0.0f;
  const int32_t* irow = idx + t * P.K;
  for (int s = tid; s < P.kpad; s += kThreads) {
    int id = -1;
    if (s < P.K) {
      const int32_t raw = irow[s];
      if (raw >= 0 && static_cast<int64_t>(raw) < P.S) id = raw;
    }
    ids[s] = id;
  }
  __syncthreads();

  // 1. scores, one warp per slot
  const T* kbase = k + hk * P.k_sh;
  for (int s = warp; s < P.kpad; s += kWarps) {
    const int id = ids[s];
    float sc = -INFINITY;
    if (id >= 0) {
      const T* krow = kbase + static_cast<int64_t>(id) * P.k_ss;
      float a[J];
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int d = lane + 32 * j;
        a[j] = d < P.Dq ? __fmul_rn(qs[d], to_f32(krow[d])) : 0.0f;
      }
#pragma unroll
      for (int w = J / 2; w >= 1; w >>= 1) {
#pragma unroll
        for (int j = 0; j < w; ++j) a[j] = __fadd_rn(a[j], a[j + w]);
      }
      float r = a[0];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, off));
      sc = __fmul_rn(r, P.scale);
    }
    if (lane == 0) p_s[s] = sc;
  }
  __syncthreads();

  // 2. max (exact, order free)
  float mx = -INFINITY;
  for (int s = tid; s < P.kpad; s += kThreads) mx = max_nan(mx, p_s[s]);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) mx = max_nan(mx, red[w]);

  float* orow = o + row * P.Dv;
  if (mx == -INFINITY) {  // no valid slot
    for (int d = tid; d < P.Dv; d += kThreads) orow[d] = 0.0f;
    if (tid == 0) lse[row] = -INFINITY;
    return;
  }

  // 3. probabilities
  for (int s = tid; s < P.kpad; s += kThreads) {
    const float e = ids[s] >= 0 ? expf(__fsub_rn(p_s[s], mx)) : 0.0f;
    p_s[s] = e;
    fold[s] = e;
  }
  __syncthreads();

  // 4a. denominator: fold-halves tree in shared memory
  for (int w = P.kpad >> 1; w >= 1; w >>= 1) {
    for (int i = tid; i < w; i += kThreads) fold[i] = __fadd_rn(fold[i], fold[i + w]);
    __syncthreads();
  }
  const float denom = fold[0];

  // 4b. numerators: thread item (g, d) streams slots g + G c in bit-reversed c order
  const T* vbase = v + hk * P.v_sh;
  const int log_c = P.log_kpad - P.log_groups;
  const int c_len = 1 << log_c;
  const int64_t items = static_cast<int64_t>(P.groups) * P.Dv;
  for (int64_t item = tid; item < items; item += kThreads) {
    const int g = static_cast<int>(item / P.Dv);
    const int64_t d = item % P.Dv;
    float stack[kStackDepth];
    int sp = 0;
    for (int jj = 0; jj < c_len; ++jj) {
      const int s = g + (bitrev(jj, log_c) << P.log_groups);
      const int id = ids[s];
      float val = 0.0f;
      if (id >= 0) val = __fmul_rn(p_s[s], to_f32(vbase[static_cast<int64_t>(id) * P.v_ss + d]));
      for (int tz = jj; tz & 1; tz >>= 1) val = __fadd_rn(stack[--sp], val);
      stack[sp++] = val;
    }
    part[item] = stack[0];
  }
  __syncthreads();
  for (int w = P.groups >> 1; w >= 1; w >>= 1) {
    const int64_t n = static_cast<int64_t>(w) * P.Dv;
    for (int64_t i = tid; i < n; i += kThreads) part[i] = __fadd_rn(part[i], part[i + n]);
    __syncthreads();
  }

  // 5. normalise
  for (int d = tid; d < P.Dv; d += kThreads) orow[d] = __fdiv_rn(part[d], denom);
  if (tid == 0) lse[row] = __fadd_rn(mx, logf(denom));
}

// ------------------------------------------------------------------------------------
// Head-shared path (H / Hkv >= 2, e.g. the absorbed MLA latent layout with Hkv = 1).
// Same arithmetic, same trees, same bits as the per-row kernel above; only the data reuse
// and the work split differ: every gathered key/value row is read once per (token, kv head,
// head block) instead of once per head. Slots are visited in bit-reversed order
// jj (slot = bitrev(jj)); in that order the fold-halves tree over slots is the adjacent-pair
// tree over jj, so any aligned jj range is a subtree.
//   score    CTA per (t, hk, head block, jj range). One warp holds a key row in registers
//            and scores every head of the block from it; scores go to a scratch buffer.
//   softmax  CTA per (t, h): m, p = exp(s - m) (written back to the scratch), and the
//            denominator folded in place (stride doubling = adjacent-pair tree over jj).
//   num      CTA per (t, hk, 16 heads, 128 dims, jj range). V rows are staged in tiles of
//            32 consecutive jj, shared by all heads; each thread owns 2 heads x 4 dims. A tile
//            is an aligned 32-leaf subtree folded with compile-time indices; tile results are
//            combined by a binary-counter carry (the same adjacent-pair tree). The next tile
//            is prefetched into registers while the current one is reduced.
//   combine  only when the jj range is split (small T): folds the range partials in order.
// ------------------------------------------------------------------------------------

constexpr int kMaxHeadBlock = 16;
constexpr int kTileJ = 32;        // jj per numerator tile (log 5)
constexpr int kTileLog = 5;
constexpr int kChunkD = 128;      // dims per numerator CTA
constexpr int kItems = 8;         // 2 heads x 4 dims per thread
constexpr int kTileLevels = 8;    // log2(kMaxSlots / kTileJ)
constexpr int kScoreChunk = 512;  // max jj per score CTA
constexpr int kPrefetch = kTileJ * kChunkD / kThreads;  // 16 V elements per thread per tile
constexpr int64_t kScratchBytes = int64_t{256} << 20;

struct GParams {
  int64_t T, H, Hkv, S, K, Dq, Dv;
  int64_t q_st, q_sh;
  int64_t k_ss, k_sh;
  int64_t v_ss, v_sh;
  int64_t t0;     // first token of this launch chunk
  int kpad, log_kpad;
  int hg;         // heads per kv head (H / Hkv)
  int ha;         // heads per score CTA
  int nj, cj;     // score jj ranges and their length
  int ndc;        // numerator dim chunks
  int ns, tps;    // numerator jj ranges and tiles per range
  float scale;
};

__device__ __forceinline__ int load_id(const int32_t* irow, int slot, int64_t K, int64_t S) {
  if (slot >= K) return -1;
  const int32_t raw = irow[slot];
  return (raw >= 0 && static_cast<int64_t>(raw) < S) ? raw : -1;
}

// Binary-counter carry: feeding leaves (or aligned subtree results) i = 0, 1, ... builds the
// adjacent-pair tree; the value returned for the last index 2^b - 1 is the root.
template <int L>
__device__ __forceinline__ float carry_push(float (&acc)[L], float val, int i) {
  bool done = false;
#pragma unroll
  for (int l = 0; l < L; ++l) {
    if (!done) {
      if ((i >> l) & 1) {
        val = __fadd_rn(acc[l], val);
      } else {
        acc[l] = val;
        done = true;
      }
    }
  }
  return val;
}

// Fold-halves levels W, W/2, ..., 1 of a register array, with compile-time indices.
template <int W, int N>
__device__ __forceinline__ void fold_halves(float (&a)[N]) {
  if constexpr (W >= 1) {
#pragma unroll
    for (int j = 0; j < W; ++j) a[j] = __fadd_rn(a[j], a[j + W]);
    fold_halves<W / 2>(a);
  }
}

// Shared layout: float qs[ha * Dq] | float so[ha * cj]
// JQ = number of 32-wide head-dim columns that hold data (ceil(Dq / 32)); columns JQ..J-1
// are the +0 padding of the Dpad tree. They are still added (the tree is unchanged), but
// never loaded or multiplied.
template <typename T, int J, int JQ>
__global__ void __launch_bounds__(kThreads)
k31_dsa_grouped_score_kernel(const T* __restrict__ q, const T* __restrict__ k,
                             const int32_t* __restrict__ idx, float* __restrict__ sbuf,
                             GParams P) {
  extern __shared__ float smem[];
  const int ha = P.ha;
  float* qs = smem;
  float* so = qs + static_cast<int64_t>(ha) * P.Dq;

  const int64_t tl = blockIdx.x;
  const int64_t t = P.t0 + tl;
  const int64_t hk = blockIdx.y;
  const int hblk = static_cast<int>(blockIdx.z) / P.nj;
  const int jc = static_cast<int>(blockIdx.z) % P.nj;
  const int h_lo = hblk * ha;
  const int nh = min(ha, P.hg - h_lo);
  const int64_t h_base = hk * P.hg + h_lo;
  const int jj0 = jc * P.cj;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int64_t qn = static_cast<int64_t>(nh) * P.Dq;
  for (int64_t e = tid; e < qn; e += kThreads) {
    const int64_t hh = e / P.Dq;
    const int64_t d = e % P.Dq;
    qs[e] = to_f32(q[t * P.q_st + (h_base + hh) * P.q_sh + d]);
  }
  __syncthreads();

  const int32_t* irow = idx + t * P.K;
  const T* kbase = k + hk * P.k_sh;
  for (int jl = warp; jl < P.cj; jl += kWarps) {
    const int id = load_id(irow, bitrev(jj0 + jl, P.log_kpad), P.K, P.S);
    if (id < 0) {
      for (int hh = lane; hh < nh; hh += 32) so[static_cast<int64_t>(hh) * P.cj + jl] = -INFINITY;
      continue;
    }
    const T* krow = kbase + static_cast<int64_t>(id) * P.k_ss;
    float kv[JQ];
#pragma unroll
    for (int j = 0; j < JQ; ++j) {
      const int d = lane + 32 * j;
      kv[j] = d < P.Dq ? to_f32(krow[d]) : 0.0f;
    }
    for (int hh = 0; hh < nh; ++hh) {
      const float* qh = qs + static_cast<int64_t>(hh) * P.Dq;
      auto prod = [&](int j) {
        const int d = lane + 32 * j;
        return (j < JQ && d < P.Dq) ? __fmul_rn(qh[d], kv[j < JQ ? j : 0]) : 0.0f;
      };
      // first fold level (w = J / 2) fused with the products: half the live temporaries
      constexpr int H2 = J > 1 ? J / 2 : 1;
      float a[H2];
      if constexpr (J == 1) {
        a[0] = prod(0);
      } else {
#pragma unroll
        for (int j = 0; j < H2; ++j) a[j] = __fadd_rn(prod(j), prod(j + H2));
      }
      fold_halves<H2 / 2>(a);
      float r = a[0];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, off));
      if (lane == 0) so[static_cast<int64_t>(hh) * P.cj + jl] = __fmul_rn(r, P.scale);
    }
  }
  __syncthreads();
  const int64_t sn = static_cast<int64_t>(nh) * P.cj;
  for (int64_t e = tid; e < sn; e += kThreads) {
    const int64_t hh = e / P.cj;
    const int64_t jl = e % P.cj;
    sbuf[(tl * P.H + h_base + hh) * P.kpad + jj0 + jl] = so[e];
  }
}

// Shared layout: float s[kpad]
__global__ void __launch_bounds__(kThreads)
k31_dsa_grouped_softmax_kernel(const int32_t* __restrict__ idx, float* __restrict__ sbuf,
                               float* __restrict__ denom_out, float* __restrict__ lse,
                               GParams P) {
  extern __shared__ float s[];
  __shared__ float red[kWarps];
  const int64_t rl = blockIdx.x;  // tl * H + h
  const int64_t t = P.t0 + rl / P.H;
  const int64_t row = P.t0 * P.H + rl;
  const int kpad = P.kpad;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* prow = sbuf + rl * kpad;
  const int32_t* irow = idx + t * P.K;

  float mx = -INFINITY;
  for (int jj = tid; jj < kpad; jj += kThreads) {
    const float x = prow[jj];
    s[jj] = x;
    mx = max_nan(mx, x);
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) mx = max_nan(mx, red[w]);

  if (mx == -INFINITY) {  // no valid slot
    for (int jj = tid; jj < kpad; jj += kThreads) prow[jj] = 0.0f;
    if (tid == 0) {
      denom_out[row] = 0.0f;  // a real denominator is >= 1 or NaN
      lse[row] = -INFINITY;
    }
    return;
  }
  for (int jj = tid; jj < kpad; jj += kThreads) {
    const bool valid = load_id(irow, bitrev(jj, P.log_kpad), P.K, P.S) >= 0;
    const float e = valid ? expf(__fsub_rn(s[jj], mx)) : 0.0f;
    s[jj] = e;
    prow[jj] = e;
  }
  __syncthreads();
  for (int st = 1; st < kpad; st <<= 1) {
    const int n = kpad / (2 * st);
    for (int i = tid; i < n; i += kThreads) {
      const int b = i * 2 * st;
      s[b] = __fadd_rn(s[b], s[b + st]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float denom = s[0];
    denom_out[row] = denom;
    lse[row] = __fadd_rn(mx, logf(denom));
  }
}

// Shared layout (dynamic): float acc[kTileLevels][kItems][kThreads]
template <typename T>
__global__ void __launch_bounds__(kThreads, 2)
k31_dsa_grouped_num_kernel(const T* __restrict__ v, const int32_t* __restrict__ idx,
                           const float* __restrict__ pbuf, const float* __restrict__ denom_in,
                           float* __restrict__ o, float* __restrict__ part, GParams P) {
  __shared__ __align__(16) float vs[kTileJ][kChunkD];
  __shared__ float ps[kMaxHeadBlock][kTileJ];
  extern __shared__ float acc_s[];

  const int64_t tl = blockIdx.x;
  const int64_t t = P.t0 + tl;
  const int64_t hk = blockIdx.y;
  const int z = static_cast<int>(blockIdx.z);
  const int sidx = z % P.ns;
  const int dc = (z / P.ns) % P.ndc;
  const int hb = z / (P.ns * P.ndc);
  const int h_lo = hb * kMaxHeadBlock;
  const int nh = min(kMaxHeadBlock, P.hg - h_lo);
  const int64_t h_base = hk * P.hg + h_lo;
  const int64_t d0 = static_cast<int64_t>(dc) * kChunkD;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int hp = tid >> 5;  // heads 2 hp, 2 hp + 1
  const int32_t* irow = idx + t * P.K;
  const T* vbase = v + hk * P.v_sh;
  const float* pblk = pbuf + (tl * P.H + h_base) * P.kpad;

  // prefetch layout: element m of this thread is row j = (tid / kChunkD) + 2 m, dim dd
  const int dd_ld = tid % kChunkD;
  const int j_ld = tid / kChunkD;
  const int64_t d_ld = d0 + dd_ld;
  const bool d_ok = d_ld < P.Dv;
  T pv[kPrefetch];
  bool pok[kPrefetch];
  float pp[2];
  auto prefetch = [&](int tile) {
    const int jj0 = tile * kTileJ;
#pragma unroll
    for (int m = 0; m < kPrefetch; ++m) {
      const int id = load_id(irow, bitrev(jj0 + j_ld + 2 * m, P.log_kpad), P.K, P.S);
      pok[m] = id >= 0 && d_ok;
      if (pok[m]) pv[m] = vbase[static_cast<int64_t>(id) * P.v_ss + d_ld];
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int e = tid + kThreads * m;
      const int hh = e / kTileJ;
      pp[m] = hh < nh ? pblk[static_cast<int64_t>(hh) * P.kpad + jj0 + e % kTileJ] : 0.0f;
    }
  };

  float st[kItems][kTileLog];
  float res[kItems];
  const int tile0 = sidx * P.tps;
  prefetch(tile0);
  for (int ti = 0; ti < P.tps; ++ti) {
    __syncthreads();  // previous tile fully consumed
#pragma unroll
    for (int m = 0; m < kPrefetch; ++m) vs[j_ld + 2 * m][dd_ld] = pok[m] ? to_f32(pv[m]) : 0.0f;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int e = tid + kThreads * m;
      ps[e / kTileJ][e % kTileJ] = pp[m];
    }
    __syncthreads();
    if (ti + 1 < P.tps) prefetch(tile0 + ti + 1);
#pragma unroll
    for (int j = 0; j < kTileJ; ++j) {
      const float4 vv = *reinterpret_cast<const float4*>(&vs[j][4 * lane]);
      const float vr[4] = {vv.x, vv.y, vv.z, vv.w};
      const float pr[2] = {ps[2 * hp][j], ps[2 * hp + 1][j]};
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int it = r * 4 + c;
          float val = __fmul_rn(pr[r], vr[c]);
          bool done = false;
#pragma unroll
          for (int l = 0; l < kTileLog; ++l) {
            if (!done) {
              if ((j >> l) & 1) {
                val = __fadd_rn(st[it][l], val);
              } else {
                st[it][l] = val;
                done = true;
              }
            }
          }
          if (j == kTileJ - 1) {
            // carry the tile root into the per-thread level accumulators (shared memory)
            bool cdone = false;
#pragma unroll
            for (int l = 0; l < kTileLevels; ++l) {
              if (!cdone) {
                float* slot = acc_s + (l * kItems + it) * kThreads + tid;
                if ((ti >> l) & 1) {
                  val = __fadd_rn(*slot, val);
                } else {
                  *slot = val;
                  cdone = true;
                }
              }
            }
            res[it] = val;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int hh = 2 * hp + r;
    if (hh >= nh) continue;
    const int64_t row = t * P.H + h_base + hh;
    const float den = denom_in[row];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t d = d0 + 4 * lane + c;
      if (d >= P.Dv) continue;
      if (P.ns == 1) {
        o[row * P.Dv + d] = den == 0.0f ? 0.0f : __fdiv_rn(res[r * 4 + c], den);
      } else {
        part[((static_cast<int64_t>(sidx) * gridDim.x + tl) * P.H + h_base + hh) * P.Dv + d] =
            res[r * 4 + c];
      }
    }
  }
}

// Folds the ns range partials of every (row, d) in range order (adjacent-pair tree).
__global__ void __launch_bounds__(kThreads)
k31_dsa_grouped_combine_kernel(const float* __restrict__ part, const float* __restrict__ denom_in,
                               float* __restrict__ o, int64_t rows, GParams P) {
  const int64_t n = rows * P.H * P.Dv;
  for (int64_t e = blockIdx.x * static_cast<int64_t>(kThreads) + threadIdx.x; e < n;
       e += static_cast<int64_t>(gridDim.x) * kThreads) {
    float acc[kTileLevels];
    float val = 0.0f;
    for (int i = 0; i < P.ns; ++i) val = carry_push<kTileLevels>(acc, part[i * n + e], i);
    const int64_t row = P.t0 * P.H + e / P.Dv;
    const float den = denom_in[row];
    o[P.t0 * P.H * P.Dv + e] = den == 0.0f ? 0.0f : __fdiv_rn(val, den);
  }
}

int log2_exact(int64_t x) {
  int l = 0;
  while ((int64_t{1} << l) < x) ++l;
  return l;
}

template <typename T, int J>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            const torch::Tensor& idx, torch::Tensor& o, torch::Tensor& lse, const Params& P,
            size_t smem, cudaStream_t stream) {
  auto kern = k31_dsa_sparse_fwd_kernel<T, J>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
  }
  const int64_t rows = P.T * P.H;
  kern<<<static_cast<unsigned>(rows), kThreads, smem, stream>>>(
      reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()), idx.data_ptr<int32_t>(), o.data_ptr<float>(),
      lse.data_ptr<float>(), P);
}

// Head-shared path: chunks of tokens so that the score/p scratch stays <= kScratchBytes.
template <typename T, int J, int JQ>
void launch_grouped_jq(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                       const torch::Tensor& idx, torch::Tensor& o, torch::Tensor& lse,
                       GParams G, cudaStream_t stream) {
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int ntiles = G.kpad / kTileJ;
  const int nha = (G.hg + G.ha - 1) / G.ha;
  const int nhb = (G.hg + kMaxHeadBlock - 1) / kMaxHeadBlock;
  auto score = k31_dsa_grouped_score_kernel<T, J, JQ>;
  auto num = k31_dsa_grouped_num_kernel<T>;
  const size_t num_smem = sizeof(float) * kTileLevels * kItems * kThreads;
  C10_CUDA_CHECK(cudaFuncSetAttribute(num, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(num_smem)));
  const size_t soft_smem = sizeof(float) * static_cast<size_t>(G.kpad);
  if (soft_smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k31_dsa_grouped_softmax_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(soft_smem)));
  }
  const int64_t row_bytes = G.H * static_cast<int64_t>(G.kpad) * sizeof(float);
  const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(G.T, kScratchBytes / row_bytes));
  auto fopt = q.options().dtype(torch::kFloat32);
  torch::Tensor sbuf = torch::empty({chunk * G.H * G.kpad}, fopt);
  torch::Tensor denom = torch::empty({G.T * G.H}, fopt);
  for (int64_t t0 = 0; t0 < G.T; t0 += chunk) {
    G.t0 = t0;
    const int64_t rows = std::min(chunk, G.T - t0);
    // score: split jj so that small T still fills the GPU; ranges are aligned subtrees
    int nj = std::max(1, G.kpad / kScoreChunk);
    while (rows * G.Hkv * nha * nj < 2 * sms && G.kpad / (2 * nj) >= 64) nj *= 2;
    G.nj = nj;
    G.cj = G.kpad / nj;
    const size_t score_smem = sizeof(float) * static_cast<size_t>(G.ha) * (G.Dq + G.cj);
    if (score_smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(score, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(score_smem)));
    }
    // numerator: split the tiles for small T, then combine the range partials in order
    int ns = 1;
    while (rows * G.Hkv * nhb * G.ndc * ns < 2 * sms && 2 * ns <= ntiles && ns < 256) ns *= 2;
    G.ns = ns;
    G.tps = ntiles / ns;
    TORCH_CHECK(static_cast<int64_t>(nha) * nj <= 65535 &&
                    static_cast<int64_t>(nhb) * G.ndc * ns <= 65535 && G.Hkv <= 65535,
                "k31_dsa_sparse_fwd: grid too large");
    const unsigned ur = static_cast<unsigned>(rows);
    const unsigned uh = static_cast<unsigned>(G.Hkv);
    score<<<dim3(ur, uh, static_cast<unsigned>(nha * nj)), kThreads, score_smem, stream>>>(
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
        idx.data_ptr<int32_t>(), sbuf.data_ptr<float>(), G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    k31_dsa_grouped_softmax_kernel<<<static_cast<unsigned>(rows * G.H), kThreads, soft_smem,
                                     stream>>>(idx.data_ptr<int32_t>(), sbuf.data_ptr<float>(),
                                               denom.data_ptr<float>(), lse.data_ptr<float>(), G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    torch::Tensor part;
    if (ns > 1) part = torch::empty({ns * rows * G.H * G.Dv}, fopt);
    num<<<dim3(ur, uh, static_cast<unsigned>(nhb * G.ndc * ns)), kThreads, num_smem, stream>>>(
        reinterpret_cast<const T*>(v.data_ptr()), idx.data_ptr<int32_t>(), sbuf.data_ptr<float>(),
        denom.data_ptr<float>(), o.data_ptr<float>(), ns > 1 ? part.data_ptr<float>() : nullptr,
        G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (ns > 1) {
      const int64_t n = rows * G.H * G.Dv;
      const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n + kThreads - 1) / kThreads, 8 * sms));
      k31_dsa_grouped_combine_kernel<<<blocks, kThreads, 0, stream>>>(
          part.data_ptr<float>(), denom.data_ptr<float>(), o.data_ptr<float>(), rows, G);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
}

template <typename T, int J>
void launch_grouped(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                    const torch::Tensor& idx, torch::Tensor& o, torch::Tensor& lse,
                    const Params& P0, cudaStream_t stream) {
  GParams G{};
  G.T = P0.T;
  G.H = P0.H;
  G.Hkv = P0.Hkv;
  G.S = P0.S;
  G.K = P0.K;
  G.Dq = P0.Dq;
  G.Dv = P0.Dv;
  G.q_st = P0.q_st;
  G.q_sh = P0.q_sh;
  G.k_ss = P0.k_ss;
  G.k_sh = P0.k_sh;
  G.v_ss = P0.v_ss;
  G.v_sh = P0.v_sh;
  G.kpad = P0.kpad;
  G.log_kpad = P0.log_kpad;
  G.scale = P0.scale;
  G.hg = static_cast<int>(P0.H / P0.Hkv);
  G.ha = std::min(G.hg, kMaxHeadBlock);
  G.ndc = static_cast<int>((G.Dv + kChunkD - 1) / kChunkD);
  // K3.1 shapes get the padding columns compiled out: Dq 192 (J 8, 6 data columns) and the
  // absorbed latent Dq 576 (J 32, 18 data columns). Other shapes use JQ = J.
  const int jq = static_cast<int>((G.Dq + 31) / 32);
  if constexpr (J == 32) {
    if (jq == 18) return launch_grouped_jq<T, 32, 18>(q, k, v, idx, o, lse, G, stream);
  }
  if constexpr (J == 8) {
    if (jq == 6) return launch_grouped_jq<T, 8, 6>(q, k, v, idx, o, lse, G, stream);
  }
  launch_grouped_jq<T, J, J>(q, k, v, idx, o, lse, G, stream);
}

template <typename T, int J>
void launch_any(bool grouped, const torch::Tensor& q, const torch::Tensor& k,
                const torch::Tensor& v, const torch::Tensor& idx, torch::Tensor& o,
                torch::Tensor& lse, const Params& P, size_t smem, cudaStream_t stream) {
  if (grouped) {
    launch_grouped<T, J>(q, k, v, idx, o, lse, P, stream);
  } else {
    launch<T, J>(q, k, v, idx, o, lse, P, smem, stream);
  }
}

template <typename T>
void dispatch_j(int J, bool grouped, const torch::Tensor& q, const torch::Tensor& k,
                const torch::Tensor& v, const torch::Tensor& idx, torch::Tensor& o,
                torch::Tensor& lse, const Params& P, size_t smem, cudaStream_t stream) {
  switch (J) {
    case 1: launch_any<T, 1>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    case 2: launch_any<T, 2>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    case 4: launch_any<T, 4>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    case 8: launch_any<T, 8>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    case 16: launch_any<T, 16>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    case 32: launch_any<T, 32>(grouped, q, k, v, idx, o, lse, P, smem, stream); break;
    default: TORCH_CHECK(false, "k31_dsa_sparse_fwd: unsupported head dim");
  }
}

}  // namespace rl_k31_dsa_fwd

std::vector<torch::Tensor> k31_dsa_sparse_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                              torch::Tensor idx, double scale) {
  using namespace rl_k31_dsa_fwd;
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && idx.is_cuda(),
              "k31_dsa_sparse_fwd: all inputs must be CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && idx.dim() == 2,
              "k31_dsa_sparse_fwd: q [T,H,Dq], k [S,Hkv,Dq], v [S,Hkv,Dv], idx [T,K]");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "k31_dsa_sparse_fwd: q, k, v must share a dtype");
  TORCH_CHECK(idx.scalar_type() == torch::kInt32 && idx.is_contiguous(),
              "k31_dsa_sparse_fwd: idx must be contiguous int32");
  TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1,
              "k31_dsa_sparse_fwd: the last dim of q, k, v must be contiguous");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() && idx.device() == q.device(),
              "k31_dsa_sparse_fwd: inputs must be on one device");
  Params P{};
  P.T = q.size(0);
  P.H = q.size(1);
  P.Dq = q.size(2);
  P.S = k.size(0);
  P.Hkv = k.size(1);
  P.Dv = v.size(2);
  P.K = idx.size(1);
  TORCH_CHECK(idx.size(0) == P.T, "k31_dsa_sparse_fwd: idx rows must equal T");
  TORCH_CHECK(k.size(2) == P.Dq && v.size(0) == P.S && v.size(1) == P.Hkv,
              "k31_dsa_sparse_fwd: k/v shapes do not match");
  TORCH_CHECK(P.Hkv >= 1 && P.H % P.Hkv == 0, "k31_dsa_sparse_fwd: H must be a multiple of Hkv");
  TORCH_CHECK(P.Dq >= 1 && P.Dq <= kMaxDq, "k31_dsa_sparse_fwd: Dq must be in [1, 1024]");
  TORCH_CHECK(P.Dv >= 1, "k31_dsa_sparse_fwd: Dv must be positive");
  TORCH_CHECK(P.K >= 1 && P.K <= kMaxSlots, "k31_dsa_sparse_fwd: K must be in [1, 8192]");
  TORCH_CHECK(P.S <= INT32_MAX, "k31_dsa_sparse_fwd: key table too large for int32 ids");
  TORCH_CHECK(std::isfinite(scale), "k31_dsa_sparse_fwd: scale must be finite");
  P.q_st = q.stride(0);
  P.q_sh = q.stride(1);
  P.k_ss = k.stride(0);
  P.k_sh = k.stride(1);
  P.v_ss = v.stride(0);
  P.v_sh = v.stride(1);
  P.log_kpad = log2_exact(P.K);
  P.kpad = 1 << P.log_kpad;
  int log_g = 0;
  while ((int64_t{2} << log_g) * P.Dv <= kThreads && (2 << log_g) <= P.kpad) ++log_g;
  P.log_groups = log_g;
  P.groups = 1 << log_g;
  P.scale = static_cast<float>(scale);
  const int dpad = std::max<int>(32, 1 << log2_exact(P.Dq));
  const int J = dpad / 32;

  auto fopt = q.options().dtype(torch::kFloat32);
  torch::Tensor o = torch::empty({P.T, P.H, P.Dv}, fopt);
  torch::Tensor lse = torch::empty({P.T, P.H}, fopt);
  if (P.T == 0 || P.H == 0) return {o, lse};
  TORCH_CHECK(P.T * P.H <= INT32_MAX, "k31_dsa_sparse_fwd: too many rows");

  const size_t smem = sizeof(float) * (2 * static_cast<size_t>(P.kpad) + dpad +
                                       static_cast<size_t>(P.groups) * P.Dv) +
                      sizeof(int) * static_cast<size_t>(P.kpad);
  // Heads sharing a kv head (absorbed latent: all heads) take the head-shared path; the
  // per-row kernel stays for Hkv == H and for tiny K (both paths produce the same bits).
  const bool grouped = P.H / P.Hkv >= 2 && P.kpad >= kTileJ;
  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  switch (q.scalar_type()) {
    case torch::kBFloat16:
      dispatch_j<__nv_bfloat16>(J, grouped, q, k, v, idx, o, lse, P, smem, stream);
      break;
    case torch::kFloat16:
      dispatch_j<__half>(J, grouped, q, k, v, idx, o, lse, P, smem, stream);
      break;
    case torch::kFloat32:
      dispatch_j<float>(J, grouped, q, k, v, idx, o, lse, P, smem, stream);
      break;
    default:
      TORCH_CHECK(false, "k31_dsa_sparse_fwd: q/k/v must be bf16, fp16 or fp32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o, lse};
}

#ifdef RL_KERNEL_K31_DSA_FWD_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("k31_dsa_sparse_fwd", &k31_dsa_sparse_fwd,
        "Kimi-K3.1 strict DSA sparse attention forward (k31-sparse-attn-tree-fp32-v1)");
}
#endif
