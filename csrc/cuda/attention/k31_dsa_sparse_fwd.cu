// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro strict DSA sparse attention forward, numeric profile
// ``k31-sparse-attn-tree-fp32-v2`` (RFC #924 work item 17 ``dsa_sparse_attention_fwd``).
//
//   q   [T, H, Dq]     bf16 / fp16 / fp32, last dim contiguous, any T/H strides
//   k   [S, Hkv, Dq]   same dtype, last dim contiguous, any S/Hkv strides
//   v   [S, Hkv, Dv]   same dtype, last dim contiguous (a view of the MLA latent is fine)
//   idx [T, K]         int32 selected key ids in any order; ids outside [0, S) are padding
//                      and are never read. Paged mode: logical ids (positions in the token's
//                      request), mapped through block_table after sorting; k / v are then
//                      the flat [num_blocks * block_size, Hkv, D] view of the paged cache
//   o   [T, H, Dv]     fp32 (pre-gate attention output)
//   lse [T, H]         fp32 (m + log(denom), the value the item 18 backward consumes)
//
// Step 0 (canonicalize kernel, one CTA per token): the valid ids of the row are sorted
// ascending (repeats kept), padding last, and n = the valid count is stored. K <= 4096 uses a
// CUB block radix sort over only the bits the row's largest id needs; wider rows use a
// bitonic network in shared memory (any sort gives the same sorted row). Paged mode maps every sorted logical id to its physical row. The slot
// tree of the row has L = max(32, next_pow2(n)) leaves; slots n..L-1 are +0 padding and
// slots past L are never touched, so short contexts skip the padding work.
//
// Head h reads kv head h / (H / Hkv). For Hkv == H, one CTA computes one (t, h) row. When
// heads share a kv head (the absorbed latent layout has Hkv = 1), a head-shared path reads
// each gathered row once per head block (see below). Neither path uses atomics on floats,
// and both evaluate the same trees, so a row's bits depend only on its own query row, the
// multiset of its valid ids and the selected key/value rows, whichever path runs.
//
// Frozen arithmetic
// -----------------
//  1. s[j] = __fmul_rn(tree_Dpad(__fmul_rn(q[d], k[id_j, d])), scale)
//     Fold-halves tree (x[i] + x[i + m/2] per level), Dpad = max(32, next_pow2(Dq)),
//     elements d >= Dq are +0. Lane l of the slot's warp owns d = l + 32 j; the top levels
//     are folded in registers, the last five levels are __shfl_xor 16, 8, 4, 2, 1.
//  2. m = max over the n valid slots (exact).
//  3. p[j] = j < n ? expf(__fsub_rn(s[j], m)) : +0        (accurate expf, no fast math)
//  4. denom = pair_L(p), num[d] = pair_L(j < n ? __fmul_rn(p[j], v[id_j, d]) : +0):
//     the adjacent-pair tree (x[2i] + x[2i + 1] per level) over the L canonical slots. Any
//     aligned slot range is a subtree, so the kernels fold ranges independently and combine
//     their roots in order.
//  5. o[d] = __fdiv_rn(num[d], denom); lse = __fadd_rn(m, logf(denom)).
//     A row with no valid slot writes o = 0 and lse = -inf.
// With BF16 inputs every product is exact, so on the same GPU these bits equal the PyTorch
// golden ``rl_engine/reference/attention/dsa_sparse_attention.py`` evaluated with CUDA
// tensors (elementwise IEEE ops, the same expf / logf).
//
// CUDA graphs: with a caller workspace and caller outputs, the call allocates nothing and
// never synchronizes with the host; every data-dependent length stays on the device.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_dsa_sparse_fwd.cu requires precise FP32 math (expf/logf); do not build with --use_fast_math"
#endif

namespace rl_k31_dsa_fwd {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxSlots = 8192;     // K limit (shared memory: ~12 bytes per slot)
constexpr int kMaxDq = 1024;        // Dpad limit (32 registers per lane)
constexpr int kStackDepth = 16;     // log2(kMaxSlots) + 1 + margin
constexpr int kMinTreeLog = 5;      // slot trees have at least 32 leaves
constexpr int64_t kAlign = 256;     // workspace sub-buffer alignment (bytes)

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

// log2 of the slot-tree width L = max(32, next_pow2(n)).
__device__ __forceinline__ int row_log_width(int n) {
  int l = kMinTreeLog;
  while ((1 << l) < n) ++l;
  return l;
}

// ------------------------------------------------------------------------------------
// Step 0: canonical slot order. One CTA per token row.
// ------------------------------------------------------------------------------------

struct CParams {
  int64_t T, K, S;        // S = rows of the (flat) key table
  int kpad, nsort;        // canonical row stride, bitonic width next_pow2(K)
  const int32_t* bt;      // paged: block_table [R, max_blocks] (nullptr = packed)
  int64_t bt_st, nreq, max_blocks, block_size;
  const int32_t* req;     // paged: request of each token [T]
};

// Physical row of logical id p of request r, or -1 when it has no legal row.
__device__ __forceinline__ int32_t paged_row(const CParams& P, int64_t r, int64_t p) {
  const int64_t blk = p / P.block_size;
  if (blk >= P.max_blocks) return -1;
  const int64_t pb = P.bt[r * P.bt_st + blk];
  if (pb < 0) return -1;
  const int64_t row = pb * P.block_size + p % P.block_size;
  return row < P.S ? static_cast<int32_t>(row) : -1;
}

// Shared layout: uint32 keys[nsort]
__global__ void __launch_bounds__(kThreads)
k31_dsa_canon_kernel(const int32_t* __restrict__ idx, int32_t* __restrict__ canon,
                     int32_t* __restrict__ nvalid, CParams P) {
  extern __shared__ uint32_t keys[];
  __shared__ int count;
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x;
  int64_t r = 0;
  bool r_ok = true;
  if (P.bt != nullptr) {
    r = P.req[t];
    r_ok = r >= 0 && r < P.nreq;
  }
  if (tid == 0) count = 0;
  __syncthreads();
  int local = 0;
  const int32_t* irow = idx + t * P.K;
  for (int i = tid; i < P.nsort; i += kThreads) {
    uint32_t key = 0xFFFFFFFFu;  // padding sorts last
    if (i < P.K) {
      const int32_t raw = irow[i];
      bool ok = raw >= 0;
      if (ok) ok = P.bt != nullptr ? (r_ok && paged_row(P, r, raw) >= 0)
                                   : static_cast<int64_t>(raw) < P.S;
      if (ok) {
        key = static_cast<uint32_t>(raw);
        ++local;
      }
    }
    keys[i] = key;
  }
  if (local) atomicAdd(&count, local);  // integer count: order free
  __syncthreads();
  for (int w = 2; w <= P.nsort; w <<= 1) {
    for (int j = w >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < P.nsort; i += kThreads) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const uint32_t a = keys[i];
          const uint32_t b = keys[ixj];
          if ((a > b) == ((i & w) == 0)) {
            keys[i] = b;
            keys[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  const int n = count;
  int32_t* crow = canon + t * P.kpad;
  for (int pos = tid; pos < P.kpad; pos += kThreads) {
    int32_t out = -1;
    if (pos < n) {
      const int64_t logical = keys[pos];
      out = P.bt != nullptr ? paged_row(P, r, logical) : static_cast<int32_t>(logical);
    }
    crow[pos] = out;
  }
  if (tid == 0) nvalid[t] = n;
}

// Same output as k31_dsa_canon_kernel for K <= 256 * ITEMS. Padding gets the sentinel
// max_id + 1, so the radix sort only runs over the bits of the row's largest id (14 bits
// for an 8192-key table) instead of 32.
template <int ITEMS>
__global__ void __launch_bounds__(kThreads)
k31_dsa_canon_radix_kernel(const int32_t* __restrict__ idx, int32_t* __restrict__ canon,
                           int32_t* __restrict__ nvalid, CParams P) {
  using Sort = cub::BlockRadixSort<uint32_t, kThreads, ITEMS>;
  __shared__ typename Sort::TempStorage tmp;
  __shared__ int count;
  __shared__ unsigned int max_id;
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x;
  int64_t r = 0;
  bool r_ok = true;
  if (P.bt != nullptr) {
    r = P.req[t];
    r_ok = r >= 0 && r < P.nreq;
  }
  if (tid == 0) {
    count = 0;
    max_id = 0;
  }
  __syncthreads();
  constexpr uint32_t kPad = 0xFFFFFFFFu;
  uint32_t keys[ITEMS];
  int local = 0;
  uint32_t local_max = 0;
  const int32_t* irow = idx + t * P.K;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    const int i = tid + j * kThreads;
    uint32_t key = kPad;
    if (i < P.K) {
      const int32_t raw = irow[i];
      bool ok = raw >= 0;
      if (ok) ok = P.bt != nullptr ? (r_ok && paged_row(P, r, raw) >= 0)
                                   : static_cast<int64_t>(raw) < P.S;
      if (ok) {
        key = static_cast<uint32_t>(raw);
        local_max = max(local_max, key);
        ++local;
      }
    }
    keys[j] = key;
  }
  if (local) {
    atomicAdd(&count, local);  // integer count and max: order free
    atomicMax(&max_id, local_max);
  }
  __syncthreads();
  const int n = count;
  if (n > 0) {
    const uint32_t sentinel = max_id + 1u;  // ids <= INT32_MAX, so no overflow
    const int end_bit = 32 - __clz(static_cast<int>(sentinel));
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) keys[j] = keys[j] == kPad ? sentinel : keys[j];
    Sort(tmp).Sort(keys, 0, end_bit);  // blocked result: thread tid holds tid * ITEMS + j
  }
  int32_t* crow = canon + t * P.kpad;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    const int pos = tid * ITEMS + j;
    if (pos < P.kpad) {
      int32_t out = -1;
      if (pos < n) {
        out = P.bt != nullptr ? paged_row(P, r, keys[j]) : static_cast<int32_t>(keys[j]);
      }
      crow[pos] = out;
    }
  }
  for (int pos = kThreads * ITEMS + tid; pos < P.kpad; pos += kThreads) crow[pos] = -1;
  if (tid == 0) nvalid[t] = n;
}

template <int ITEMS>
void launch_canon_radix(const int32_t* idx, int32_t* canon, int32_t* nvalid, const CParams& C,
                        cudaStream_t stream) {
  k31_dsa_canon_radix_kernel<ITEMS><<<static_cast<unsigned>(C.T), kThreads, 0, stream>>>(
      idx, canon, nvalid, C);
}

void launch_canon(const int32_t* idx, int32_t* canon, int32_t* nvalid, const CParams& C,
                  cudaStream_t stream) {
  switch (std::max(1, C.nsort / kThreads)) {
    case 1: launch_canon_radix<1>(idx, canon, nvalid, C, stream); break;
    case 2: launch_canon_radix<2>(idx, canon, nvalid, C, stream); break;
    case 4: launch_canon_radix<4>(idx, canon, nvalid, C, stream); break;
    case 8: launch_canon_radix<8>(idx, canon, nvalid, C, stream); break;
    case 16: launch_canon_radix<16>(idx, canon, nvalid, C, stream); break;
    default:  // K > 4096: bitonic network in dynamic shared memory
      k31_dsa_canon_kernel<<<static_cast<unsigned>(C.T), kThreads, sizeof(uint32_t) * C.nsort,
                             stream>>>(idx, canon, nvalid, C);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------
// Per-row path (Hkv == H): one CTA per (t, h) row.
// ------------------------------------------------------------------------------------

struct Params {
  int64_t T, H, Hkv, S, K, Dq, Dv;
  int64_t q_st, q_sh;
  int64_t k_ss, k_sh;
  int64_t v_ss, v_sh;
  int kpad;                // canonical row stride = max(32, next_pow2(K))
  int log_groups;          // numerator slot groups G <= 256 / Dv (power of two)
  float scale;
};

// Shared layout: float p[kpad] | float fold[kpad] | float qs[Dpad] | float part[G * Dv] |
//                int ids[kpad]
template <typename T, int J>
__global__ void __launch_bounds__(kThreads)
k31_dsa_sparse_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k,
                          const T* __restrict__ v, const int32_t* __restrict__ canon,
                          const int32_t* __restrict__ nvalid, float* __restrict__ o,
                          float* __restrict__ lse, Params P) {
  constexpr int Dpad = 32 * J;
  extern __shared__ float smem[];
  float* p_s = smem;
  float* fold = p_s + P.kpad;
  float* qs = fold + P.kpad;
  float* part = qs + Dpad;
  int* ids = reinterpret_cast<int*>(part + (static_cast<int64_t>(1) << P.log_groups) * P.Dv);
  __shared__ float red[kWarps];

  const int64_t row = blockIdx.x;  // t * H + h
  const int64_t t = row / P.H;
  const int64_t h = row % P.H;
  const int64_t hk = h / (P.H / P.Hkv);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* orow = o + row * P.Dv;

  const int n = nvalid[t];
  if (n == 0) {  // no valid slot
    for (int d = tid; d < P.Dv; d += kThreads) orow[d] = 0.0f;
    if (tid == 0) lse[row] = -INFINITY;
    return;
  }
  const int log_l = row_log_width(n);
  const int L = 1 << log_l;

  const T* qrow = q + t * P.q_st + h * P.q_sh;
  for (int d = tid; d < Dpad; d += kThreads) qs[d] = d < P.Dq ? to_f32(qrow[d]) : 0.0f;
  const int32_t* crow = canon + t * P.kpad;
  for (int s = tid; s < L; s += kThreads) ids[s] = s < n ? crow[s] : -1;
  __syncthreads();

  // 1. scores of the n valid slots, one warp per slot
  const T* kbase = k + hk * P.k_sh;
  for (int s = warp; s < n; s += kWarps) {
    const T* krow = kbase + static_cast<int64_t>(ids[s]) * P.k_ss;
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
    if (lane == 0) p_s[s] = __fmul_rn(r, P.scale);
  }
  __syncthreads();

  // 2. max (exact, order free)
  float mx = -INFINITY;
  for (int s = tid; s < n; s += kThreads) mx = max_nan(mx, p_s[s]);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) mx = max_nan(mx, red[w]);

  // 3. probabilities over the L tree slots
  for (int s = tid; s < L; s += kThreads) {
    const float e = s < n ? expf(__fsub_rn(p_s[s], mx)) : 0.0f;
    p_s[s] = e;
    fold[s] = e;
  }
  __syncthreads();

  // 4a. denominator: adjacent-pair tree in shared memory (stride doubling)
  for (int st = 1; st < L; st <<= 1) {
    const int cnt = L / (2 * st);
    for (int i = tid; i < cnt; i += kThreads) {
      const int b = i * 2 * st;
      fold[b] = __fadd_rn(fold[b], fold[b + st]);
    }
    __syncthreads();
  }
  const float denom = fold[0];

  // 4b. numerators: item (g, d) folds the aligned slot block [g C, g C + C) in order through
  //     a pairwise stack (an adjacent-pair subtree); the G block roots are then folded by
  //     stride doubling.
  const T* vbase = v + hk * P.v_sh;
  const int lg = min(P.log_groups, log_l);
  const int G = 1 << lg;
  const int C = L >> lg;
  const int64_t items = static_cast<int64_t>(G) * P.Dv;
  for (int64_t item = tid; item < items; item += kThreads) {
    const int g = static_cast<int>(item / P.Dv);
    const int64_t d = item % P.Dv;
    float stack[kStackDepth];
    int sp = 0;
    for (int c = 0; c < C; ++c) {
      const int s = g * C + c;
      const int id = ids[s];
      float val = 0.0f;
      if (id >= 0) val = __fmul_rn(p_s[s], to_f32(vbase[static_cast<int64_t>(id) * P.v_ss + d]));
      for (int tz = c; tz & 1; tz >>= 1) val = __fadd_rn(stack[--sp], val);
      stack[sp++] = val;
    }
    part[item] = stack[0];
  }
  __syncthreads();
  for (int st = 1; st < G; st <<= 1) {
    const int64_t cnt = static_cast<int64_t>(G / (2 * st)) * P.Dv;
    for (int64_t i = tid; i < cnt; i += kThreads) {
      const int64_t b = (i / P.Dv) * 2 * st * P.Dv + i % P.Dv;
      part[b] = __fadd_rn(part[b], part[b + st * P.Dv]);
    }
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
// head block) instead of once per head. Any aligned range of canonical slots is a subtree
// of the adjacent-pair tree. All heads of a CTA belong to one token, so the row's valid
// count n and tree width L are uniform per CTA; work past L is skipped.
//   score    CTA per (t, hk, head block, slot range). One warp holds a key row in registers
//            and scores every head of the block from it; scores go to a scratch buffer.
//   softmax  CTA per (t, h): m, p = exp(s - m) (written back to the scratch), and the
//            denominator folded in place (stride doubling).
//   num      CTA per (t, hk, 16 heads, 128 dims, slot range). V rows are staged in tiles of
//            32 consecutive slots, shared by all heads; each thread owns 2 heads x 4 dims. A
//            tile is an aligned 32-leaf subtree folded with compile-time indices; tile results
//            are combined by a binary-counter carry. The next tile is prefetched into
//            registers while the current one is reduced.
//   combine  only when the slot range is split (small T): folds the range partials in order.
// ------------------------------------------------------------------------------------

constexpr int kMaxHeadBlock = 16;
constexpr int kTileJ = 32;        // slots per numerator tile (log 5)
constexpr int kTileLog = 5;
constexpr int kChunkD = 128;      // dims per numerator CTA
constexpr int kItems = 8;         // 2 heads x 4 dims per thread
constexpr int kTileLevels = 8;    // log2(kMaxSlots / kTileJ)
constexpr int kScoreChunk = 512;  // max slots per score CTA
constexpr int kPrefetch = kTileJ * kChunkD / kThreads;  // 16 V elements per thread per tile
constexpr int64_t kScratchBytes = int64_t{256} << 20;

struct GParams {
  int64_t T, H, Hkv, S, K, Dq, Dv;
  int64_t q_st, q_sh;
  int64_t k_ss, k_sh;
  int64_t v_ss, v_sh;
  int64_t t0;     // first token of this launch chunk
  int kpad;
  int hg;         // heads per kv head (H / Hkv)
  int ha;         // heads per score CTA
  int nj, cj;     // score slot ranges and their length
  int ndc;        // numerator dim chunks
  int ns, tps;    // numerator slot ranges and tiles per range
  float scale;
};

__device__ __forceinline__ int canon_id(const int32_t* crow, int slot, int n) {
  return slot < n ? crow[slot] : -1;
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
                             const int32_t* __restrict__ canon,
                             const int32_t* __restrict__ nvalid, float* __restrict__ sbuf,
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
  const int jj0 = jc * P.cj;
  const int n = nvalid[t];
  const int L = 1 << row_log_width(n);
  if (jj0 >= L) return;  // past the row's tree: no work
  const int cl = min(P.cj, L - jj0);
  const int h_lo = hblk * ha;
  const int nh = min(ha, P.hg - h_lo);
  const int64_t h_base = hk * P.hg + h_lo;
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

  const int32_t* crow = canon + t * P.kpad;
  const T* kbase = k + hk * P.k_sh;
  for (int jl = warp; jl < cl; jl += kWarps) {
    const int id = canon_id(crow, jj0 + jl, n);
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
  const int64_t sn = static_cast<int64_t>(nh) * cl;
  for (int64_t e = tid; e < sn; e += kThreads) {
    const int64_t hh = e / cl;
    const int64_t jl = e % cl;
    sbuf[(tl * P.H + h_base + hh) * P.kpad + jj0 + jl] = so[hh * P.cj + jl];
  }
}

// Shared layout: float s[kpad]
__global__ void __launch_bounds__(kThreads)
k31_dsa_grouped_softmax_kernel(const int32_t* __restrict__ nvalid, float* __restrict__ sbuf,
                               float* __restrict__ denom_out, float* __restrict__ lse,
                               GParams P) {
  extern __shared__ float s[];
  __shared__ float red[kWarps];
  const int64_t rl = blockIdx.x;  // tl * H + h
  const int64_t t = P.t0 + rl / P.H;
  const int64_t row = P.t0 * P.H + rl;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* prow = sbuf + rl * P.kpad;
  const int n = nvalid[t];
  const int L = 1 << row_log_width(n);

  if (n == 0) {  // no valid slot
    for (int jj = tid; jj < L; jj += kThreads) prow[jj] = 0.0f;
    if (tid == 0) {
      denom_out[row] = 0.0f;  // a real denominator is >= 1 or NaN
      lse[row] = -INFINITY;
    }
    return;
  }

  float mx = -INFINITY;
  for (int jj = tid; jj < n; jj += kThreads) {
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

  for (int jj = tid; jj < L; jj += kThreads) {
    const float e = jj < n ? expf(__fsub_rn(s[jj], mx)) : 0.0f;
    s[jj] = e;
    prow[jj] = e;
  }
  __syncthreads();
  for (int st = 1; st < L; st <<= 1) {
    const int cnt = L / (2 * st);
    for (int i = tid; i < cnt; i += kThreads) {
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

// Number of slot ranges that hold the row's tree (a power of two, at least 1).
__device__ __forceinline__ int row_ranges(int n, int tps) {
  const int ntile = (1 << row_log_width(n)) / kTileJ;
  return max(1, ntile / tps);
}

// Shared layout (dynamic): float acc[kTileLevels][kItems][kThreads]
template <typename T>
__global__ void __launch_bounds__(kThreads, 2)
k31_dsa_grouped_num_kernel(const T* __restrict__ v, const int32_t* __restrict__ canon,
                           const int32_t* __restrict__ nvalid, const float* __restrict__ pbuf,
                           const float* __restrict__ denom_in, float* __restrict__ o,
                           float* __restrict__ part, GParams P) {
  __shared__ __align__(16) float vs[kTileJ][kChunkD];
  __shared__ float ps[kMaxHeadBlock][kTileJ];
  extern __shared__ float acc_s[];

  const int64_t tl = blockIdx.x;
  const int64_t t = P.t0 + tl;
  const int64_t hk = blockIdx.y;
  const int z = static_cast<int>(blockIdx.z);
  const int sidx = z % P.ns;
  const int n = nvalid[t];
  if (sidx >= row_ranges(n, P.tps)) return;  // range past the row's tree
  const int ntile_row = (1 << row_log_width(n)) / kTileJ;
  const int cnt = min(P.tps, ntile_row);
  const int dc = (z / P.ns) % P.ndc;
  const int hb = z / (P.ns * P.ndc);
  const int h_lo = hb * kMaxHeadBlock;
  const int nh = min(kMaxHeadBlock, P.hg - h_lo);
  const int64_t h_base = hk * P.hg + h_lo;
  const int64_t d0 = static_cast<int64_t>(dc) * kChunkD;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int hp = tid >> 5;  // heads 2 hp, 2 hp + 1
  const int32_t* crow = canon + t * P.kpad;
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
      const int id = canon_id(crow, jj0 + j_ld + 2 * m, n);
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
  for (int ti = 0; ti < cnt; ++ti) {
    __syncthreads();  // previous tile fully consumed
#pragma unroll
    for (int m = 0; m < kPrefetch; ++m) vs[j_ld + 2 * m][dd_ld] = pok[m] ? to_f32(pv[m]) : 0.0f;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int e = tid + kThreads * m;
      ps[e / kTileJ][e % kTileJ] = pp[m];
    }
    __syncthreads();
    if (ti + 1 < cnt) prefetch(tile0 + ti + 1);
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

// Folds the range partials of every (row, d) that hold the row's tree, in range order.
__global__ void __launch_bounds__(kThreads)
k31_dsa_grouped_combine_kernel(const float* __restrict__ part, const int32_t* __restrict__ nvalid,
                               const float* __restrict__ denom_in, float* __restrict__ o,
                               int64_t rows, GParams P) {
  const int64_t n_el = rows * P.H * P.Dv;
  for (int64_t e = blockIdx.x * static_cast<int64_t>(kThreads) + threadIdx.x; e < n_el;
       e += static_cast<int64_t>(gridDim.x) * kThreads) {
    const int64_t rl = e / P.Dv;
    const int nr = row_ranges(nvalid[P.t0 + rl / P.H], P.tps);
    float acc[kTileLevels];
    float val = 0.0f;
    for (int i = 0; i < nr; ++i) val = carry_push<kTileLevels>(acc, part[i * n_el + e], i);
    const float den = denom_in[P.t0 * P.H + rl];
    o[P.t0 * P.H * P.Dv + e] = den == 0.0f ? 0.0f : __fdiv_rn(val, den);
  }
}

// ------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------

int log2_ceil(int64_t x) {
  int l = 0;
  while ((int64_t{1} << l) < x) ++l;
  return l;
}

int64_t align_up(int64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

// Work split of the head-shared path for one launch chunk of `rows` tokens.
struct Split {
  int nj, ns;
};

Split pick_split(int64_t rows, int64_t hkv, int nha, int nhb, int ndc, int kpad, int sms) {
  Split s{};
  const int ntiles = kpad / kTileJ;
  // score: split the slots so that small T still fills the GPU; ranges are aligned subtrees
  int nj = std::max(1, kpad / kScoreChunk);
  while (rows * hkv * nha * nj < 2 * sms && kpad / (2 * nj) >= 64) nj *= 2;
  // numerator: split the tiles for small T, then combine the range partials in order
  int ns = 1;
  while (rows * hkv * nhb * ndc * ns < 2 * sms && 2 * ns <= ntiles && ns < 256) ns *= 2;
  s.nj = nj;
  s.ns = ns;
  return s;
}

// Workspace layout (byte offsets, each aligned to kAlign).
struct Layout {
  int64_t canon, nvalid, sbuf, denom, part, bytes;
  int64_t chunk;  // tokens per head-shared launch chunk
};

Layout make_layout(int64_t T, int64_t H, int64_t Hkv, int64_t K, int64_t Dv, bool grouped,
                   int sms) {
  Layout L{};
  const int kpad = std::max(32, 1 << log2_ceil(K));
  int64_t off = 0;
  L.canon = off;
  off = align_up(off + T * kpad * 4);
  L.nvalid = off;
  off = align_up(off + T * 4);
  L.sbuf = L.denom = L.part = off;
  L.chunk = 0;
  if (grouped && T > 0) {
    const int64_t row_bytes = H * static_cast<int64_t>(kpad) * 4;
    L.chunk = std::max<int64_t>(1, std::min<int64_t>(T, kScratchBytes / row_bytes));
    L.sbuf = off;
    off = align_up(off + L.chunk * row_bytes);
    L.denom = off;
    off = align_up(off + T * H * 4);
    const int hg = static_cast<int>(H / Hkv);
    const int nha = (hg + std::min(hg, kMaxHeadBlock) - 1) / std::min(hg, kMaxHeadBlock);
    const int nhb = (hg + kMaxHeadBlock - 1) / kMaxHeadBlock;
    const int ndc = static_cast<int>((Dv + kChunkD - 1) / kChunkD);
    int64_t part = 0;
    for (int64_t rows : {L.chunk, T % L.chunk}) {
      if (rows == 0) continue;
      const Split sp = pick_split(rows, Hkv, nha, nhb, ndc, kpad, sms);
      if (sp.ns > 1) part = std::max(part, sp.ns * rows * H * Dv * 4);
    }
    L.part = off;
    off = align_up(off + part);
  }
  L.bytes = off;
  return L;
}

template <typename T, int J>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            const int32_t* canon, const int32_t* nvalid, torch::Tensor& o, torch::Tensor& lse,
            const Params& P, cudaStream_t stream) {
  constexpr int dpad = 32 * J;
  const size_t smem = sizeof(float) * (2 * static_cast<size_t>(P.kpad) + dpad +
                                       (size_t{1} << P.log_groups) * P.Dv) +
                      sizeof(int) * static_cast<size_t>(P.kpad);
  auto kern = k31_dsa_sparse_fwd_kernel<T, J>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
  }
  const int64_t rows = P.T * P.H;
  kern<<<static_cast<unsigned>(rows), kThreads, smem, stream>>>(
      reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()), canon, nvalid, o.data_ptr<float>(),
      lse.data_ptr<float>(), P);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Head-shared path: chunks of tokens so that the score/p scratch stays <= kScratchBytes.
template <typename T, int J, int JQ>
void launch_grouped_jq(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                       const int32_t* canon, const int32_t* nvalid, torch::Tensor& o,
                       torch::Tensor& lse, GParams G, char* ws, const Layout& W, int sms,
                       cudaStream_t stream) {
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
  float* sbuf = reinterpret_cast<float*>(ws + W.sbuf);
  float* denom = reinterpret_cast<float*>(ws + W.denom);
  float* part = reinterpret_cast<float*>(ws + W.part);
  const int64_t chunk = W.chunk;
  for (int64_t t0 = 0; t0 < G.T; t0 += chunk) {
    G.t0 = t0;
    const int64_t rows = std::min(chunk, G.T - t0);
    const Split sp = pick_split(rows, G.Hkv, nha, nhb, G.ndc, G.kpad, sms);
    G.nj = sp.nj;
    G.cj = G.kpad / sp.nj;
    G.ns = sp.ns;
    G.tps = ntiles / sp.ns;
    const size_t score_smem = sizeof(float) * static_cast<size_t>(G.ha) * (G.Dq + G.cj);
    if (score_smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(score, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(score_smem)));
    }
    TORCH_CHECK(static_cast<int64_t>(nha) * G.nj <= 65535 &&
                    static_cast<int64_t>(nhb) * G.ndc * G.ns <= 65535 && G.Hkv <= 65535,
                "k31_dsa_sparse_fwd: grid too large");
    const unsigned ur = static_cast<unsigned>(rows);
    const unsigned uh = static_cast<unsigned>(G.Hkv);
    score<<<dim3(ur, uh, static_cast<unsigned>(nha * G.nj)), kThreads, score_smem, stream>>>(
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()), canon,
        nvalid, sbuf, G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    k31_dsa_grouped_softmax_kernel<<<static_cast<unsigned>(rows * G.H), kThreads, soft_smem,
                                     stream>>>(nvalid, sbuf, denom, lse.data_ptr<float>(), G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    num<<<dim3(ur, uh, static_cast<unsigned>(nhb * G.ndc * G.ns)), kThreads, num_smem, stream>>>(
        reinterpret_cast<const T*>(v.data_ptr()), canon, nvalid, sbuf, denom, o.data_ptr<float>(),
        G.ns > 1 ? part : nullptr, G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (G.ns > 1) {
      const int64_t n = rows * G.H * G.Dv;
      const unsigned blocks =
          static_cast<unsigned>(std::min<int64_t>((n + kThreads - 1) / kThreads, 8 * sms));
      k31_dsa_grouped_combine_kernel<<<blocks, kThreads, 0, stream>>>(
          part, nvalid, denom, o.data_ptr<float>(), rows, G);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
}

template <typename T, int J>
void launch_grouped(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                    const int32_t* canon, const int32_t* nvalid, torch::Tensor& o,
                    torch::Tensor& lse, const Params& P0, char* ws, const Layout& W, int sms,
                    cudaStream_t stream) {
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
  G.scale = P0.scale;
  G.hg = static_cast<int>(P0.H / P0.Hkv);
  G.ha = std::min(G.hg, kMaxHeadBlock);
  G.ndc = static_cast<int>((G.Dv + kChunkD - 1) / kChunkD);
  // K3.1 shapes get the padding columns compiled out: Dq 192 (J 8, 6 data columns) and the
  // absorbed latent Dq 576 (J 32, 18 data columns). Other shapes use JQ = J.
  const int jq = static_cast<int>((G.Dq + 31) / 32);
  if constexpr (J == 32) {
    if (jq == 18) {
      return launch_grouped_jq<T, 32, 18>(q, k, v, canon, nvalid, o, lse, G, ws, W, sms, stream);
    }
  }
  if constexpr (J == 8) {
    if (jq == 6) {
      return launch_grouped_jq<T, 8, 6>(q, k, v, canon, nvalid, o, lse, G, ws, W, sms, stream);
    }
  }
  launch_grouped_jq<T, J, J>(q, k, v, canon, nvalid, o, lse, G, ws, W, sms, stream);
}

template <typename T, int J>
void launch_any(bool grouped, const torch::Tensor& q, const torch::Tensor& k,
                const torch::Tensor& v, const int32_t* canon, const int32_t* nvalid,
                torch::Tensor& o, torch::Tensor& lse, const Params& P, char* ws,
                const Layout& W, int sms, cudaStream_t stream) {
  if (grouped) {
    launch_grouped<T, J>(q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream);
  } else {
    launch<T, J>(q, k, v, canon, nvalid, o, lse, P, stream);
  }
}

template <typename T>
void dispatch_j(int J, bool grouped, const torch::Tensor& q, const torch::Tensor& k,
                const torch::Tensor& v, const int32_t* canon, const int32_t* nvalid,
                torch::Tensor& o, torch::Tensor& lse, const Params& P, char* ws,
                const Layout& W, int sms, cudaStream_t stream) {
  switch (J) {
    case 1: launch_any<T, 1>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    case 2: launch_any<T, 2>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    case 4: launch_any<T, 4>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    case 8: launch_any<T, 8>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    case 16: launch_any<T, 16>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    case 32: launch_any<T, 32>(grouped, q, k, v, canon, nvalid, o, lse, P, ws, W, sms, stream); break;
    default: TORCH_CHECK(false, "k31_dsa_sparse_fwd: unsupported head dim");
  }
}

bool use_grouped(int64_t H, int64_t Hkv) { return H / Hkv >= 2; }

int device_sms() { return at::cuda::getCurrentDeviceProperties()->multiProcessorCount; }

}  // namespace rl_k31_dsa_fwd

// Bytes of workspace k31_dsa_sparse_fwd needs on the current device for these shapes.
int64_t k31_dsa_sparse_fwd_workspace_bytes(int64_t T, int64_t H, int64_t Hkv, int64_t K,
                                           int64_t Dv) {
  using namespace rl_k31_dsa_fwd;
  TORCH_CHECK(T >= 0 && H >= 1 && Hkv >= 1 && H % Hkv == 0 && K >= 1 && K <= kMaxSlots && Dv >= 1,
              "k31_dsa_sparse_fwd_workspace_bytes: bad shape");
  return make_layout(T, H, Hkv, K, Dv, use_grouped(H, Hkv), device_sms()).bytes;
}

std::vector<torch::Tensor> k31_dsa_sparse_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, double scale,
    std::optional<torch::Tensor> block_table, std::optional<torch::Tensor> token_req,
    int64_t block_size, std::optional<torch::Tensor> workspace,
    std::optional<torch::Tensor> out_o, std::optional<torch::Tensor> out_lse) {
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
  const int nsort = 1 << log2_ceil(P.K);
  P.kpad = std::max(32, nsort);
  int log_g = 0;
  while ((int64_t{2} << log_g) * P.Dv <= kThreads && (2 << log_g) <= P.kpad) ++log_g;
  P.log_groups = log_g;
  P.scale = static_cast<float>(scale);
  const int dpad = std::max<int>(32, 1 << log2_ceil(P.Dq));
  const int J = dpad / 32;

  const bool paged = block_table.has_value();
  CParams C{};
  C.T = P.T;
  C.K = P.K;
  C.S = P.S;
  C.kpad = P.kpad;
  C.nsort = nsort;
  if (paged) {
    TORCH_CHECK(token_req.has_value(), "k31_dsa_sparse_fwd: paged mode needs token_req");
    const auto& bt = *block_table;
    const auto& rq = *token_req;
    TORCH_CHECK(bt.is_cuda() && bt.device() == q.device() && bt.scalar_type() == torch::kInt32 &&
                    bt.dim() == 2 && bt.stride(1) == 1,
                "k31_dsa_sparse_fwd: block_table must be CUDA int32 [R, max_blocks]");
    TORCH_CHECK(rq.is_cuda() && rq.device() == q.device() && rq.scalar_type() == torch::kInt32 &&
                    rq.dim() == 1 && rq.size(0) == P.T && rq.is_contiguous(),
                "k31_dsa_sparse_fwd: token_req must be contiguous CUDA int32 [T]");
    TORCH_CHECK(block_size >= 1 && P.S % block_size == 0,
                "k31_dsa_sparse_fwd: block_size must divide the flat cache rows");
    C.bt = bt.data_ptr<int32_t>();
    C.bt_st = bt.stride(0);
    C.nreq = bt.size(0);
    C.max_blocks = bt.size(1);
    C.block_size = block_size;
    C.req = rq.data_ptr<int32_t>();
  } else {
    TORCH_CHECK(!token_req.has_value(), "k31_dsa_sparse_fwd: token_req needs block_table");
    C.bt = nullptr;
    C.req = nullptr;
  }

  auto fopt = q.options().dtype(torch::kFloat32);
  torch::Tensor o, lse;
  if (out_o.has_value()) {
    o = *out_o;
    TORCH_CHECK(o.is_cuda() && o.device() == q.device() && o.scalar_type() == torch::kFloat32 &&
                    o.is_contiguous() && o.dim() == 3 && o.size(0) == P.T && o.size(1) == P.H &&
                    o.size(2) == P.Dv,
                "k31_dsa_sparse_fwd: out_o must be contiguous fp32 [T, H, Dv]");
  } else {
    o = torch::empty({P.T, P.H, P.Dv}, fopt);
  }
  if (out_lse.has_value()) {
    lse = *out_lse;
    TORCH_CHECK(lse.is_cuda() && lse.device() == q.device() &&
                    lse.scalar_type() == torch::kFloat32 && lse.is_contiguous() &&
                    lse.dim() == 2 && lse.size(0) == P.T && lse.size(1) == P.H,
                "k31_dsa_sparse_fwd: out_lse must be contiguous fp32 [T, H]");
  } else {
    lse = torch::empty({P.T, P.H}, fopt);
  }
  if (P.T == 0 || P.H == 0) return {o, lse};
  TORCH_CHECK(P.T * P.H <= INT32_MAX, "k31_dsa_sparse_fwd: too many rows");

  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int sms = device_sms();
  const bool grouped = use_grouped(P.H, P.Hkv);
  const Layout W = make_layout(P.T, P.H, P.Hkv, P.K, P.Dv, grouped, sms);
  torch::Tensor ws;
  if (workspace.has_value()) {
    ws = *workspace;
    TORCH_CHECK(ws.is_cuda() && ws.device() == q.device() && ws.scalar_type() == torch::kUInt8 &&
                    ws.is_contiguous() && ws.numel() >= W.bytes,
                "k31_dsa_sparse_fwd: workspace must be contiguous CUDA uint8 with at least ",
                W.bytes, " bytes (k31_dsa_sparse_fwd_workspace_bytes)");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(ws.data_ptr()) % 16 == 0,
                "k31_dsa_sparse_fwd: workspace must be 16-byte aligned");
  } else {
    ws = torch::empty({W.bytes}, q.options().dtype(torch::kUInt8));
  }
  char* base = reinterpret_cast<char*>(ws.data_ptr());
  int32_t* canon = reinterpret_cast<int32_t*>(base + W.canon);
  int32_t* nvalid = reinterpret_cast<int32_t*>(base + W.nvalid);

  launch_canon(idx.data_ptr<int32_t>(), canon, nvalid, C, stream);
  switch (q.scalar_type()) {
    case torch::kBFloat16:
      dispatch_j<__nv_bfloat16>(J, grouped, q, k, v, canon, nvalid, o, lse, P, base, W, sms, stream);
      break;
    case torch::kFloat16:
      dispatch_j<__half>(J, grouped, q, k, v, canon, nvalid, o, lse, P, base, W, sms, stream);
      break;
    case torch::kFloat32:
      dispatch_j<float>(J, grouped, q, k, v, canon, nvalid, o, lse, P, base, W, sms, stream);
      break;
    default:
      TORCH_CHECK(false, "k31_dsa_sparse_fwd: q/k/v must be bf16, fp16 or fp32");
  }
  return {o, lse};
}

#ifdef RL_KERNEL_K31_DSA_FWD_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("k31_dsa_sparse_fwd", &k31_dsa_sparse_fwd,
        "Kimi-K3.1 strict DSA sparse attention forward (k31-sparse-attn-tree-fp32-v2)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("idx"), py::arg("scale"),
        py::arg("block_table") = py::none(), py::arg("token_req") = py::none(),
        py::arg("block_size") = 1, py::arg("workspace") = py::none(),
        py::arg("out_o") = py::none(), py::arg("out_lse") = py::none());
  m.def("k31_dsa_sparse_fwd_workspace_bytes", &k31_dsa_sparse_fwd_workspace_bytes,
        "Workspace bytes of k31_dsa_sparse_fwd on the current device", py::arg("T"),
        py::arg("H"), py::arg("Hkv"), py::arg("K"), py::arg("Dv"));
}
#endif
