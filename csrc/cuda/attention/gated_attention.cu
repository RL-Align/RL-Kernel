// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Muse Glimmer gated attention, RFC #501 rows F3 (local) and F4 (global).
//
// Contract rlkernel.museglimmer.gated_attention.v1, docs/contracts/global-gated-attention.md.
// Causal global or sliding-window GQA (32 Q heads, 2 KV heads, head dim 128, BF16) with the elementwise
// sigmoid output gate fused into the epilogue, for training (packed sequences), prefill and
// decode (paged KV cache), plus the deterministic training backward.
//
// The kernels mirror rl_engine/backends/shared/triton/attention/gated_attention.py operation
// for operation so both backends produce identical bytes:
//   * every product of two tiles is a chain of mma.sync.m16n8k16 (BF16 in, FP32 accumulate)
//     over the reduction axis in ascending 16-wide steps;
//   * every other FP32 operation is a separately rounded __f*_rn intrinsic (no contraction);
//   * exp2 is ex2.approx.ftz.f32 (what tl.exp2 emits), log2 is lg2.approx.ftz.f32 (the Triton
//     kernels emit it through inline PTX on CUDA), divisions are div.rn.ftz.f32 (tl.div_rn);
//   * row sums are the adjacent-pair binary folds of the Triton _fold64 helper.
// This file is NVIDIA-only (PTX). It refuses to run when built with --use_fast_math.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rlk_gated_attention {

constexpr int D = 128;
// Only the four contiguous Muse TP layouts reach these kernels.
struct Heads {
  int q;
  int kv;
  int group;
};

Heads local_heads(const torch::Tensor& q) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D, "gated attention: q must be [T, Hq, 128]");
  const auto h = q.size(1);
  TORCH_CHECK(h == 32 || h == 16 || h == 8 || h == 4, "gated attention: invalid Q head count");
  return {static_cast<int>(h), h == 32 ? 2 : 1, h == 32 ? 16 : static_cast<int>(h)};
}
constexpr int BLOCK_N = 64;
constexpr int CHUNK_KV = 512;
constexpr int PAGE = 16;
constexpr int LOCAL_WINDOW = 2048;
constexpr int HEAD_GROUP = 4;
constexpr int NUM_QCHUNKS = 8;
constexpr int ROW = D + 8;  // shared-memory row pitch in BF16 elements (272 bytes)
constexpr float NEG_INF = -__builtin_huge_valf();

using bf16 = __nv_bfloat16;

// ------------------------------------------------------------------ scalar primitives

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lg2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fsub(float a, float b) { return __fsub_rn(a, b); }
// tl.div_rn lowers to div.rn.ftz.f32 (Triton links libdevice with FTZ on).
__device__ __forceinline__ float fdiv(float a, float b) {
  float y;
  asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// s = div_rn(1, 1 + exp2(-g * log2 e))
__device__ __forceinline__ float sigmoid_c(float g, float log2e) {
  return fdiv(1.0f, fadd(1.0f, ex2(fmul(-g, log2e))));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }

// Two consecutive BF16 values tile[row][col], tile[row][col + 1] (col even).
__device__ __forceinline__ uint32_t pair(const bf16* tile, int row, int col) {
  return *reinterpret_cast<const uint32_t*>(tile + row * ROW + col);
}

// tile[row][col] and tile[row + 1][col] packed low/high.
__device__ __forceinline__ uint32_t pair_down(const bf16* tile, int row, int col) {
  __nv_bfloat162 v;
  v.x = tile[row * ROW + col];
  v.y = tile[(row + 1) * ROW + col];
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A fragment (16 rows x 16 k) of a row-major smem tile whose rows are the MMA rows.
__device__ __forceinline__ void a_frag(uint32_t a[4], const bf16* tile, int r0, int k0, int g,
                                       int t) {
  a[0] = pair(tile, r0 + g, k0 + 2 * t);
  a[1] = pair(tile, r0 + g + 8, k0 + 2 * t);
  a[2] = pair(tile, r0 + g, k0 + 2 * t + 8);
  a[3] = pair(tile, r0 + g + 8, k0 + 2 * t + 8);
}

// A fragment for k chunk kc built from an FP32 accumulator s[8][4] (16 x 64), rounded to BF16.
__device__ __forceinline__ void a_from_acc(uint32_t a[4], const float s[8][4], int kc) {
  a[0] = pack_bf16(s[2 * kc][0], s[2 * kc][1]);
  a[1] = pack_bf16(s[2 * kc][2], s[2 * kc][3]);
  a[2] = pack_bf16(s[2 * kc + 1][0], s[2 * kc + 1][1]);
  a[3] = pack_bf16(s[2 * kc + 1][2], s[2 * kc + 1][3]);
}

// In place: x = x - F(B(x)), the part of an FP32 tile below its BF16 rounding.
__device__ __forceinline__ void split_lo(float x[8][4]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[nt][e] = fsub(x[nt][e], bf(__float2bfloat16_rn(x[nt][e])));
  }
}

// out[8][4] (16 rows x 64 cols) = A(16 x 128, a[8][4]) . T^T where T is a 64 x 128 smem tile
// whose rows are the output columns: the head dimension is reduced in ascending 16-wide steps.
__device__ __forceinline__ void mma_rows_tile(float out[8][4], const uint32_t a[8][4],
                                              const bf16* tile, int g, int t) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.0f;
  }
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mma(out[nt], a[kk], pair(tile, 8 * nt + g, 16 * kk + 2 * t),
          pair(tile, 8 * nt + g, 16 * kk + 2 * t + 8));
    }
  }
}

// As mma_rows_tile, with the A operand read per 16-wide k step from rows r0 .. r0 + 15 of a smem
// tile instead of being held in registers. Same accumulation order, same bits.
template <bool Accumulate = false>
__device__ __forceinline__ void mma_rows_tile_s(float out[8][4], const bf16* atile, int r0,
                                                const bf16* tile, int g, int t) {
  if (!Accumulate) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.0f;
    }
  }
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    uint32_t a[4];
    a_frag(a, atile, r0, 16 * kk, g, t);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mma(out[nt], a, pair(tile, 8 * nt + g, 16 * kk + 2 * t),
          pair(tile, 8 * nt + g, 16 * kk + 2 * t + 8));
    }
  }
}

// acc[16][4] (16 x 128) += A(16 x 64 from an accumulator) . T where T is a 64 x 128 smem tile
// whose rows are the reduction axis, consumed in ascending 16-wide steps.
__device__ __forceinline__ void mma_acc_tile(float acc[16][4], const float s[8][4],
                                             const bf16* tile, int g, int t) {
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    uint32_t a[4];
    a_from_acc(a, s, kc);
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      mma(acc[dt], a, pair_down(tile, 16 * kc + 2 * t, 8 * dt + g),
          pair_down(tile, 16 * kc + 2 * t + 8, 8 * dt + g));
    }
  }
}

// Adjacent-pair fold of the 64 columns of row half `r` (0: row g, 1: row g + 8).
__device__ __forceinline__ float fold64(const float p[8][4], int r) {
  float v[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) v[nt] = fadd(p[nt][2 * r], p[nt][2 * r + 1]);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) v[nt] = fadd(v[nt], __shfl_xor_sync(0xffffffffu, v[nt], 1));
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) v[nt] = fadd(v[nt], __shfl_xor_sync(0xffffffffu, v[nt], 2));
  const float w0 = fadd(v[0], v[1]), w1 = fadd(v[2], v[3]);
  const float w2 = fadd(v[4], v[5]), w3 = fadd(v[6], v[7]);
  return fadd(fadd(w0, w1), fadd(w2, w3));
}

__device__ __forceinline__ float rowmax64(const float x[8][4], int r) {
  float m = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) m = fmaxf(m, fmaxf(x[nt][2 * r], x[nt][2 * r + 1]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  return m;
}

// ------------------------------------------------------------------ KV addressing and loads

struct KvSource {
  const bf16* k;
  const bf16* v;
  int64_t row_stride;  // elements between consecutive token rows
  const int* kv_start;  // contiguous layout: first row of each sequence
  const int* block_table;  // paged layout: [batch, bt_stride]
  int64_t bt_stride;
  bool paged;

  __device__ __forceinline__ int64_t row(int seq, int n) const {
    if (paged) {
      const int page = block_table[seq * bt_stride + n / PAGE];
      return static_cast<int64_t>(page) * PAGE + (n % PAGE);
    }
    return static_cast<int64_t>(kv_start[seq]) + n;
  }
};

// Copy rows [n0, n0 + 64) of one KV head into smem tiles; rows with n >= kv_len are zero.
template <int NT>
__device__ __forceinline__ void load_kv_tile(bf16* ks, bf16* vs, const KvSource& src, int seq,
                                             int kv_head, int n0, int kv_len, int tid) {
  // 64 rows x 16 chunks of 8 BF16 (16 bytes).
  for (int idx = tid; idx < BLOCK_N * (D / 8); idx += NT) {
    const int r = idx / (D / 8);
    const int c = (idx % (D / 8)) * 8;
    const int n = n0 + r;
    uint4 kval = make_uint4(0, 0, 0, 0), vval = make_uint4(0, 0, 0, 0);
    if (n < kv_len) {
      const int64_t off = src.row(seq, n) * src.row_stride + kv_head * D + c;
      kval = *reinterpret_cast<const uint4*>(src.k + off);
      vval = *reinterpret_cast<const uint4*>(src.v + off);
    }
    *reinterpret_cast<uint4*>(ks + r * ROW + c) = kval;
    *reinterpret_cast<uint4*>(vs + r * ROW + c) = vval;
  }
}

// Copy 64 token rows of one head of a [T, H, D] tensor into a smem tile (zero past `limit`).
template <int NT>
__device__ __forceinline__ void load_rows(bf16* dst, const bf16* src, int64_t tok0, int head,
                                          int heads, int count, int tid) {
  for (int idx = tid; idx < 64 * (D / 8); idx += NT) {
    const int r = idx / (D / 8);
    const int c = (idx % (D / 8)) * 8;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < count) {
      val = *reinterpret_cast<const uint4*>(src + ((tok0 + r) * heads + head) * D + c);
    }
    *reinterpret_cast<uint4*>(dst + r * ROW + c) = val;
  }
}

// ------------------------------------------------------------------ forward core

// Per-warp online-softmax state of 16 rows (this thread: rows g and g + 8).
struct ChunkState {
  float m[2];
  float l[2];
  float acc[16][4];

  __device__ __forceinline__ void reset() {
    m[0] = m[1] = NEG_INF;
    l[0] = l[1] = 0.0f;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
  }
};

// One 64-key block of the online softmax (contract section 4, step 2).
__device__ __forceinline__ void softmax_block(ChunkState& st, const uint32_t qa[8][4],
                                              const bf16* ks, const bf16* vs, float* spill,
                                              int n0, int kv_len, const int qpos[2],
                                              float scale_log2, int g, int t, bool local) {
  float x[8][4];
  mma_rows_tile(x, qa, ks, g, t);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int n = n0 + 8 * nt + 2 * t + (e & 1);
      const bool visible = n < kv_len && n <= qpos[e >> 1] &&
                           (!local || n > qpos[e >> 1] - LOCAL_WINDOW);
      x[nt][e] = visible ? fmul(x[nt][e], scale_log2) : NEG_INF;
    }
  }
  float alpha[2], m_new[2];
  bool empty[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float row_max = rowmax64(x, r);
    empty[r] = row_max == NEG_INF;
    m_new[r] = fmaxf(st.m[r], row_max);
    const float m_safe = m_new[r] == NEG_INF ? 0.0f : m_new[r];
    alpha[r] = ex2(fsub(st.m[r], m_safe));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      x[nt][2 * r] = ex2(fsub(x[nt][2 * r], m_safe));
      x[nt][2 * r + 1] = ex2(fsub(x[nt][2 * r + 1], m_safe));
    }
  }
  const float l_blk[2] = {fold64(x, 0), fold64(x, 1)};
  // acc' = MMA(B(p), v, acc * alpha). A row with no visible key in this block keeps its state
  // by selection: its old accumulator is parked in the per-thread smem slot `spill` across the
  // MMA (warp-uniform branch; only diagonal and chunk-edge blocks take it).
  const bool any_empty = __any_sync(0xffffffffu, empty[0] || empty[1]);
  if (any_empty) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) spill[(dt * 4 + e) * 32] = st.acc[dt][e];
    }
  }
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) st.acc[dt][e] = fmul(st.acc[dt][e], alpha[e >> 1]);
  }
  mma_acc_tile(st.acc, x, vs, g, t);
  if (any_empty) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (empty[e >> 1]) st.acc[dt][e] = spill[(dt * 4 + e) * 32];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float next = fadd(fmul(st.l[r], alpha[r]), l_blk[r]);
    st.l[r] = empty[r] ? st.l[r] : next;
    st.m[r] = empty[r] ? st.m[r] : m_new[r];
  }
}

// Running state merge (contract section 4, step 3). The running accumulator lives in a
// per-thread smem slot `run` (64 floats, stride 32), m/l in registers.
__device__ __forceinline__ void merge_into(float run_m[2], float run_l[2], float* run,
                                           const ChunkState& c) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const bool chunk_empty = c.m[r] == NEG_INF;
    const bool prev_empty = run_m[r] == NEG_INF;
    const float m_new = fmaxf(run_m[r], c.m[r]);
    const float m_safe = m_new == NEG_INF ? 0.0f : m_new;
    const float a = ex2(fsub(run_m[r], m_safe));
    const float b = ex2(fsub(c.m[r], m_safe));
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int e = 2 * r + h;
        const float old = run[(dt * 4 + e) * 32];
        const float merged = fadd(fmul(old, a), fmul(c.acc[dt][e], b));
        run[(dt * 4 + e) * 32] = chunk_empty ? old : (prev_empty ? c.acc[dt][e] : merged);
      }
    }
    const float l_merged = fadd(fmul(run_l[r], a), fmul(c.l[r], b));
    run_l[r] = chunk_empty ? run_l[r] : (prev_empty ? c.l[r] : l_merged);
    run_m[r] = chunk_empty ? run_m[r] : m_new;
  }
}

struct FwdParams {
  Heads heads;
  bool local;
  const bf16* q;
  const bf16* gate;
  bf16* y;
  bf16* ob;
  float* lse;
  const int* cu_q;
  const int* seqlen_k;
  KvSource kv;
  float* pm;  // split partials [chunks, T, HQ]
  float* pl;
  float* pacc;  // [chunks, T, HQ, D]
  const int* seq_of_tok;
  int64_t total_q;
  float scale_log2;
  float log2e;
  bool save_aux;
};

// Gate epilogue for one row half: o = (l > 0) ? div_rn(acc, l) + 0 : 0; O_b = B(o);
// y = B(F(O_b) * sigmoid(g)); lse2 = (l > 0) ? m + lg2(l) : -inf. `acc_at(i)` yields the two
// accumulator values of column pair i.
__device__ __forceinline__ void store_pair(const FwdParams& p, int64_t tok, int head, int col,
                                           float a0, float a1, float l) {
  const bool nonempty = l > 0.0f;
  const float l_div = nonempty ? l : 1.0f;
  const float o0 = nonempty ? fadd(fdiv(a0, l_div), 0.0f) : 0.0f;
  const float o1 = nonempty ? fadd(fdiv(a1, l_div), 0.0f) : 0.0f;
  const bf16 b0 = __float2bfloat16_rn(o0), b1 = __float2bfloat16_rn(o1);
  const int64_t off = tok * (p.heads.q * D) + head * D + col;
  const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(p.gate + off);
  const float s0 = sigmoid_c(bf(gv.x), p.log2e), s1 = sigmoid_c(bf(gv.y), p.log2e);
  __nv_bfloat162 yv;
  yv.x = __float2bfloat16_rn(fmul(bf(b0), s0));
  yv.y = __float2bfloat16_rn(fmul(bf(b1), s1));
  *reinterpret_cast<__nv_bfloat162*>(p.y + off) = yv;
  if (p.save_aux) {
    __nv_bfloat162 ov;
    ov.x = b0;
    ov.y = b1;
    *reinterpret_cast<__nv_bfloat162*>(p.ob + off) = ov;
  }
}

__device__ __forceinline__ float lse2_of(float m, float l) {
  return l > 0.0f ? fadd(m, lg2(l)) : NEG_INF;
}

// Monolithic schedule: one CTA (4 warps, 64 query rows of one head) per (tile, head, seq);
// chunks evaluated in order, merged into a running state kept in smem.
__global__ void __launch_bounds__(128) fwd_monolithic_kernel(FwdParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* ks = reinterpret_cast<bf16*>(smem_raw);
  bf16* vs = ks + BLOCK_N * ROW;
  float* run_all = reinterpret_cast<float*>(vs + BLOCK_N * ROW);  // [4 warps][64][32]
  float* spill_all = run_all + 4 * 64 * 32;                         // [4 warps][64][32]

  const int tile = blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int start_m = tile * 64;
  if (start_m >= q_len) return;
  const int kv_len = p.seqlen_k[seq];
  const int kv_head = head / p.heads.group;
  float* run = run_all + warp * (64 * 32) + lane;
  float* spill = spill_all + warp * (64 * 32) + lane;

  int qpos[2];
  int64_t tok[2];
  bool valid[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = start_m + warp * 16 + g + 8 * r;
    valid[r] = i < q_len;
    tok[r] = static_cast<int64_t>(q_start) + i;
    qpos[r] = valid[r] ? kv_len - q_len + i : -1;
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = j & 1;
      const int col = 16 * kk + 2 * t + 8 * (j >> 1);
      qa[kk][j] = valid[r] ? *reinterpret_cast<const uint32_t*>(
                                 p.q + (tok[r] * p.heads.q + head) * D + col)
                           : 0u;
    }
  }
  const int tile_kv_end = min(kv_len, kv_len - q_len + start_m + 64);
  float run_m[2] = {NEG_INF, NEG_INF}, run_l[2] = {0.0f, 0.0f};
  for (int i = 0; i < 64; ++i) run[i * 32] = 0.0f;
  ChunkState st;
  // Skip only whole chunks. The position of the first visible key inside
  // a chunk must be independent of the prefill or decode split.
  const int first = p.local ? max(kv_len - q_len + start_m - LOCAL_WINDOW + 1, 0) : 0;
  for (int c0 = (first / CHUNK_KV) * CHUNK_KV; c0 < tile_kv_end; c0 += CHUNK_KV) {
    const int c1 = min(c0 + CHUNK_KV, tile_kv_end);
    st.reset();
    for (int n0 = c0; n0 < c1; n0 += BLOCK_N) {
      __syncthreads();
      load_kv_tile<128>(ks, vs, p.kv, seq, kv_head, n0, kv_len, tid);
      __syncthreads();
      softmax_block(st, qa, ks, vs, spill, n0, kv_len, qpos, p.scale_log2, g, t, p.local);
    }
    merge_into(run_m, run_l, run, st);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!valid[r]) continue;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      store_pair(p, tok[r], head, 8 * dt + 2 * t, run[(dt * 4 + 2 * r) * 32],
                 run[(dt * 4 + 2 * r + 1) * 32], run_l[r]);
    }
    if (p.save_aux && t == 0) p.lse[static_cast<int64_t>(head) * p.total_q + tok[r]] =
        lse2_of(run_m[r], run_l[r]);
  }
}

// Split schedule (single-token decode): one warp per (chunk, kv head, seq); the 16 rows are the
// group's Q heads of the sequence's one query token. Writes the unnormalized chunk state.
__global__ void __launch_bounds__(32) fwd_split_partial_kernel(FwdParams p) {
  __shared__ __align__(16) bf16 ks[BLOCK_N * ROW];
  __shared__ __align__(16) bf16 vs[BLOCK_N * ROW];
  __shared__ float spill_s[64 * 32];
  const int chunk = blockIdx.x, kv_head = blockIdx.y, seq = blockIdx.z;
  const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int kv_len = p.seqlen_k[seq];
  // Compact only the scratch indices. Keep key chunks anchored at logical position zero.
  const int first = p.local ? max(kv_len - LOCAL_WINDOW, 0) / CHUNK_KV : 0;
  const int c0 = (first + chunk) * CHUNK_KV;
  if (c0 >= kv_len) return;
  const int c1 = min(c0 + CHUNK_KV, kv_len);
  int qpos[2], head[2];
  int64_t tok[2];
  bool valid[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = g + 8 * r;
    const int rq = row / p.heads.group;
    valid[r] = rq < q_len;
    head[r] = kv_head * p.heads.group + row % p.heads.group;
    tok[r] = static_cast<int64_t>(q_start) + rq;
    qpos[r] = valid[r] ? kv_len - q_len + rq : -1;
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = j & 1;
      const int col = 16 * kk + 2 * t + 8 * (j >> 1);
      qa[kk][j] = valid[r] ? *reinterpret_cast<const uint32_t*>(
                                 p.q + (tok[r] * p.heads.q + head[r]) * D + col)
                           : 0u;
    }
  }
  ChunkState st;
  st.reset();
  for (int n0 = c0; n0 < c1; n0 += BLOCK_N) {
    __syncwarp();
    load_kv_tile<32>(ks, vs, p.kv, seq, kv_head, n0, kv_len, lane);
    __syncwarp();
    softmax_block(st, qa, ks, vs, spill_s + lane, n0, kv_len, qpos, p.scale_log2, g, t, p.local);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!valid[r]) continue;
    const int64_t state = (static_cast<int64_t>(chunk) * p.total_q + tok[r]) * p.heads.q + head[r];
    if (t == 0) {
      p.pm[state] = st.m[r];
      p.pl[state] = st.l[r];
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = 8 * dt + 2 * t;
      p.pacc[state * D + col] = st.acc[dt][2 * r];
      p.pacc[state * D + col + 1] = st.acc[dt][2 * r + 1];
    }
  }
}

// Ascending chunk merge and gate epilogue for the split schedule: one CTA per (token, head),
// one thread per column pair.
__global__ void __launch_bounds__(64) fwd_split_merge_kernel(FwdParams p) {
  const int64_t tok = blockIdx.x;
  const int head = blockIdx.y;
  const int col = 2 * threadIdx.x;
  const int seq = p.seq_of_tok[tok];
  const int kv_len = p.seqlen_k[seq];
  const int first = p.local ? max(kv_len - LOCAL_WINDOW, 0) / CHUNK_KV : 0;
  const int chunks = (kv_len + CHUNK_KV - 1) / CHUNK_KV - first;
  float m = NEG_INF, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const int64_t state = (static_cast<int64_t>(c) * p.total_q + tok) * p.heads.q + head;
    const float mc = p.pm[state], lc = p.pl[state];
    const float a0c = p.pacc[state * D + col], a1c = p.pacc[state * D + col + 1];
    const bool chunk_empty = mc == NEG_INF;
    const bool prev_empty = m == NEG_INF;
    const float m_new = fmaxf(m, mc);
    const float m_safe = m_new == NEG_INF ? 0.0f : m_new;
    const float a = ex2(fsub(m, m_safe));
    const float b = ex2(fsub(mc, m_safe));
    const float acc0_m = fadd(fmul(acc0, a), fmul(a0c, b));
    const float acc1_m = fadd(fmul(acc1, a), fmul(a1c, b));
    const float l_m = fadd(fmul(l, a), fmul(lc, b));
    acc0 = chunk_empty ? acc0 : (prev_empty ? a0c : acc0_m);
    acc1 = chunk_empty ? acc1 : (prev_empty ? a1c : acc1_m);
    l = chunk_empty ? l : (prev_empty ? lc : l_m);
    m = chunk_empty ? m : m_new;
  }
  store_pair(p, tok, head, col, acc0, acc1, l);
  if (p.save_aux && threadIdx.x == 0) {
    p.lse[static_cast<int64_t>(head) * p.total_q + tok] = lse2_of(m, l);
  }
}

// ------------------------------------------------------------------ backward

// Preserve the residual of dy * s for dP. Rounding it away can flip the sign of dP1 - dP0.
__global__ void __launch_bounds__(128) bwd_preprocess_kernel(
    const bf16* dy, const bf16* gate, const bf16* ob, bf16* d_o, bf16* d_o_lo, bf16* dgate,
    int64_t elements, float log2e) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  if (i >= elements) return;
  const float dyf = bf(dy[i]);
  const float obf = bf(ob[i]);
  const float s = sigmoid_c(bf(gate[i]), log2e);
  const float grad = fmul(dyf, s);
  const bf16 hi = __float2bfloat16_rn(grad);
  d_o[i] = hi;
  d_o_lo[i] = __float2bfloat16_rn(fsub(grad, bf(hi)));
  dgate[i] = __float2bfloat16_rn(fmul(fmul(dyf, obf), fmul(s, fsub(1.0f, s))));
}

struct BwdParams {
  Heads heads;
  bool local;
  const bf16* q;
  const bf16* k;
  const bf16* v;
  const bf16* d_o;
  const bf16* d_o_lo;
  const float* lse;
  const float* delta;
  float* delta_out;
  bf16* dq;
  float* pdk;  // [NUM_QCHUNKS, HEAD_GROUPS, workspace_rows, p.heads.kv, D]
  float* pdv;
  const int* cu;
  int64_t total;
  float scale_log2;
  float sm_scale;
};

// Store D as a center and a residual. A probability > 3/4 identifies a unique
// dominant key. Excluding it from both sums avoids subtracting two nearly equal
// FP32 values when its probability rounds to one. See contract section 5.
__global__ void __launch_bounds__(128) bwd_delta_kernel(BwdParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* ks = reinterpret_cast<bf16*>(smem_raw);
  bf16* vs = ks + BLOCK_N * ROW;
  bf16* dos = vs + BLOCK_N * ROW;
  bf16* dos_lo = dos + 64 * ROW;
  const int tile = blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int start = p.cu[seq];
  const int length = p.cu[seq + 1] - start;
  const int start_m = tile * 64;
  if (start_m >= length) return;
  const int kv_head = head / p.heads.group;
  load_rows<128>(dos, p.d_o, start + start_m, head, p.heads.q, min(64, length - start_m), tid);
  load_rows<128>(dos_lo, p.d_o_lo, start + start_m, head, p.heads.q, min(64, length - start_m), tid);
  int rowi[2];
  int64_t tok[2];
  bool live[2];
  float lse_safe[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    rowi[r] = start_m + warp * 16 + g + 8 * r;
    const bool valid = rowi[r] < length;
    tok[r] = static_cast<int64_t>(start) + rowi[r];
    const float lse = valid ? p.lse[static_cast<int64_t>(head) * p.total + tok[r]] : NEG_INF;
    live[r] = valid && lse > NEG_INF;
    lse_safe[r] = live[r] ? lse : 0.0f;
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = j & 1;
      const int col = 16 * kk + 2 * t + 8 * (j >> 1);
      qa[kk][j] = rowi[r] < length ? *reinterpret_cast<const uint32_t*>(
                                         p.q + (tok[r] * p.heads.q + head) * D + col)
                                   : 0u;
    }
  }
  __syncthreads();
  uint32_t da[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) a_frag(da[kk], dos, warp * 16, 16 * kk, g, t);
  float delta[2] = {}, mass[2] = {}, center[2] = {};
  KvSource kv{p.k, p.v, p.heads.kv * D, p.cu, nullptr, 0, false};
  const int end_n = min(length, start_m + 64);
  const int first_n = p.local ? max(start_m - LOCAL_WINDOW, 0) : 0;
  for (int n0 = first_n; n0 < end_n; n0 += BLOCK_N) {
    __syncthreads();
    load_kv_tile<128>(ks, vs, kv, seq, kv_head, n0, length, tid);
    __syncthreads();
    float x[8][4], dp[8][4];
    mma_rows_tile(x, qa, ks, g, t);
    mma_rows_tile(dp, da, vs, g, t);
    mma_rows_tile_s<true>(dp, dos_lo, warp * 16, vs, g, t);
    float selected[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1;
        const int n = n0 + 8 * nt + 2 * t + (e & 1);
        const bool visible = live[r] && n < length && n <= rowi[r] &&
                             (!p.local || n > rowi[r] - LOCAL_WINDOW);
        const float pr = visible ? ex2(fsub(fmul(x[nt][e], p.scale_log2), lse_safe[r])) : 0.0f;
        const bool dominant = pr > 0.75f;
        selected[nt][e] = dominant ? dp[nt][e] : 0.0f;
        x[nt][e] = dominant ? 0.0f : pr;
        dp[nt][e] = fmul(x[nt][e], dp[nt][e]);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      center[r] = fadd(center[r], fold64(selected, r));
      mass[r] = fadd(mass[r], fold64(x, r));
      delta[r] = fadd(delta[r], fold64(dp, r));
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (rowi[r] < length && t == 0) {
      const int64_t idx = 2LL * head * p.total + tok[r];
      p.delta_out[idx] = center[r];
      p.delta_out[idx + p.total] = fsub(delta[r], fmul(center[r], mass[r]));
    }
  }
}

// dQ: one CTA (4 warps, 64 query rows of one head) per (tile, head, seq); key blocks ascending.
__global__ void __launch_bounds__(128) bwd_dq_kernel(BwdParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* ks = reinterpret_cast<bf16*>(smem_raw);
  bf16* vs = ks + BLOCK_N * ROW;
  bf16* dos = vs + BLOCK_N * ROW;
  bf16* dos_lo = dos + 64 * ROW;
  bf16* qs = dos_lo + 64 * ROW;
  const int tile = blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int start = p.cu[seq];
  const int length = p.cu[seq + 1] - start;
  const int start_m = tile * 64;
  if (start_m >= length) return;
  const int kv_head = head / p.heads.group;
  load_rows<128>(dos, p.d_o, start + start_m, head, p.heads.q, min(64, length - start_m), tid);
  load_rows<128>(dos_lo, p.d_o_lo, start + start_m, head, p.heads.q, min(64, length - start_m), tid);
  load_rows<128>(qs, p.q, start + start_m, head, p.heads.q, min(64, length - start_m), tid);
  int rowi[2];
  int64_t tok[2];
  bool live[2];
  float lse_safe[2], dlt[2], center[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    rowi[r] = start_m + warp * 16 + g + 8 * r;
    const bool valid = rowi[r] < length;
    tok[r] = static_cast<int64_t>(start) + rowi[r];
    const float lse = valid ? p.lse[static_cast<int64_t>(head) * p.total + tok[r]] : NEG_INF;
    live[r] = valid && lse > NEG_INF;
    lse_safe[r] = live[r] ? lse : 0.0f;
    const int64_t idx = 2LL * head * p.total + tok[r];
    center[r] = valid ? p.delta[idx] : 0.0f;
    dlt[r] = valid ? p.delta[idx + p.total] : 0.0f;
  }
  __syncthreads();
  float dq[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) dq[dt][0] = dq[dt][1] = dq[dt][2] = dq[dt][3] = 0.0f;
  KvSource kv{p.k, p.v, p.heads.kv * D, p.cu, nullptr, 0, false};
  const int end_n = min(length, start_m + 64);
  const int first_n = p.local ? max(start_m - LOCAL_WINDOW, 0) : 0;
  for (int n0 = first_n; n0 < end_n; n0 += BLOCK_N) {
    __syncthreads();
    load_kv_tile<128>(ks, vs, kv, seq, kv_head, n0, length, tid);
    __syncthreads();
    float x[8][4], dp[8][4];
    mma_rows_tile_s(x, qs, warp * 16, ks, g, t);
    mma_rows_tile_s(dp, dos, warp * 16, vs, g, t);
    mma_rows_tile_s<true>(dp, dos_lo, warp * 16, vs, g, t);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1;
        const int n = n0 + 8 * nt + 2 * t + (e & 1);
        const bool visible = live[r] && n < length && n <= rowi[r] &&
                             (!p.local || n > rowi[r] - LOCAL_WINDOW);
        const float pr = visible ? ex2(fsub(fmul(x[nt][e], p.scale_log2), lse_safe[r])) : 0.0f;
        x[nt][e] = fmul(pr, fsub(fsub(dp[nt][e], center[r]), dlt[r]));
      }
    }
    // dq += B(ds_hi) . K, then B(ds_lo) . K with ds_lo = ds - ds_hi (about 16 mantissa bits),
    // keys consumed in ascending 16-wide steps on one chain.
    mma_acc_tile(dq, x, ks, g, t);
    split_lo(x);
    mma_acc_tile(dq, x, ks, g, t);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (rowi[r] >= length) continue;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = 8 * dt + 2 * t;
      __nv_bfloat162 out;
      out.x = __float2bfloat16_rn(fmul(dq[dt][2 * r], p.sm_scale));
      out.y = __float2bfloat16_rn(fmul(dq[dt][2 * r + 1], p.sm_scale));
      *reinterpret_cast<__nv_bfloat162*>(p.dq + (tok[r] * p.heads.q + head) * D + col) = out;
    }
  }
}

// dK/dV partial: one CTA (4 warps, 64 keys) per (key block, kv head x group x chunk,
// sequence). Heads of the group ascending, query tiles of the chunk
// ascending, all on one accumulator chain.
__global__ void __launch_bounds__(128) bwd_dkdv_partial_kernel(BwdParams p, int key_start,
                                                            int64_t workspace_rows) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* ks = reinterpret_cast<bf16*>(smem_raw);
  bf16* vs = ks + BLOCK_N * ROW;
  bf16* qs = vs + BLOCK_N * ROW;
  bf16* dos = qs + 64 * ROW;
  bf16* dos_lo = dos + 64 * ROW;
  float* lse_s = reinterpret_cast<float*>(dos_lo + 64 * ROW);
  float* dlt_s = lse_s + 64;
  float* center_s = dlt_s + 64;
  const int GROUPS = p.heads.group / HEAD_GROUP;
  const int nb = blockIdx.x;
  // Keep grid.z equal to the batch, including packs of 8192+ short sequences.
  const int hg = blockIdx.y / NUM_QCHUNKS, chunk = blockIdx.y % NUM_QCHUNKS;
  const int kv_head = hg / GROUPS, grp = hg % GROUPS;
  const int seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int start = p.cu[seq];
  const int length = p.cu[seq + 1] - start;
  const int n0 = key_start + nb * BLOCK_N;
  if (n0 >= length) return;
  const int chunk_len = (length + NUM_QCHUNKS - 1) / NUM_QCHUNKS;
  const int c0 = min(chunk * chunk_len, length);
  const int c1 = min(c0 + chunk_len, length);
  const int stop_m = p.local ? min(c1, n0 + BLOCK_N - 1 + LOCAL_WINDOW) : c1;
  KvSource kv{p.k, p.v, p.heads.kv * D, p.cu, nullptr, 0, false};
  if (n0 < c1 && c0 < stop_m) load_kv_tile<128>(ks, vs, kv, seq, kv_head, n0, length, tid);
  float dk[16][4], dv[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) dk[dt][e] = dv[dt][e] = 0.0f;
  }
  int key[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) key[r] = n0 + warp * 16 + g + 8 * r;
  const int first_m = n0 >= c1 ? stop_m : c0 + max(((n0 - c0) / 64) * 64, 0);
  for (int hh = 0; hh < HEAD_GROUP; ++hh) {
    const int head = kv_head * p.heads.group + grp * HEAD_GROUP + hh;
    for (int m0 = first_m; m0 < stop_m; m0 += 64) {
      const int count = min(64, c1 - m0);
      __syncthreads();
      load_rows<128>(qs, p.q, start + m0, head, p.heads.q, count, tid);
      load_rows<128>(dos, p.d_o, start + m0, head, p.heads.q, count, tid);
      load_rows<128>(dos_lo, p.d_o_lo, start + m0, head, p.heads.q, count, tid);
      if (tid < 64) {
        const bool valid = tid < count;
        const int64_t tk = static_cast<int64_t>(start) + m0 + tid;
        const float lse = valid ? p.lse[static_cast<int64_t>(head) * p.total + tk] : NEG_INF;
        lse_s[tid] = lse;
        const int64_t idx = 2LL * head * p.total + tk;
        center_s[tid] = valid ? p.delta[idx] : 0.0f;
        dlt_s[tid] = valid ? p.delta[idx + p.total] : 0.0f;
      }
      __syncthreads();
      float pt[8][4];
      mma_rows_tile_s(pt, ks, warp * 16, qs, g, t);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = e >> 1;
          const int qi = 8 * nt + 2 * t + (e & 1);
          const float lse = lse_s[qi];
          const bool live = qi < count && lse > NEG_INF;
          const bool visible = live && key[r] < length && key[r] <= m0 + qi &&
                               (!p.local || key[r] > m0 + qi - LOCAL_WINDOW);
          const float lse_safe = live ? lse : 0.0f;
          pt[nt][e] = visible ? ex2(fsub(fmul(pt[nt][e], p.scale_log2), lse_safe)) : 0.0f;
        }
      }
      mma_acc_tile(dv, pt, dos, g, t);
      float dpt[8][4];
      mma_rows_tile_s(dpt, vs, warp * 16, dos, g, t);
      mma_rows_tile_s<true>(dpt, vs, warp * 16, dos_lo, g, t);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int qi = 8 * nt + 2 * t + (e & 1);
          dpt[nt][e] = fmul(pt[nt][e], fsub(fsub(dpt[nt][e], center_s[qi]), dlt_s[qi]));
        }
      }
      mma_acc_tile(dk, dpt, qs, g, t);
      split_lo(dpt);
      mma_acc_tile(dk, dpt, qs, g, t);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (key[r] >= length) continue;
    const int64_t ktok = static_cast<int64_t>(start) + key[r] - key_start;
    const int64_t base =
        (((static_cast<int64_t>(chunk) * GROUPS + grp) * workspace_rows + ktok) * p.heads.kv + kv_head) * D;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = 8 * dt + 2 * t;
      p.pdk[base + col] = dk[dt][2 * r];
      p.pdk[base + col + 1] = dk[dt][2 * r + 1];
      p.pdv[base + col] = dv[dt][2 * r];
      p.pdv[base + col + 1] = dv[dt][2 * r + 1];
    }
  }
}

__device__ __forceinline__ float tree8(const float* part, int64_t base, int64_t stride_c) {
  float c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) c[i] = part[base + i * stride_c];
  return fadd(fadd(fadd(c[0], c[1]), fadd(c[2], c[3])), fadd(fadd(c[4], c[5]), fadd(c[6], c[7])));
}

// A TP4/8 rank owns only a subtree. Export unscaled FP32 roots in that case.
template <int GROUPS, typename Out>
__global__ void __launch_bounds__(128) bwd_combine_kernel(const float* pdk, const float* pdv,
                                                          Out* dk, Out* dv, int64_t total,
                                                          float sm_scale) {
  const int HK = gridDim.y;
  const int64_t tok = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int d = threadIdx.x;
  const int64_t stride_g = total * HK * D;
  const int64_t stride_c = GROUPS * stride_g;
  const int64_t base = (tok * HK + kv_head) * D + d;
  float gk[GROUPS], gv[GROUPS];
#pragma unroll
  for (int j = 0; j < GROUPS; ++j) {
    gk[j] = tree8(pdk, base + j * stride_g, stride_c);
    gv[j] = tree8(pdv, base + j * stride_g, stride_c);
  }
  if constexpr (GROUPS == 4) {
    const float tk = fadd(fadd(gk[0], gk[1]), fadd(gk[2], gk[3]));
    dk[base] = __float2bfloat16_rn(fmul(tk, sm_scale));
    dv[base] = __float2bfloat16_rn(fadd(fadd(gv[0], gv[1]), fadd(gv[2], gv[3])));
  } else if constexpr (GROUPS == 2) {
    dk[base] = fadd(gk[0], gk[1]);
    dv[base] = fadd(gv[0], gv[1]);
  } else {
    dk[base] = gk[0];
    dv[base] = gv[0];
  }
}

// One block per sequence. Only live page IDs matter. Do not read past the table
// even if the host has yet to reject an oversized length.
__global__ void check_pages_kernel(const int* cu, const int* lens, const int* table,
                                   int64_t width, int64_t pages, int* packed) {
  const int row = blockIdx.x, batch = gridDim.x;
  const int n = lens[row];
  bool bad = false;
  for (int col = threadIdx.x; col < width && static_cast<int64_t>(col) * PAGE < n;
       col += blockDim.x) {
    const int page = table[row * width + col];
    bad |= page < 0 || page >= pages;
  }
  const int invalid = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    packed[row] = cu[row];
    if (row == 0) packed[batch] = cu[batch];
    packed[batch + 1 + row] = n;
    packed[2 * batch + 1 + row] = invalid;
  }
}

__global__ void write_kv_cache_kernel(const bf16* k, const bf16* v, bf16* kc, bf16* vc,
                                      const int64_t* slots, int64_t capacity) {
  const int64_t tok = blockIdx.x;
  const int64_t slot = slots[tok];
  // The public API rejects out-of-range slots before any write. Keep the
  // vector stores in bounds even for a direct extension call.
  if (slot < 0 || slot >= capacity) return;
  // Eight BF16 values per thread, one block per complete local KV row.
  const int HK = blockDim.x * 8 / D;
  const int i = threadIdx.x;
  reinterpret_cast<uint4*>(kc + slot * HK * D)[i] = reinterpret_cast<const uint4*>(k + tok * HK * D)[i];
  reinterpret_cast<uint4*>(vc + slot * HK * D)[i] = reinterpret_cast<const uint4*>(v + tok * HK * D)[i];
}

// ------------------------------------------------------------------ host

constexpr size_t kTileBytes = BLOCK_N * ROW * sizeof(bf16);

void refuse_fast_math() {
#ifdef RL_KERNEL_USE_FAST_MATH  // build_tools/extensions.py defines it with --use_fast_math
  TORCH_CHECK(false, "gated attention: rl_engine._C was built with --use_fast_math; the strict "
                     "kernels refuse to run");
#endif
}

void check_bf16(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
              "gated attention: ", name, " must be a contiguous CUDA BF16 tensor");
}

// A contiguous view may still start partway through a vector.
void check_alignment(const torch::Tensor& t, int bytes, const char* name) {
  TORCH_CHECK(t.numel() == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0,
              "gated attention: ", name, " must be ", bytes, "-byte aligned");
}

void check_i32(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous(),
              "gated attention: ", name, " must be a contiguous CUDA int32 tensor");
}

void check_packed_kv(const torch::Tensor& k, const torch::Tensor& v, int64_t total, int HK) {
  TORCH_CHECK(k.dim() == 3 && k.size(0) == total && k.size(1) == HK && k.size(2) == D &&
                  v.sizes() == k.sizes(),
              "gated attention: packed K/V must be [T, Hkv, 128]");
}

void check_cache(const torch::Tensor& k, const torch::Tensor& v, int HK) {
  TORCH_CHECK(k.dim() == 4 && k.size(1) == PAGE && k.size(2) == HK && k.size(3) == D &&
                  v.sizes() == k.sizes(),
              "gated attention: paged K/V must be [pages, 16, Hkv, 128]");
}

// Python checks each offset and sequence length in one host transfer. Check
// launch dimensions here without synchronizing the stream a second time.
int check_grid(const torch::Tensor& cu, int64_t total, int64_t maximum) {
  TORCH_CHECK(cu.dim() == 1 && cu.numel() >= 2 && cu.numel() <= 65536,
              "gated attention: invalid grid.z batch");
  const int batch = static_cast<int>(cu.numel() - 1);
  TORCH_CHECK(maximum >= 0 && maximum <= 131072 && total <= maximum * batch,
              "gated attention: invalid max_seqlen");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8,
              "gated attention: requires SM80 or newer");
  return batch;
}

template <typename K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) {
    TORCH_CHECK(bytes <= at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin,
                "gated attention: kernel requires ", bytes, " bytes of dynamic shared memory");
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
  }
}

}  // namespace rlk_gated_attention

using namespace rlk_gated_attention;

torch::Tensor gated_attention_check_pages(torch::Tensor cu, torch::Tensor lens,
                                          torch::Tensor table, int64_t pages) {
  check_i32(cu, "cu_seqlens_q");
  check_i32(lens, "seq_lens");
  check_i32(table, "block_table");
  const int64_t batch = lens.numel();
  TORCH_CHECK(batch > 0 && batch <= 65535 && cu.numel() == batch + 1 && table.dim() == 2 &&
                  table.size(0) == batch && lens.device() == cu.device() && table.device() == cu.device(),
              "gated attention: invalid page metadata");
  const c10::cuda::CUDAGuard guard(cu.device());
  auto packed = torch::empty({3 * batch + 1}, cu.options());
  check_pages_kernel<<<batch, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      cu.data_ptr<int>(), lens.data_ptr<int>(), table.data_ptr<int>(), table.size(1), pages,
      packed.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}

std::vector<torch::Tensor> gated_attention_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor cu_seqlens_q, torch::Tensor seqlen_k, torch::optional<torch::Tensor> kv_start,
    torch::optional<torch::Tensor> block_table, torch::optional<torch::Tensor> seq_of_token,
    int64_t max_seqlen_q, int64_t max_seqlen_k, bool split, bool save_aux, double scale_log2,
    double log2e, bool local) {
  refuse_fast_math();
  check_bf16(q, "q");
  check_bf16(k, "k");
  check_bf16(v, "v");
  check_bf16(gate, "gate");
  // Backward also reads Q via uint4. Reject before producing a training result.
  check_alignment(q, save_aux ? 16 : 4, "q");
  check_alignment(k, 16, "k");
  check_alignment(v, 16, "v");
  check_alignment(gate, 4, "gate");
  check_i32(cu_seqlens_q, "cu_seqlens_q");
  check_i32(seqlen_k, "seqlen_k");
  const Heads heads = local_heads(q);
  const int HQ = heads.q, HK = heads.kv;
  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == q.size(0) && gate.size(1) == HQ * D,
              "gated attention: gate must be [T, Hq * 128]");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() && gate.device() == q.device() &&
                  cu_seqlens_q.device() == q.device() && seqlen_k.device() == q.device(),
              "gated attention: forward inputs must be on the Q device");
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t total = q.size(0);
  const int batch = check_grid(cu_seqlens_q, total, max_seqlen_q);
  TORCH_CHECK(seqlen_k.dim() == 1 && seqlen_k.numel() == batch,
              "gated attention: seqlen_k must have one entry per sequence");
  const bool paged = block_table.has_value();
  TORCH_CHECK(paged != kv_start.has_value(), "gated attention: pass exactly one of kv_start / block_table");
  if (paged) {
    check_i32(*block_table, "block_table");
    TORCH_CHECK(block_table->device() == q.device() && block_table->dim() == 2 &&
                    block_table->size(0) == batch && !save_aux,
                "gated attention: expected inference block table on the Q device");
    check_cache(k, v, HK);
  } else {
    check_i32(*kv_start, "kv_start");
    check_packed_kv(k, v, total, HK);
    // Backward indexes packed K/V with the same offsets as Q.
    TORCH_CHECK(kv_start->device() == q.device() && kv_start->dim() == 1 &&
                    kv_start->numel() == batch &&
                    (kv_start->data_ptr() == cu_seqlens_q.data_ptr() ||
                     kv_start->equal(cu_seqlens_q.narrow(0, 0, batch))),
                "gated attention: packed kv_start must match the cu_seqlens_q prefix");
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto y = torch::empty({total, HQ * D}, q.options());
  auto ob = save_aux ? torch::empty_like(y) : torch::empty({0}, q.options());
  auto lse = save_aux ? torch::empty({HQ, total}, q.options().dtype(torch::kFloat32))
                      : torch::empty({0}, q.options().dtype(torch::kFloat32));
  if (total == 0) return {y, ob, lse};
  FwdParams p{};
  p.heads = heads;
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.gate = reinterpret_cast<const bf16*>(gate.data_ptr());
  p.y = reinterpret_cast<bf16*>(y.data_ptr());
  p.ob = save_aux ? reinterpret_cast<bf16*>(ob.data_ptr()) : nullptr;
  p.lse = save_aux ? lse.data_ptr<float>() : nullptr;
  p.cu_q = cu_seqlens_q.data_ptr<int>();
  p.seqlen_k = seqlen_k.data_ptr<int>();
  p.kv.k = reinterpret_cast<const bf16*>(k.data_ptr());
  p.kv.v = reinterpret_cast<const bf16*>(v.data_ptr());
  p.kv.row_stride = HK * D;
  p.kv.paged = paged;
  p.kv.kv_start = paged ? nullptr : kv_start->data_ptr<int>();
  p.kv.block_table = paged ? block_table->data_ptr<int>() : nullptr;
  p.kv.bt_stride = paged ? block_table->stride(0) : 0;
  p.total_q = total;
  p.local = local;
  p.scale_log2 = static_cast<float>(scale_log2);
  p.log2e = static_cast<float>(log2e);
  p.save_aux = save_aux;
  if (!split) {
    const size_t smem = 2 * kTileBytes + 2 * 4 * 64 * 32 * sizeof(float);
    set_smem(fwd_monolithic_kernel, smem);
    dim3 grid(static_cast<unsigned>((max_seqlen_q + 63) / 64), HQ, batch);
    fwd_monolithic_kernel<<<grid, 128, smem, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, ob, lse};
  }
  TORCH_CHECK(seq_of_token.has_value(), "gated attention: the split schedule needs seq_of_token");
  check_i32(*seq_of_token, "seq_of_token");
  TORCH_CHECK(seq_of_token->device() == q.device() && seq_of_token->dim() == 1 &&
                  seq_of_token->numel() == total,
              "gated attention: seq_of_token must be [T] on the Q device");
  TORCH_CHECK(max_seqlen_q <= 1, "gated attention: split serves single-token rows only");
  TORCH_CHECK(max_seqlen_k >= 0 && max_seqlen_k <= 131072, "gated attention: invalid max_seqlen_k");
  // A local decode row touches at most one extra partial chunk at the left edge.
  const int max_kv = local ? std::min(static_cast<int>(max_seqlen_k), LOCAL_WINDOW + CHUNK_KV - 1)
                           : static_cast<int>(max_seqlen_k);
  const int chunks = std::max((max_kv + CHUNK_KV - 1) / CHUNK_KV, 1);
  auto f32 = q.options().dtype(torch::kFloat32);
  // Merge reads only chunks covered by each sequence.
  auto pm = torch::empty({chunks, total, HQ}, f32);
  auto pl = torch::empty({chunks, total, HQ}, f32);
  auto pacc = torch::empty({chunks, total, HQ, D}, f32);
  p.pm = pm.data_ptr<float>();
  p.pl = pl.data_ptr<float>();
  p.pacc = pacc.data_ptr<float>();
  p.seq_of_tok = seq_of_token->data_ptr<int>();
  fwd_split_partial_kernel<<<dim3(chunks, HK, batch), 32, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  fwd_split_merge_kernel<<<dim3(static_cast<unsigned>(total), HQ), 64, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, ob, lse};
}

std::vector<torch::Tensor> gated_attention_backward(
    torch::Tensor dy, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor ob, torch::Tensor lse, torch::Tensor cu_seqlens, int64_t max_seqlen,
    double scale_log2, double sm_scale, double log2e, bool local) {
  refuse_fast_math();
  for (auto* pr : {&dy, &q, &k, &v, &gate, &ob}) check_bf16(*pr, "backward input");
  check_alignment(q, 16, "q");
  check_alignment(k, 16, "k");
  check_alignment(v, 16, "v");
  check_i32(cu_seqlens, "cu_seqlens");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == torch::kFloat32 && lse.is_contiguous(),
              "gated attention: lse must be contiguous FP32");
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  for (const auto* t : {&dy, &k, &v, &gate, &ob, &lse, &cu_seqlens}) {
    TORCH_CHECK(t->device() == q.device(), "gated attention: backward inputs must be on the Q device");
  }
  const Heads heads = local_heads(q);
  const int HQ = heads.q, HK = heads.kv, GROUP = heads.group;
  const int64_t total = q.size(0);
  const int batch = check_grid(cu_seqlens, total, max_seqlen);
  check_packed_kv(k, v, total, HK);
  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == total && gate.size(1) == HQ * D &&
                  dy.sizes() == gate.sizes() && ob.sizes() == gate.sizes(),
              "gated attention: gate, dy and saved ob must be [T, Hq * 128]");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == HQ && lse.size(1) == total,
              "gated attention: saved lse must be [Hq, T]");
  auto dq = torch::empty_like(q);
  const int groups = GROUP / HEAD_GROUP;
  auto dk = torch::empty(k.sizes(), groups == 4 ? k.options() : k.options().dtype(torch::kFloat32));
  auto dv = torch::empty_like(dk);
  auto dgate = torch::empty_like(gate);
  if (total == 0) return {dq, dk, dv, dgate};
  auto d_o = torch::empty_like(q);
  auto d_o_lo = torch::empty_like(q);
  auto delta = torch::empty({HQ, 2, total}, q.options().dtype(torch::kFloat32));
  bwd_preprocess_kernel<<<static_cast<unsigned>((total * HQ * D + 127) / 128), 128, 0, stream>>>(
      reinterpret_cast<const bf16*>(dy.data_ptr()), reinterpret_cast<const bf16*>(gate.data_ptr()),
      reinterpret_cast<const bf16*>(ob.data_ptr()), reinterpret_cast<bf16*>(d_o.data_ptr()),
      reinterpret_cast<bf16*>(d_o_lo.data_ptr()), reinterpret_cast<bf16*>(dgate.data_ptr()), total * HQ * D,
      static_cast<float>(log2e));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto f32 = q.options().dtype(torch::kFloat32);
  // For one long sequence, reuse 1 GiB of FP32 scratch across key tiles.
  // Each key retains all eight query partials and the original reduction tree.
  const int64_t rows = batch == 1 ? std::min<int64_t>(total, 16384) : total;
  auto pdk = torch::empty({NUM_QCHUNKS, groups, rows, HK, D}, f32);
  auto pdv = torch::empty_like(pdk);
  BwdParams p{};
  p.heads = heads;
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.k = reinterpret_cast<const bf16*>(k.data_ptr());
  p.v = reinterpret_cast<const bf16*>(v.data_ptr());
  p.d_o = reinterpret_cast<const bf16*>(d_o.data_ptr());
  p.d_o_lo = reinterpret_cast<const bf16*>(d_o_lo.data_ptr());
  p.lse = lse.data_ptr<float>();
  p.delta = delta.data_ptr<float>();
  p.dq = reinterpret_cast<bf16*>(dq.data_ptr());
  p.pdk = pdk.data_ptr<float>();
  p.pdv = pdv.data_ptr<float>();
  p.cu = cu_seqlens.data_ptr<int>();
  p.total = total;
  p.local = local;
  p.scale_log2 = static_cast<float>(scale_log2);
  p.sm_scale = static_cast<float>(sm_scale);
  const unsigned tiles = static_cast<unsigned>((max_seqlen + 63) / 64);
  const size_t smem_delta = 4 * kTileBytes;
  const size_t smem_dq = 5 * kTileBytes;
  p.delta_out = delta.data_ptr<float>();
  set_smem(bwd_delta_kernel, smem_delta);
  bwd_delta_kernel<<<dim3(tiles, HQ, batch), 128, smem_delta, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  set_smem(bwd_dq_kernel, smem_dq);
  bwd_dq_kernel<<<dim3(tiles, HQ, batch), 128, smem_dq, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const size_t smem_kv = 5 * kTileBytes + 3 * 64 * sizeof(float);
  set_smem(bwd_dkdv_partial_kernel, smem_kv);
  for (int64_t first = 0; first < total; first += rows) {
    const int64_t count = std::min(rows, total - first);
    const unsigned key_tiles = batch == 1 ? static_cast<unsigned>((count + 63) / 64) : tiles;
    bwd_dkdv_partial_kernel<<<dim3(key_tiles, HK * groups * NUM_QCHUNKS, batch), 128, smem_kv,
                                stream>>>(p, static_cast<int>(first), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const dim3 grid(static_cast<unsigned>(count), HK);
    const int64_t offset = first * HK * D;
    if (groups == 4) {
      bwd_combine_kernel<4, bf16><<<grid, D, 0, stream>>>(
          pdk.data_ptr<float>(), pdv.data_ptr<float>(),
          reinterpret_cast<bf16*>(dk.data_ptr()) + offset,
          reinterpret_cast<bf16*>(dv.data_ptr()) + offset, rows, static_cast<float>(sm_scale));
    } else if (groups == 2) {
      bwd_combine_kernel<2, float><<<grid, D, 0, stream>>>(
          pdk.data_ptr<float>(), pdv.data_ptr<float>(),
          dk.data_ptr<float>() + offset, dv.data_ptr<float>() + offset, rows, 1.f);
    } else {
      bwd_combine_kernel<1, float><<<grid, D, 0, stream>>>(
          pdk.data_ptr<float>(), pdv.data_ptr<float>(),
          dk.data_ptr<float>() + offset, dv.data_ptr<float>() + offset, rows, 1.f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dq, dk, dv, dgate};
}

void gated_attention_write_kv_cache(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache,
                                    torch::Tensor v_cache, torch::Tensor slot_mapping) {
  check_bf16(k, "k");
  check_bf16(v, "v");
  check_bf16(k_cache, "k_cache");
  check_bf16(v_cache, "v_cache");
  check_alignment(k, 16, "k");
  check_alignment(v, 16, "v");
  check_alignment(k_cache, 16, "k_cache");
  check_alignment(v_cache, 16, "v_cache");
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.scalar_type() == torch::kInt64 &&
                  slot_mapping.is_contiguous(),
              "gated attention: slot_mapping must be contiguous CUDA int64");
  TORCH_CHECK(v.device() == k.device() && k_cache.device() == k.device() &&
                  v_cache.device() == k.device() && slot_mapping.device() == k.device(),
              "gated attention: cache inputs must be on the K device");
  TORCH_CHECK(slot_mapping.dim() == 1, "gated attention: slot_mapping must be [T]");
  const int64_t total = slot_mapping.numel();
  TORCH_CHECK(k.dim() == 3 && (k.size(1) == 1 || k.size(1) == 2),
              "gated attention: packed K/V require one or two KV heads");
  const int HK = k.size(1);
  check_packed_kv(k, v, total, HK);
  check_cache(k_cache, v_cache, HK);
  if (total == 0) return;
  const c10::cuda::CUDAGuard guard(k.device());
  write_kv_cache_kernel<<<static_cast<unsigned>(total), HK * D / 8, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(k.data_ptr()), reinterpret_cast<const bf16*>(v.data_ptr()),
      reinterpret_cast<bf16*>(k_cache.data_ptr()), reinterpret_cast<bf16*>(v_cache.data_ptr()),
      slot_mapping.data_ptr<int64_t>(), k_cache.size(0) * PAGE);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
