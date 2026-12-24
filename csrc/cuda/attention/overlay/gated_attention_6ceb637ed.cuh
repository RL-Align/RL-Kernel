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
#include <climits>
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

// ldmatrix moves the same BF16 pairs that `pair` / `pair_down` would read, so every MMA below
// consumes bit-identical operands in the same order as the scalar loads it replaces. A tile row is
// ROW = 136 elements (272 bytes): 16-byte aligned, and 8 consecutive rows hit 8 distinct 16-byte
// bank groups, so the 8x8 matrices load without bank conflicts.
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Four 8x8 BF16 matrices; lane l supplies the address of row (l % 8) of matrix l / 8.
__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const bf16* row_ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(row_ptr)));
}

// Transposed variant: register j of lane l holds (row 2 (l % 4), row 2 (l % 4) + 1) of column
// l / 4 of matrix j, i.e. exactly `pair_down`.
__device__ __forceinline__ void ldsm_x4_t(uint32_t r[4], const bf16* row_ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(row_ptr)));
}

// A fragment (16 rows x 16 k) of a row-major smem tile whose rows are the MMA rows:
// a[0] = pair(r0 + g, k0 + 2t), a[1] = pair(r0 + g + 8, ..), a[2] = (.., k0 + 2t + 8), a[3].
__device__ __forceinline__ void a_frag(uint32_t a[4], const bf16* tile, int r0, int k0, int g,
                                       int t) {
  const int lane = 4 * g + t;
  ldsm_x4(a, tile + (r0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * ROW + k0 + 8 * (lane >> 4));
}

// B fragments of n tiles 2 np and 2 np + 1 at k step kk of a tile whose rows are the MMA columns:
// b[0], b[1] = pair(8 n + g, 16 kk + 2t), pair(.., + 8) for n = 2 np; b[2], b[3] for 2 np + 1.
__device__ __forceinline__ void b_rows(uint32_t b[4], const bf16* tile, int np, int kk, int lane) {
  ldsm_x4(b, tile + (16 * np + 8 * (lane >> 4) + (lane & 7)) * ROW + 16 * kk + 8 * ((lane >> 3) & 1));
}

// B fragments of d tiles 2 dp and 2 dp + 1 at k step kc of a tile whose rows are the reduction
// axis: b[0], b[1] = pair_down(16 kc + 2t, 8 d + g), pair_down(16 kc + 2t + 8, ..) for d = 2 dp.
__device__ __forceinline__ void b_cols(uint32_t b[4], const bf16* tile, int kc, int dp, int lane) {
  ldsm_x4_t(b, tile + (16 * kc + (lane & 7) + 8 * ((lane >> 3) & 1)) * ROW + 16 * dp + 8 * (lane >> 4));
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
  const int lane = 4 * g + t;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.0f;
  }
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t b[4];
      b_rows(b, tile, np, kk, lane);
      mma(out[2 * np], a[kk], b[0], b[1]);
      mma(out[2 * np + 1], a[kk], b[2], b[3]);
    }
  }
}

// As mma_rows_tile, with the A operand read per 16-wide k step from rows r0 .. r0 + 15 of a smem
// tile instead of being held in registers. Same accumulation order, same bits.
template <bool Accumulate = false>
__device__ __forceinline__ void mma_rows_tile_s(float out[8][4], const bf16* atile, int r0,
                                                const bf16* tile, int g, int t) {
  const int lane = 4 * g + t;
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
    for (int np = 0; np < 4; ++np) {
      uint32_t b[4];
      b_rows(b, tile, np, kk, lane);
      mma(out[2 * np], a, b[0], b[1]);
      mma(out[2 * np + 1], a, b[2], b[3]);
    }
  }
}

// acc[16][4] (16 x 128) += A(16 x 64 from an accumulator) . T where T is a 64 x 128 smem tile
// whose rows are the reduction axis, consumed in ascending 16-wide steps.
__device__ __forceinline__ void mma_acc_tile(float acc[16][4], const float s[8][4],
                                             const bf16* tile, int g, int t) {
  const int lane = 4 * g + t;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    uint32_t a[4];
    a_from_acc(a, s, kc);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      uint32_t b[4];
      b_cols(b, tile, kc, dp, lane);
      mma(acc[2 * dp], a, b[0], b[1]);
      mma(acc[2 * dp + 1], a, b[2], b[3]);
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

// 16-byte global -> shared copy; src_bytes = 0 writes 16 zero bytes without reading `src`.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src),
               "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// Issue the copies of rows [n0, n0 + 64) of one KV head into smem tiles; rows with n >= kv_len
// are zero. The caller waits (cp.async.wait_*) and synchronizes before reading.
template <int NT>
__device__ __forceinline__ void load_kv_tile_async(bf16* ks, bf16* vs, const KvSource& src, int seq,
                                                   int kv_head, int n0, int kv_len, int tid) {
  // 64 rows x 16 chunks of 8 BF16 (16 bytes).
#pragma unroll 4
  for (int idx = tid; idx < BLOCK_N * (D / 8); idx += NT) {
    const int r = idx / (D / 8);
    const int c = (idx % (D / 8)) * 8;
    const int n = n0 + r;
    const bool valid = n < kv_len;
    const int64_t off = valid ? src.row(seq, n) * src.row_stride + kv_head * D + c : 0;
    cp_async16(ks + r * ROW + c, src.k + off, valid);
    cp_async16(vs + r * ROW + c, src.v + off, valid);
  }
}

// Copy rows [n0, n0 + 64) of one KV head into smem tiles; rows with n >= kv_len are zero.
// Complete for this thread on return; the caller synchronizes before other threads read.
template <int NT>
__device__ __forceinline__ void load_kv_tile(bf16* ks, bf16* vs, const KvSource& src, int seq,
                                             int kv_head, int n0, int kv_len, int tid) {
  load_kv_tile_async<NT>(ks, vs, src, seq, kv_head, n0, kv_len, tid);
  cp_async_wait_all();
}

// Copy 64 token rows of one head of a [T, H, D] tensor into a smem tile (zero past `limit`).
template <int NT>
__device__ __forceinline__ void load_rows(bf16* dst, const bf16* src, int64_t tok0, int head,
                                          int heads, int count, int tid) {
#pragma unroll 4
  for (int idx = tid; idx < 64 * (D / 8); idx += NT) {
    const int r = idx / (D / 8);
    const int c = (idx % (D / 8)) * 8;
    const bool valid = r < count;
    cp_async16(dst + r * ROW + c, src + (valid ? ((tok0 + r) * heads + head) * D + c : 0), valid);
  }
  cp_async_wait_all();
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

// Mask and scale of one 64-key block (contract section 4, step 2): x = visible ? x * scale_log2 : -inf.
// `x` holds the raw S = q . k^T tile (mma accumulator layout: rows g, g + 8; columns
// 8 nt + 2 t + {0, 1}).
__device__ __forceinline__ void mask_scale(float x[8][4], int n0, int kv_len, const int qpos[2],
                                           float scale_log2, int t, bool local) {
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
}

// The online-softmax update of one 64-key block on a masked, scaled tile `x` (contract section 4,
// step 2); `pv(acc, p)` performs acc' = MMA(B(p), v, acc) for the block's V tile.
// `spill` is this thread's smem slot, consecutive values SLOT floats apart.
template <int SLOT, class PV>
__device__ __forceinline__ void softmax_update(ChunkState& st, float x[8][4], float* spill,
                                               PV&& pv) {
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
      for (int e = 0; e < 4; ++e) spill[(dt * 4 + e) * SLOT] = st.acc[dt][e];
    }
  }
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) st.acc[dt][e] = fmul(st.acc[dt][e], alpha[e >> 1]);
  }
  pv(st.acc, x);
  if (any_empty) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (empty[e >> 1]) st.acc[dt][e] = spill[(dt * 4 + e) * SLOT];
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

// One 64-key block of the online softmax (contract section 4, step 2) on the raw S tile `x`.
template <int SLOT, class PV>
__device__ __forceinline__ void softmax_step(ChunkState& st, float x[8][4], float* spill, int n0,
                                             int kv_len, const int qpos[2], float scale_log2,
                                             int t, bool local, PV&& pv) {
  mask_scale(x, n0, kv_len, qpos, scale_log2, t, local);
  softmax_update<SLOT>(st, x, spill, pv);
}

// One warp, 16 rows: S and PV with mma.sync from smem tiles (pitch ROW).
__device__ __forceinline__ void softmax_block(ChunkState& st, const uint32_t qa[8][4],
                                              const bf16* ks, const bf16* vs, float* spill,
                                              int n0, int kv_len, const int qpos[2],
                                              float scale_log2, int g, int t, bool local) {
  float x[8][4];
  mma_rows_tile(x, qa, ks, g, t);
  softmax_step<32>(st, x, spill, n0, kv_len, qpos, scale_log2, t, local,
                   [&](float acc[16][4], const float pr[8][4]) { mma_acc_tile(acc, pr, vs, g, t); });
}

// Running state merge (contract section 4, step 3). The running accumulator lives in a
// per-thread smem slot `run` (64 floats, stride SLOT), m/l in registers.
template <int SLOT = 32>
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
        const float old = run[(dt * 4 + e) * SLOT];
        const float merged = fadd(fmul(old, a), fmul(c.acc[dt][e], b));
        run[(dt * 4 + e) * SLOT] = chunk_empty ? old : (prev_empty ? c.acc[dt][e] : merged);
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

// store_pair's gate load for the SM90 forward epilogue (wg::fwd_gate_epilogue loads every gate
// pair of its rows before the first store) through the read-only path: the kernel never writes
// gate. store_pair itself stays as it is for the decode merge and the mma.sync forward.
__device__ __forceinline__ __nv_bfloat162 load_gate_pair(const bf16* __restrict__ gate,
                                                         int64_t off) {
  return __ldg(reinterpret_cast<const __nv_bfloat162*>(gate + off));
}

__device__ __forceinline__ float lse2_of(float m, float l) {
  return l > 0.0f ? fadd(m, lg2(l)) : NEG_INF;
}

// Monolithic schedule: one CTA (FWD_WARPS warps, 16 query rows each, one head) per
// (tile, head, seq). Key blocks are streamed through a FWD_STAGES-deep cp.async ring shared by the
// warps; chunks are evaluated in order and merged into a running state kept in smem.
// Schedule-only choices (bytes are unchanged, contract section 4): the CTA starts at the first
// key block any of its rows can see (earlier blocks of that chunk are empty for every row, which
// leaves the chunk state unchanged), and a warp skips a block in which none of its 16 rows has a
// visible key (the same no-op by selection). Heavy (late) tiles are scheduled first.
constexpr int FWD_WARPS = 8;
constexpr int FWD_ROWS = 16 * FWD_WARPS;
constexpr int FWD_STAGES = 2;

__global__ void __launch_bounds__(32 * FWD_WARPS, 1) fwd_monolithic_kernel(FwdParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* kv_ring = reinterpret_cast<bf16*>(smem_raw);  // [FWD_STAGES][K, V][BLOCK_N * ROW]
  float* run_all = reinterpret_cast<float*>(kv_ring + FWD_STAGES * 2 * BLOCK_N * ROW);  // [warps][64][32]
  float* spill_all = run_all + FWD_WARPS * 64 * 32;  // [warps][64][32]

  const int tile = gridDim.x - 1 - blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int start_m = tile * FWD_ROWS;
  if (start_m >= q_len) return;
  const int kv_len = p.seqlen_k[seq];
  const int kv_head = head / p.heads.group;
  float* run = run_all + warp * (64 * 32) + lane;
  float* spill = spill_all + warp * (64 * 32) + lane;

  int qpos[2];
  int64_t tok[2];
  bool valid[2];
  // Union of the visible key intervals of this thread's rows (consecutive positions, so the
  // warp's union is one interval too).
  int lo = INT_MAX, hi = -1;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = start_m + warp * 16 + g + 8 * r;
    valid[r] = i < q_len;
    tok[r] = static_cast<int64_t>(q_start) + i;
    qpos[r] = valid[r] ? kv_len - q_len + i : -1;
    if (valid[r]) {
      lo = min(lo, p.local ? max(qpos[r] - LOCAL_WINDOW + 1, 0) : 0);
      hi = max(hi, qpos[r]);
    }
  }
  const int warp_lo = __reduce_min_sync(0xffffffffu, lo);
  const int warp_hi = __reduce_max_sync(0xffffffffu, hi);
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
  const int tile_kv_end = min(kv_len, kv_len - q_len + start_m + FWD_ROWS);
  const int first_key = p.local ? max(kv_len - q_len + start_m - LOCAL_WINDOW + 1, 0) : 0;
  const int first_block = (first_key / BLOCK_N) * BLOCK_N;
  const int nblocks = tile_kv_end > first_block ? (tile_kv_end - first_block + BLOCK_N - 1) / BLOCK_N : 0;
  float run_m[2] = {NEG_INF, NEG_INF}, run_l[2] = {0.0f, 0.0f};
  for (int i = 0; i < 64; ++i) run[i * 32] = 0.0f;
  ChunkState st;
  st.reset();
  if (nblocks > 0) {
    load_kv_tile_async<32 * FWD_WARPS>(kv_ring, kv_ring + BLOCK_N * ROW, p.kv, seq, kv_head,
                                       first_block, kv_len, tid);
  }
  cp_async_commit();
  for (int b = 0; b < nblocks; ++b) {
    const int n0 = first_block + b * BLOCK_N;
    if (b + 1 < nblocks) {
      bf16* nk = kv_ring + ((b + 1) % FWD_STAGES) * 2 * BLOCK_N * ROW;
      load_kv_tile_async<32 * FWD_WARPS>(nk, nk + BLOCK_N * ROW, p.kv, seq, kv_head, n0 + BLOCK_N,
                                         kv_len, tid);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    const bf16* ks = kv_ring + (b % FWD_STAGES) * 2 * BLOCK_N * ROW;
    const bf16* vs = ks + BLOCK_N * ROW;
    // Chunk boundaries stay aligned to absolute key 0.
    if (b > 0 && n0 % CHUNK_KV == 0) st.reset();
    if (n0 <= warp_hi && n0 + BLOCK_N - 1 >= warp_lo) {
      softmax_block(st, qa, ks, vs, spill, n0, kv_len, qpos, p.scale_log2, g, t, p.local);
    }
    if (b + 1 == nblocks || (n0 + BLOCK_N) % CHUNK_KV == 0) merge_into(run_m, run_l, run, st);
    __syncthreads();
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

// SM90 monolithic schedule (sm_90a builds; same bytes as fwd_monolithic_kernel). One CTA = two
// consumer warpgroups x 64 query rows of one head per (tile, head, seq) plus one producer warp.
// Per 64-key block a consumer warpgroup computes
//   S = Q . K^T  with 8 wgmma.m64n64k16 (Q and K K-major in smem, 128B swizzle) onto C = +0, and
//   acc' = B(p) . V + acc * alpha  with 4 wgmma.m64n128k16 (P from registers, V MN-major),
// which are the ascending-k16 chains of the mma.sync tiles above (contract section 3): every
// element of S and of acc' sees the same products in the same order. The fragments that a thread
// holds for its rows g, g + 8 of warp w (rows 16 w' + g, w' = w mod 4) are the mma.sync
// fragments, so the softmax_step code (mask_scale + softmax_update) and merge_into run unchanged.
// Key blocks are streamed through a 2-deep ring filled by the producer warp (cp.async, completion
// tracked by the stage's `full` mbarrier); each consumer warpgroup releases a stage through its
// `empty` mbarrier, so the two warpgroups run up to one stage apart and there is no per-block CTA
// barrier (schedule only: no row's chain changes). Block skipping is per warpgroup, and interior
// blocks (every element visible) skip the per-element mask.
namespace wg {

constexpr int GROUPS = 2;
constexpr int ROWS = 64 * GROUPS;
constexpr int CONSUMERS = 128 * GROUPS;        // consumer threads (warps 0 .. 4 GROUPS - 1)
constexpr int PRODUCER_WARP = CONSUMERS / 32;  // the last warp loads K/V
constexpr int THREADS = CONSUMERS + 32;
constexpr int STAGES = 2;
constexpr int TILE_BYTES = 64 * D * 2;  // [2 halves of 64 columns][64 rows][128 B], swizzled

struct alignas(1024) Smem {
  uint8_t q[GROUPS][TILE_BYTES];
  uint8_t kv[STAGES][2][TILE_BYTES];
  float run[64][CONSUMERS];
  float spill[64][CONSUMERS];
  int lo[4 * GROUPS], hi[4 * GROUPS];
  int qmin[4 * GROUPS];    // per warp: min qpos over its 16 rows (invalid rows count as -1)
  uint64_t full[STAGES];   // producer -> consumers: block's K/V copies landed (32 async arrivals)
  uint64_t empty[STAGES];  // consumers -> producer: stage read by both warpgroups (GROUPS arrivals)
};
constexpr size_t kSmemBytes = sizeof(Smem) + 1024;  // + alignment slack of the dynamic base
static_assert(kSmemBytes <= 232448, "wg::Smem exceeds the 227 KB opt-in limit");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
constexpr int SLOT = CONSUMERS;  // stride of a thread's run/spill slots (floats)

// Byte offset of 16-byte chunk c (0..15) of row r in a swizzled 64-row tile.
__device__ __forceinline__ uint32_t swz(int r, int c) {
  return (c >> 3) * 8192 + r * 128 + (((c & 7) ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>((lbo & 0x3FFFF) >> 4) << 16;
  d |= static_cast<uint64_t>((sbo & 0x3FFFF) >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;  // 128-byte swizzle
  return d;
}

__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}

// CTA-scope mbarrier primitives (default .release / .acquire semantics, no cluster scope).
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// Wait until the phase of parity `parity` has completed.
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "RLK_GA_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra RLK_GA_DONE;\n\t"
      "bra RLK_GA_WAIT;\n\t"
      "RLK_GA_DONE:\n\t"
      "}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// One arrival on `bar` once all prior cp.async of this thread have completed (counted in the
// barrier's expected arrivals: .noinc).
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// Named barrier of the 128 threads of one consumer warpgroup (id 0 is __syncthreads).
__device__ __forceinline__ void group_sync(int grp) {
  asm volatile("bar.sync %0, 128;" ::"r"(1 + grp) : "memory");
}

#define RLK_WG_F8(a, i)                                                                       \
  "+f"(a[i][0]), "+f"(a[i][1]), "+f"(a[i][2]), "+f"(a[i][3]), "+f"(a[i + 1][0]),            \
      "+f"(a[i + 1][1]), "+f"(a[i + 1][2]), "+f"(a[i + 1][3])

// x += Q . K^T over one k16 step; x[nt] is the 8-column tile nt (mma.sync accumulator layout).
__device__ __forceinline__ void wgmma_s(float x[8][4], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : RLK_WG_F8(x, 0), RLK_WG_F8(x, 2), RLK_WG_F8(x, 4), RLK_WG_F8(x, 6)
      : "l"(da), "l"(db));
}

// acc += P . V over one k16 step: P (A fragment) from registers, V MN-major (tnspB = 1).
__device__ __forceinline__ void wgmma_pv(float acc[16][4], const uint32_t a[4], uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,"
      "%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      " {%64,%65,%66,%67}, %68, 1, 1, 1, 1;\n"
      : RLK_WG_F8(acc, 0), RLK_WG_F8(acc, 2), RLK_WG_F8(acc, 4), RLK_WG_F8(acc, 6),
        RLK_WG_F8(acc, 8), RLK_WG_F8(acc, 10), RLK_WG_F8(acc, 12), RLK_WG_F8(acc, 14)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#undef RLK_WG_F8

// Swizzled K and V tiles of rows [n0, n0 + 64) of one KV head (zero past kv_len); all NT threads.
// kh / vh = the head's K / V base and kv_row0 = kv_start[seq] (contiguous layout only) are
// loop-invariant and hoisted by the caller; paged rows resolve through KvSource::row as before.
// (bwd_delta_dq_kernel's loader; fwd_wgmma_kernel loads through its producer warp, produce_kv.)
template <int NT>
__device__ __forceinline__ void load_kv(uint8_t* kt, uint8_t* vt, const KvSource& src,
                                        const bf16* kh, const bf16* vh, int64_t kv_row0, int seq,
                                        int n0, int kv_len, int tid) {
  static_assert((64 * (D / 8)) % NT == 0, "load_kv: NT must divide the tile's 16-byte chunks");
#pragma unroll
  for (int i = 0; i < 64 * (D / 8) / NT; ++i) {
    const int idx = tid + i * NT;
    const int r = idx / (D / 8), c = idx % (D / 8);
    const int n = n0 + r;
    const bool valid = n < kv_len;
    const int64_t off =
        valid ? (src.paged ? src.row(seq, n) : kv_row0 + n) * src.row_stride + c * 8 : 0;
    cp_async16(kt + swz(r, c), kh + off, valid);
    cp_async16(vt + swz(r, c), vh + off, valid);
  }
}

// Producer warp. KvSource::row resolved once per 16-row page of the key block at n0: page_row[pg]
// is the cache row of key n0 + 16 pg (contiguous layout: kv_row0 + n with kv_row0 = kv_start[seq],
// hoisted by the caller). Only pages holding a key below kv_len are looked up, i.e. exactly the
// block-table entries KvSource::row reads.
__device__ __forceinline__ void resolve_pages(int64_t page_row[4], const KvSource& src, int seq,
                                              int n0, int kv_len, int64_t kv_row0) {
  static_assert(BLOCK_N == 4 * PAGE, "the producer resolves four pages per key block");
#pragma unroll
  for (int pg = 0; pg < 4; ++pg) {
    const int n = n0 + pg * PAGE;
    if (src.paged) {
      page_row[pg] = n < kv_len
                         ? static_cast<int64_t>(src.block_table[seq * src.bt_stride + n / PAGE]) * PAGE
                         : 0;
    } else {
      page_row[pg] = kv_row0 + n;
    }
  }
}

// 16-byte global -> shared copy of a row known to be below kv_len (src-size 16).
__device__ __forceinline__ void cp_async16_all(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

// Producer warp: swizzled K and V tiles of rows [n0, n0 + 64) of one KV head, zero past kv_len, the
// same bytes at the same smem offsets as load_kv. load_kv's argument list with the hoisted head
// bases kh / vh; (kv_row0, seq) enter through page_row (resolve_pages, one block ahead). Lane l
// copies 16-byte chunk l % 16 of rows r = l / 16 + 2 i (i = 8 pg + j: page pg, page row
// l / 16 + 2 j).
__device__ __forceinline__ void produce_kv(uint8_t* kt, uint8_t* vt, const KvSource& src,
                                           const bf16* kh, const bf16* vh,
                                           const int64_t page_row[4], int n0, int kv_len,
                                           int lane) {
  const int c = lane % 16, h = lane / 16;
  if (n0 + BLOCK_N <= kv_len) {
    // Every row is valid: one source pointer per page, rows r and r + 2 are `step` bytes apart.
    const uint32_t step = static_cast<uint32_t>(src.row_stride) * 2u * sizeof(bf16);
#pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int64_t off = (page_row[pg] + h) * src.row_stride + c * 8;
      const char* kp = reinterpret_cast<const char*>(kh + off);
      const char* vp = reinterpret_cast<const char*>(vh + off);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = h + 2 * (8 * pg + j);
        cp_async16_all(kt + swz(r, c), kp + j * step);
        cp_async16_all(vt + swz(r, c), vp + j * step);
      }
    }
    return;
  }
  // Last (partial) block of the sequence: rows past kv_len are zero-filled without a read.
#pragma unroll
  for (int i = 0; i < BLOCK_N / 2; ++i) {
    const int r = h + 2 * i;  // page r / 16 = i / 8, page row r % 16 = h + 2 (i % 8)
    const bool valid = n0 + r < kv_len;
    const int64_t off = valid ? (page_row[i / 8] + (h + 2 * (i % 8))) * src.row_stride + c * 8 : 0;
    cp_async16(kt + swz(r, c), kh + off, valid);
    cp_async16(vt + swz(r, c), vh + off, valid);
  }
}

// L2 prefetch hint for the cache line holding `ptr` (nothing is loaded into the SM; no fault path).
__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
}

// Branch-free copy of the fast path ptxas emits for div.rn.ftz.f32 a, b on sm_90a (SASS: MUFU.RCP
// b; FCHK a, b; FFMA -b*r0+1; FFMA r0*e+r0; FFMA a*r+RZ; FFMA -b*q+a; FFMA r*rem+q; slow-path CALL
// when FCHK flags), without the FCHK / BSSY / CALL region per element. rcp_ref(b) is the
// reciprocal of that sequence (one per divisor, so one per row for o = acc / l); div_fast(a, b, r)
// is the rest. Where the operands lie in the ranges below, div_fast(a, b, rcp_ref(b)) equals
// div.rn.ftz.f32 a, b bitwise (exhaustive SM90 check: v2/logs/i3-v6/divcheck/); outside them
// fwd_gate_epilogue recomputes the warp's elements with fdiv / sigmoid_c.
__device__ __forceinline__ float rcp_ref(float b) {
  float r0, e, r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(b));
  asm("fma.rn.f32 %0, %1, %2, 0f3F800000;" : "=f"(e) : "f"(-b), "f"(r0));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r) : "f"(r0), "f"(e));
  return r;
}

__device__ __forceinline__ float div_fast(float a, float b, float r) {
  float q, rem, q1;
  asm("fma.rn.f32 %0, %1, %2, 0f00000000;" : "=f"(q) : "f"(a), "f"(r));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rem) : "f"(-b), "f"(q), "f"(a));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q1) : "f"(r), "f"(rem), "f"(q));
  return q1;
}

// 1 / b through the same fast path for r = rcp_ref(b) > 0: div_fast(1, b, r) computes q = 1 r + 0,
// which is r itself, so the first FFMA is dropped (the same bytes).
__device__ __forceinline__ float recip_fast(float b, float r) {
  float rem, q1;
  asm("fma.rn.f32 %0, %1, %2, 0f3F800000;" : "=f"(rem) : "f"(-b), "f"(r));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(q1) : "f"(r), "f"(rem));
  return q1;
}

// Operand ranges of the fast path (conservative: normal operands, normal quotient, exact FFMA
// remainder): o = acc / l needs kDivA_LO <= |acc| < kDivA_HI and kDivL_LO <= l < kDivL_HI; the
// sigmoid's 1 / b with b = 1 + ex2(-g log2e) >= 1 by construction (ex2.approx.ftz is >= +0 or NaN)
// needs b < kSigB_HI. The thread folds its operands into NaN-propagating maxima (and a minimum of
// |acc|), so a NaN or infinite operand fails the test as well.
constexpr float kDivA_LO = 0x1p-64f, kDivA_HI = 0x1p64f;
constexpr float kDivL_LO = 0x1p-1f, kDivL_HI = 0x1p32f;
constexpr float kSigB_HI = 0x1p96f;

// max(m, x), NaN if either operand is NaN (max.f32 / fmaxf would drop a NaN operand).
__device__ __forceinline__ float max_nan(float m, float x) {
  float y;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(y) : "f"(m), "f"(x));
  return y;
}

// Fold of one o operand into the row's |acc| maximum (NaN-propagating) and minimum.
__device__ __forceinline__ void fold_acc(float& amax, float& amin, float a) {
  amax = max_nan(amax, fabsf(a));
  amin = fminf(amin, fabsf(a));
}

// The row's fast-path test: l and every folded operand inside the ranges above (folds start at
// amax = 0, amin = kDivA_HI, bmax = 1).
__device__ __forceinline__ bool fast_path_ok(float l, float amax, float amin, float bmax) {
  return l >= kDivL_LO && l < kDivL_HI && amax < kDivA_HI && amin >= kDivA_LO && bmax < kSigB_HI;
}

// F(x) of the low / high BF16 of a packed pair (the BF16 bits are the top 16 bits of the FP32
// value, so these are exactly bf(v.x) / bf(v.y)); one shift / mask each.
__device__ __forceinline__ uint32_t pair_bits(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// sigmoid_c(g, log2e) through the fast path; folds its divisor into bmax.
__device__ __forceinline__ float sigmoid_fast(float g, float log2e, float& bmax) {
  const float b = fadd(1.0f, ex2(fmul(-g, log2e)));
  bmax = max_nan(bmax, b);
  return recip_fast(b, rcp_ref(b));
}

// Epilogue of the monolithic schedule for the thread's two rows, store_pair's formula and rounding:
// o = (l > 0) ? div_rn(acc, l) + 0 : 0; O_b = B(o); y = B(F(O_b) * sigmoid(g)). All 32 gate pairs
// are read first through the read-only path (y / ob are fresh outputs). Then, per row, every o and
// sigmoid division runs through the branch-free fast path (one reciprocal of l per row); if any
// lane of the warp has a valid row with an operand outside the fast-path ranges (which includes
// l <= 0), the whole warp recomputes that row with store_pair's fdiv / sigmoid_c (warp-uniform; every
// wgmma has retired). Stores are for valid rows only. row_off[r] = element offset of column 2 t of
// row r (an invalid row points at a valid row of the sequence, so every gate load is in bounds); the
// pair of 8-column tile dt sits at row_off[r] + 8 dt.
__device__ __forceinline__ void fwd_gate_epilogue(const bf16* __restrict__ gate,
                                                  bf16* __restrict__ y, bf16* __restrict__ ob,
                                                  bool save_aux, float log2e,
                                                  const int64_t row_off[2], const bool valid[2],
                                                  const float* run, const float run_l[2]) {
  __nv_bfloat162 gv[2][16];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) gv[r][dt] = load_gate_pair(gate, row_off[r] + 8 * dt);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float l = run_l[r];
    const float rl = rcp_ref(l);
    // Two partial folds per quantity (even / odd column), so each chain is 16 deep.
    float amax[2] = {0.0f, 0.0f}, amin[2] = {kDivA_HI, kDivA_HI}, bmax[2] = {1.0f, 1.0f};
    __nv_bfloat162 ov[16], yv[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const float a0 = run[(dt * 4 + 2 * r) * SLOT], a1 = run[(dt * 4 + 2 * r + 1) * SLOT];
      fold_acc(amax[0], amin[0], a0);
      fold_acc(amax[1], amin[1], a1);
      ov[dt] = __floats2bfloat162_rn(fadd(div_fast(a0, l, rl), 0.0f),
                                     fadd(div_fast(a1, l, rl), 0.0f));
      const uint32_t gb = pair_bits(gv[r][dt]), ob_bits = pair_bits(ov[dt]);
      const float s0 = sigmoid_fast(bf_lo(gb), log2e, bmax[0]);
      const float s1 = sigmoid_fast(bf_hi(gb), log2e, bmax[1]);
      yv[dt] = __floats2bfloat162_rn(fmul(bf_lo(ob_bits), s0), fmul(bf_hi(ob_bits), s1));
    }
    const bool ok = fast_path_ok(l, max_nan(amax[0], amax[1]), fminf(amin[0], amin[1]),
                                 max_nan(bmax[0], bmax[1]));
    if (__any_sync(0xffffffffu, valid[r] && !ok)) {
      const bool nonempty = l > 0.0f;
      const float l_div = nonempty ? l : 1.0f;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const float a0 = run[(dt * 4 + 2 * r) * SLOT], a1 = run[(dt * 4 + 2 * r + 1) * SLOT];
        const float o0 = nonempty ? fadd(fdiv(a0, l_div), 0.0f) : 0.0f;
        const float o1 = nonempty ? fadd(fdiv(a1, l_div), 0.0f) : 0.0f;
        ov[dt].x = __float2bfloat16_rn(o0);
        ov[dt].y = __float2bfloat16_rn(o1);
        const float s0 = sigmoid_c(bf(gv[r][dt].x), log2e);
        const float s1 = sigmoid_c(bf(gv[r][dt].y), log2e);
        yv[dt].x = __float2bfloat16_rn(fmul(bf(ov[dt].x), s0));
        yv[dt].y = __float2bfloat16_rn(fmul(bf(ov[dt].y), s1));
      }
    }
    if (valid[r]) {
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        *reinterpret_cast<__nv_bfloat162*>(y + row_off[r] + 8 * dt) = yv[dt];
        if (save_aux) *reinterpret_cast<__nv_bfloat162*>(ob + row_off[r] + 8 * dt) = ov[dt];
      }
    }
  }
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

__global__ void __launch_bounds__(THREADS, 1) fwd_wgmma_kernel(FwdParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ unsigned char wg_smem_raw[];
  // 1024-byte aligned base (128B-swizzle atoms), padded by pointer arithmetic on the __shared__
  // array rather than through an integer cast, so the compiler keeps the shared address space and
  // the per-thread run / spill slots compile to LDS / STS instead of generic LD.E / ST.E.
  Smem& sm = *reinterpret_cast<Smem*>(wg_smem_raw + ((0u - smem_u32(wg_smem_raw)) & 1023u));
  const int tile = gridDim.x - 1 - blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x;
  // Warp index broadcast from lane 0, so ptxas sees the role split as warp-uniform.
  const int warp = __shfl_sync(0xffffffffu, tid / 32, 0);
  const int lane = tid % 32, g = lane / 4, t = lane % 4;
  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int start_m = tile * ROWS;
  if (start_m >= q_len) return;
  const int kv_len = p.seqlen_k[seq];
  const int kv_head = head / p.heads.group;
  const int tile_kv_end = min(kv_len, kv_len - q_len + start_m + ROWS);
  const int first_key = p.local ? max(kv_len - q_len + start_m - LOCAL_WINDOW + 1, 0) : 0;
  const int first_block = (first_key / BLOCK_N) * BLOCK_N;
  const int nblocks =
      tile_kv_end > first_block ? (tile_kv_end - first_block + BLOCK_N - 1) / BLOCK_N : 0;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&sm.full[s], 32);
      mbar_init(&sm.empty[s], GROUPS);
    }
  }
  __syncthreads();  // the only CTA-wide barrier: the producer warp leaves after its loop

  if (warp == PRODUCER_WARP) {
    // Loop invariants, loaded once: the KV head bases and the contiguous layout's first KV row of
    // the sequence (nblocks > 0 means row first_block < kv_len is read, so kv_start[seq] is read
    // exactly when a copy reads it). Block b uses stage b % 2 for the (b / 2)-th time; the first
    // use of a stage needs no release (parity 1 of a fresh barrier counts as completed). The next
    // block's page rows are resolved before the wait, off the copy path.
    const bf16* kh = p.kv.k + kv_head * D;
    const bf16* vh = p.kv.v + kv_head * D;
    const int64_t kv_row0 =
        (!p.kv.paged && nblocks > 0) ? static_cast<int64_t>(p.kv.kv_start[seq]) : 0;
    int64_t page_row[4] = {0, 0, 0, 0};
    if (nblocks > 0) resolve_pages(page_row, p.kv, seq, first_block, kv_len, kv_row0);
    for (int b = 0; b < nblocks; ++b) {
      const int s = b % STAGES;
      const int n0 = first_block + b * BLOCK_N;
      mbar_wait(&sm.empty[s], ((b / STAGES) & 1) ^ 1);
      produce_kv(sm.kv[s][0], sm.kv[s][1], p.kv, kh, vh, page_row, n0, kv_len, lane);
      cp_async_mbar_arrive(&sm.full[s]);
      if (b + 1 < nblocks) resolve_pages(page_row, p.kv, seq, n0 + BLOCK_N, kv_len, kv_row0);
    }
    cp_async_wait_all();
    return;
  }

  const int grp = warp / 4;
  const int gtid = tid % 128;  // thread index inside the consumer warpgroup
  {
    // L2 prefetch of the gate rows the epilogue reads: each consumer warpgroup covers its 64 rows
    // (rows < q_len) x 256 B, one prefetch per 32-byte sector, ROWS * kSectors / CONSUMERS per
    // thread. A cache hint: no data or arithmetic change.
    constexpr int kSectors = D * static_cast<int>(sizeof(bf16)) / 32;  // 8 per row
    constexpr int kPerThread = ROWS * kSectors / CONSUMERS;
    static_assert(kPerThread * 128 == 64 * kSectors, "prefetch covers the warpgroup's 64 rows");
    const bf16* gate_head = p.gate + head * D;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
      const int idx = gtid + k * 128;
      const int i = start_m + grp * 64 + idx / kSectors;
      if (i < q_len) {
        prefetch_l2(gate_head + (static_cast<int64_t>(q_start) + i) * (p.heads.q * D) +
                    (idx % kSectors) * 16);
      }
    }
  }
  float* run = &sm.run[0][tid];
  float* spill = &sm.spill[0][tid];

  // Q rows of this warpgroup (zero past q_len) -> its swizzled tile.
#pragma unroll
  for (int i = 0; i < 64 * (D / 8) / 128; ++i) {
    const int idx = gtid + i * 128;
    const int r = idx / (D / 8), c = idx % (D / 8);
    const int row = start_m + grp * 64 + r;
    const bool valid = row < q_len;
    const int64_t off =
        valid ? ((static_cast<int64_t>(q_start) + row) * p.heads.q + head) * D + c * 8 : 0;
    cp_async16(&sm.q[grp][0] + swz(r, c), p.q + off, valid);
  }

  int qpos[2];
  int64_t tok[2];
  bool valid[2];
  int lo = INT_MAX, hi = -1;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = start_m + warp * 16 + g + 8 * r;
    valid[r] = i < q_len;
    tok[r] = static_cast<int64_t>(q_start) + i;
    qpos[r] = valid[r] ? kv_len - q_len + i : -1;
    if (valid[r]) {
      lo = min(lo, p.local ? max(qpos[r] - LOCAL_WINDOW + 1, 0) : 0);
      hi = max(hi, qpos[r]);
    }
  }
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  const int qmin = __reduce_min_sync(0xffffffffu, min(qpos[0], qpos[1]));  // invalid rows: -1
  if (lane == 0) {
    sm.lo[warp] = lo;
    sm.hi[warp] = hi;
    sm.qmin[warp] = qmin;
  }
  float run_m[2] = {NEG_INF, NEG_INF}, run_l[2] = {0.0f, 0.0f};
  for (int i = 0; i < 64; ++i) run[i * SLOT] = 0.0f;
  ChunkState st;
  st.reset();
  // Loop-invariant params, loaded once.
  const bool local = p.local;
  const float scale_log2 = p.scale_log2;
  cp_async_wait_all();
  fence_async_smem();  // generic-proxy (cp.async) Q writes -> async-proxy (wgmma) reads
  group_sync(grp);     // ... of the warpgroup's 128 threads; sm.lo / hi / qmin of its 4 warps
  // Visible key interval of the warpgroup's 64 rows, and the lowest qpos among them.
  int glo = INT_MAX, ghi = -1, gqmin = INT_MAX;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    glo = min(glo, sm.lo[4 * grp + w]);
    ghi = max(ghi, sm.hi[4 * grp + w]);
    gqmin = min(gqmin, sm.qmin[4 * grp + w]);
  }
  // Interior blocks [n0, n0 + 64): every element of the warpgroup's 64 x 64 S tile is visible,
  // i.e. n0 + 63 < kv_len, n0 + 63 <= the qpos of each of the 64 rows (so every row is valid: an
  // invalid row has qpos -1) and, for local layers, n0 > qpos - LOCAL_WINDOW for each row. There
  // mask_scale selects x * scale_log2 for every element, so the plain product gives the same bytes.
  // Every row has qpos <= kv_len - 1, so the kv_len bound is implied; it is kept explicit.
  const int interior_last = min(gqmin, kv_len - 1);  // interior needs n0 + 63 <= interior_last
  const int interior_first = local ? ghi - LOCAL_WINDOW + 1 : INT_MIN;  // and n0 >= interior_first
  const uint32_t q_base = smem_u32(&sm.q[grp][0]);
  for (int b = 0; b < nblocks; ++b) {
    const int n0 = first_block + b * BLOCK_N;
    const int s0 = b % STAGES;
    mbar_wait(&sm.full[s0], (b / STAGES) & 1);
    fence_async_smem();  // generic-proxy (cp.async) K/V writes -> async-proxy (wgmma) reads
    const uint32_t k_base = smem_u32(&sm.kv[s0][0][0]);
    const uint32_t v_base = smem_u32(&sm.kv[s0][1][0]);
    if (n0 <= ghi && n0 + BLOCK_N - 1 >= glo) {
      const bool interior = n0 + BLOCK_N - 1 <= interior_last && n0 >= interior_first;
      float x[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) x[nt][0] = x[nt][1] = x[nt][2] = x[nt][3] = 0.0f;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        // k16 step kk: columns 16 kk .. 16 kk + 15 (half kk / 4, 32-byte column offset).
        const uint32_t off = (kk >> 2) * 8192 + (kk & 3) * 32;
        wgmma_s(x, desc_sw128(q_base + off, 16, 1024), desc_sw128(k_base + off, 16, 1024));
      }
      wg_commit();
      wg_wait0();
      // Warpgroup-uniform ALU-only branch between the S wait and the PV issue (no wgmma inside).
      if (interior) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) x[nt][e] = fmul(x[nt][e], scale_log2);
        }
      } else {
        mask_scale(x, n0, kv_len, qpos, scale_log2, t, local);
      }
      softmax_update<SLOT>(st, x, spill, [&](float acc[16][4], const float pr[8][4]) {
        uint32_t a[4][4];
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) a_from_acc(a[kc], pr, kc);
        wg_fence();
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          // keys 16 kc .. 16 kc + 15: rows 16 kc.. of both V halves.
          wgmma_pv(acc, a[kc], desc_sw128(v_base + kc * 2048, 8192, 1024));
        }
        wg_commit();
        wg_wait0();
      });
    } else {
      // No wgmma of this warpgroup read the stage; make sure all four of its warps have passed the
      // full wait above before the stage is released (a lapped warp would misread the parity).
      group_sync(grp);
    }
    // Every read of stage s0 by this warpgroup was a wgmma that has completed (PV wait_group 0
    // above). A warpgroup-collective wgmma cannot run before all four warps issued it, i.e. passed
    // the full wait, so one arrival per warpgroup releases the stage (empty[] expects GROUPS).
    if (gtid == 0) mbar_arrive(&sm.empty[s0]);
    if (b + 1 == nblocks || (n0 + BLOCK_N) % CHUNK_KV == 0) {
      merge_into<SLOT>(run_m, run_l, run, st);
      // Chunk boundaries stay aligned to absolute key 0: block b + 1 (if any) starts at a multiple
      // of CHUNK_KV, which is where the loop head used to reset (b > 0 && n0 % CHUNK_KV == 0).
      if (b + 1 < nblocks) st.reset();
    }
  }
  // Epilogue row offsets; an invalid row (i >= q_len) points at the sequence's last row, which this
  // CTA has (start_m < q_len), so its gate loads stay in bounds; it stores nothing.
  int64_t row_off[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int64_t tok_ld = valid[r] ? tok[r] : static_cast<int64_t>(q_start) + q_len - 1;
    row_off[r] = tok_ld * (p.heads.q * D) + head * D + 2 * t;
  }
  fwd_gate_epilogue(p.gate, p.y, p.ob, p.save_aux, p.log2e, row_off, valid, run, run_l);
  if (p.save_aux && t == 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (valid[r]) {
        p.lse[static_cast<int64_t>(head) * p.total_q + tok[r]] = lse2_of(run_m[r], run_l[r]);
      }
    }
  }
#else
  __trap();  // not built for sm_90a: the host never selects this kernel (wgmma_available)
#endif
}

}  // namespace wg

// Split schedule (single-token decode): one CTA of SPLIT_WARPS warps per (chunk, kv head, seq); the
// 16 rows are the group's Q heads of the sequence's one query token. Writes the unnormalized chunk
// state. Blocks of the chunk with no visible key for any row (left of a local window, right of the
// last query) are not loaded: they leave the chunk state unchanged (contract section 4).
//
// The chunk's visible blocks b = 0 .. nblocks - 1 run in two phases (schedule only, same bytes):
//  1. in round j, warp w computes S_b = Q . K_b^T (the mma_rows_tile chain) and its mask / scale for
//     block b = w + SPLIT_WARPS j and publishes the row maxima. After the round's barrier the warp
//     rebuilds the m prefix m_b = (rowmax_b == -inf) ? m_{b-1} : max(m_{b-1}, rowmax_b) (softmax_step's
//     st.m update; it needs blocks 0 .. b only) and evaluates m_safe_b, alpha_b = ex2(m_{b-1} -
//     m_safe_b), p_b = ex2(x - m_safe_b) and l_blk_b = fold64(p_b): the values softmax_step computes
//     for block b. B(p_b) is published as mma A fragments (a_from_acc), alpha_b and l_blk_b as floats.
//  2. warp w owns head-dim columns [32 w, 32 w + 32): for b ascending, acc = acc * alpha_b and
//     acc' = MMA(B(p_b), V_b[:, 32 w ..], acc) over the four k16 steps in ascending order (the
//     mma_acc_tile chain restricted to the warp's n tiles); rows with an empty block keep their old
//     accumulator by selection. The l chain l = empty ? l : l * alpha + l_blk runs in one warp.
// Every output element therefore sees the same products in the same order as the one-warp
// online softmax (splitting n tiles across warps changes no element's chain).
// K tiles (phase 1) and then V tiles (phase 2) stream through one SPLIT_RING-deep cp.async ring that
// all threads fill; the chunk's page rows are resolved once into shared memory.
constexpr int SPLIT_WARPS = 4;
constexpr int SPLIT_THREADS = 32 * SPLIT_WARPS;
constexpr int SPLIT_BLOCKS = CHUNK_KV / BLOCK_N;  // 8 key blocks per chunk
constexpr int SPLIT_RING = 5;
constexpr int SPLIT_PAGES = CHUNK_KV / PAGE;  // 32 page rows per chunk
constexpr int SPLIT_TILE = BLOCK_N * ROW;  // BF16 elements of one K or V tile
static_assert(SPLIT_BLOCKS == 2 * SPLIT_WARPS, "phase 1 gives every warp two key blocks");
static_assert(SPLIT_WARPS * 32 == D, "phase 2 gives every warp 32 head-dim columns");
static_assert(SPLIT_RING >= SPLIT_WARPS + 1, "phase 1 needs SPLIT_WARPS resident K tiles");
// ring | P fragments [blocks][k16 step][lane] | row max, alpha, l_blk [blocks][16] | page rows
constexpr size_t kSplitSmemBytes = SPLIT_RING * SPLIT_TILE * sizeof(bf16) +
                                   SPLIT_BLOCKS * 4 * 32 * sizeof(uint4) +
                                   3 * SPLIT_BLOCKS * 16 * sizeof(float) + SPLIT_PAGES * sizeof(int64_t);

// cp.async.wait_group with a CTA-uniform runtime count (more than SPLIT_RING - 1 waits for more).
__device__ __forceinline__ void cp_async_wait_upto(int pending) {
  if (pending <= 0) {
    cp_async_wait<0>();
  } else if (pending == 1) {
    cp_async_wait<1>();
  } else if (pending == 2) {
    cp_async_wait<2>();
  } else if (pending == 3) {
    cp_async_wait<3>();
  } else {
    cp_async_wait<4>();
  }
}
static_assert(SPLIT_RING - 1 <= 4, "cp_async_wait_upto covers counts up to 4");

__global__ void __launch_bounds__(SPLIT_THREADS, 2) fwd_split_partial_kernel(FwdParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* ring = reinterpret_cast<bf16*>(smem_raw);  // [SPLIT_RING][SPLIT_TILE]
  uint4* pfrag = reinterpret_cast<uint4*>(ring + SPLIT_RING * SPLIT_TILE);  // [blocks][4][32]
  float* rmax_s = reinterpret_cast<float*>(pfrag + SPLIT_BLOCKS * 4 * 32);  // [blocks][16]
  float* alpha_s = rmax_s + SPLIT_BLOCKS * 16;
  float* lblk_s = alpha_s + SPLIT_BLOCKS * 16;
  int64_t* prow_s = reinterpret_cast<int64_t*>(lblk_s + SPLIT_BLOCKS * 16);  // [SPLIT_PAGES]
  const int chunk = blockIdx.x, kv_head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int kv_len = p.seqlen_k[seq];
  // Compact only the scratch indices. Keep key chunks anchored at logical position zero.
  const int first = p.local ? max(kv_len - LOCAL_WINDOW, 0) / CHUNK_KV : 0;
  const int c0 = (first + chunk) * CHUNK_KV;
  if (c0 >= kv_len) return;  // CTA-uniform
  const int c1 = min(c0 + CHUNK_KV, kv_len);
  int qpos[2], head[2];
  int64_t tok[2];
  bool valid[2];
  int lo = INT_MAX, hi = -1;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = g + 8 * r;
    const int rq = row / p.heads.group;
    valid[r] = rq < q_len;
    head[r] = kv_head * p.heads.group + row % p.heads.group;
    tok[r] = static_cast<int64_t>(q_start) + rq;
    qpos[r] = valid[r] ? kv_len - q_len + rq : -1;
    if (valid[r]) {
      lo = min(lo, p.local ? max(qpos[r] - LOCAL_WINDOW + 1, 0) : 0);
      hi = max(hi, qpos[r]);
    }
  }
  // Visible keys of the 16 rows form one interval [lo, hi] (consecutive positions); every warp holds
  // the same rows, so the interval is CTA-uniform.
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  const int b0 = max(c0, (lo / BLOCK_N) * BLOCK_N);
  const int b1 = min(c1, hi + 1);
  const int nblocks = b1 > b0 ? (b1 - b0 + BLOCK_N - 1) / BLOCK_N : 0;
  // First row of each 16-key page of the loaded blocks (paged: page * PAGE; contiguous: the token row).
  if (tid < SPLIT_PAGES) {
    const int key = c0 + PAGE * tid;
    int64_t prow = 0;
    if (key >= b0 && key < b0 + nblocks * BLOCK_N && key < kv_len) {
      prow = p.kv.paged ? static_cast<int64_t>(p.kv.block_table[seq * p.kv.bt_stride + key / PAGE]) * PAGE
                        : static_cast<int64_t>(p.kv.kv_start[seq]) + key;
    }
    prow_s[tid] = prow;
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
  __syncthreads();  // prow_s

  // Tile i of the stream: K_i for i < nblocks, else V_{i - nblocks}; ring slot i % SPLIT_RING; one
  // commit group per tile, so `issued - 1 - i` groups may stay pending once tile i is needed. Tile i
  // is issued only after tile i - SPLIT_RING was consumed by every warp and a barrier passed.
  const int ntiles = 2 * nblocks;
  const int ld_row = tid / (D / 8), ld_col = (tid % (D / 8)) * 8;
  int issued = 0;
  auto issue_to = [&](int lim) {
    lim = min(lim, ntiles);
    for (; issued < lim; ++issued) {
      const int i = issued;
      const bool is_v = i >= nblocks;
      const int n0 = b0 + (is_v ? i - nblocks : i) * BLOCK_N;
      const bf16* base = (is_v ? p.kv.v : p.kv.k) + kv_head * D + ld_col;
      bf16* dst = ring + (i % SPLIT_RING) * SPLIT_TILE + ld_col;
      const int pg0 = (n0 - c0) / PAGE;
#pragma unroll
      for (int m = 0; m < BLOCK_N / PAGE; ++m) {
        const int64_t prow = prow_s[pg0 + m];
#pragma unroll
        for (int h = 0; h < PAGE / 8; ++h) {
          // 64 rows x 16 chunks of 8 BF16: thread `tid` copies rows 16 m + 8 h + ld_row.
          const int r = PAGE * m + 8 * h + ld_row;
          const bool ok = n0 + r < kv_len;
          const int64_t off = ok ? (prow + 8 * h + ld_row) * p.kv.row_stride : 0;
          cp_async16(dst + r * ROW, base + off, ok);
        }
      }
      cp_async_commit();
    }
  };
  auto wait_tile = [&](int i) { cp_async_wait_upto(issued - 1 - i); };

  // Phase 1: warp w takes blocks w and w + SPLIT_WARPS, one per round. Block b's p only needs the row
  // maxima of blocks 0 .. b, so each round finishes its blocks (1b) right after publishing them.
  issue_to(SPLIT_RING);
#pragma unroll 1  // one round body: both rounds get the same S schedule
  for (int j = 0; j < 2; ++j) {
    if (SPLIT_WARPS * j < nblocks) {  // CTA-uniform
      const int last = min(SPLIT_WARPS * j + SPLIT_WARPS, nblocks) - 1;
      wait_tile(last);
      __syncthreads();  // K tiles of this round visible
      const int b = warp + SPLIT_WARPS * j;
      float x[8][4];
      if (b < nblocks) {  // warp-uniform: S, mask / scale, row maxima
        mma_rows_tile(x, qa, ring + (b % SPLIT_RING) * SPLIT_TILE, g, t);
        const int n0 = b0 + b * BLOCK_N;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int n = n0 + 8 * nt + 2 * t + (e & 1);
            const bool visible = n < kv_len && n <= qpos[e >> 1] &&
                                 (!p.local || n > qpos[e >> 1] - LOCAL_WINDOW);
            x[nt][e] = visible ? fmul(x[nt][e], p.scale_log2) : NEG_INF;
          }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float row_max = rowmax64(x, r);
          if (t == 0) rmax_s[b * 16 + g + 8 * r] = row_max;
        }
      }
      __syncthreads();  // row maxima of blocks <= last visible; this round's ring slots are free
      issue_to(last + 1 + SPLIT_RING);
      if (b < nblocks) {  // warp-uniform 1b: m prefix, alpha, p = ex2(x - m_safe), l_blk, B(p)
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int row = g + 8 * r;
          float m = NEG_INF;  // softmax_step's st.m before block b
          for (int c = 0; c < b; ++c) {
            const float rm = rmax_s[c * 16 + row];
            const float m_next = fmaxf(m, rm);
            m = rm == NEG_INF ? m : m_next;
          }
          const float m_new = fmaxf(m, rmax_s[b * 16 + row]);
          const float m_safe = m_new == NEG_INF ? 0.0f : m_new;
          alpha[r] = ex2(fsub(m, m_safe));
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            x[nt][2 * r] = ex2(fsub(x[nt][2 * r], m_safe));
            x[nt][2 * r + 1] = ex2(fsub(x[nt][2 * r + 1], m_safe));
          }
        }
        const float l_blk[2] = {fold64(x, 0), fold64(x, 1)};
        if (t == 0) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            alpha_s[b * 16 + g + 8 * r] = alpha[r];
            lblk_s[b * 16 + g + 8 * r] = l_blk[r];
          }
        }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          uint32_t a[4];
          a_from_acc(a, x, kc);
          pfrag[(b * 4 + kc) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
        }
      }
    }
  }
  __syncthreads();  // P fragments, alpha, l_blk visible

  // Phase 2: acc[dl] is the 16 x 8 tile of head-dim columns 8 (4 warp + dl) .. + 7.
  float acc[4][4];
#pragma unroll
  for (int dl = 0; dl < 4; ++dl) acc[dl][0] = acc[dl][1] = acc[dl][2] = acc[dl][3] = 0.0f;
  for (int s = 0; s < nblocks; ++s) {
    const int i = nblocks + s;
    wait_tile(i);
    __syncthreads();  // V_s visible; every warp is done with tile i - 1
    issue_to(i + SPLIT_RING);
    const bf16* vs = ring + (i % SPLIT_RING) * SPLIT_TILE;
    float alpha[2];
    bool empty[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      alpha[r] = alpha_s[s * 16 + g + 8 * r];
      empty[r] = rmax_s[s * 16 + g + 8 * r] == NEG_INF;
    }
    float old[4][4];
#pragma unroll
    for (int dl = 0; dl < 4; ++dl) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        old[dl][e] = acc[dl][e];
        acc[dl][e] = fmul(acc[dl][e], alpha[e >> 1]);
      }
    }
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const uint4 av = pfrag[(s * 4 + kc) * 32 + lane];
      const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        uint32_t bv[4];
        b_cols(bv, vs, kc, 2 * warp + dh, lane);
        mma(acc[2 * dh], a, bv[0], bv[1]);
        mma(acc[2 * dh + 1], a, bv[2], bv[3]);
      }
    }
#pragma unroll
    for (int dl = 0; dl < 4; ++dl) {
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[dl][e] = empty[e >> 1] ? old[dl][e] : acc[dl][e];
    }
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!valid[r]) continue;
    const int row = g + 8 * r;
    const int64_t state = (static_cast<int64_t>(chunk) * p.total_q + tok[r]) * p.heads.q + head[r];
    if (warp == 0 && t == 0) {
      float m = NEG_INF, l = 0.0f;
      for (int s = 0; s < nblocks; ++s) {
        const float rm = rmax_s[s * 16 + row];
        const bool empty = rm == NEG_INF;
        const float m_new = fmaxf(m, rm);
        const float next = fadd(fmul(l, alpha_s[s * 16 + row]), lblk_s[s * 16 + row]);
        l = empty ? l : next;
        m = empty ? m : m_new;
      }
      p.pm[state] = m;
      p.pl[state] = l;
    }
#pragma unroll
    for (int dl = 0; dl < 4; ++dl) {
      const int col = 8 * (4 * warp + dl) + 2 * t;
      *reinterpret_cast<float2*>(p.pacc + state * D + col) = make_float2(acc[dl][2 * r], acc[dl][2 * r + 1]);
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

// SM90 delta + dQ (sm_90a builds; same bytes as bwd_delta_kernel followed by bwd_dq_kernel). One
// warpgroup = 64 query rows of one head per (tile, head, seq), two CTAs per SM. Q, dO and dO_lo stay
// in 128B-swizzled smem tiles for both passes; K/V blocks stream through a 2-deep cp.async ring.
// Per 64-key block, with the probe-proven operand patterns of fwd_wgmma_kernel:
//   S  = Q . K^T                     8 wgmma.m64n64k16 (SS) onto C = +0,
//   dP = dO . V^T, then dO_lo . V^T  16 wgmma.m64n64k16 (SS) on one chain from +0,
// the ascending-k16 chains of mma_rows_tile / mma_rows_tile_s, with the mma.sync fragments.
// Pass 1 runs the bwd_delta_kernel elementwise code and keeps center / dlt in registers (and writes
// them for dK/dV); pass 2 runs the bwd_dq_kernel code over the same blocks, dq += B(ds) . K and
// B(ds_lo) . K as 4 + 4 wgmma.m64n128k16 (ds from registers, K MN-major: the forward's P.V pattern,
// i.e. the mma_acc_tile chain). Every block of [first_n, end_n) has a visible key for some row of the
// tile, so wgmma issue / wait are not predicated. S and dP are two commit groups (the masks of S run
// while dP is in flight) and the dq group of block b stays in flight until block b + 1 has issued its
// S and dP. Heavy (late) tiles are scheduled first.
// Instruction trims (same schedule, same bytes): every wgmma descriptor is a low word built once
// (Q / dO / dO_lo per CTA, K / V per ring stage) plus a compile-time offset (sw128_lo / sw128_desc);
// the visibility test's invariants live in registers; interior blocks (every element visible, a
// CTA-uniform test) skip the per-element mask, and edge blocks use one unsigned range compare per
// element (bwd_probs); the row sums are fold64_bfly (fold64's tree as a lane butterfly).
namespace wg {

constexpr int BWD_THREADS = 128;

struct alignas(1024) BwdSmem {
  uint8_t q[TILE_BYTES];
  uint8_t d_o[TILE_BYTES];
  uint8_t d_o_lo[TILE_BYTES];
  uint8_t kv[STAGES][2][TILE_BYTES];
};
// No alignment slack: two CTAs per SM need 2 x (114688 + 1024 reserved) <= 228 KB. Without static
// shared memory the dynamic base is the window offset 0x400 (after the 1 KB reserved block, SASS),
// 1024-aligned as the __align__(1024) declaration requires (ptxas folds the guard in the kernel).
constexpr size_t kBwdSmemBytes = sizeof(BwdSmem);

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void wg_wait1() {
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
__device__ __forceinline__ void wg_wait2() {
  asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
}

// Order the compiler's accesses of wgmma registers against the issue / wait above.
template <int N>
__device__ __forceinline__ void fence_regs(float (&x)[N][4]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(x[i][e])::"memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(a[i][e])::"memory");
  }
}

// Swizzled tile of 64 token rows of one head of a [T, H, D] tensor (zero past `count`).
__device__ __forceinline__ void load_rows_swz(uint8_t* dst, const bf16* src, int64_t tok0, int head,
                                              int heads, int count, int tid) {
#pragma unroll
  for (int i = 0; i < 64 * (D / 8) / BWD_THREADS; ++i) {
    const int idx = tid + i * BWD_THREADS;
    const int r = idx / (D / 8), c = idx % (D / 8);
    const bool valid = r < count;
    cp_async16(dst + swz(r, c), src + (valid ? ((tok0 + r) * heads + head) * D + c * 8 : 0), valid);
  }
}

// desc_sw128(a, lbo, 1024) split into a low word (start address >> 4 | LBO >> 4 << 16) and its
// constant high word (SBO 1024 >> 4, 128-byte swizzle). Shared addresses are < 2^18 and every
// operand offset is a multiple of 16, so the 14-bit start-address field never carries into the LBO
// field: desc_sw128(a + off, lbo, 1024) == sw128_desc(sw128_lo(a, lbo) + (off >> 4)). The low word
// of each tile is built once (per CTA, or per ring stage), and every k-step descriptor is that word
// plus a compile-time offset.
__device__ __forceinline__ uint32_t sw128_lo(uint32_t saddr, uint32_t lbo) {
  return ((saddr & 0x3FFFF) >> 4) | (((lbo & 0x3FFFF) >> 4) << 16);
}
__device__ __forceinline__ uint64_t sw128_desc(uint32_t lo) {
  return (static_cast<uint64_t>((1024u >> 4) | (1u << 30)) << 32) | lo;
}

// x += A . B^T over the head dimension (8 k16 steps); a_lo / b_lo = sw128_lo(tile, 16) of two
// swizzled 64-row K-major tiles. Step kk reads columns 16 kk .. 16 kk + 15 (half kk / 4, 32-byte
// column offset).
__device__ __forceinline__ void wgmma_rows(float x[8][4], uint32_t a_lo, uint32_t b_lo) {
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const uint32_t off = ((kk >> 2) * 8192 + (kk & 3) * 32) >> 4;
    wgmma_s(x, sw128_desc(a_lo + off), sw128_desc(b_lo + off));
  }
}

// Commit group 1: S = Q . K^T; commit group 2: dP = dO . V^T + dO_lo . V^T. Both from +0.
__device__ __forceinline__ void issue_s_dp(float x[8][4], float dp[8][4], uint32_t q_lo,
                                           uint32_t do_lo, uint32_t dl_lo, uint32_t k_lo,
                                           uint32_t v_lo) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[nt][e] = dp[nt][e] = 0.0f;
  }
  wg_fence();
  wgmma_rows(x, q_lo, k_lo);
  wg_commit();
  wgmma_rows(dp, do_lo, v_lo);
  wgmma_rows(dp, dl_lo, v_lo);
  wg_commit();
}

// P of one 64-key block on the raw S tile x, the bwd_delta_kernel / bwd_dq_kernel element code:
//   visible = live && n < length && n <= row && (!local || n > row - LOCAL_WINDOW),
//   x = visible ? ex2(fsub(fmul(x, scale_log2), lse_safe)) : 0.
// Interior blocks (every row of the tile live, n0 + 63 <= start_m <= row, n0 + 63 < length and,
// local, n0 > start_m + 63 - LOCAL_WINDOW >= row - LOCAL_WINDOW) see every element, so they take
// no per-element predicate. Edge blocks: with ahead = row - n, n <= row && (!local || n > row - W)
// <=> (uint32_t) ahead < win (W local, 2^31 global; |ahead| < 2^31); a live row has row < length,
// so n < length is implied, and visible <=> (uint32_t) ahead < row_win (row_win = live ? win : 0).
// ahead = ahead0[r] - (8 nt + (e & 1)) with ahead0[r] = row - n0 - 2 t. `interior` is uniform over
// the CTA (one warpgroup), and the branch holds ALU code only.
__device__ __forceinline__ void bwd_probs(float x[8][4], bool interior, const int ahead0[2],
                                          const uint32_t row_win[2], const float lse_safe[2],
                                          float scale_log2) {
  if (interior) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        x[nt][e] = ex2(fsub(fmul(x[nt][e], scale_log2), lse_safe[e >> 1]));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1;
        const bool visible = static_cast<uint32_t>(ahead0[r] - (8 * nt + (e & 1))) < row_win[r];
        x[nt][e] = visible ? ex2(fsub(fmul(x[nt][e], scale_log2), lse_safe[r])) : 0.0f;
      }
    }
  }
}

// fold64(p, r) as a butterfly transpose over the four lanes t of the row: every node of the tree
// adds the same two operands as in fold64, some in swapped order, so the bits are the same (fadd is
// commutative, and FP32 NaN results are the canonical NaN; fold64's lanes 1-3 already add swapped
// operands). After the pair sums a[nt] (columns 8 nt + 2 t, 8 nt + 2 t + 1), lanes t and t ^ 1 split
// the 8 tiles (even t keeps nt 0..3, odd t keeps 4..7) and swap the other 4 values; lanes t and
// t ^ 2 split the 4 kept tiles (t & 2 == 0 keeps the first two) and swap 2. Lane t then holds the
// tile sums of nt = 4 (t & 1) + 2 (t >> 1 & 1) + {0, 1}, whose sum is fold64's w0 (lane 0), w1 (2),
// w2 (1) or w3 (3); w0 + w1 / w2 + w3 across xor 2, the root across xor 1. Every lane returns the
// root. 8 SHFL and 17 FADD instead of 16 and 31.
__device__ __forceinline__ float fold64_bfly(const float p[8][4], int r, bool odd, bool hi2) {
  float a[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) a[nt] = fadd(p[nt][2 * r], p[nt][2 * r + 1]);
  float b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float keep = odd ? a[4 + i] : a[i];
    const float send = odd ? a[i] : a[4 + i];
    b[i] = fadd(keep, __shfl_xor_sync(0xffffffffu, send, 1));
  }
  float c[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float keep = hi2 ? b[2 + i] : b[i];
    const float send = hi2 ? b[i] : b[2 + i];
    c[i] = fadd(keep, __shfl_xor_sync(0xffffffffu, send, 2));
  }
  const float w = fadd(c[0], c[1]);
  const float u = fadd(w, __shfl_xor_sync(0xffffffffu, w, 2));
  return fadd(u, __shfl_xor_sync(0xffffffffu, u, 1));
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

__global__ void __launch_bounds__(BWD_THREADS, 2) bwd_delta_dq_kernel(BwdParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) unsigned char wg_bwd_smem_raw[];
  if ((smem_u32(wg_bwd_smem_raw) & 1023u) != 0) __trap();  // 128B-swizzle tiles need 1024 B alignment
  BwdSmem& sm = *reinterpret_cast<BwdSmem*>(wg_bwd_smem_raw);
  const int tile = gridDim.x - 1 - blockIdx.x, head = blockIdx.y, seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int start = p.cu[seq];
  const int length = p.cu[seq + 1] - start;
  const int start_m = tile * 64;
  if (start_m >= length) return;
  const int kv_head = head / p.heads.group;
  const int count = min(64, length - start_m);
  load_rows_swz(sm.q, p.q, start + start_m, head, p.heads.q, count, tid);
  load_rows_swz(sm.d_o, p.d_o, start + start_m, head, p.heads.q, count, tid);
  load_rows_swz(sm.d_o_lo, p.d_o_lo, start + start_m, head, p.heads.q, count, tid);
  const KvSource kv{p.k, p.v, p.heads.kv * D, p.cu, nullptr, 0, false};
  const int end_n = min(length, start_m + 64);
  const int first_n = p.local ? max(start_m - LOCAL_WINDOW, 0) : 0;
  const int nb = (end_n - first_n + BLOCK_N - 1) / BLOCK_N;  // >= 1
  const bf16* kh = p.k + kv_head * D;
  const bf16* vh = p.v + kv_head * D;
  load_kv<BWD_THREADS>(sm.kv[0][0], sm.kv[0][1], kv, kh, vh, static_cast<int64_t>(start), seq,
                       first_n, length, tid);
  cp_async_commit();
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
  // Loop invariants of both passes (registers): the params, the per-row window of the visibility
  // test (bwd_probs), the interior-block range and the lane bits of fold64_bfly.
  const float scale_log2 = p.scale_log2;
  const uint32_t win = p.local ? static_cast<uint32_t>(LOCAL_WINDOW) : 0x80000000u;
  uint32_t row_win[2];
  int row_t[2];  // row - 2 t: ahead0 = row_t - n0
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    row_win[r] = live[r] ? win : 0u;
    row_t[r] = rowi[r] - 2 * t;
  }
  // Interior blocks: n0 in [int_first, int_last] (see bwd_probs); none unless all 64 rows are live.
  // The CTA is one warpgroup, so the vote makes `interior` CTA-uniform.
  const bool all_live = __syncthreads_and(live[0] && live[1]) != 0;
  const int int_last = all_live ? min(start_m - (BLOCK_N - 1), length - BLOCK_N) : INT_MIN;
  const int int_first = p.local ? start_m + BLOCK_N - LOCAL_WINDOW : INT_MIN;
  const bool odd = (t & 1) != 0, hi2 = (t & 2) != 0;
  // Descriptor low words (sw128_lo): Q / dO / dO_lo once per CTA, K / V of ring stage s at
  // + s * kStageLo (K-major for S and dP; MN-major K for dq).
  const uint32_t q_lo = sw128_lo(smem_u32(sm.q), 16), do_lo = sw128_lo(smem_u32(sm.d_o), 16),
                 dl_lo = sw128_lo(smem_u32(sm.d_o_lo), 16);
  const uint32_t kv_lo0 = sw128_lo(smem_u32(sm.kv[0][0]), 16);
  const uint32_t kmn_lo0 = sw128_lo(smem_u32(sm.kv[0][0]), 8192);
  constexpr uint32_t kStageLo = (2 * TILE_BYTES) >> 4;  // sm.kv[s + 1][0] - sm.kv[s][0], >> 4
  constexpr uint32_t kTileLo = TILE_BYTES >> 4;         // sm.kv[s][1] - sm.kv[s][0], >> 4

  // Pass 1 (bwd_delta_kernel). Block j of the two-pass sequence uses ring stage j % 2.
  float delta[2] = {}, mass[2] = {}, center[2] = {};
  for (int j = 0; j < nb; ++j) {
    const int n0 = first_n + j * BLOCK_N;
    cp_async_wait_all();
    fence_async_smem();  // generic-proxy (cp.async) writes -> async-proxy (wgmma) reads
    __syncthreads();     // ... of every thread; stage (j + 1) % 2 is free (block j - 1 waited)
    const int s0 = j % STAGES;
    const uint32_t k_lo = kv_lo0 + s0 * kStageLo;
    float x[8][4], dp[8][4];
    issue_s_dp(x, dp, q_lo, do_lo, dl_lo, k_lo, k_lo + kTileLo);
    {
      // Next block of the sequence; pass 2 restarts at first_n.
      const int s1 = (j + 1) % STAGES;
      load_kv<BWD_THREADS>(sm.kv[s1][0], sm.kv[s1][1], kv, kh, vh, static_cast<int64_t>(start),
                           seq, j + 1 < nb ? n0 + BLOCK_N : first_n, length, tid);
      cp_async_commit();
    }
    const bool interior = n0 >= int_first && n0 <= int_last;
    const int ahead0[2] = {row_t[0] - n0, row_t[1] - n0};
    wg_wait1();
    fence_regs(x);
    bwd_probs(x, interior, ahead0, row_win, lse_safe, scale_log2);
    wg_wait0();
    fence_regs(dp);
    float selected[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float pr = x[nt][e];
        const bool dominant = pr > 0.75f;
        selected[nt][e] = dominant ? dp[nt][e] : 0.0f;
        x[nt][e] = dominant ? 0.0f : pr;
        dp[nt][e] = fmul(x[nt][e], dp[nt][e]);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      center[r] = fadd(center[r], fold64_bfly(selected, r, odd, hi2));
      mass[r] = fadd(mass[r], fold64_bfly(x, r, odd, hi2));
      delta[r] = fadd(delta[r], fold64_bfly(dp, r, odd, hi2));
    }
  }
  float dlt[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    dlt[r] = fsub(delta[r], fmul(center[r], mass[r]));
    if (rowi[r] < length && t == 0) {
      const int64_t idx = 2LL * head * p.total + tok[r];
      p.delta_out[idx] = center[r];
      p.delta_out[idx + p.total] = dlt[r];
    }
  }

  // Pass 2 (bwd_dq_kernel).
  float dq[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) dq[dt][0] = dq[dt][1] = dq[dt][2] = dq[dt][3] = 0.0f;
  uint32_t ah[4][4] = {}, al[4][4] = {};  // A fragments of the dq group in flight
  for (int j = nb; j < 2 * nb; ++j) {
    const int n0 = first_n + (j - nb) * BLOCK_N;
    cp_async_wait_all();
    fence_async_smem();
    __syncthreads();
    const int s0 = j % STAGES;
    const uint32_t k_lo = kv_lo0 + s0 * kStageLo;
    float x[8][4], dp[8][4];
    issue_s_dp(x, dp, q_lo, do_lo, dl_lo, k_lo, k_lo + kTileLo);
    // The dq group of the previous block (K tile of stage (j + 1) % 2, ah / al) is complete once
    // at most the two new groups are pending; then every warp has left that stage.
    wg_wait2();
    fence_regs(ah);
    fence_regs(al);
    __syncthreads();
    if (j + 1 < 2 * nb) {
      const int s1 = (j + 1) % STAGES;
      load_kv<BWD_THREADS>(sm.kv[s1][0], sm.kv[s1][1], kv, kh, vh, static_cast<int64_t>(start),
                           seq, n0 + BLOCK_N, length, tid);
    }
    cp_async_commit();
    const bool interior = n0 >= int_first && n0 <= int_last;
    const int ahead0[2] = {row_t[0] - n0, row_t[1] - n0};
    wg_wait1();
    fence_regs(x);
    bwd_probs(x, interior, ahead0, row_win, lse_safe, scale_log2);
    wg_wait0();
    fence_regs(dp);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1;
        x[nt][e] = fmul(x[nt][e], fsub(fsub(dp[nt][e], center[r]), dlt[r]));
      }
    }
    // dq += B(ds_hi) . K, then B(ds_lo) . K with ds_lo = ds - ds_hi, keys in ascending 16-wide
    // steps on one chain (mma_acc_tile twice).
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) a_from_acc(ah[kc], x, kc);
    split_lo(x);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) a_from_acc(al[kc], x, kc);
    // keys 16 kc .. 16 kc + 15: rows 16 kc.. of both K halves (+2048 bytes per step), MN-major.
    const uint32_t kmn_lo = kmn_lo0 + s0 * kStageLo;
    wg_fence();
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) wgmma_pv(dq, ah[kc], sw128_desc(kmn_lo + kc * (2048 >> 4)));
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) wgmma_pv(dq, al[kc], sw128_desc(kmn_lo + kc * (2048 >> 4)));
    wg_commit();
  }
  wg_wait0();
  fence_regs(dq);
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
#else
  __trap();  // not built for sm_90a: the host never selects this kernel (wgmma_available)
#endif
}

}  // namespace wg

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

// SM90 dK/dV partial (sm_90a builds; same bytes as bwd_dkdv_partial_kernel). One CTA = two
// warpgroups x 64 keys (two consecutive 64-key blocks) per (key block pair, kv head x group x chunk,
// sequence). Each warpgroup keeps the partial kernel's per-block query range [first_m, stop_m) and
// chain order (heads of the group ascending, then the chunk's query tiles ascending). Per (head,
// query tile) a warpgroup computes
//   S^T  = K . Q^T                        8 wgmma.m64n64k16 (K, Q K-major) onto C = +0,
//   dP^T = V . dO^T, then V . dO_lo^T     one 16-step wgmma.m64n64k16 chain onto C = +0,
//   dV  += B(P^T) . dO                    4 wgmma.m64n128k16 (P^T from registers, dO MN-major),
//   dK  += B(dS^T) . Q, then B(dS^T_lo) . Q   8 wgmma.m64n128k16 (Q MN-major),
// the ascending-k16 chains of the mma.sync tiles (contract section 3) with the mma.sync fragment
// layout, so the elementwise code is the partial kernel's. Q, dO, dO_lo and lse / center / dlt of
// the (head, query tile) sequence stream through a 3-stage cp.async ring shared by both
// warpgroups (zero past the tile's row count), two tiles ahead. There is no CTA-wide barrier in
// the loop: every thread loads its share of a tile and signals the stage's `full` mbarrier with
// cp.async.mbarrier.arrive.noinc (DKDV_THREADS arrivals); a warpgroup waits `full` before it
// reads the stage, and one thread per warpgroup arrives on the stage's `empty` mbarrier once the
// warpgroup is done with it (DKDV_GROUPS arrivals), which a thread waits for before it refills
// that stage. So each warpgroup may run up to one tile ahead of the other (schedule only: same
// tiles, same chains, same stores). A warpgroup outside its query range skips the tile; every
// wgmma issue and wait of a tile sits inside that warpgroup-uniform branch.
namespace wg {

constexpr int DKDV_GROUPS = 2;
constexpr int DKDV_KEYS = 64 * DKDV_GROUPS;
constexpr int DKDV_THREADS = 128 * DKDV_GROUPS;
constexpr int DKDV_STAGES = 3;

struct alignas(1024) DkdvSmem {
  uint8_t k[DKDV_GROUPS][TILE_BYTES];
  uint8_t v[DKDV_GROUPS][TILE_BYTES];
  uint8_t q[DKDV_STAGES][TILE_BYTES];
  uint8_t d_o[DKDV_STAGES][TILE_BYTES];
  uint8_t d_o_lo[DKDV_STAGES][TILE_BYTES];
  float lse[DKDV_STAGES][64];
  float center[DKDV_STAGES][64];
  float dlt[DKDV_STAGES][64];
  uint64_t full[DKDV_STAGES];   // tile's copies landed (DKDV_THREADS cp.async arrivals)
  uint64_t empty[DKDV_STAGES];  // stage released by both warpgroups (DKDV_GROUPS arrivals)
};
constexpr size_t kDkdvSmemBytes = sizeof(DkdvSmem) + 1024;  // + alignment slack of the dynamic base
static_assert(kDkdvSmemBytes <= 232448, "wg::DkdvSmem exceeds the 227 KB opt-in limit");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// CTA-scope mbarrier primitives (default .release / .acquire semantics, no cluster scope).
__device__ __forceinline__ void dkdv_mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void dkdv_mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// Wait until the phase of parity `parity` of `bar` has completed.
__device__ __forceinline__ void dkdv_mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "RLK_DKDV_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra RLK_DKDV_DONE;\n\t"
      "bra RLK_DKDV_WAIT;\n\t"
      "RLK_DKDV_DONE:\n\t"
      "}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// One arrival on `bar` once all prior cp.async of this thread have completed (counted in the
// barrier's expected arrivals: .noinc).
__device__ __forceinline__ void dkdv_cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// Named barrier of the 128 threads of one warpgroup (id 0 is __syncthreads).
__device__ __forceinline__ void dkdv_group_sync(int wgi) {
  asm volatile("bar.sync %0, 128;" ::"r"(1 + wgi) : "memory");
}

template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// Pin register operands to their place between the wgmma fence / wait asm statements (CUTLASS's
// warpgroup_fence_operand): accumulator inits and A fragments are written before wgmma.fence, and
// accumulators are read only after the wait that retires their wgmma. Otherwise the compiler may
// sink plain register writes past wgmma.fence, and ptxas then injects its own arrive / wait.
template <int N>
__device__ __forceinline__ void fence_acc(float (&x)[N][4]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(x[i][e])::"memory");
  }
}
__device__ __forceinline__ void fence_frag(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(a[i][e])::"memory");
  }
}

// 4-byte global -> shared copy; valid = false writes zero without reading `src`.
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(dst)), "l"(src),
               "r"(valid ? 4 : 0)
               : "memory");
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

__global__ void __launch_bounds__(DKDV_THREADS, 1)
    bwd_dkdv_wgmma_kernel(BwdParams p, int key_start, int64_t workspace_rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ unsigned char wg_smem_raw[];
  // Align by pointer arithmetic on the shared base (not through uintptr_t) so the compiler keeps
  // the shared address space and the lse / center / dlt reads stay LDS.
  const uint32_t pad = (1024u - (smem_u32(wg_smem_raw) & 1023u)) & 1023u;
  DkdvSmem& sm = *reinterpret_cast<DkdvSmem*>(wg_smem_raw + pad);
  const int GROUPS = p.heads.group / HEAD_GROUP;
  const int hg = blockIdx.y / NUM_QCHUNKS, chunk = blockIdx.y % NUM_QCHUNKS;
  const int kv_head = hg / GROUPS, grp = hg % GROUPS;
  const int seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int wgi = warp / 4;
  const int start = p.cu[seq];
  const int length = p.cu[seq + 1] - start;
  const int cta_n0 = key_start + blockIdx.x * DKDV_KEYS;
  if (cta_n0 >= length) return;
  const int chunk_len = (length + NUM_QCHUNKS - 1) / NUM_QCHUNKS;
  const int c0 = min(chunk * chunk_len, length);
  const int c1 = min(c0 + chunk_len, length);
  // Query range of each 64-key block, exactly bwd_dkdv_partial_kernel's [first_m, stop_m). All of
  // them start on the c0 + 64 j grid, so the CTA walks the union [lo, hi) in 64-row tiles.
  int lo = INT_MAX, hi = INT_MIN, my_first = 0, my_stop = 0;
#pragma unroll
  for (int w = 0; w < DKDV_GROUPS; ++w) {
    const int nb = cta_n0 + w * BLOCK_N;
    const int stop = p.local ? min(c1, nb + BLOCK_N - 1 + LOCAL_WINDOW) : c1;
    const int first = nb >= c1 ? stop : c0 + max(((nb - c0) / 64) * 64, 0);
    if (first < stop) {
      lo = min(lo, first);
      hi = max(hi, stop);
    }
    if (w == wgi) {
      my_first = first;
      my_stop = stop;
    }
  }
  const int ntiles = hi > lo ? (hi - lo + 63) / 64 : 0;
  const int total_tiles = HEAD_GROUP * ntiles;
  const int n0 = cta_n0 + wgi * BLOCK_N;

  // Q, dO, dO_lo rows [m0, m0 + 64) of head `head` (zero past count) and their lse / center / dlt.
  auto load_tile = [&](int hh, int m0, int s) {
    const int head = kv_head * p.heads.group + grp * HEAD_GROUP + hh;
    const int count = min(64, c1 - m0);
    const int64_t tok0 = static_cast<int64_t>(start) + m0;
#pragma unroll
    for (int i = 0; i < 64 * (D / 8) / DKDV_THREADS; ++i) {
      const int idx = tid + i * DKDV_THREADS;
      const int r = idx / (D / 8), c = idx % (D / 8);
      const bool valid = r < count;
      const int64_t off = valid ? ((tok0 + r) * p.heads.q + head) * D + c * 8 : 0;
      const uint32_t so = swz(r, c);
      cp_async16(&sm.q[s][0] + so, p.q + off, valid);
      cp_async16(&sm.d_o[s][0] + so, p.d_o + off, valid);
      cp_async16(&sm.d_o_lo[s][0] + so, p.d_o_lo + off, valid);
    }
    if (tid < 3 * 64) {
      const int which = tid / 64, r = tid % 64;
      const bool valid = r < count;
      // lse[head][tok]; delta[head][0][tok] = center, delta[head][1][tok] = dlt.
      const float* src = which == 0 ? p.lse + static_cast<int64_t>(head) * p.total
                                    : p.delta + (2LL * head + (which - 1)) * p.total;
      float* dst = which == 0 ? sm.lse[s] : (which == 1 ? sm.center[s] : sm.dlt[s]);
      cp_async4(dst + r, valid ? src + tok0 + r : src, valid);
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < DKDV_STAGES; ++s) {
      dkdv_mbar_init(&sm.full[s], DKDV_THREADS);
      dkdv_mbar_init(&sm.empty[s], DKDV_GROUPS);
    }
  }
  __syncthreads();  // barrier inits visible to every thread; the only CTA-wide barrier

  // Tile u of the sequence is query tile u % ntiles of head u / ntiles of the group; it uses ring
  // stage u % DKDV_STAGES for the (u / DKDV_STAGES)-th time. (lj, lh) = next tile to load.
  static_assert(HEAD_GROUP >= 2 && DKDV_STAGES == 3, "the prologue loads tiles 0 and 1");
  int lj = 0, lh = 0;
  auto next_load = [&]() {
    if (++lj == ntiles) {
      lj = 0;
      ++lh;
    }
  };
  if (ntiles > 0) {
    // K and V rows of both key blocks (zero past length), tracked by full[0] with tile 0.
#pragma unroll
    for (int i = 0; i < DKDV_GROUPS * 64 * (D / 8) / DKDV_THREADS; ++i) {
      const int idx = tid + i * DKDV_THREADS;
      const int w = idx / (64 * (D / 8));
      const int r = (idx / (D / 8)) % 64, c = idx % (D / 8);
      const int n = cta_n0 + w * BLOCK_N + r;
      const bool valid = n < length;
      const int64_t off =
          valid ? ((static_cast<int64_t>(start) + n) * p.heads.kv + kv_head) * D + c * 8 : 0;
      cp_async16(&sm.k[w][0] + swz(r, c), p.k + off, valid);
      cp_async16(&sm.v[w][0] + swz(r, c), p.v + off, valid);
    }
    load_tile(0, lo, 0);
    dkdv_cp_async_arrive(&sm.full[0]);
    next_load();
    load_tile(lh, lo + 64 * lj, 1);  // total_tiles = HEAD_GROUP * ntiles >= 2
    dkdv_cp_async_arrive(&sm.full[1]);
    next_load();
  }

  float dk[16][4], dv[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) dk[dt][e] = dv[dt][e] = 0.0f;
  }
  // key <= query (and query - key < W when local) <=> (uint32_t)(query - key) < win; a key past
  // the sequence sees no query (key_win = 0).
  const uint32_t win = p.local ? static_cast<uint32_t>(LOCAL_WINDOW) : 0x80000000u;
  int key[2];
  uint32_t key_win[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    key[r] = n0 + (warp % 4) * 16 + g + 8 * r;
    key_win[r] = key[r] < length ? win : 0u;
  }
  const uint64_t k_kmaj = desc_sw128(smem_u32(&sm.k[wgi][0]), 16, 1024);
  const uint64_t v_kmaj = desc_sw128(smem_u32(&sm.v[wgi][0]), 16, 1024);
  int j = 0;  // current tile i: query tile j (of head i / ntiles of the group)
  for (int i = 0; i < total_tiles; ++i) {
    const int s = i % DKDV_STAGES;
    const int m0 = lo + 64 * j;
    if (m0 >= my_first && m0 < my_stop) {
      // Every thread's copies of tile i (and, for i = 0, of K / V) have landed.
      dkdv_mbar_wait(&sm.full[s], (i / DKDV_STAGES) & 1);
      fence_async_smem();  // generic-proxy (cp.async) writes -> async-proxy (wgmma) reads
      const int count = min(64, c1 - m0);
      const uint32_t q_base = smem_u32(&sm.q[s][0]);
      const uint32_t do_base = smem_u32(&sm.d_o[s][0]);
      const uint32_t dl_base = smem_u32(&sm.d_o_lo[s][0]);
      const float* lse_s = sm.lse[s];
      const float* center_s = sm.center[s];
      const float* dlt_s = sm.dlt[s];
      float pt[8][4], dpt[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) pt[nt][e] = dpt[nt][e] = 0.0f;
      }
      fence_acc(pt);
      fence_acc(dpt);
      // Shared addresses are < 2^18 and the offsets are multiples of 16, so desc(base + off) ==
      // desc(base) + (off >> 4): the same descriptors as the forward's, built once per tile.
      const uint64_t q_kmaj = desc_sw128(q_base, 16, 1024);
      const uint64_t do_kmaj = desc_sw128(do_base, 16, 1024);
      const uint64_t dl_kmaj = desc_sw128(dl_base, 16, 1024);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        // k16 step kk: columns 16 kk .. 16 kk + 15 (half kk / 4, 32-byte column offset).
        const uint32_t off = ((kk >> 2) * 8192 + (kk & 3) * 32) >> 4;
        wgmma_s(pt, k_kmaj + off, q_kmaj + off);
      }
      wg_commit();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t off = ((kk >> 2) * 8192 + (kk & 3) * 32) >> 4;
        wgmma_s(dpt, v_kmaj + off, do_kmaj + off);
      }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t off = ((kk >> 2) * 8192 + (kk & 3) * 32) >> 4;
        wgmma_s(dpt, v_kmaj + off, dl_kmaj + off);
      }
      wg_commit();
      wg_wait<1>();  // S^T retired; dP^T still in flight
      fence_acc(pt);
      // P^T as in bwd_dkdv_partial_kernel, branch-free. Its visibility test
      //   qi < count && lse > -inf && key < length && key <= m0 + qi && (!local || key > m0 + qi - W)
      // is evaluated as one unsigned range check of ahead = m0 + qi - key against key_win (see
      // above) plus the column bound; a visible element is live, so its lse_safe is lse, and every
      // other element is selected to 0 (same bytes).
      const float scale_log2 = p.scale_log2;
      const int col_lim = count - 2 * t;  // qi < count  <=>  8 nt + (e & 1) < col_lim
      int ahead0[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) ahead0[r] = m0 + 2 * t - key[r];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = e >> 1;
          const int c = 8 * nt + (e & 1);
          const float lse = lse_s[c + 2 * t];
          const bool visible = (static_cast<uint32_t>(ahead0[r] + c) < key_win[r]) & (c < col_lim) &
                               (lse > NEG_INF);
          const float pr = ex2(fsub(fmul(pt[nt][e], scale_log2), lse));
          pt[nt][e] = visible ? pr : 0.0f;
        }
      }
      uint32_t ap[4][4];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) a_from_acc(ap[kc], pt, kc);
      fence_frag(ap);
      const uint64_t do_mn = desc_sw128(do_base, 8192, 1024);
      wg_fence();
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        // queries 16 kc .. 16 kc + 15: rows 16 kc.. of both dO halves (+2048 bytes per step).
        wgmma_pv(dv, ap[kc], do_mn + kc * (2048 >> 4));
      }
      wg_commit();
      wg_wait<1>();  // dP^T retired; dV still in flight
      fence_acc(dpt);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int qi = 8 * nt + 2 * t + (e & 1);
          dpt[nt][e] = fmul(pt[nt][e], fsub(fsub(dpt[nt][e], center_s[qi]), dlt_s[qi]));
        }
      }
      uint32_t ah[4][4], al[4][4];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) a_from_acc(ah[kc], dpt, kc);
      split_lo(dpt);
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) a_from_acc(al[kc], dpt, kc);
      fence_frag(ah);
      fence_frag(al);
      const uint64_t q_mn = desc_sw128(q_base, 8192, 1024);
      wg_fence();
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) wgmma_pv(dk, ah[kc], q_mn + kc * (2048 >> 4));
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) wgmma_pv(dk, al[kc], q_mn + kc * (2048 >> 4));
      wg_commit();
      wg_wait<0>();  // dV and dK retired: A fragments and stage s are free
      fence_acc(dv);
      fence_acc(dk);
    }
    // The four warps of this warpgroup are done with stage s (their wgmmas retired by the wait
    // above, their LDS of lse / center / dlt consumed) or never read it (skipped tile); a
    // warpgroup barrier, which does not couple the two warpgroups, makes that hold for all of
    // them before one thread releases the stage (empty[] expects DKDV_GROUPS arrivals per phase),
    // and keeps every warp within one ring lap of each barrier's phase. Executed on both paths, it
    // also lets ptxas keep the loop counter and the per-stage descriptors in uniform registers.
    dkdv_group_sync(wgi);
    if ((tid & 127) == 0) dkdv_mbar_arrive(&sm.empty[s]);
    // Refill: tile i + 2 goes to stage (i + 2) % 3, last used by tile i - 1. Wait until both
    // warpgroups released it (the phase of tile i - 1; a fresh barrier's parity-1 phase counts as
    // completed for i = 0), then load it and signal full[] when this thread's copies land.
    if (i + 2 < total_tiles) {
      const int u = i + 2, su = u % DKDV_STAGES;
      dkdv_mbar_wait(&sm.empty[su], ((u / DKDV_STAGES) & 1) ^ 1);
      load_tile(lh, lo + 64 * lj, su);
      dkdv_cp_async_arrive(&sm.full[su]);
      next_load();
    }
    if (++j == ntiles) j = 0;
  }
  // Copies of tiles this warpgroup skipped land before the CTA can exit (every tile is computed by
  // a warpgroup that waits for all of its copies; this keeps the exit independent of that).
  cp_async_wait_all();
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (key[r] >= length) continue;
    const int64_t ktok = static_cast<int64_t>(start) + key[r] - key_start;
    const int64_t base =
        (((static_cast<int64_t>(chunk) * GROUPS + grp) * workspace_rows + ktok) * p.heads.kv + kv_head) * D;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = 8 * dt + 2 * t;
      *reinterpret_cast<float2*>(p.pdk + base + col) = make_float2(dk[dt][2 * r], dk[dt][2 * r + 1]);
      *reinterpret_cast<float2*>(p.pdv + base + col) = make_float2(dv[dt][2 * r], dv[dt][2 * r + 1]);
    }
  }
#else
  (void)p;
  (void)key_start;
  (void)workspace_rows;
  __trap();  // not built for sm_90a: the host never selects this kernel (wgmma_available)
#endif
}

}  // namespace wg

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

// The SM90 forward needs sm_90a device code: KERNEL_ALIGN_WITH_SM90 builds compile every CUDA
// source for compute_90a only (build_tools/extensions.py), and it runs on compute capability 9.0.
// Both schedules produce the same bytes, so this choice is not observable in the results.
bool wgmma_available(int device) {
#if defined(KERNEL_ALIGN_WITH_SM90)
  const cudaDeviceProp* prop = at::cuda::getDeviceProperties(device);
  return prop->major == 9 && prop->minor == 0;
#else
  (void)device;
  return false;
#endif
}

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
  if (!split && wgmma_available(q.get_device())) {
    set_smem(wg::fwd_wgmma_kernel, wg::kSmemBytes);
    dim3 grid(static_cast<unsigned>((max_seqlen_q + wg::ROWS - 1) / wg::ROWS), HQ, batch);
    wg::fwd_wgmma_kernel<<<grid, wg::THREADS, wg::kSmemBytes, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, ob, lse};
  }
  if (!split) {
    const size_t smem = FWD_STAGES * 2 * kTileBytes + 2 * FWD_WARPS * 64 * 32 * sizeof(float);
    set_smem(fwd_monolithic_kernel, smem);
    dim3 grid(static_cast<unsigned>((max_seqlen_q + FWD_ROWS - 1) / FWD_ROWS), HQ, batch);
    fwd_monolithic_kernel<<<grid, 32 * FWD_WARPS, smem, stream>>>(p);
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
  set_smem(fwd_split_partial_kernel, kSplitSmemBytes);
  fwd_split_partial_kernel<<<dim3(chunks, HK, batch), SPLIT_THREADS, kSplitSmemBytes, stream>>>(p);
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
  if (wgmma_available(q.get_device())) {
    // Same bytes as the two kernels below (delta, then dQ), fused; two CTAs per SM.
    set_smem(wg::bwd_delta_dq_kernel, wg::kBwdSmemBytes);
    C10_CUDA_CHECK(cudaFuncSetAttribute(wg::bwd_delta_dq_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    wg::bwd_delta_dq_kernel<<<dim3(tiles, HQ, batch), wg::BWD_THREADS, wg::kBwdSmemBytes, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    set_smem(bwd_delta_kernel, smem_delta);
    bwd_delta_kernel<<<dim3(tiles, HQ, batch), 128, smem_delta, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    set_smem(bwd_dq_kernel, smem_dq);
    bwd_dq_kernel<<<dim3(tiles, HQ, batch), 128, smem_dq, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // Both dK/dV kernels write the same partials (same bytes); the SM90 one needs sm_90a code.
  const bool dkdv_wgmma = wgmma_available(q.get_device());
  const size_t smem_kv = 5 * kTileBytes + 3 * 64 * sizeof(float);
  if (dkdv_wgmma) {
    set_smem(wg::bwd_dkdv_wgmma_kernel, wg::kDkdvSmemBytes);
  } else {
    set_smem(bwd_dkdv_partial_kernel, smem_kv);
  }
  for (int64_t first = 0; first < total; first += rows) {
    const int64_t count = std::min(rows, total - first);
    const unsigned key_tiles = batch == 1 ? static_cast<unsigned>((count + 63) / 64) : tiles;
    const unsigned y_blocks = static_cast<unsigned>(HK * groups * NUM_QCHUNKS);
    if (dkdv_wgmma) {
      // Two 64-key blocks per CTA. A trailing block past the launch's keys lies past the sequence
      // (rows is a multiple of 128 whenever a batch-1 launch is not the last one), so it stores nothing.
      wg::bwd_dkdv_wgmma_kernel<<<dim3((key_tiles + wg::DKDV_GROUPS - 1) / wg::DKDV_GROUPS, y_blocks, batch),
                                  wg::DKDV_THREADS, wg::kDkdvSmemBytes, stream>>>(
          p, static_cast<int>(first), rows);
    } else {
      bwd_dkdv_partial_kernel<<<dim3(key_tiles, y_blocks, batch), 128, smem_kv, stream>>>(
          p, static_cast<int>(first), rows);
    }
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
