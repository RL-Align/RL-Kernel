// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM100 (Blackwell, sm_100a) schedule of rlkernel.museglimmer.gated_attention.v1
// (docs/contracts/global-gated-attention.md): prefill / training forward, dQ and dK/dV on TMA +
// tcgen05. Same bytes as the mma.sync kernels of overlay/gated_attention_6ceb637ed.cuh, whose
// parameter structs, scalar primitives and combine kernel it uses. Include it after that file.
//
// Why the bytes agree:
//   * tcgen05.mma.kind::f16 rounds like mma.sync.m16n8k16 on the same operands (K = 16 per
//     instruction), and every chain below takes the same 16-wide steps in the same order.
//   * The elementwise code, the fold64 tree, the block / chunk order and the merges are the ones of
//     the contract. A lane owns one whole output row, so fold64 needs no shuffles.
//   * A chain that starts without an accumulator differs from one that starts at +0 only by the sign
//     of an all-zero result, which no output keeps: ex2, the folds (added to a +0 running sum) and the
//     `+ 0` of the forward epilogue drop it, and the dq / dk / dv chains start from a stored +0.
//   * Rows without a visible key in a block keep their state: the PV product leaves their tensor-memory
//     lanes alone (disable-output-lane).
// Backward tiles are 128 rows here, 64 there: a 64-row half may see one more key block (or query
// tile), all masked, whose products are zeros for finite inputs.
//
// CTA = 4 consumer warps (one output row per lane), one warp for the loads and one that issues the
// MMAs. Tensor-memory lane i = row i of the tile.

#pragma once

#include "../gemm/seg8_sm100.cuh"

namespace rlk_gated_attention_ov_attn {
namespace sm100 {

using seg8::mbar_arrive;
using seg8::mbar_arrive_expect_tx;
using seg8::mbar_init;
using seg8::mbar_wait;
using seg8s::make_desc;
using seg8s::make_idesc;
using seg8s::tc_after_sync;
using seg8s::tc_before_sync;
using seg8s::tc_wait_ld;
using seg8s::tmem_ld32;
using seg8s::umma_commit;

constexpr int kRows = 128;             // output rows of one CTA
constexpr int kBox = 64 * 64 * 2;      // 64 rows x 64 head columns, SWIZZLE_128B
constexpr int kTile64 = 2 * kBox;      // 64 rows: [2 column halves][64 rows][128 B]
constexpr int kTile128 = 2 * kTile64;  // 128 rows: [2 column halves][128 rows][128 B]
constexpr int kTmemCols = 512;
constexpr int kThreads = 32 * 6;
constexpr int kLoadWarp = 4, kMmaWarp = 5;

struct Maps {
  CUtensorMap q, k, v, hi, lo, gate;  // [tokens, heads, 128] BF16 (k, v: cache rows when paged)
};

// ---------------------------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------------------------
// The loads and the MMAs run warp-wide with one issuing thread `one` (see seg8s::elect_one).
__device__ __forceinline__ void tma_box(uint32_t dst, const CUtensorMap* map, int col, int head,
                                        int row, uint32_t bar, uint32_t one) {
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %6, 0;\n"
      "@q cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];\n}\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(col), "r"(head), "r"(row), "r"(bar), "r"(one)
      : "memory");
}
// Rows [row, row + 64 * boxes) of one head, both column halves.
__device__ __forceinline__ void tma_rows(uint32_t dst, const CUtensorMap* map, int head, int row,
                                         int boxes, uint32_t bar, uint32_t one) {
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int i = 0; i < boxes; ++i)
      tma_box(dst + (c * boxes + i) * kBox, map, 64 * c, head, row + 64 * i, bar, one);
}

__device__ __forceinline__ void tmem_st32(uint32_t addr, const uint32_t* v) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
      "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, "
      "%30, %31, %32};" ::"r"(addr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
      "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]),
      "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]),
      "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]),
      "r"(v[30]), "r"(v[31])
      : "memory");
}
__device__ __forceinline__ void tmem_st32(uint32_t addr, const float* v) {
  uint32_t w[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) w[i] = __float_as_uint(v[i]);
  tmem_st32(addr, w);
}
__device__ __forceinline__ void tmem_zero128(uint32_t addr) {
  uint32_t w[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) w[i] = 0;
#pragma unroll
  for (int c = 0; c < 128; c += 32) tmem_st32(addr + c, w);
}
__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

// D (+)= A B^T, A in shared memory.
__device__ __forceinline__ void mma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                       bool keep, uint32_t one) {
  seg8s::umma<1>(d, a, b, idesc, keep, one);
}
// D += A B^T, A (BF16 pairs, 8 columns per 16 k) in tensor memory; rows set in `off` keep D.
__device__ __forceinline__ void mma_ts(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc,
                                       const uint32_t* off, uint32_t one) {
  asm volatile(
      "{\n.reg .pred p, q;\nsetp.eq.b32 p, 0, 0;\nsetp.ne.b32 q, %8, 0;\n"
      "@q tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%4, %5, %6, %7}, p;\n}\n" ::"r"(d),
      "r"(a), "l"(b), "r"(idesc), "r"(off[0]), "r"(off[1]), "r"(off[2]), "r"(off[3]), "r"(one)
      : "memory");
}
// D (+)= A B^T over the 128 head columns (8 steps of 16): K-major tiles of kRows and 64 rows, given by
// the descriptors of their first step (the steps only move the address field).
__device__ __forceinline__ uint64_t desc_add(uint64_t desc, uint32_t step) {
  return (desc & 0xFFFFFFFF00000000ull) | (static_cast<uint32_t>(desc) + step);
}
__device__ __forceinline__ void mma_heads(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                          bool keep, uint32_t one) {
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const uint32_t k = kk % 4 * seg8s::desc_step(false);
    mma_ss(d, desc_add(a, kk / 4 * (kRows * 128 / 16) + k), desc_add(b, kk / 4 * (64 * 128 / 16) + k),
           idesc, keep || kk > 0, one);
  }
}

// Adjacent-pair tree over 64 values.
__device__ __forceinline__ float fold64(const float* p) {
  float w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = fadd(p[16 * i + 2 * j], p[16 * i + 2 * j + 1]);
    w[i] = fadd(fadd(fadd(v[0], v[1]), fadd(v[2], v[3])), fadd(fadd(v[4], v[5]), fadd(v[6], v[7])));
  }
  return fadd(fadd(w[0], w[1]), fadd(w[2], w[3]));
}

// The barriers of a CTA, `count[i]` arrivals each.
template <int N>
__device__ __forceinline__ void init_barriers(uint32_t bars, const int (&count)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) mbar_init(bars + 8 * i, count[i]);
  seg8::fence_barrier_init();
}

// Output rows leave through shared memory: a lane writes its row there in 16-byte units, then every
// thread of the CTA stores 16-byte units side by side, so that a warp writes whole cache lines. The
// unit order within a row is XORed with the row index, which keeps both sides free of bank conflicts.
template <int ROW>
__device__ __forceinline__ uint4* out_unit(uint8_t* base, int row, int unit) {
  return reinterpret_cast<uint4*>(base + row * ROW + (unit ^ (row & 7)) * 16);
}
// Rows [0, rows) of `out`, ROW bytes each and `pitch` bytes apart.
template <int ROW>
__device__ __forceinline__ void store_rows(uint8_t* base, void* out, int64_t pitch, int rows) {
  constexpr int kUnits = ROW / 16;
  for (int u = threadIdx.x; u < rows * kUnits; u += kThreads) {
    const int row = u / kUnits, unit = u % kUnits;
    *reinterpret_cast<uint4*>(static_cast<uint8_t*>(out) + row * pitch + unit * 16) =
        *out_unit<ROW>(base, row, unit);
  }
}

// div.rn.ftz.f32 without the per-element range check ptxas emits: the same FFMA sequence on the same
// reciprocal, valid for operands in the ranges tested by the callers (they redo a row that fails).
constexpr float kAccLo = 0x1p-64f, kAccHi = 0x1p64f, kMassLo = 0x1p-1f, kMassHi = 0x1p32f;
constexpr float kSigHi = 0x1p96f;
__device__ __forceinline__ float rcp_step(float b) {
  float r, e;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
  asm("fma.rn.f32 %0, %1, %2, 0f3F800000;" : "=f"(e) : "f"(-b), "f"(r));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r) : "f"(r), "f"(e));
  return r;
}
__device__ __forceinline__ float div_fast(float a, float b, float r) {
  float q, e;
  asm("fma.rn.f32 %0, %1, %2, 0f00000000;" : "=f"(q) : "f"(a), "f"(r));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(e) : "f"(-b), "f"(q), "f"(a));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q) : "f"(r), "f"(e), "f"(q));
  return q;
}

struct Range {  // columns [lo, hi] of a 64-column block
  int lo, hi;
  __device__ __forceinline__ bool has(int j) const { return j >= lo && j <= hi; }
  // Every column, in every row of the warp: the masks can be skipped.
  __device__ __forceinline__ bool all_warp() const { return __all_sync(0xffffffffu, lo <= 0 && hi >= 63); }
};

// ---------------------------------------------------------------------------------------------
// Forward (contract section 4): one CTA per (128 query rows, head, sequence).
//   tensor memory: chunk state / running state (128 columns each) | S (2 x 64) | P (2 x 32)
//   Step b: consumers turn S_b into p, alpha and l, store B(p), scale the state by alpha and hand
//   both to the issuer; S_{b+1} and S_{b+2} are computed ahead.
// ---------------------------------------------------------------------------------------------
constexpr int kFwdStages = 5;  // key blocks in flight: [K tile][V tile]
constexpr int kFwdBars = 1 + 2 * kFwdStages + 6;
constexpr int kFwdSmem = 1024 + kTile128 + kFwdStages * 2 * kTile64 + 8 * kFwdBars + 2 * 16 + 16;

__global__ void __launch_bounds__(kThreads, 1)
    fwd_sm100_kernel(const __grid_constant__ Maps maps, const FwdParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t qs = (seg8::smem_u32(smem_raw) + 1023u) & ~1023u, ring = qs + kTile128;
  uint8_t* const out_s = smem_raw + (qs - seg8::smem_u32(smem_raw));
  const uint32_t bars = ring + kFwdStages * 2 * kTile64;
  const uint32_t off_s = bars + 8 * kFwdBars, scratch = off_s + 32;
  const uint32_t q_full = bars;
  auto full = [&](int s) { return bars + 8u * (1 + s); };
  auto empty_bar = [&](int s) { return bars + 8u * (1 + kFwdStages + s); };
  auto s_full = [&](int b) { return bars + 8u * (1 + 2 * kFwdStages + (b & 1)); };
  auto p_ready = [&](int b) { return bars + 8u * (3 + 2 * kFwdStages + (b & 1)); };
  auto pv_done = [&](int b) { return bars + 8u * (5 + 2 * kFwdStages + (b & 1)); };
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  // Heavy (late) tiles first.
  const int tile = gridDim.y - 1 - blockIdx.y, head = blockIdx.x, seq = blockIdx.z;
  seg8s::grid_launch_dependents();
  seg8s::grid_wait();
  const int q_start = p.cu_q[seq], q_len = p.cu_q[seq + 1] - q_start, start_m = tile * kRows;
  if (start_m >= q_len) return;
  const int kv_len = p.seqlen_k[seq], pos0 = kv_len - q_len, kv_head = head / p.heads.group;
  const int key_end = min(kv_len, pos0 + min(start_m + kRows, q_len));
  const int first_key = p.local ? max(pos0 + start_m - LOCAL_WINDOW + 1, 0) : 0;
  const int first = first_key / BLOCK_N * BLOCK_N;
  const int nb = key_end > first ? (key_end - first + BLOCK_N - 1) / BLOCK_N : 0;
  const int gate_stage = nb % kFwdStages;
  if (tid == 0) {
    int count[kFwdBars];
#pragma unroll
    for (int i = 0; i < kFwdBars; ++i) count[i] = 1;
    count[3 + 2 * kFwdStages] = count[4 + 2 * kFwdStages] = 4;  // p_ready: consumer warps
    init_barriers(bars, count);
  }
  if (warp == kMmaWarp) seg8s::tmem_alloc<1>(scratch, kTmemCols);
  __syncthreads();
  const uint32_t tm0 = seg8::ld_shared_b32(scratch);
  constexpr int kColS = 256, kColP = 384;
  // The first chunk's state becomes the running state in place; later chunks use the other half.
  auto state_col = [&](int b) { return (first + b * BLOCK_N) / CHUNK_KV == first / CHUNK_KV ? 0 : 128; };
  // Keys of block b that any row sees, rounded up to a 16-wide step.
  auto keys16 = [&](int b) { return min(BLOCK_N, (key_end - first - b * BLOCK_N + 15) / 16 * 16); };

  if (warp == kLoadWarp) {
    {
      const uint32_t one = seg8s::elect_one();
      if (one) mbar_arrive_expect_tx(q_full, kTile128);
      tma_rows(qs, &maps.q, head, q_start + start_m, 2, q_full, one);
      for (int b = 0; b < nb; ++b) {
        const int s = b % kFwdStages, n0 = first + b * BLOCK_N;
        if (b >= kFwdStages) mbar_wait(empty_bar(s), (b / kFwdStages - 1) & 1);
        const uint32_t ks = ring + s * 2 * kTile64, vs = ks + kTile64;
        if (p.kv.paged) {
          const int pages = keys16(b) / PAGE;
          if (one) mbar_arrive_expect_tx(full(s), pages * PAGE * D * 2 * 2);
          for (int i = 0; i < pages; ++i) {
            const int row = p.kv.block_table[seq * p.kv.bt_stride + n0 / PAGE + i] * PAGE;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              tma_box(ks + c * kBox + i * PAGE * 128, &maps.k, 64 * c, kv_head, row, full(s), one);
              tma_box(vs + c * kBox + i * PAGE * 128, &maps.v, 64 * c, kv_head, row, full(s), one);
            }
          }
        } else {
          const int row = p.kv.kv_start[seq] + n0;
          if (one) mbar_arrive_expect_tx(full(s), 2 * kTile64);
          tma_rows(ks, &maps.k, kv_head, row, 1, full(s), one);
          tma_rows(vs, &maps.v, kv_head, row, 1, full(s), one);
        }
      }
      // The gate rows follow the last key block.
      if (nb >= kFwdStages) mbar_wait(empty_bar(gate_stage), (nb / kFwdStages - 1) & 1);
      if (one) mbar_arrive_expect_tx(full(gate_stage), kTile128);
      tma_rows(ring + gate_stage * 2 * kTile64, &maps.gate, head, q_start + start_m, 2, full(gate_stage), one);
    }
  } else if (warp == kMmaWarp) {
    if (nb > 0) {
      const uint32_t one = seg8s::elect_one();
      const uint64_t dq = make_desc(qs, false);
      auto scores = [&](int b) {
        const int s = b % kFwdStages;
        mbar_wait(full(s), (b / kFwdStages) & 1);
        tc_after_sync();
        const uint32_t ks = ring + s * 2 * kTile64, id = make_idesc<1>(false, false, keys16(b));
        // Keys past the end of the sequence are zero, whatever their page holds (0 * NaN).
        const int past = kv_len - first - b * BLOCK_N;
        if (past < keys16(b)) {
          for (int u = lane; u < (keys16(b) - past) * 16; u += 32)
            *reinterpret_cast<uint4*>(out_s + (ks - qs) + kTile64 + u % 2 * kBox + (past + u / 16) * 128 +
                                      u % 16 / 2 * 16) = make_uint4(0, 0, 0, 0);
          __syncwarp();
          tc_before_sync();
          tc_after_sync();
        }
        mma_heads(tm0 + kColS + (b & 1) * 64, dq, make_desc(ks, false), id, false, one);
        umma_commit<1>(s_full(b), one);
      };
      const uint32_t id = make_idesc<1>(false, true, D);
      mbar_wait(q_full, 0);
      scores(0);
      if (nb > 1) scores(1);
      for (int b = 0; b < nb; ++b) {
        mbar_wait(p_ready(b), (b >> 1) & 1);
        tc_after_sync();
        const int s = b % kFwdStages, steps = keys16(b) / 16;
        uint32_t off[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) off[i] = seg8::ld_shared_b32(off_s + (b & 1) * 16 + 4 * i);
        const uint32_t acc = tm0 + state_col(b), ps = tm0 + kColP + (b & 1) * 32;
        const uint64_t dv = make_desc(ring + s * 2 * kTile64 + kTile64, true);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
          if (kc < steps) mma_ts(acc, ps + 8 * kc, desc_add(dv, kc * seg8s::desc_step(true)), id, off, one);
        umma_commit<1>(pv_done(b), one);
        umma_commit<1>(empty_bar(s), one);
        if (b + 2 < nb) scores(b + 2);
      }
    }
  } else {
    const uint32_t tm = tm0 | (static_cast<uint32_t>(warp * 32) << 16);
    // A lane past the sequence follows the last row (its results are not stored).
    const int i = min(start_m + tid, q_len - 1);
    const bool valid = start_m + tid < q_len;
    const int64_t tok = static_cast<int64_t>(q_start) + i;
    const int pos = pos0 + i;
    const int lo = p.local ? max(pos - LOCAL_WINDOW + 1, 0) : 0, hi = min(pos, kv_len - 1);
    float m = NEG_INF, l = 0.0f, run_m = NEG_INF, run_l = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const int n0 = first + b * BLOCK_N;
      const bool reset = b == 0 || n0 % CHUNK_KV == 0;
      if (reset) {
        m = NEG_INF;
        l = 0.0f;
      }
      mbar_wait(s_full(b), (b >> 1) & 1);
      tc_after_sync();
      float x[64];
      tmem_ld32(tm + kColS + (b & 1) * 64, x);
      tmem_ld32(tm + kColS + (b & 1) * 64 + 32, x + 32);
      tc_wait_ld();
      const Range vis{lo - n0, hi - n0};
      float row_max = NEG_INF;
#pragma unroll
      for (int j = 0; j < 64; ++j) x[j] = fmul(x[j], p.scale_log2);
      if (!vis.all_warp())
#pragma unroll
        for (int j = 0; j < 64; ++j) x[j] = vis.has(j) ? x[j] : NEG_INF;
#pragma unroll
      for (int j = 0; j < 64; ++j) row_max = fmaxf(row_max, x[j]);
      const bool none = row_max == NEG_INF;  // no visible key: the row keeps its state
      const float m_new = fmaxf(m, row_max), m_safe = m_new == NEG_INF ? 0.0f : m_new;
      const float alpha = ex2(fsub(m, m_safe));
#pragma unroll
      for (int j = 0; j < 64; ++j) x[j] = ex2(fsub(x[j], m_safe));
      const float l_next = fadd(fmul(l, alpha), fold64(x));
      l = none ? l : l_next;
      m = none ? m : m_new;
      uint32_t w[32];
#pragma unroll
      for (int j = 0; j < 32; ++j) w[j] = pack_bf16(x[2 * j], x[2 * j + 1]);
      tmem_st32(tm + kColP + (b & 1) * 32, w);

      const uint32_t acc = tm + state_col(b);
      if (b > 0) {
        mbar_wait(pv_done(b - 1), ((b - 1) >> 1) & 1);
        tc_after_sync();
      }
      if (reset) {
        tmem_zero128(acc);
      } else if (__any_sync(0xffffffffu, !none && alpha != 1.0f)) {
        float a[128];
#pragma unroll
        for (int c = 0; c < 128; c += 32) tmem_ld32(acc + c, a + c);
        tc_wait_ld();
        if (!none)
#pragma unroll
          for (int j = 0; j < 128; ++j) a[j] = fmul(a[j], alpha);
#pragma unroll
        for (int c = 0; c < 128; c += 32) tmem_st32(acc + c, a + c);
      }
      const uint32_t off = __ballot_sync(0xffffffffu, none);
      if (lane == 0) seg8::st_shared_b32(off_s + (b & 1) * 16 + 4 * warp, off);
      tc_wait_st();
      tc_before_sync();
      if (lane == 0) mbar_arrive(p_ready(b));

      if (b + 1 < nb && (n0 + BLOCK_N) % CHUNK_KV != 0) continue;
      // End of a chunk: merge it into the running state (contract section 4, step 3).
      mbar_wait(pv_done(b), (b >> 1) & 1);
      tc_after_sync();
      if (state_col(b) == 0) {
        run_m = m;
        run_l = l;
        continue;
      }
      const bool chunk_empty = m == NEG_INF, prev_empty = run_m == NEG_INF;
      const float t_new = fmaxf(run_m, m), t_safe = t_new == NEG_INF ? 0.0f : t_new;
      const float fa = ex2(fsub(run_m, t_safe)), fb = ex2(fsub(m, t_safe));
#pragma unroll
      for (int c = 0; c < 128; c += 32) {
        float r[32], a[32];
        tmem_ld32(tm + c, r);
        tmem_ld32(acc + c, a);
        tc_wait_ld();
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const float merged = fadd(fmul(r[j], fa), fmul(a[j], fb));
          r[j] = chunk_empty ? r[j] : (prev_empty ? a[j] : merged);
        }
        tmem_st32(tm + c, r);
      }
      const float l_merged = fadd(fmul(run_l, fa), fmul(l, fb));
      run_l = chunk_empty ? run_l : (prev_empty ? l : l_merged);
      run_m = chunk_empty ? run_m : t_new;
    }
    tc_wait_st();
    // O_b = B(acc / l + 0), into the shared memory of Q (every score is done).
    const bool nonempty = run_l > 0.0f;
    const float l_div = nonempty ? run_l : 1.0f, rl = rcp_step(l_div);
#pragma unroll
    for (int c = 0; c < 128; c += 32) {
      float a[32];
      tmem_ld32(tm + c, a);
      tc_wait_ld();
      bool fast = l_div >= kMassLo && l_div < kMassHi;
#pragma unroll
      for (int j = 0; j < 32; ++j) fast = fast && fabsf(a[j]) >= kAccLo && fabsf(a[j]) < kAccHi;
      if (__all_sync(0xffffffffu, fast || !nonempty)) {
#pragma unroll
        for (int j = 0; j < 32; ++j) a[j] = div_fast(a[j], l_div, rl);
      } else {
        for (int j = 0; j < 32; ++j) a[j] = fdiv(a[j], l_div);
      }
#pragma unroll
      for (int j = 0; j < 32; ++j) a[j] = nonempty ? fadd(a[j], 0.0f) : 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u)
        *out_unit<256>(out_s, tid, c / 8 + u) =
            make_uint4(pack_bf16(a[8 * u], a[8 * u + 1]), pack_bf16(a[8 * u + 2], a[8 * u + 3]),
                       pack_bf16(a[8 * u + 4], a[8 * u + 5]), pack_bf16(a[8 * u + 6], a[8 * u + 7]));
    }
    if (valid && p.save_aux)
      p.lse[static_cast<int64_t>(head) * p.total_q + tok] = lse2_of(run_m, run_l);
  }
  __syncthreads();
  if (warp == kMmaWarp) seg8s::tmem_free<1>(tm0, kTmemCols);
  // y = B(F(O_b) * sigmoid(gate)), 8 elements per thread and step.
  const int rows = min(kRows, q_len - start_m);
  const int64_t out0 = (static_cast<int64_t>(q_start) + start_m) * (p.heads.q * D) + head * D;
  mbar_wait(full(gate_stage), (nb / kFwdStages) & 1);
  const uint8_t* const gate_s = out_s + (ring - qs) + gate_stage * 2 * kTile64;
  for (int u = tid; u < rows * 16; u += kThreads) {
    const int row = u / 16, unit = u % 16;
    const int64_t at = out0 + static_cast<int64_t>(row) * (p.heads.q * D) + unit * 8;
    const uint4 ob = *out_unit<256>(out_s, row, unit);
    // SWIZZLE_128B: the 16-byte units of a 128-byte box row are XORed with the row index.
    const uint4 gv = *reinterpret_cast<const uint4*>(
        gate_s + (unit / 8 * kRows + row) * 128 + ((unit % 8) ^ (row & 7)) * 16);
    const uint32_t ow[4] = {ob.x, ob.y, ob.z, ob.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float g[8], y[8];
    bool fast = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gate = j % 2 ? seg8s::bf16_hi(gw[j / 2]) : seg8s::bf16_lo(gw[j / 2]);
      g[j] = fadd(1.0f, ex2(fmul(-gate, p.log2e)));
      fast = fast && g[j] < kSigHi;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = div_fast(1.0f, g[j], rcp_step(g[j]));
    if (!fast)
      for (int j = 0; j < 8; ++j) y[j] = fdiv(1.0f, g[j]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      y[j] = fmul(j % 2 ? seg8s::bf16_hi(ow[j / 2]) : seg8s::bf16_lo(ow[j / 2]), y[j]);
    *reinterpret_cast<uint4*>(p.y + at) =
        make_uint4(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]), pack_bf16(y[4], y[5]), pack_bf16(y[6], y[7]));
    if (p.save_aux) *reinterpret_cast<uint4*>(p.ob + at) = ob;
  }
}

// ---------------------------------------------------------------------------------------------
// dP mean, then dQ (contract section 5, steps 2-5): one CTA per (128 query rows, head, sequence),
// two passes over the key blocks. Step e = pass * nb + b computes S_b and dP_b; pass 0 folds the
// center and residual, pass 1 appends B(ds_hi) K and B(ds_lo) K to the dq chain.
//   tensor memory: S (2 x 64) | dP (2 x 64) | ds hi, lo (2 x 2 x 32) | dq (128)
// ---------------------------------------------------------------------------------------------
constexpr int kDqStages = 4;
constexpr int kDqBars = 1 + 2 * kDqStages + 8;
constexpr int kDqSmem = 1024 + 3 * kTile128 + kDqStages * 2 * kTile64 + 8 * kDqBars + 16;
static_assert(kDqSmem <= seg8s::kSmemLimit && kFwdSmem <= seg8s::kSmemLimit, "shared memory limit");

__global__ void __launch_bounds__(kThreads, 1)
    bwd_dq_sm100_kernel(const __grid_constant__ Maps maps, const BwdParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t qs = (seg8::smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* const out_s = smem_raw + (qs - seg8::smem_u32(smem_raw));
  const uint32_t his = qs + kTile128, los = his + kTile128, ring = los + kTile128;
  const uint32_t bars = ring + kDqStages * 2 * kTile64, scratch = bars + 8 * kDqBars;
  const uint32_t q_full = bars;
  auto full = [&](int s) { return bars + 8u * (1 + s); };
  auto empty_bar = [&](int s) { return bars + 8u * (1 + kDqStages + s); };
  auto s_full = [&](int e) { return bars + 8u * (1 + 2 * kDqStages + (e & 1)); };
  auto s_free = [&](int e) { return bars + 8u * (3 + 2 * kDqStages + (e & 1)); };
  auto ds_ready = [&](int d) { return bars + 8u * (5 + 2 * kDqStages + (d & 1)); };
  auto dq_done = [&](int d) { return bars + 8u * (7 + 2 * kDqStages + (d & 1)); };
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int tile = gridDim.y - 1 - blockIdx.y, head = blockIdx.x, seq = blockIdx.z;
  seg8s::grid_launch_dependents();
  seg8s::grid_wait();
  const int start = p.cu[seq], length = p.cu[seq + 1] - start, start_m = tile * kRows;
  if (start_m >= length) return;
  const int kv_head = head / p.heads.group;
  const int end = min(length, start_m + kRows);
  const int first = p.local ? max(start_m - LOCAL_WINDOW, 0) : 0;  // a multiple of 64
  const int nb = (end - first + BLOCK_N - 1) / BLOCK_N;
  if (tid == 0) {
    int count[kDqBars];
#pragma unroll
    for (int i = 0; i < kDqBars; ++i) count[i] = 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) count[3 + 2 * kDqStages + i] = 4;  // s_free, ds_ready: consumer warps
    init_barriers(bars, count);
  }
  if (warp == kMmaWarp) seg8s::tmem_alloc<1>(scratch, kTmemCols);
  __syncthreads();
  const uint32_t tm0 = seg8::ld_shared_b32(scratch);
  constexpr int kColS = 0, kColP = 128, kColDs = 256, kColDq = 384;

  if (warp == kLoadWarp) {
    {
      const uint32_t one = seg8s::elect_one();
      if (one) mbar_arrive_expect_tx(q_full, 3 * kTile128);
      tma_rows(qs, &maps.q, head, start + start_m, 2, q_full, one);
      tma_rows(his, &maps.hi, head, start + start_m, 2, q_full, one);
      tma_rows(los, &maps.lo, head, start + start_m, 2, q_full, one);
      for (int e = 0; e < 2 * nb; ++e) {
        const int s = e % kDqStages, row = start + first + e % nb * BLOCK_N;
        if (e >= kDqStages) mbar_wait(empty_bar(s), (e / kDqStages - 1) & 1);
        const uint32_t ks = ring + s * 2 * kTile64;
        if (one) mbar_arrive_expect_tx(full(s), 2 * kTile64);
        tma_rows(ks, &maps.k, kv_head, row, 1, full(s), one);
        tma_rows(ks + kTile64, &maps.v, kv_head, row, 1, full(s), one);
      }
    }
  } else if (warp == kMmaWarp) {
    {
      const uint32_t one = seg8s::elect_one();
      const uint32_t id64 = make_idesc<1>(false, false, 64), id = make_idesc<1>(false, true, D);
      const uint32_t off[4] = {0, 0, 0, 0};
      const uint64_t dq = make_desc(qs, false), dhi = make_desc(his, false), dlo = make_desc(los, false);
      auto products = [&](int e) {
        const int s = e % kDqStages;
        mbar_wait(full(s), (e / kDqStages) & 1);
        tc_after_sync();
        const uint32_t ks = ring + s * 2 * kTile64, vs = ks + kTile64;
        const uint32_t sc = tm0 + kColS + (e & 1) * 64, dp = tm0 + kColP + (e & 1) * 64;
        const uint64_t dv = make_desc(vs, false);
        mma_heads(sc, dq, make_desc(ks, false), id64, false, one);
        mma_heads(dp, dhi, dv, id64, false, one);
        mma_heads(dp, dlo, dv, id64, true, one);
        umma_commit<1>(s_full(e), one);
        if (e < nb) umma_commit<1>(empty_bar(s), one);
      };
      mbar_wait(q_full, 0);
      products(0);
      products(1);
      for (int e = 0; e < 2 * nb; ++e) {
        mbar_wait(s_free(e), (e >> 1) & 1);
        tc_after_sync();
        if (e + 2 < 2 * nb) products(e + 2);
        if (e >= nb) {
          const int s = e % kDqStages, d = e - nb;
          mbar_wait(ds_ready(d), (d >> 1) & 1);
          tc_after_sync();
          const uint32_t ds = tm0 + kColDs + (d & 1) * 64;
          const uint64_t dk = make_desc(ring + s * 2 * kTile64, true);
#pragma unroll
          for (int kc = 0; kc < 8; ++kc)  // ds_hi, then ds_lo
            mma_ts(tm0 + kColDq, ds + 8 * kc, desc_add(dk, kc % 4 * seg8s::desc_step(true)), id, off, one);
          umma_commit<1>(dq_done(d), one);
          umma_commit<1>(empty_bar(s), one);
        }
      }
    }
  } else {
    const uint32_t tm = tm0 | (static_cast<uint32_t>(warp * 32) << 16);
    // A lane past the sequence follows the last row (its results are not stored).
    const int i = min(start_m + tid, length - 1);
    const bool valid = start_m + tid < length;
    const int64_t tok = static_cast<int64_t>(start) + i;
    const float lse = p.lse[static_cast<int64_t>(head) * p.total + tok];
    const bool live = lse > NEG_INF;
    const float lse_safe = live ? lse : 0.0f;
    const int lo = live ? (p.local ? i - LOCAL_WINDOW + 1 : 0) : INT_MAX / 2;
    float delta = 0.0f, mass = 0.0f, center = 0.0f;
    tmem_zero128(tm + kColDq);
    for (int e = 0; e < 2 * nb; ++e) {
      const int n0 = first + e % nb * BLOCK_N, d = e - nb;
      if (d == 0) {
        delta = fsub(delta, fmul(center, mass));
        if (valid) {
          const int64_t idx = 2LL * head * p.total + tok;
          p.delta_out[idx] = center;
          p.delta_out[idx + p.total] = delta;
        }
      }
      mbar_wait(s_full(e), (e >> 1) & 1);
      tc_after_sync();
      float x[64], y[64];
      const uint32_t sc = tm + kColS + (e & 1) * 64, dp = tm + kColP + (e & 1) * 64;
      tmem_ld32(sc, x);
      tmem_ld32(sc + 32, x + 32);
      tmem_ld32(dp, y);
      tmem_ld32(dp + 32, y + 32);
      tc_wait_ld();
      if (e == 0) tc_wait_st();  // the zeroed dq
      tc_before_sync();
      if (lane == 0) mbar_arrive(s_free(e));
      const Range vis{lo - n0, i - n0};
      const bool all = vis.all_warp();
      if (d < 0) {
        // The key with p > 0.75, if any, is the center; the others give the residual. Fold as if there
        // were none (then the center fold is +0), and redo the block for a warp that has one.
        float py[64], top = 0.0f;
        if (all) {
#pragma unroll
          for (int j = 0; j < 64; ++j) x[j] = ex2(fsub(fmul(x[j], p.scale_log2), lse_safe));
        } else {
#pragma unroll
          for (int j = 0; j < 64; ++j)
            x[j] = vis.has(j) ? ex2(fsub(fmul(x[j], p.scale_log2), lse_safe)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 64; ++j) {
          top = fmaxf(top, x[j]);
          py[j] = fmul(x[j], y[j]);
        }
        float f_mass = fold64(x), f_delta = fold64(py);
        if (__any_sync(0xffffffffu, top > 0.75f)) {
#pragma unroll
          for (int j = 0; j < 64; ++j) {
            const bool dominant = x[j] > 0.75f;
            x[j] = dominant ? 0.0f : x[j];
            py[j] = fmul(x[j], y[j]);
            y[j] = dominant ? y[j] : 0.0f;
          }
          f_mass = fold64(x);
          f_delta = fold64(py);
          center = fadd(center, fold64(y));
        }
        mass = fadd(mass, f_mass);
        delta = fadd(delta, f_delta);
        continue;
      }
      uint32_t hi[32], low[32];
      auto residual = [&](auto masked) {
#pragma unroll
        for (int j = 0; j < 64; ++j) {
          x[j] = ex2(fsub(fmul(x[j], p.scale_log2), lse_safe));
          if constexpr (masked) x[j] = vis.has(j) ? x[j] : 0.0f;
          x[j] = fmul(x[j], fsub(fsub(y[j], center), delta));
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          hi[j] = pack_bf16(x[2 * j], x[2 * j + 1]);
          low[j] = pack_bf16(fsub(x[2 * j], seg8s::bf16_lo(hi[j])),
                             fsub(x[2 * j + 1], seg8s::bf16_hi(hi[j])));
        }
      };
      if (all) residual(std::false_type{});
      else residual(std::true_type{});
      if (d >= 2) {
        mbar_wait(dq_done(d), ((d - 2) >> 1) & 1);
        tc_after_sync();
      }
      tmem_st32(tm + kColDs + (d & 1) * 64, hi);
      tmem_st32(tm + kColDs + (d & 1) * 64 + 32, low);
      tc_wait_st();
      tc_before_sync();
      if (lane == 0) mbar_arrive(ds_ready(d));
    }
    mbar_wait(dq_done(nb - 1), ((nb - 1) >> 1) & 1);
    tc_after_sync();
#pragma unroll
    for (int c = 0; c < 128; c += 32) {
      float a[32];
      tmem_ld32(tm + kColDq + c, a);
      tc_wait_ld();
#pragma unroll
      for (int j = 0; j < 32; ++j) a[j] = fmul(a[j], p.sm_scale);
#pragma unroll
      for (int u = 0; u < 4; ++u)
        *out_unit<256>(out_s, tid, c / 8 + u) =
            make_uint4(pack_bf16(a[8 * u], a[8 * u + 1]), pack_bf16(a[8 * u + 2], a[8 * u + 3]),
                       pack_bf16(a[8 * u + 4], a[8 * u + 5]), pack_bf16(a[8 * u + 6], a[8 * u + 7]));
    }
  }
  __syncthreads();
  if (warp == kMmaWarp) seg8s::tmem_free<1>(tm0, kTmemCols);
  store_rows<256>(out_s, p.dq + ((static_cast<int64_t>(start) + start_m) * p.heads.q + head) * D,
                  static_cast<int64_t>(p.heads.q) * D * 2, end - start_m);
}

// ---------------------------------------------------------------------------------------------
// dK / dV partials (contract section 5, step 6): one CTA per (two 64-key blocks, KV head x group x
// query chunk, sequence); the heads of the group ascending, for each the 64-row query tiles of the
// chunk ascending, on one chain per output.
//   tensor memory: S^T | dP^T | B(P^T), ds hi, ds lo (32 each) | dv | dk
// ---------------------------------------------------------------------------------------------
constexpr int kKvStages = 3;                                 // query tiles in flight: [Q][dO hi][dO lo]
constexpr int kKvAux = 3 * 64 * 4;                           // lse2, center, residual of the 64 queries
constexpr int kKvBars = 1 + 2 * kKvStages + 4;
constexpr int kKvSmem =
    1024 + 2 * kTile128 + kKvStages * (3 * kTile64 + kKvAux) + 8 * kKvBars + 16;
static_assert(kKvSmem <= seg8s::kSmemLimit && 2 * kRows * 512 <= kKvSmem - 1024, "shared memory limit");

__global__ void __launch_bounds__(kThreads, 1)
    bwd_dkdv_sm100_kernel(const __grid_constant__ Maps maps, const BwdParams p, int key_start,
                          int64_t workspace_rows) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t ks = (seg8::smem_u32(smem_raw) + 1023u) & ~1023u, vs = ks + kTile128;
  uint8_t* const out_s = smem_raw + (ks - seg8::smem_u32(smem_raw));  // dv, then dk: 64 KB each
  const uint32_t ring = vs + kTile128, aux0 = ring + kKvStages * 3 * kTile64;
  const uint32_t bars = aux0 + kKvStages * kKvAux, scratch = bars + 8 * kKvBars;
  const uint32_t kv_full = bars;
  auto full = [&](int s) { return bars + 8u * (1 + s); };
  auto empty_bar = [&](int s) { return bars + 8u * (1 + kKvStages + s); };
  const uint32_t s_full = bars + 8u * (1 + 2 * kKvStages), loaded = s_full + 8, ready = s_full + 16,
                 d_done = s_full + 24;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int groups = p.heads.group / HEAD_GROUP;
  // Low keys (seen by every later chunk) first.
  const int hg = blockIdx.x / NUM_QCHUNKS, chunk = blockIdx.x % NUM_QCHUNKS, seq = blockIdx.z;
  const int kv_head = hg / groups, grp = hg % groups;
  seg8s::grid_launch_dependents();
  seg8s::grid_wait();
  const int start = p.cu[seq], length = p.cu[seq + 1] - start;
  const int n0 = key_start + blockIdx.y * kRows;
  if (n0 >= length) return;
  const int chunk_len = (length + NUM_QCHUNKS - 1) / NUM_QCHUNKS;
  const int c0 = min(chunk * chunk_len, length), c1 = min(c0 + chunk_len, length);
  // Query tiles (64-row steps from c0) that see a key of this CTA.
  const int stop_m = p.local ? min(c1, n0 + kRows - 1 + LOCAL_WINDOW) : c1;
  const int first_m = n0 >= c1 ? stop_m : c0 + max((n0 - c0) / 64 * 64, 0);
  const int tiles = stop_m > first_m ? (stop_m - first_m + 63) / 64 : 0, steps = HEAD_GROUP * tiles;
  const int rows_out = min(kRows, length - n0);
  const int64_t pitch = static_cast<int64_t>(p.heads.kv) * D;
  const int64_t base =
      ((static_cast<int64_t>(chunk) * groups + grp) * workspace_rows + start + n0 - key_start) * pitch +
      kv_head * D;
  if (tiles == 0) {
    for (int u = tid; u < rows_out * 32; u += kThreads) {
      const int64_t at = base + u / 32 * pitch + u % 32 * 4;
      *reinterpret_cast<float4*>(p.pdk + at) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(p.pdv + at) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }
  if (tid == 0) {
    int count[kKvBars];
#pragma unroll
    for (int i = 0; i < kKvBars; ++i) count[i] = 1;
#pragma unroll
    for (int s = 0; s < kKvStages; ++s) count[1 + s] = 2;             // the boxes and the aux rows
    count[2 + 2 * kKvStages] = count[3 + 2 * kKvStages] = 4;          // loaded, ready: consumers
    init_barriers(bars, count);
  }
  if (warp == kMmaWarp) seg8s::tmem_alloc<1>(scratch, kTmemCols);
  __syncthreads();
  const uint32_t tm0 = seg8::ld_shared_b32(scratch);
  constexpr int kColS = 0, kColP = 64, kColPt = 128, kColDs = 160, kColDv = 256, kColDk = 384;
  auto tile_rows = [&](int e) { return min(64, c1 - first_m - e % tiles * 64); };

  if (warp == kLoadWarp) {
    const uint32_t one = seg8s::elect_one();
    if (one) mbar_arrive_expect_tx(kv_full, 2 * kTile128);
    tma_rows(ks, &maps.k, kv_head, start + n0, 2, kv_full, one);
    tma_rows(vs, &maps.v, kv_head, start + n0, 2, kv_full, one);
    for (int e = 0; e < steps; ++e) {
      const int s = e % kKvStages, m0 = first_m + e % tiles * 64, rows = tile_rows(e);
      const int head = kv_head * p.heads.group + grp * HEAD_GROUP + e / tiles;
      if (e >= kKvStages) mbar_wait(empty_bar(s), (e / kKvStages - 1) & 1);
      const uint32_t st = ring + s * 3 * kTile64;
      if (one) mbar_arrive_expect_tx(full(s), 3 * kTile64);
      tma_rows(st, &maps.q, head, start + m0, 1, full(s), one);
      tma_rows(st + kTile64, &maps.hi, head, start + m0, 1, full(s), one);
      tma_rows(st + 2 * kTile64, &maps.lo, head, start + m0, 1, full(s), one);
      // A dead query (padding, empty row) gets lse2 = +inf, so its p is 0.
      const uint32_t aux = aux0 + s * kKvAux;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int qi = lane + 32 * h;
        float lse = -NEG_INF, center = 0.0f, dlt = 0.0f;
        if (qi < rows) {
          const int64_t tk = static_cast<int64_t>(start) + m0 + qi, idx = 2LL * head * p.total + tk;
          const float v = p.lse[static_cast<int64_t>(head) * p.total + tk];
          lse = v > NEG_INF ? v : -NEG_INF;
          center = p.delta[idx];
          dlt = p.delta[idx + p.total];
        }
        seg8::st_shared_b32(aux + 4 * qi, __float_as_uint(lse));
        seg8::st_shared_b32(aux + 256 + 4 * qi, __float_as_uint(center));
        seg8::st_shared_b32(aux + 512 + 4 * qi, __float_as_uint(dlt));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(full(s));
    }
  } else if (warp == kMmaWarp) {
    {
      const uint32_t one = seg8s::elect_one();
      const uint32_t id = make_idesc<1>(false, true, D), off[4] = {0, 0, 0, 0};
      const uint64_t dk = make_desc(ks, false), dv = make_desc(vs, false);
      auto products = [&](int e) {
        const int s = e % kKvStages;
        mbar_wait(full(s), (e / kKvStages) & 1);
        tc_after_sync();
        const uint32_t q = ring + s * 3 * kTile64, hi = q + kTile64, lo = hi + kTile64;
        const uint32_t idn = make_idesc<1>(false, false, (tile_rows(e) + 15) / 16 * 16);
        mma_heads(tm0 + kColS, dk, make_desc(q, false), idn, false, one);
        mma_heads(tm0 + kColP, dv, make_desc(hi, false), idn, false, one);
        mma_heads(tm0 + kColP, dv, make_desc(lo, false), idn, true, one);
        umma_commit<1>(s_full, one);
      };
      mbar_wait(kv_full, 0);
      products(0);
      for (int e = 0; e < steps; ++e) {
        mbar_wait(loaded, e & 1);
        tc_after_sync();
        if (e + 1 < steps) products(e + 1);
        mbar_wait(ready, e & 1);
        tc_after_sync();
        const int s = e % kKvStages, kcs = (tile_rows(e) + 15) / 16;
        const uint32_t q = ring + s * 3 * kTile64;
        const uint64_t db[2] = {make_desc(q + kTile64, true), make_desc(q, true)};
#pragma unroll
        for (int t = 0; t < 3; ++t)  // dv += P^T dO_hi; dk += ds_hi Q, then ds_lo Q
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
            if (kc < kcs)
              mma_ts(tm0 + (t == 0 ? kColDv : kColDk), tm0 + kColPt + 32 * t + 8 * kc,
                     desc_add(db[t > 0], kc * seg8s::desc_step(true)), id, off, one);
        umma_commit<1>(d_done, one);
        umma_commit<1>(empty_bar(s), one);
      }
    }
  } else {
    const uint32_t tm = tm0 | (static_cast<uint32_t>(warp * 32) << 16);
    const int key = min(n0 + tid, length - 1);  // a lane past the sequence follows the last key
    tmem_zero128(tm + kColDv);
    tmem_zero128(tm + kColDk);
    for (int e = 0; e < steps; ++e) {
      const int m0 = first_m + e % tiles * 64;
      const uint32_t aux = aux0 + e % kKvStages * kKvAux;
      // Queries of this tile that see the key.
      const Range vis{key - m0,
                      min(tile_rows(e) - 1, p.local ? key + LOCAL_WINDOW - 1 - m0 : 63)};
      mbar_wait(s_full, e & 1);
      tc_after_sync();
      float x[64], y[64];
      tmem_ld32(tm + kColS, x);
      tmem_ld32(tm + kColS + 32, x + 32);
      tmem_ld32(tm + kColP, y);
      tmem_ld32(tm + kColP + 32, y + 32);
      tc_wait_ld();
      if (e == 0) tc_wait_st();  // the zeroed chains
      tc_before_sync();
      if (lane == 0) mbar_arrive(loaded);
      uint32_t pt[32], hi[32], low[32];
      auto residual = [&](auto masked) {
#pragma unroll
        for (int j = 0; j < 64; j += 4) {
          const float4 l = seg8s::ld_shared_v4_f32(aux + 4 * j),
                       c = seg8s::ld_shared_v4_f32(aux + 256 + 4 * j),
                       r = seg8s::ld_shared_v4_f32(aux + 512 + 4 * j);
          const float lse[4] = {l.x, l.y, l.z, l.w}, center[4] = {c.x, c.y, c.z, c.w},
                      rest[4] = {r.x, r.y, r.z, r.w};
          float ds[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float pk = ex2(fsub(fmul(x[j + i], p.scale_log2), lse[i]));
            if constexpr (masked) pk = vis.has(j + i) ? pk : 0.0f;
            ds[i] = fmul(pk, fsub(fsub(y[j + i], center[i]), rest[i]));
            if constexpr (masked) ds[i] = vis.has(j + i) ? ds[i] : 0.0f;
            x[j + i] = pk;
          }
#pragma unroll
          for (int i = 0; i < 4; i += 2) {
            const int w = (j + i) / 2;
            pt[w] = pack_bf16(x[j + i], x[j + i + 1]);
            hi[w] = pack_bf16(ds[i], ds[i + 1]);
            low[w] = pack_bf16(fsub(ds[i], seg8s::bf16_lo(hi[w])), fsub(ds[i + 1], seg8s::bf16_hi(hi[w])));
          }
        }
      };
      if (vis.all_warp()) residual(std::false_type{});
      else residual(std::true_type{});
      if (e > 0) {
        mbar_wait(d_done, (e - 1) & 1);
        tc_after_sync();
      }
      tmem_st32(tm + kColPt, pt);
      tmem_st32(tm + kColDs, hi);
      tmem_st32(tm + kColDs + 32, low);
      tc_wait_st();
      tc_before_sync();
      if (lane == 0) mbar_arrive(ready);
    }
    mbar_wait(d_done, (steps - 1) & 1);
    tc_after_sync();
#pragma unroll
    for (int c = 0; c < 256; c += 32) {  // dv, dk
      float a[32];
      tmem_ld32(tm + kColDv + c, a);
      tc_wait_ld();
#pragma unroll
      for (int u = 0; u < 8; ++u)
        *out_unit<512>(out_s + c / 128 * kRows * 512, tid, c % 128 / 4 + u) =
            make_uint4(__float_as_uint(a[4 * u]), __float_as_uint(a[4 * u + 1]),
                       __float_as_uint(a[4 * u + 2]), __float_as_uint(a[4 * u + 3]));
    }
  }
  __syncthreads();
  if (warp == kMmaWarp) seg8s::tmem_free<1>(tm0, kTmemCols);
  store_rows<512>(out_s, p.pdv + base, pitch * 4, rows_out);
  store_rows<512>(out_s + kRows * 512, p.pdk + base, pitch * 4, rows_out);
}

// ---------------------------------------------------------------------------------------------
// Decode (one query token per sequence): the split schedule of contract section 4, one work item per
// (sequence, 512-key chunk, KV head), rows = the Q heads of the group. The grid is one CTA per SM and
// the items are the chunks that exist (counted from seqlen_k on the device), not the KV capacity.
//   1. S^T = K Q^T with the keys as MMA rows (tensor memory [128 keys][16 heads] x 4), masked, through
//      shared memory to one thread per (row, 64-key block): row max, prefix max, p, fold64, B(p).
//   2. acc = acc * alpha + B(p) V with mma.sync, a warp per 32 head columns: the chain is 16 rows wide
//      and needs alpha between blocks, so it stays in registers.
// A sequence of one chunk is finished here; the others leave their chunk states to decode_merge.
// ---------------------------------------------------------------------------------------------
constexpr int kDecThreads = 192, kDecCompute = 128;  // 4 compute warps, one loads, one issues MMAs
constexpr int kDecSeqs = 1024;                       // sequences per launch
constexpr int kDecStages = 5;                        // tiles of 128 keys: K 0..3, V 0..3, next item
constexpr int kDecQ = 2 * 16 * 128, kDecX = CHUNK_KV * 16 * 4;
constexpr int kDecBlocks = CHUNK_KV / BLOCK_N;
constexpr int kDecBars = 3 * kDecStages + 3;
constexpr int kDecSmem = 1024 + kDecStages * kTile128 + kDecQ + kDecX + 3 * kDecBlocks * 16 * 4 +
                         3 * 4 * kDecSeqs + 4 * CHUNK_KV / PAGE + 8 * kDecBars + 16;
static_assert(kDecSmem <= seg8s::kSmemLimit, "shared memory limit");

__device__ __forceinline__ void compute_barrier() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

// o = acc / l + 0, O_b = B(o), y = B(F(O_b) * sigmoid(gate)) of N column pairs (store_pair of the
// overlay source), every gate loaded before the first store.
template <int N>
__device__ __forceinline__ void store_pairs(const FwdParams& p, const int64_t (&at)[N],
                                            const float (&a)[2 * N], const float (&l)[N]) {
  __nv_bfloat162 g[N];
#pragma unroll
  for (int i = 0; i < N; ++i) g[i] = load_gate_pair(p.gate, at[i]);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const bool nonempty = l[i] > 0.0f;
    const float d = nonempty ? l[i] : 1.0f;
    const float o0 = nonempty ? fadd(fdiv(a[2 * i], d), 0.0f) : 0.0f;
    const float o1 = nonempty ? fadd(fdiv(a[2 * i + 1], d), 0.0f) : 0.0f;
    const uint32_t ob = pack_bf16(o0, o1);
    *reinterpret_cast<uint32_t*>(p.y + at[i]) =
        pack_bf16(fmul(seg8s::bf16_lo(ob), sigmoid_c(bf(g[i].x), p.log2e)),
                  fmul(seg8s::bf16_hi(ob), sigmoid_c(bf(g[i].y), p.log2e)));
    if (p.save_aux) *reinterpret_cast<uint32_t*>(p.ob + at[i]) = ob;
  }
}

__global__ void __launch_bounds__(kDecThreads, 1)
    decode_sm100_kernel(const __grid_constant__ Maps maps, const FwdParams p, int batch) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = seg8::smem_u32(smem_raw);
  const uint32_t ring = (raw + 1023u) & ~1023u, qs = ring + kDecStages * kTile128;
  uint8_t* const ring_s = smem_raw + (ring - raw);
  uint8_t* const x_s = ring_s + kDecStages * kTile128 + kDecQ;
  float* const rmax_s = reinterpret_cast<float*>(x_s + kDecX);  // [blocks][16]
  float* const alpha_s = rmax_s + kDecBlocks * 16;
  float* const lblk_s = alpha_s + kDecBlocks * 16;
  int* const len_s = reinterpret_cast<int*>(lblk_s + kDecBlocks * 16);
  int* const tok_s = len_s + kDecSeqs;
  int* const end_s = tok_s + kDecSeqs;  // work items up to and including the sequence
  int* const page_s = end_s + kDecSeqs;
  const uint32_t bars = seg8::smem_u32(page_s + CHUNK_KV / PAGE), scratch = bars + 8 * kDecBars;
  // K and V tiles are counted apart, so that whoever waits for tile i of a kind has waited for tile
  // i - kDecStages: a barrier tells only the parity of its last phase.
  auto k_full = [&](int i) { return bars + 8u * (i % kDecStages); };
  auto v_full = [&](int i) { return bars + 8u * (2 * kDecStages + i % kDecStages); };
  auto empty_bar = [&](int q) { return bars + 8u * (kDecStages + q % kDecStages); };
  auto phase = [](int q) { return static_cast<uint32_t>(q / kDecStages) & 1u; };
  const uint32_t q_full = bars + 24 * kDecStages, s_full = q_full + 8, s_free = q_full + 16;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  seg8s::grid_launch_dependents();
  if (tid == 0) {
    int count[kDecBars];
#pragma unroll
    for (int i = 0; i < kDecStages; ++i) {
      count[i] = count[2 * kDecStages + i] = 1;
      count[kDecStages + i] = 4;  // the compute warps (V), or the MMA warp for all of them (K)
    }
    count[3 * kDecStages] = count[3 * kDecStages + 1] = 1;
    count[3 * kDecStages + 2] = 4;
    init_barriers(bars, count);
  }
  if (warp == 5) seg8s::tmem_alloc<1>(scratch, 128);
  seg8s::grid_wait();

  auto first_chunk = [&](int len) { return p.local ? max(len - LOCAL_WINDOW, 0) / CHUNK_KV : 0; };
  auto chunks_of = [&](int len) { return (len + CHUNK_KV - 1) / CHUNK_KV - first_chunk(len); };
  // Items per sequence, then their running sum (a scan in every warp, then across the warps).
  int carry = 0;
  __syncthreads();
  for (int base = 0; base < batch; base += kDecCompute) {
    int sum = 0;
    const int sq = base + tid;
    if (warp < 4 && sq < batch) {
      const int len = p.seqlen_k[sq], tok = p.cu_q[sq], next = p.cu_q[sq + 1];
      len_s[sq] = len;
      tok_s[sq] = tok;
      sum = next > tok ? chunks_of(len) * p.heads.kv : 0;
      if (len == 0 && next > tok && blockIdx.x == 0) {  // no key, no work item: the output is zero
        const int64_t row = static_cast<int64_t>(p.heads.q) * D;
        for (int64_t i = 0; i < row; i += 8) {
          *reinterpret_cast<uint4*>(p.y + tok * row + i) = make_uint4(0, 0, 0, 0);
          if (p.save_aux) *reinterpret_cast<uint4*>(p.ob + tok * row + i) = make_uint4(0, 0, 0, 0);
        }
        for (int h = 0; p.save_aux && h < p.heads.q; ++h) p.lse[h * p.total_q + tok] = NEG_INF;
      }
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int up = __shfl_up_sync(0xffffffffu, sum, d);
      sum += lane >= d ? up : 0;
    }
    if (warp < 4 && lane == 31) page_s[warp] = sum;
    __syncthreads();
    int before = carry;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      before += w < warp ? page_s[w] : 0;
      carry += page_s[w];
    }
    if (warp < 4 && sq < batch) end_s[sq] = before + sum;
    __syncthreads();
  }
  const int items = carry;

  struct Item {
    int seq, chunk, kv, len, c0, b0, end, lo;  // keys [b0, end) are loaded, b0 a multiple of 64
    int t0, tiles;                             // 128-key tiles of the chunk
  };
  auto find = [&](int item) {
    Item it;
    for (int base = 0;; base += 32) {
      const uint32_t hit =
          __ballot_sync(0xffffffffu, base + lane < batch && end_s[min(base + lane, batch - 1)] > item);
      if (hit != 0) {
        it.seq = base + __ffs(hit) - 1;
        break;
      }
    }
    const int rank = item - (it.seq > 0 ? end_s[it.seq - 1] : 0);
    it.chunk = rank / p.heads.kv;
    it.kv = rank % p.heads.kv;
    it.len = len_s[it.seq];
    it.c0 = (first_chunk(it.len) + it.chunk) * CHUNK_KV;
    it.lo = p.local ? max(it.len - LOCAL_WINDOW, 0) : 0;
    it.b0 = max(it.c0, it.lo / BLOCK_N * BLOCK_N);
    it.end = min(it.c0 + CHUNK_KV, it.len);
    it.t0 = (it.b0 - it.c0) / kRows;
    it.tiles = (it.end - it.c0 + kRows - 1) / kRows - it.t0;
    return it;
  };

  int n = 0, done = 0;  // items so far, and their tiles of either kind (the ring holds 2 * done)
  if (warp == 4) {
    const uint32_t one = seg8s::elect_one();
    for (int item = blockIdx.x; item < items; item += gridDim.x, ++n) {
      const Item it = find(item);
      const int first = (it.b0 - it.c0) / PAGE, last = (it.end - it.c0 + PAGE - 1) / PAGE;
      if (lane >= first && lane < last)
        page_s[lane] = p.kv.paged ? p.kv.block_table[it.seq * p.kv.bt_stride + it.c0 / PAGE + lane] * PAGE
                                  : p.kv.kv_start[it.seq] + it.c0 + lane * PAGE;
      __syncwarp();
      if (n > 0) mbar_wait(s_free, (n - 1) & 1);
      if (one) mbar_arrive_expect_tx(q_full, 2 * p.heads.group * 128);
#pragma unroll
      for (int c = 0; c < 2; ++c)
        tma_box(qs + c * 16 * 128, &maps.q, 64 * c, it.kv * p.heads.group, tok_s[it.seq], q_full, one);
      for (int i = 0; i < 2 * it.tiles; ++i) {
        const bool key = i < it.tiles;
        const CUtensorMap* const map = key ? &maps.k : &maps.v;
        const int q = 2 * done + i, nth = done + i % it.tiles;
        const int p0 = (it.t0 + i % it.tiles) * (kRows / PAGE);
        const int lo = max(first - p0, 0), hi = min(last - p0, kRows / PAGE);
        if (q >= kDecStages) mbar_wait(empty_bar(q), phase(q - kDecStages));
        const uint32_t dst = ring + q % kDecStages * kTile128, bar = key ? k_full(nth) : v_full(nth);
        if (one) mbar_arrive_expect_tx(bar, (hi - lo) * PAGE * D * 2);
        for (int j = lo; j < hi; ++j) {
          const int row = page_s[p0 + j];
#pragma unroll
          for (int c = 0; c < 2; ++c)
            tma_box(dst + (c * kRows + j * PAGE) * 128, map, 64 * c, it.kv, row, bar, one);
        }
      }
      done += it.tiles;
    }
    return;
  }
  if (warp == 5) {
    const uint32_t one = seg8s::elect_one(), tm = seg8::ld_shared_b32(scratch);
    const uint32_t id = make_idesc<1>(false, false, 16);
    const uint64_t dq = make_desc(qs, false);
    for (int item = blockIdx.x; item < items; item += gridDim.x, ++n) {
      const Item it = find(item);
      mbar_wait(q_full, n & 1);
      for (int t = 0; t < it.tiles; ++t) {
        const int q = 2 * done + t;
        mbar_wait(k_full(done + t), phase(done + t));
        tc_after_sync();
        const uint64_t dk = make_desc(ring + q % kDecStages * kTile128, false);
        const uint32_t d = tm + 16 * (it.t0 + t);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const uint32_t k = kk % 4 * seg8s::desc_step(false);
          mma_ss(d, desc_add(dk, kk / 4 * (kRows * 128 / 16) + k), desc_add(dq, kk / 4 * (16 * 128 / 16) + k),
                 id, kk > 0, one);
        }
        if (one)
          for (int i = 0; i < 3; ++i) mbar_arrive(empty_bar(q));
        umma_commit<1>(empty_bar(q), one);
      }
      umma_commit<1>(s_full, one);
      done += it.tiles;
      mbar_wait(s_free, n & 1);
    }
    seg8s::tmem_free<1>(tm, 128);
    return;
  }

  const uint32_t tm = seg8::ld_shared_b32(scratch) | (static_cast<uint32_t>(warp * 32) << 16);
  const int g = lane / 4, t = lane % 4;
  for (int item = blockIdx.x; item < items; item += gridDim.x, ++n) {
    const Item it = find(item);
    const int nblocks = (it.end - it.b0 + BLOCK_N - 1) / BLOCK_N, b_first = (it.b0 - it.c0) / BLOCK_N;
    if (n > 0) compute_barrier();  // the last item's B(p) and alpha are read
    mbar_wait(s_full, n & 1);
    tc_after_sync();
    float s[64];
    tmem_ld32(tm, s);
    tmem_ld32(tm + 32, s + 32);
    tc_wait_ld();
    tc_before_sync();
    if (lane == 0) mbar_arrive(s_free);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int key = kt * kRows + tid, pos = it.c0 + key;
      const bool visible = pos >= it.lo && pos < it.len;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float4 v;
        v.x = visible ? fmul(s[16 * kt + 4 * u], p.scale_log2) : NEG_INF;
        v.y = visible ? fmul(s[16 * kt + 4 * u + 1], p.scale_log2) : NEG_INF;
        v.z = visible ? fmul(s[16 * kt + 4 * u + 2], p.scale_log2) : NEG_INF;
        v.w = visible ? fmul(s[16 * kt + 4 * u + 3], p.scale_log2) : NEG_INF;
        *reinterpret_cast<float4*>(x_s + key * 64 + (u ^ (key >> 1 & 3)) * 16) = v;
      }
    }
    compute_barrier();
    {
      // One thread per (row, block of the chunk).
      const int row = tid % 16, b = tid / 16;
      const bool in = b >= b_first && b < b_first + nblocks && row < p.heads.group;
      float x[64], row_max = NEG_INF;
#pragma unroll
      for (int j = 0; j < 64; ++j) {
        const int key = b * 64 + j;
        x[j] = *reinterpret_cast<const float*>(x_s + key * 64 + ((row / 4) ^ (key >> 1 & 3)) * 16 +
                                               row % 4 * 4);
        row_max = fmaxf(row_max, x[j]);
      }
      if (!in) row_max = NEG_INF;
      rmax_s[tid] = row_max;
      compute_barrier();  // row maxima; X is in registers, its memory now takes B(p)
      float m = NEG_INF;  // running maximum before block b
#pragma unroll
      for (int c = 0; c < kDecBlocks - 1; ++c) m = c < b ? fmaxf(m, rmax_s[c * 16 + row]) : m;
      const float m_new = fmaxf(m, row_max), m_safe = m_new == NEG_INF ? 0.0f : m_new;
      alpha_s[tid] = ex2(fsub(m, m_safe));
#pragma unroll
      for (int j = 0; j < 64; ++j) x[j] = in ? ex2(fsub(x[j], m_safe)) : 0.0f;
      lblk_s[tid] = fold64(x);
      // [block][k16 step][k / 8][row / 8][row % 8][pair]: no bank conflict on either side.
      uint32_t* const pw = reinterpret_cast<uint32_t*>(x_s) + b * 512 + row / 8 * 32 + row % 8 * 4;
#pragma unroll
      for (int w = 0; w < 32; ++w)
        pw[w / 8 * 128 + w % 8 / 4 * 64 + (w % 4 ^ row / 8)] = pack_bf16(x[2 * w], x[2 * w + 1]);
    }
    compute_barrier();  // B(p), alpha and the block sums

    float acc[4][4], m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int dl = 0; dl < 4; ++dl) acc[dl][0] = acc[dl][1] = acc[dl][2] = acc[dl][3] = 0.0f;
    int nth = done, q = 2 * done + it.tiles;  // V tiles follow the K tiles
    done += it.tiles;
    for (int b = b_first; b < b_first + nblocks; ++b) {
      const uint8_t* const v_s = ring_s + q % kDecStages * kTile128 + b % 2 * 64 * 128;
      if (b == b_first || b % 2 == 0) mbar_wait(v_full(nth), phase(nth));
      const int past = it.end - it.c0 - b * BLOCK_N;
      if (past < BLOCK_N) {  // keys past the end of the sequence are zero, whatever their page holds
        for (int u = tid; u < (BLOCK_N - past) * 16; u += kDecCompute)
          *reinterpret_cast<uint4*>(const_cast<uint8_t*>(v_s) +
                                    (u % 2 * kRows + past + u / 16) * 128 + u % 16 / 2 * 16) =
              make_uint4(0, 0, 0, 0);
        compute_barrier();
      }
      float alpha[2], old[4][4];
      bool none[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int at = b * 16 + g + 8 * r;
        const float rm = rmax_s[at];
        alpha[r] = alpha_s[at];
        none[r] = rm == NEG_INF;
        const float l_next = fadd(fmul(l[r], alpha[r]), lblk_s[at]);
        l[r] = none[r] ? l[r] : l_next;
        m[r] = none[r] ? m[r] : fmaxf(m[r], rm);
      }
#pragma unroll
      for (int dl = 0; dl < 4; ++dl)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          old[dl][e] = acc[dl][e];
          acc[dl][e] = fmul(acc[dl][e], alpha[e >> 1]);
        }
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const uint32_t* const pw = reinterpret_cast<const uint32_t*>(x_s) + (b * 4 + kc) * 128 + g * 4;
        const uint32_t a[4] = {pw[t], pw[32 + (t ^ 1)], pw[64 + t], pw[96 + (t ^ 1)]};
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
          // Lane l gives the row of matrix l / 8: rows of the k16 step, 8 head columns.
          const int key = 16 * kc + lane % 16, col8 = 2 * (2 * warp + dh) + lane / 16;
          uint32_t bv[4];
          ldsm_x4_t(bv, reinterpret_cast<const bf16*>(v_s + (col8 / 8 * kRows + key) * 128 +
                                                      ((col8 % 8) ^ (key & 7)) * 16));
          mma(acc[2 * dh], a, bv[0], bv[1]);
          mma(acc[2 * dh + 1], a, bv[2], bv[3]);
        }
      }
#pragma unroll
      for (int dl = 0; dl < 4; ++dl)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[dl][e] = none[e >> 1] ? old[dl][e] : acc[dl][e];
      if (b % 2 == 1 || b == b_first + nblocks - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty_bar(q));
        ++q, ++nth;
      }
    }

    const bool single = chunks_of(it.len) == 1;
    const int64_t tok = tok_s[it.seq];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = g + 8 * r, head = it.kv * p.heads.group + row;
      if (row >= p.heads.group) continue;
      if (single) {
        int64_t at[4];
        float a[8], ls[4];
#pragma unroll
        for (int dl = 0; dl < 4; ++dl) {
          at[dl] = (tok * p.heads.q + head) * D + 8 * (4 * warp + dl) + 2 * t;
          a[2 * dl] = acc[dl][2 * r];
          a[2 * dl + 1] = acc[dl][2 * r + 1];
          ls[dl] = l[r];
        }
        store_pairs<4>(p, at, a, ls);
        if (p.save_aux && warp == 0 && t == 0)
          p.lse[static_cast<int64_t>(head) * p.total_q + tok] = lse2_of(m[r], l[r]);
        continue;
      }
      const int64_t state = (static_cast<int64_t>(it.chunk) * p.total_q + tok) * p.heads.q + head;
      if (warp == 0 && t == 0) {
        p.pm[state] = m[r];
        p.pl[state] = l[r];
      }
#pragma unroll
      for (int dl = 0; dl < 4; ++dl)
        *reinterpret_cast<float2*>(p.pacc + state * D + 8 * (4 * warp + dl) + 2 * t) =
            make_float2(acc[dl][2 * r], acc[dl][2 * r + 1]);
    }
  }
}

// Ascending merge of the chunk states and the gate, for the sequences with more than one chunk: one CTA
// per (sequence, head), a thread per 4 columns.
__global__ void __launch_bounds__(32) decode_merge_sm100_kernel(const FwdParams p) {
  seg8s::grid_launch_dependents();
  seg8s::grid_wait();
  const int seq = blockIdx.y, head = blockIdx.x, col = threadIdx.x * 4;
  const int len = p.seqlen_k[seq], tok = p.cu_q[seq], next = p.cu_q[seq + 1];
  const int chunks = (len + CHUNK_KV - 1) / CHUNK_KV - (p.local ? max(len - LOCAL_WINDOW, 0) / CHUNK_KV : 0);
  if (next == tok || chunks == 1) return;
  float m = NEG_INF, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr int kAhead = 8;  // chunk states read ahead of the chain
  for (int c0 = 0; c0 < chunks; c0 += kAhead) {
    float mcs[kAhead], lcs[kAhead];
    float4 acs[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      const bool in = c0 + j < chunks;
      const int64_t state = (static_cast<int64_t>(in ? c0 + j : c0) * p.total_q + tok) * p.heads.q + head;
      mcs[j] = in ? p.pm[state] : NEG_INF;  // an empty chunk leaves the state as it is
      lcs[j] = p.pl[state];
      acs[j] = *reinterpret_cast<const float4*>(p.pacc + state * D + col);
    }
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      const float mc = mcs[j], lc = lcs[j];
      const bool chunk_empty = mc == NEG_INF, prev_empty = m == NEG_INF;
      const float m_new = fmaxf(m, mc), m_safe = m_new == NEG_INF ? 0.0f : m_new;
      const float fa = ex2(fsub(m, m_safe)), fb = ex2(fsub(mc, m_safe));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v = i == 0 ? acs[j].x : i == 1 ? acs[j].y : i == 2 ? acs[j].z : acs[j].w;
        const float merged = fadd(fmul(acc[i], fa), fmul(v, fb));
        acc[i] = chunk_empty ? acc[i] : (prev_empty ? v : merged);
      }
      const float l_merged = fadd(fmul(l, fa), fmul(lc, fb));
      l = chunk_empty ? l : (prev_empty ? lc : l_merged);
      m = chunk_empty ? m : m_new;
    }
  }
  const int64_t off = (static_cast<int64_t>(tok) * p.heads.q + head) * D + col;
  store_pairs<2>(p, {off, off + 2}, acc, {l, l});
  if (p.save_aux && col == 0) p.lse[static_cast<int64_t>(head) * p.total_q + tok] = lse2_of(m, l);
}

// ---------------------------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------------------------
// BF16 [rows, heads, 128] -> boxes of box_rows x 64 columns of one head.
inline void encode(CUtensorMap* m, const void* ptr, int64_t rows, int64_t heads, int box_rows,
                   int box_heads = 1) {
  if (rows == 0) return;
  const cuuint64_t dims[3] = {D, static_cast<cuuint64_t>(heads), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[2] = {D * 2, static_cast<cuuint64_t>(heads) * D * 2};
  const cuuint32_t box[3] = {64, static_cast<cuuint32_t>(box_heads), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "gated attention: cuTensorMapEncodeTiled failed (", int(r), ")");
}

inline void require_sm100(int device) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  TORCH_CHECK(major == 10, "gated attention: this build serves SM100 (Blackwell); device is sm_", major, "x");
}

template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), dim3 grid, int threads, int smem, const Args&... args) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// gated_attention_forward: same arguments, same checks.
inline std::vector<torch::Tensor> forward(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                          torch::Tensor gate, torch::Tensor cu_seqlens_q,
                                          torch::Tensor seqlen_k, torch::optional<torch::Tensor> kv_start,
                                          torch::optional<torch::Tensor> block_table,
                                          int64_t max_seqlen_q, int64_t max_seqlen_k, bool split,
                                          bool save_aux, double scale_log2, double log2e, bool local) {
  refuse_fast_math();
  check_bf16(q, "q");
  check_bf16(k, "k");
  check_bf16(v, "v");
  check_bf16(gate, "gate");
  check_alignment(q, 4, "q");
  check_alignment(k, 16, "k");
  check_alignment(v, 16, "v");
  check_alignment(gate, 4, "gate");
  check_i32(cu_seqlens_q, "cu_seqlens_q");
  check_i32(seqlen_k, "seqlen_k");
  const Heads heads = local_heads(q);
  const int64_t total = q.size(0);
  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == total && gate.size(1) == heads.q * D,
              "gated attention: gate must be [T, Hq * 128]");
  for (const auto* t : {&k, &v, &gate, &cu_seqlens_q, &seqlen_k})
    TORCH_CHECK(t->device() == q.device(), "gated attention: forward inputs must be on the Q device");
  const c10::cuda::CUDAGuard guard(q.device());
  require_sm100(q.get_device());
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
    check_cache(k, v, heads.kv);
  } else {
    check_i32(*kv_start, "kv_start");
    check_packed_kv(k, v, total, heads.kv);
    TORCH_CHECK(kv_start->device() == q.device() && kv_start->dim() == 1 && kv_start->numel() == batch &&
                    (kv_start->data_ptr() == cu_seqlens_q.data_ptr() ||
                     kv_start->equal(cu_seqlens_q.narrow(0, 0, batch))),
                "gated attention: packed kv_start must match the cu_seqlens_q prefix");
  }
  auto y = torch::empty({total, heads.q * D}, q.options());
  auto ob = save_aux ? torch::empty_like(y) : torch::empty({0}, q.options());
  auto lse = torch::empty(save_aux ? std::vector<int64_t>{heads.q, total} : std::vector<int64_t>{0},
                          q.options().dtype(torch::kFloat32));
  if (total == 0) return {y, ob, lse};
  for (auto* t : {&q, &gate})  // TMA reads need 16-byte alignment
    if (reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 != 0) *t = t->clone();
  FwdParams p{};
  p.heads = heads;
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.gate = reinterpret_cast<const bf16*>(gate.data_ptr());
  p.y = reinterpret_cast<bf16*>(y.data_ptr());
  p.ob = save_aux ? reinterpret_cast<bf16*>(ob.data_ptr()) : nullptr;
  p.lse = save_aux ? lse.data_ptr<float>() : nullptr;
  p.cu_q = cu_seqlens_q.data_ptr<int>();
  p.seqlen_k = seqlen_k.data_ptr<int>();
  p.kv.paged = paged;
  p.kv.kv_start = paged ? nullptr : kv_start->data_ptr<int>();
  p.kv.block_table = paged ? block_table->data_ptr<int>() : nullptr;
  p.kv.bt_stride = paged ? block_table->stride(0) : 0;
  p.total_q = total;
  p.local = local;
  p.scale_log2 = static_cast<float>(scale_log2);
  p.log2e = static_cast<float>(log2e);
  p.save_aux = save_aux;
  Maps maps{};
  const int64_t kv_rows = paged ? k.size(0) * PAGE : total;
  if (split) {
    TORCH_CHECK(max_seqlen_q <= 1, "gated attention: split serves single-token rows only");
    TORCH_CHECK(max_seqlen_k >= 0 && max_seqlen_k <= 131072, "gated attention: invalid max_seqlen_k");
    // A local decode row touches at most one extra partial chunk at the left edge.
    const int64_t max_kv = local ? std::min<int64_t>(max_seqlen_k, LOCAL_WINDOW + CHUNK_KV - 1) : max_seqlen_k;
    const int64_t chunks = std::max<int64_t>((max_kv + CHUNK_KV - 1) / CHUNK_KV, 1);
    const auto f32 = q.options().dtype(torch::kFloat32);
    torch::Tensor pm, pl, pacc;  // read back only for the chunks of the longer sequences
    if (chunks > 1) {
      pm = torch::empty({chunks, total, heads.q}, f32);
      pl = torch::empty({chunks, total, heads.q}, f32);
      pacc = torch::empty({chunks, total, heads.q, D}, f32);
      p.pm = pm.data_ptr<float>();
      p.pl = pl.data_ptr<float>();
      p.pacc = pacc.data_ptr<float>();
    }
    encode(&maps.q, q.data_ptr(), total, heads.q, 1, heads.group);
    encode(&maps.k, k.data_ptr(), kv_rows, heads.kv, PAGE);
    encode(&maps.v, v.data_ptr(), kv_rows, heads.kv, PAGE);
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, q.get_device()));
    for (int base = 0; base < batch; base += kDecSeqs) {
      const int count = std::min(batch - base, kDecSeqs);
      const int64_t grid = std::min<int64_t>(chunks * heads.kv * count, sms);
      launch(decode_sm100_kernel, dim3(static_cast<unsigned>(grid)), kDecThreads, kDecSmem, maps, p, count);
      if (chunks > 1) launch(decode_merge_sm100_kernel, dim3(heads.q, count), 32, 0, p);
      p.cu_q += count;
      p.seqlen_k += count;
      if (paged) p.kv.block_table += count * p.kv.bt_stride;
      else p.kv.kv_start += count;
    }
    return {y, ob, lse};
  }
  encode(&maps.q, q.data_ptr(), total, heads.q, 64);
  encode(&maps.k, k.data_ptr(), kv_rows, heads.kv, paged ? PAGE : 64);
  encode(&maps.v, v.data_ptr(), kv_rows, heads.kv, paged ? PAGE : 64);
  encode(&maps.gate, gate.data_ptr(), total, heads.q, 64);
  launch(fwd_sm100_kernel, dim3(heads.q, static_cast<unsigned>((max_seqlen_q + kRows - 1) / kRows), batch),
         kThreads, kFwdSmem, maps, p);
  return {y, ob, lse};
}

// gated_attention_backward: same arguments, same checks.
inline std::vector<torch::Tensor> backward(torch::Tensor dy, torch::Tensor q, torch::Tensor k,
                                           torch::Tensor v, torch::Tensor gate, torch::Tensor ob,
                                           torch::Tensor lse, torch::Tensor cu_seqlens,
                                           int64_t max_seqlen, double scale_log2, double sm_scale,
                                           double log2e, bool local) {
  refuse_fast_math();
  for (auto* t : {&dy, &q, &k, &v, &gate, &ob}) check_bf16(*t, "backward input");
  check_alignment(q, 16, "q");
  check_alignment(k, 16, "k");
  check_alignment(v, 16, "v");
  check_i32(cu_seqlens, "cu_seqlens");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == torch::kFloat32 && lse.is_contiguous(),
              "gated attention: lse must be contiguous FP32");
  for (const auto* t : {&dy, &k, &v, &gate, &ob, &lse, &cu_seqlens})
    TORCH_CHECK(t->device() == q.device(), "gated attention: backward inputs must be on the Q device");
  const c10::cuda::CUDAGuard guard(q.device());
  require_sm100(q.get_device());
  const Heads heads = local_heads(q);
  const int HQ = heads.q, HK = heads.kv, groups = heads.group / HEAD_GROUP;
  const int64_t total = q.size(0);
  const int batch = check_grid(cu_seqlens, total, max_seqlen);
  check_packed_kv(k, v, total, HK);
  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == total && gate.size(1) == HQ * D &&
                  dy.sizes() == gate.sizes() && ob.sizes() == gate.sizes(),
              "gated attention: gate, dy and saved ob must be [T, Hq * 128]");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == HQ && lse.size(1) == total,
              "gated attention: saved lse must be [Hq, T]");
  const auto f32 = q.options().dtype(torch::kFloat32);
  auto dq = torch::empty_like(q);
  auto dk = torch::empty(k.sizes(), groups == 4 ? k.options() : f32);
  auto dv = torch::empty_like(dk);
  auto dgate = torch::empty_like(gate);
  if (total == 0) return {dq, dk, dv, dgate};
  auto d_o = torch::empty_like(q), d_o_lo = torch::empty_like(q);
  auto delta = torch::empty({HQ, 2, total}, f32);
  const auto stream = at::cuda::getCurrentCUDAStream();
  bwd_preprocess_kernel<<<static_cast<unsigned>((total * HQ * D + 127) / 128), 128, 0, stream>>>(
      reinterpret_cast<const bf16*>(dy.data_ptr()), reinterpret_cast<const bf16*>(gate.data_ptr()),
      reinterpret_cast<const bf16*>(ob.data_ptr()), reinterpret_cast<bf16*>(d_o.data_ptr()),
      reinterpret_cast<bf16*>(d_o_lo.data_ptr()), reinterpret_cast<bf16*>(dgate.data_ptr()),
      total * HQ * D, static_cast<float>(log2e));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // One long sequence reuses 1 GiB of FP32 partials across key stripes.
  const int64_t rows = batch == 1 ? std::min<int64_t>(total, 16384) : total;
  auto pdk = torch::empty({NUM_QCHUNKS, groups, rows, HK, D}, f32);
  auto pdv = torch::empty_like(pdk);
  BwdParams p{};
  p.heads = heads;
  p.lse = lse.data_ptr<float>();
  p.delta = p.delta_out = delta.data_ptr<float>();
  p.dq = reinterpret_cast<bf16*>(dq.data_ptr());
  p.pdk = pdk.data_ptr<float>();
  p.pdv = pdv.data_ptr<float>();
  p.cu = cu_seqlens.data_ptr<int>();
  p.total = total;
  p.local = local;
  p.scale_log2 = static_cast<float>(scale_log2);
  p.sm_scale = static_cast<float>(sm_scale);
  Maps maps{};
  encode(&maps.q, q.data_ptr(), total, HQ, 64);
  encode(&maps.k, k.data_ptr(), total, HK, 64);
  encode(&maps.v, v.data_ptr(), total, HK, 64);
  encode(&maps.hi, d_o.data_ptr(), total, HQ, 64);
  encode(&maps.lo, d_o_lo.data_ptr(), total, HQ, 64);
  const unsigned tiles = static_cast<unsigned>((max_seqlen + kRows - 1) / kRows);
  launch(bwd_dq_sm100_kernel, dim3(HQ, tiles, batch), kThreads, kDqSmem, maps, p);
  for (int64_t first = 0; first < total; first += rows) {
    const int64_t count = std::min(rows, total - first), offset = first * HK * D;
    const unsigned key_tiles = batch == 1 ? static_cast<unsigned>((count + kRows - 1) / kRows) : tiles;
    launch(bwd_dkdv_sm100_kernel, dim3(HK * groups * NUM_QCHUNKS, key_tiles, batch), kThreads, kKvSmem, maps, p,
           static_cast<int>(first), rows);
    const dim3 grid(static_cast<unsigned>(count), HK);
    if (groups == 4) {
      bwd_combine_kernel<4, bf16><<<grid, D, 0, stream>>>(
          p.pdk, p.pdv, reinterpret_cast<bf16*>(dk.data_ptr()) + offset,
          reinterpret_cast<bf16*>(dv.data_ptr()) + offset, rows, p.sm_scale);
    } else if (groups == 2) {
      bwd_combine_kernel<2, float><<<grid, D, 0, stream>>>(p.pdk, p.pdv, dk.data_ptr<float>() + offset,
                                                           dv.data_ptr<float>() + offset, rows, 1.f);
    } else {
      bwd_combine_kernel<1, float><<<grid, D, 0, stream>>>(p.pdk, p.pdv, dk.data_ptr<float>() + offset,
                                                           dv.data_ptr<float>() + offset, rows, 1.f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dq, dk, dv, dgate};
}

}  // namespace sm100
}  // namespace rlk_gated_attention_ov_attn
