// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Fused q|k|v|gate projection epilogue for contract seg8_fp32_sm90.v1 (seg8_gemm_sm90.cuh) with
// the strict F2 forward (csrc/cuda/rope/qknorm_scaled_rope.cu,
// docs/contracts/qknorm-scaled-rope.md) applied to the q and k heads. No new arithmetic: every
// output byte equals the unfused composition seg8 GEMM (BF16 out) -> F2
// (docs/contracts/seg8-qkvg-f2.md).
//
// The GEMM weight is the row concatenation q | k | v | gate ([N, K], N = 2 (Hq + Hk) 128). The
// CTA tile is 128 columns == head_dim, so every N-tile is exactly one q head, one k head, 128 v
// columns or 128 gate columns, and the epilogue kind is CTA-uniform.
//
// F2 per head (same operations, same order as f2_forward): x = BF16(root); FP32 squares
// x * x summed by the fixed 64/32/16/8/4/2/1 pair tree (pairs d, d + s); r = rsqrt(sum / 128 +
// 1e-5); y = BF16(x * r); q: y = BF16(y * 3.87); local layers: neox rotate-half with the shared
// BF16 table, BF16(y * cos) + BF16(rot * sin) in FP32, BF16 out. No FMA contraction (__fmul_rn /
// __fadd_rn), same nvcc flags as the F2 TU (no fast math), so rsqrtf has the same bits.

#pragma once

#include <c10/macros/Macros.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "seg8_qkvg_base_sm90.cuh"

namespace seg8qk {
namespace qkvg {

using bf162 = __nv_bfloat162;

constexpr float kQScale = 3.87f;
constexpr float kEps = 1.0e-5f;
constexpr int kHeadDim = 128;
static_assert(kHeadDim == kBN, "one N-tile must be exactly one head");

// Destinations and RoPE inputs of one launch.
struct Out {
  bf16 *q, *k, *v, *g;    // [M, nq], [M, nkv], [M, nkv], [M, nq] row-major
  int nq, nkv;            // q (= gate) columns Hq * 128, k (= v) columns Hk * 128
  const int64_t *pos;     // local layers: [M] positions into the shared table
  const bf16 *cos, *sin;  // local layers: [table_rows, 64]
  int64_t table_rows;
};

// Destination of the 128-column tile starting at column n0 of q | k | v | gate.
struct Dst {
  bf16 *base;
  int ld, col0;
  int kind;  // 0 q, 1 k, 2 v, 3 gate
};

__device__ __forceinline__ Dst tile_dst(const Out &o, int n0) {
  if (n0 < o.nq) return Dst{o.q, o.nq, n0, 0};
  n0 -= o.nq;
  if (n0 < o.nkv) return Dst{o.k, o.nkv, n0, 1};
  n0 -= o.nkv;
  if (n0 < o.nkv) return Dst{o.v, o.nkv, n0, 2};
  return Dst{o.g, o.nq, n0 - o.nkv, 3};
}

__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float f2_rstd(float sum_sq) {
  return rsqrtf(__fadd_rn(__fmul_rn(sum_sq, 1.0f / 128), kEps));
}

// y * cos + rot * sin with F2's roundings (products rounded to BF16, FP32 add).
__device__ __forceinline__ float rope_term(float y, float c, float rot, float s) {
  return __fadd_rn(round_bf16(__fmul_rn(y, c)), round_bf16(__fmul_rn(rot, s)));
}

// Device-side input check of the WGMMA kernel that fails the launch without a host sync: when
// `bad`, a predicated global store to address 0 raises cudaErrorIllegalAddress (sticky, reported at
// the next sync like a device assert). Neither CUDA_KERNEL_ASSERT (a call to __assertfail: ptxas
// serializes every wgmma of the kernel, C7510) nor __trap (divergent k-loop codegen: R2UR 16 and
// WARPSYNC per k-tile instead of 8 / 0; spills in some instances): the predicated store changes
// neither the k-loops nor the register allocation.
__device__ __forceinline__ void fail_launch_if(bool bad) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.u32 p, %0, 0;\n@p st.global.u32 [%1], %0;\n}\n" ::"r"(
          static_cast<uint32_t>(bad)),
      "l"(static_cast<uint64_t>(0))
      : "memory");
}

// Device-side bounds check of a local position (no host sync, graph capturable); an invalid
// position aborts the launch. Combine kernel (no wgmma): CUDA_KERNEL_ASSERT.
__device__ __forceinline__ int64_t checked_position(const Out &o, int row) {
  const int64_t p = o.pos[row];
  CUDA_KERNEL_ASSERT(p >= 0 && p < o.table_rows);
  return p;
}

// Kind (0 q, 1 k, 2 v, 3 gate) and destination column of the 128-column tile at column n0.
__device__ __forceinline__ int2 tile_kind_col(const Out &o, int n0) {
  if (n0 < o.nq) return make_int2(0, n0);
  n0 -= o.nq;
  if (n0 < o.nkv) return make_int2(1, n0);
  n0 -= o.nkv;
  if (n0 < o.nkv) return make_int2(2, n0);
  return make_int2(3, n0 - o.nkv);
}

// 4 BF16 cos / sin entries of one lane: table columns 4 (l % 16) .. 4 (l % 16) + 3 of a row's
// table row (columns d and d + 64 share cos / sin [d % 64]).
struct TableRow {
  uint2 c, s;
};

// ---------------------------------------------------------------------------------------------
// F2 of one (row, 128-column q or k tile) held by one warp, shared by the combine kernel and the
// epilogue warps of the staged GEMM: lane l holds columns 4 l .. 4 l + 3 of the FP32 root in x; on
// return x holds the outputs (BF16-exact). Column d = 4 l + c: the F2 pairs d + 64 / 32 / 16 / 8 /
// 4 are lane ^ 16 / 8 / 4 / 2 / 1, d + 2 and d + 1 are in-thread; the RoPE partner d +- 64 is
// lane ^ 16. is_q (warp-uniform) applies the q scale. LOCAL: table() returns this lane's TableRow
// of the row's position; it is called after the norm (where the combine kernel has always loaded
// it).
// ---------------------------------------------------------------------------------------------
template <bool LOCAL, class Table>
__device__ __forceinline__ void f2_row(float (&x)[4], bool is_q, int lane, const Table &table) {
#pragma unroll
  for (int c = 0; c < 4; ++c) x[c] = round_bf16(x[c]);
  float sq[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) sq[c] = __fmul_rn(x[c], x[c]);
#pragma unroll
  for (int off = 16; off >= 1; off /= 2) {  // s = 64, 32, 16, 8, 4
#pragma unroll
    for (int c = 0; c < 4; ++c) sq[c] = __fadd_rn(sq[c], __shfl_xor_sync(0xffffffffu, sq[c], off));
  }
  // s = 2 (c, c + 2), s = 1
  const float rs = f2_rstd(__fadd_rn(__fadd_rn(sq[0], sq[2]), __fadd_rn(sq[1], sq[3])));
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float y = round_bf16(__fmul_rn(x[c], rs));
    if (is_q) y = round_bf16(__fmul_rn(y, kQScale));
    x[c] = y;
  }
  if constexpr (LOCAL) {
    float other[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) other[c] = __shfl_xor_sync(0xffffffffu, x[c], 16);
    const TableRow t = table();
    const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&t.c.x));
    const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&t.c.y));
    const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&t.s.x));
    const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&t.s.y));
    const float cf[4] = {c01.x, c01.y, c23.x, c23.y};
    const float sf[4] = {s01.x, s01.y, s23.x, s23.y};
    const bool first_half = lane < 16;  // d < 64: rot = -x[d + 64]; else rot = x[d - 64]
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float rot = first_half ? -other[c] : other[c];
      x[c] = rope_term(x[c], cf[c], rot, sf[c]);
    }
  }
}

// x rounded to 4 BF16 (8 bytes; the same __floats2bfloat162_rn pairs as every other store).
__device__ __forceinline__ uint2 pack_bf16x4(const float (&x)[4]) {
  __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]);
  __nv_bfloat162 hi = __floats2bfloat162_rn(x[2], x[3]);
  uint2 packed;
  packed.x = *reinterpret_cast<uint32_t *>(&lo);
  packed.y = *reinterpret_cast<uint32_t *>(&hi);
  return packed;
}

// Predicated int64 load that stays where the source puts it (volatile: before the hand-off wait of
// the epilogue warps); 0 when !pred. Every destination is defined on both paths (no live-range
// extension, LESSONS seg8 i2-v2).
__device__ __forceinline__ int64_t ld_global_s64_if(const int64_t *p, bool pred) {
  int64_t v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\nmov.b64 %0, 0;\n@q ld.global.b64 %0, [%1];\n}\n"
      : "=l"(v)
      : "l"(reinterpret_cast<uint64_t>(p)), "r"(static_cast<uint32_t>(pred)));
  return v;
}

// Plain (weak) 8-byte global store, STG.E.64: a C++ store through the bf16 pointer selected among
// the Out fields is generic (ST.E), and the st.global.wb intrinsic lowers to STG.E.64.STRONG.SM.
__device__ __forceinline__ void st_global_b64(void *p, uint2 v) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

// ---------------------------------------------------------------------------------------------
// GEMM epilogue of the staged seg8 mainloop (subtree size 8; seg8_gemm_sm90_staged_kernel). The
// consumer warpgroups hand each 64 x 128 FP32 root to shared memory; the kEpiWarps epilogue warps
// (warps 1..3 of the producer warpgroup) run F2 on it row by row with the warp mapping of
// f2_row (the combine kernel's, Z = 1: the root itself) and store BF16 rows of 256 bytes (8 bytes
// per lane, coalesced) into q, k, v or gate; rows >= M are skipped. Hooks (epilogue warp ew of
// kEpiWarps, rows r = ew + kEpiWarps i of the half [row0, row0 + 64), i < kSlots):
//   rows_prefetch(row0, n0, ew, lane, M): before the half's hand-off wait; lane i's table row of
//     slot i (local q / k tiles), bounds-checked (fail_launch_if) and clamped to row 0.
//   rows(read_row, pre, row0, n0, ew, lane, M): after it; read_row(r) returns this lane's 4 FP32
//     root columns 4 l .. 4 l + 3 of half row r.
// Tail items of a tail-split launch hand an FP32 subtree root to tail() instead (consumers).
// ---------------------------------------------------------------------------------------------
template <bool LOCAL> struct Epilogue {
  static constexpr int kEpiWarps = 3;
  static constexpr int kSlots = (64 + kEpiWarps - 1) / kEpiWarps;  // row slots per warp and half
  static_assert(kSlots <= 32, "one lane per row slot");
  Out o;
  float *tail_ws;         // [tail_z, slots, 128, 128] FP32 subtree roots of the tail CTAs
  int64_t tail_zstride;   // slots * 128 * 128

  __device__ __forceinline__ int rows_prefetch(int row0, int n0, int ew, int lane, int M) const {
    if constexpr (!LOCAL) {
      return 0;
    } else {
      const int r = ew + kEpiWarps * lane;
      const bool valid = tile_kind_col(o, n0).x < 2 && lane < kSlots && r < 64 && row0 + r < M;
      const int64_t p = ld_global_s64_if(o.pos + (row0 + r), valid);
      // Checked positions are held as int32 (the host bounds the table to 131072 rows); an
      // out-of-table position fails the launch and reads table row 0.
      const bool out = p < 0 || p >= o.table_rows;
      fail_launch_if(valid && out);
      return out ? 0 : static_cast<int>(p);
    }
  }

  template <class ReadRow>
  __device__ __forceinline__ void rows(const ReadRow &read_row, int pre, int row0, int n0, int ew,
                                       int lane, int M) const {
    const int rows_in = M - row0 < 64 ? M - row0 : 64;  // valid rows of the half (may be <= 0)
    const int n = rows_in > ew ? (rows_in - ew + kEpiWarps - 1) / kEpiWarps : 0;  // warp-uniform
    if (n <= 0) return;
    const int2 kc = tile_kind_col(o, n0);  // CTA-uniform
    bf16 *const base = kc.x == 0 ? o.q : kc.x == 1 ? o.k : kc.x == 2 ? o.v : o.g;
    const int ld = (kc.x == 1 || kc.x == 2) ? o.nkv : o.nq;
    bf16 *dst = base + static_cast<int64_t>(row0 + ew) * ld + kc.y + 4 * lane;
    const int64_t step = static_cast<int64_t>(kEpiWarps) * ld;  // one row slot
    if (kc.x >= 2) {  // v / gate: the root rounded to BF16 once
#pragma unroll 2
      for (int i = 0; i < n; ++i, dst += step) {
        const float4 v = read_row(ew + kEpiWarps * i);
        const float x[4] = {v.x, v.y, v.z, v.w};
        st_global_b64(dst, pack_bf16x4(x));
      }
      return;
    }
    const bool is_q = kc.x == 0;
    // Two row slots per step (independent shuffle chains interleave). Local tables load at the
    // start of the step (their latency runs under the norm); a one-step lookahead spills at the
    // 56 registers of the producer warpgroup.
    auto table = [&](int i) {
      TableRow t{};
      if constexpr (LOCAL) {
        const int p = __shfl_sync(0xffffffffu, pre, i);
        const int64_t idx = static_cast<int64_t>(p) * 64 + 4 * (lane % 16);
        t.c = __ldg(reinterpret_cast<const uint2 *>(o.cos + idx));
        t.s = __ldg(reinterpret_cast<const uint2 *>(o.sin + idx));
      }
      return t;
    };
    const int last = n - 1;
#pragma unroll 1
    for (int i = 0; i < n; i += 2, dst += 2 * step) {
      const int i1 = i + 1 <= last ? i + 1 : last;  // odd n: the last step repeats its slot
      const TableRow t0 = table(i), t1 = table(i1);
      const float4 v0 = read_row(ew + kEpiWarps * i), v1 = read_row(ew + kEpiWarps * i1);
      float x0[4] = {v0.x, v0.y, v0.z, v0.w}, x1[4] = {v1.x, v1.y, v1.z, v1.w};
      f2_row<LOCAL>(x0, is_q, lane, [&] { return t0; });
      f2_row<LOCAL>(x1, is_q, lane, [&] { return t1; });
      st_global_b64(dst, pack_bf16x4(x0));
      if (i + 1 <= last) st_global_b64(dst + step, pack_bf16x4(x1));
    }
  }

  // Tail item: FP32 root of subtree zt for tile rows [tile_row, tile_row + 16) of tail CTA slot.
  __device__ __forceinline__ void tail(const float (&v)[64], int zt, int slot, int tile_row,
                                       int lane) const {
    float *dst = tail_ws + zt * tail_zstride +
                 (static_cast<int64_t>(slot) * kBM + tile_row + lane / 4) * kBN + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        *reinterpret_cast<float2 *>(dst + 8 * h * kBN + 8 * j) =
            make_float2(v[4 * j + 2 * h], v[4 * j + 2 * h + 1]);
      }
    }
  }
};

// Tail CTA slot -> tile of the GEMM grid (the kernel's grouped order and cluster ranks).
struct TailMap {
  int m_groups, n_groups, main_groups, cm, cn;
};

// ---------------------------------------------------------------------------------------------
// Combine + F2: one warp per (row, 128-column tile); lane l holds columns 4 l .. 4 l + 3. Folds
// the Z FP32 subtree roots with the top of the canonical tree (Z = 2: R0+R1, 4: (R0+R1)+(R2+R3),
// 8: the full tree), rounds to BF16 once and applies F2. Column d = 4 l + c: the F2 pairs
// d + 64 / 32 / 16 / 8 / 4 are lane ^ 16 / 8 / 4 / 2 / 1, d + 2 and d + 1 are in-thread; the RoPE
// partner d +- 64 is lane ^ 16.
//   TAIL = false: decode schedule, part = [Z, M, N], item = row * (N / 128) + tile.
//   TAIL = true:  tail split, part = [Z, slots, 128, 128], item = slot * 128 + tile row.
// ---------------------------------------------------------------------------------------------
template <int Z, bool LOCAL, bool TAIL>
__global__ void __launch_bounds__(256)
    qkvg_f2_combine_kernel(const float *__restrict__ part, int64_t z_stride, Out o, int M, int N,
                           TailMap tm, int items) {
  const int item = blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (item >= items) return;  // warp-uniform
  int row, n0;
  const float *src;
  if constexpr (TAIL) {
    const int slot = item / kBM, r = item % kBM;
    const int cs = tm.cm * tm.cn, rank = slot % cs;
    const int2 gc = grouped_coords(tm.main_groups + slot / cs, tm.m_groups, tm.n_groups,
                                   kGroupM / tm.cm);
    row = (gc.x * tm.cm + rank % tm.cm) * kBM + r;
    n0 = (gc.y * tm.cn + rank / tm.cm) * kBN;
    if (row >= M || n0 >= N) return;  // warp-uniform
    src = part + (static_cast<int64_t>(slot) * kBM + r) * kBN;
  } else {
    const int n_tiles = N / kBN;
    row = item / n_tiles;
    n0 = (item % n_tiles) * kBN;
    src = part + static_cast<int64_t>(row) * N + n0;
  }
  src += 4 * lane;
  float4 p[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) p[zz] = *reinterpret_cast<const float4 *>(src + zz * z_stride);
  auto add4 = [](float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                       __fadd_rn(a.w, b.w));
  };
  float4 t;
  if constexpr (Z == 2) {
    t = add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    t = add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    t = add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
  float x[4] = {t.x, t.y, t.z, t.w};
  const Dst d = tile_dst(o, n0);
  bf16 *dst = d.base + static_cast<int64_t>(row) * d.ld + d.col0 + 4 * lane;
  auto store4 = [&](const float (&y)[4]) { *reinterpret_cast<uint2 *>(dst) = pack_bf16x4(y); };
  if (d.kind >= 2) {  // warp-uniform
    store4(x);
    return;
  }
  f2_row<LOCAL>(x, d.kind == 0, lane, [&] {
    const int64_t pp = checked_position(o, row);
    const int64_t idx = pp * 64 + 4 * (lane % 16);
    return TableRow{*reinterpret_cast<const uint2 *>(o.cos + idx),
                    *reinterpret_cast<const uint2 *>(o.sin + idx)};
  });
  store4(x);
}

}  // namespace qkvg
}  // namespace seg8qk
