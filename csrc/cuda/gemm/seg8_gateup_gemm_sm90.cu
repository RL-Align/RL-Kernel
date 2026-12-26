// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Contract seg8_fp32_sm90.v1 (docs/contracts/seg8-fp32-sm90.md): C = A @ W^T for A [M, K] and
// W [N, K] (BF16, K-major). K splits into `segments` equal segments aligned to the canonical
// TP8 shards (TP1: 8; a TP-r rank: 8 / r). Each segment is one FP32 WGMMA k-loop
// (wgmma.m64n128k16, ascending k, the first k-step starts the accumulator with scale-d = 0);
// segment partials fold with the fixed FP32 canonical tree; the root rounds to BF16 once (or
// is returned in FP32 for the deterministic TP collective).
//
// One tile configuration for all M (128 x 128 x 64, two consumer warpgroups), no split-K
// beyond the fixed segments, no M-dependent algorithm. The schedule (how many segments one
// CTA folds before handing partials to the tree-combine kernel) changes only where FP32
// partials live, never the arithmetic: every schedule evaluates the same tree.
//
// SM90 only. Non-SM90 builds compile host stubs that fail closed.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_gateup_base_sm90.cuh"

namespace {

using seg8gu::bf16;

// ---------------------------------------------------------------------------------------------
// Epilogue hook. A consumer warpgroup hands its FP32 64 x 128 subtree root (64 registers per
// thread, wgmma D-fragment layout) to the epilogue. Register r of thread (warp w, lane l)
// holds row 16 w + l / 4 + 8 ((r / 2) % 2) and column 8 (r / 4) + 2 (l % 4) + (r % 2) of the
// sub-tile. Fused epilogues (activation, norm, RoPE) replace StoreEpilogue.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct StoreEpilogue {
  static constexpr bool kStaged = false;  // stores from registers, no staging tile
  static constexpr int kOutBytes = 0;
  void *out;   // [Z, M, N] row-major; Z = subtree count of the launch
  int64_t z_stride;

  __device__ __forceinline__ void operator()(const float (&v)[64], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    const int r0 = row_base + lane / 4;
    const int c0 = col_base + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = c0 + 8 * j;
      if (col >= N) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + 8 * h;
        if (row >= M) continue;
        const int64_t off = static_cast<int64_t>(z) * z_stride + static_cast<int64_t>(row) * N + col;
        const float x = v[4 * j + 2 * h], y = v[4 * j + 2 * h + 1];
        if constexpr (OUT_F32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(out) + off) = make_float2(x, y);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<bf16 *>(out) + off) =
              __floats2bfloat162_rn(x, y);
        }
      }
    }
  }
};

// The same stores grouped into 16 B per lane (data movement only: the values and the one BF16
// rounding are those of StoreEpilogue). Used by the trimmed (TRIM) instances.
// Segment (j, h) = row r0 + 8 h, columns [8 j, 8 j + 8) of the sub-tile; the 4 lanes of a quad
// (q = lane % 4) hold its columns 8 j + 2 q, + 1 as v[4 j + 2 h], v[4 j + 2 h + 1]. The quad
// exchanges values with __shfl_xor so that every lane issues 16 B stores:
// - BF16: per group of 4 segments (j = 4 g .. 4 g + 3, fixed h), a 4 x 4 transpose of the packed
//   bf16x2 words in two xor steps (1, 2); lane q then stores segment j = 4 g + q (8 x 16 B
//   instead of 32 x 4 B).
// - FP32: lane pairs (q, q ^ 1) swap one float2; even q stores columns [4 (q / 2), +4) of segment
//   (2 g, h), odd q those of (2 g + 1, h) (16 x 16 B instead of 32 x 8 B).
// Every lane runs every shuffle; the row < M / col < N guards act per 16 B store afterwards.
// N % 8 == 0 (host check), so a segment is either inside or outside N, and every 16 B store is
// 16-byte aligned (out and the [Z, M, N] workspace are fresh 16-byte aligned allocations).
template <bool OUT_F32> struct StoreEpilogue16 {
  static constexpr bool kStaged = false;  // stores from registers, no staging tile
  static constexpr int kOutBytes = 0;
  void *out;   // [Z, M, N] row-major; Z = subtree count of the launch
  int64_t z_stride;

  __device__ __forceinline__ void operator()(const float (&v)[64], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    constexpr unsigned kFull = 0xffffffffu;
    const int q = lane % 4;
    const bool q0 = (q & 1) != 0, q1 = (q & 2) != 0;
    const int r0 = row_base + lane / 4;
    const int64_t zoff = static_cast<int64_t>(z) * z_stride;
    if constexpr (OUT_F32) {
      float *o = static_cast<float *>(out);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float ax = v[8 * g + 2 * h], ay = v[8 * g + 2 * h + 1];          // (2 g, h)
          const float bx = v[8 * g + 4 + 2 * h], by = v[8 * g + 4 + 2 * h + 1];  // (2 g + 1, h)
          const float rx = __shfl_xor_sync(kFull, q0 ? ax : bx, 1);
          const float ry = __shfl_xor_sync(kFull, q0 ? ay : by, 1);
          const float4 val = q0 ? make_float4(rx, ry, bx, by) : make_float4(ax, ay, rx, ry);
          const int row = r0 + 8 * h;
          const int seg_col = col_base + 8 * (2 * g + (q0 ? 1 : 0));
          if (row < M && seg_col < N) {
            *reinterpret_cast<float4 *>(o + zoff + static_cast<int64_t>(row) * N + seg_col +
                                        2 * (q & 2)) = val;
          }
        }
      }
    } else {
      bf16 *o = static_cast<bf16 *>(out);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // t[p] = this lane's columns of segment (4 g + p, h).
          uint32_t t[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int j = 4 * g + p;
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4 * j + 2 * h], v[4 * j + 2 * h + 1]);
            t[p] = *reinterpret_cast<uint32_t *>(&b2);
          }
          // Step xor 1: t[p] = w[(q1, p0)][(p1, q0)] (w[lane][segment]).
#pragma unroll
          for (int p1 = 0; p1 < 2; ++p1) {
            uint32_t &e = t[2 * p1], &f = t[2 * p1 + 1];
            const uint32_t r = __shfl_xor_sync(kFull, q0 ? e : f, 1);
            e = q0 ? r : e;
            f = q0 ? f : r;
          }
          // Step xor 2: t[p] = w[p][q], i.e. columns 2 p, 2 p + 1 of segment 4 g + q.
#pragma unroll
          for (int p0 = 0; p0 < 2; ++p0) {
            uint32_t &e = t[p0], &f = t[2 + p0];
            const uint32_t r = __shfl_xor_sync(kFull, q1 ? e : f, 2);
            e = q1 ? r : e;
            f = q1 ? f : r;
          }
          const int row = r0 + 8 * h;
          const int seg_col = col_base + 8 * (4 * g + q);
          if (row < M && seg_col < N) {
            *reinterpret_cast<uint4 *>(o + zoff + static_cast<int64_t>(row) * N + seg_col) =
                make_uint4(t[0], t[1], t[2], t[3]);
          }
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------------------------
// TMA-store epilogue (single-subtree launches, z == 1; ported from the seg8 owner's 8357a883).
// Each consumer warpgroup writes its 64 x 128 root into a 1024-byte aligned staging tile in the
// TMA SWIZZLE_128B layout (BF16: two 64 x 64 boxes, rounded with __floats2bfloat162_rn as in
// StoreEpilogue; FP32: four 64 x 32 boxes, the raw values), one elected thread stores the boxes
// with cp.async.bulk.tensor, and the next work item's mainloop runs while the store drains. TMA
// clips rows >= M and columns >= N. Box row r keeps its 16-byte chunk c at c ^ (r % 8); a
// thread's rows are 16 w + 8 h + lane / 4, so r % 8 = lane / 4 and the eight rows of one store
// instruction hit eight different chunks (no bank conflicts). The values, and so the bytes, are
// those of StoreEpilogue; only the store path differs.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct TmaStoreEpilogue {
  static constexpr bool kStaged = true;
  static constexpr int kOutBytes = OUT_F32 ? 4 : 2;
  static constexpr int kBoxCols = 128 / kOutBytes;  // 128-byte box rows: 64 BF16 / 32 FP32
  static constexpr int kBoxes = seg8gu::kBN / kBoxCols;
  static constexpr int kBoxBytes = 64 * 128;         // 64 rows x 128 B
  CUtensorMap tm_out;  // [M, N] row-major, box {kBoxCols, 64}, SWIZZLE_128B

  __device__ __forceinline__ void prefetch() const { seg8gu::prefetch_tmap(&tm_out); }
  // Thread (warp w of the warpgroup, lane l) writes its 64 root values; `row` = 16 w + l / 4.
  __device__ __forceinline__ void stage(const float (&v)[64], uint32_t tile, int row,
                                        int lane) const {
    const uint32_t sw = static_cast<uint32_t>(lane / 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t r = static_cast<uint32_t>(row + 8 * h);
        const float x = v[4 * j + 2 * h], y = v[4 * j + 2 * h + 1];
        if constexpr (OUT_F32) {
          // column 8 j + 2 (l % 4): box j / 4, byte 32 (j % 4) + 8 (l % 4)
          const uint32_t chunk = (static_cast<uint32_t>(2 * (j % 4) + (lane % 4) / 2)) ^ sw;
          seg8gu::st_shared_v2_f32(tile + (j / 4) * kBoxBytes + r * 128 + chunk * 16 + 8 * (lane % 2),
                                 x, y);
        } else {
          // column 8 j + 2 (l % 4): box j / 8, byte 16 (j % 8) + 4 (l % 4)
          const uint32_t chunk = static_cast<uint32_t>(j % 8) ^ sw;
          __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
          seg8gu::st_shared_b32(tile + (j / 8) * kBoxBytes + r * 128 + chunk * 16 + 4 * (lane % 4),
                              *reinterpret_cast<uint32_t *>(&p));
        }
      }
    }
  }
  // Elected thread: store the warpgroup's boxes (rows [m0, m0 + 64), columns [n0, n0 + 128)).
  __device__ __forceinline__ void issue(uint32_t tile, int m0, int n0, int M, int N) const {
    if (m0 < M) {
#pragma unroll
      for (int b = 0; b < kBoxes; ++b) {
        const int x = n0 + b * kBoxCols;
        if (x < N) seg8gu::tma_store_2d(&tm_out, tile + b * kBoxBytes, x, m0);
      }
    }
    seg8gu::bulk_commit_group();
  }
};

// ---------------------------------------------------------------------------------------------
// Fused gate/up + F5 SwiGLU epilogue (target b) of the split-B launch (seg8_gateup_swiglu_sm90).
// The W operand is the standard packed w_gu = cat[Wg; Wu] [2 Ns, K] (Ns % 64 == 0), read in place:
// the launch's output column space is N = 2 Ns and tile n0 = 128 t loads gate rows
// [64 t, 64 t + 64) into B rows [0, 64) and the matching up rows [Ns + 64 t, Ns + 64 t + 64) into
// B rows [64, 128). So in the D fragment register r < 32 holds gate column
// c = 8 (r / 4) + 2 (l % 4) + (r % 2) of row 16 w + l / 4 + 8 ((r / 2) % 2), and register r + 32
// holds the up column c of the same row, in the same thread. The FP32 roots round to BF16 once
// (exactly the gu bytes StoreEpilogue<false> writes for the merged GEMM), then the strict F5 of
// csrc/cuda/activation/activation.cu (same expression, same nvcc flags: accurate expf, IEEE
// division, no fast math) gives s = bf16(silu_f32(float(g)) * float(u)) at column 64 t + c of
// s [M, Ns]. TRAIN also writes g and u to the packed gu [M, 2 Ns] (gate column 64 t + c, up column
// Ns + 64 t + c), the layout _C.swiglu_packed_backward reads.
//
// Output path (TMA store): each consumer warpgroup stages its 64-row boxes (64 BF16 columns = one
// 128-byte SWIZZLE_128B row; s, then TRAIN g and u, 8 KB each) in its own 32 KB half of the
// spill buffer, and one elected thread stores them with cp.async.bulk.tensor (whole 128-byte
// lines) while the next work item's mainloop runs. Box row r keeps its 16-byte chunk j at
// j ^ (r % 8); a thread's rows are 16 w + 8 h + l / 4, so r % 8 = l / 4 and the 32 lanes of one
// shared store hit 32 different banks. TMA clips rows >= M.
// ---------------------------------------------------------------------------------------------
// activation.cu silu_f32, verbatim.
__device__ __forceinline__ float f5_silu_f32(float x) {
  const float s = 1.0f / (1.0f + expf(-x));
  return x * s;
}
// activation.cu swiglu_packed_forward_kernel on BF16 gate / up: silu_f32(gv) * uv; the caller
// rounds with __float2bfloat16_rn (cvt.rn.bf16.f32, the c10::BFloat16(float) conversion).
__device__ __forceinline__ float f5_swiglu_f32(bf16 g, bf16 u) {
  return f5_silu_f32(__bfloat162float(g)) * __bfloat162float(u);
}
__device__ __forceinline__ uint32_t bf162_bits(__nv_bfloat162 p) {
  return *reinterpret_cast<const uint32_t *>(&p);
}
// s of one gate / up pair (two adjacent columns of one row).
__device__ __forceinline__ __nv_bfloat162 f5_swiglu_pair(__nv_bfloat162 g, __nv_bfloat162 u) {
  return __halves2bfloat162(
      __float2bfloat16_rn(f5_swiglu_f32(__low2bfloat16(g), __low2bfloat16(u))),
      __float2bfloat16_rn(f5_swiglu_f32(__high2bfloat16(g), __high2bfloat16(u))));
}

constexpr uint32_t kSwigluBoxBytes = 64 * 128;  // one staged box: 64 rows x 64 BF16 columns

template <bool TRAIN> struct SwigluTmaEpilogue {
  // A staged (TMA-store) epilogue of 8-segment subtrees only: its boxes (s, and TRAIN g and u,
  // 8 KB each) live in the warpgroup's 32 KB half of the spill buffer, so the pipeline keeps the
  // 5 stages of an 8-segment subtree and needs no dedicated staging tile.
  static constexpr bool kStaged = true;
  static constexpr int kOutBytes = 2;
  CUtensorMap tm_s;   // s [M, Ns]: box {64, 64}, SWIZZLE_128B (first member: 64-byte aligned)
  CUtensorMap tm_gu;  // TRAIN: gu [M, 2 Ns], same boxes; unused otherwise

  __device__ __forceinline__ void prefetch() const {
    seg8gu::prefetch_tmap(&tm_s);
    if constexpr (TRAIN) seg8gu::prefetch_tmap(&tm_gu);
  }
  // Thread (warp w of the warpgroup, lane l) stages its 32 gate / up pairs; `row` = 16 w + l / 4.
  __device__ __forceinline__ void stage(const float (&v)[64], uint32_t tile, int row,
                                        int lane) const {
    const uint32_t sw = static_cast<uint32_t>(lane / 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 4 * j + 2 * h;  // gate columns 8 j + 2 (l % 4) + {0, 1}; up at r + 32
        const uint32_t off = static_cast<uint32_t>(row + 8 * h) * 128u +
                             ((static_cast<uint32_t>(j) ^ sw) << 4) +
                             4u * static_cast<uint32_t>(lane % 4);
        const __nv_bfloat162 g = __floats2bfloat162_rn(v[r], v[r + 1]);
        const __nv_bfloat162 u = __floats2bfloat162_rn(v[r + 32], v[r + 33]);
        seg8gu::st_shared_b32(tile + off, bf162_bits(f5_swiglu_pair(g, u)));
        if constexpr (TRAIN) {
          seg8gu::st_shared_b32(tile + kSwigluBoxBytes + off, bf162_bits(g));
          seg8gu::st_shared_b32(tile + 2 * kSwigluBoxBytes + off, bf162_bits(u));
        }
      }
    }
  }
  // Elected thread: store the warpgroup's boxes (rows [m0, m0 + 64) of tile n0 = 128 t) and
  // commit them as one bulk group. n0 >= N: padding CTA of an odd tile count (stores nothing).
  __device__ __forceinline__ void issue(uint32_t tile, int m0, int n0, int M, int N) const {
    if (m0 < M && n0 < N) {
      const int c = n0 / 2;
      seg8gu::tma_store_2d(&tm_s, tile, c, m0);
      if constexpr (TRAIN) {
        seg8gu::tma_store_2d(&tm_gu, tile + kSwigluBoxBytes, c, m0);
        seg8gu::tma_store_2d(&tm_gu, tile + 2 * kSwigluBoxBytes, N / 2 + c, m0);
      }
    }
    seg8gu::bulk_commit_group();
  }
};

// ---------------------------------------------------------------------------------------------
// Production kernel: grid.x = clusters x CTAs (grouped rasterization), work item = (subtree z of
// CNT segments, cluster group of CM x CN tiles). Warpgroup 0 issues TMA; warpgroups 1 and 2 run
// the WGMMA k-loop on rows [0, 64) and [64, 128) of the tile. Cluster CTA rank = rm + CM rn owns
// tile (CM gm + rm, CN gn + rn). With CN = 2 the CTAs of one M row (same rm) share the A tile:
// each loads the 64-row half rn of it and multicasts it to both. With CM = 2 the CTAs of one N
// column (same rn) share the W tile the same way (half rm). Per k-tile and CTA this cuts the
// L2 -> SM traffic from 32 KB to 24 KB (one of the two) or 16 KB (2 x 2). Data placement only:
// every CTA still sees exactly the same operand tiles in shared memory.
//
// A_MN / B_MN (default false = K-major, the forward layout): the operand is read MN-major
// (transposed) in place from its row-major storage [K, M] / [K, N], as the backward needs
// (dX = dY @ W reads W [N_out, K_in] as an MN-major B; dW = dY^T @ X reads dY [T, N_out] and
// X [T, K_in] as MN-major A and B, reducing over tokens). A 128-wide MN-major tile is two boxes
// of 64 MN x 64 K (8 KB each, at +0 / +8 KB); under multicast each cluster CTA loads its half
// exactly as in K-major mode. The WGMMA instruction, k order, tree and epilogue are unchanged;
// only the shared-memory descriptors and the instruction's transpose immediates differ.
//
// TRIM (default false; CM = 1 only): the same mainloop, tree and epilogue hook with a smaller
// per-work-item fixed cost (no change to the values, the k order or the rounding):
// - start barrier: thread 0 inits the mbarriers, publishes them to the peer CTA with
//   fence.mbarrier_init.release.cluster only when there is one (CS > 1: multicast complete_tx and
//   remote arrives target them), and orders them before its own TMA with fence.proxy.async;
//   the cluster arrive is relaxed (barrier.cluster.arrive.relaxed + wait; the .release arrive
//   lowers to MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR);
// - between the arrive and the wait, thread 0 arms the first min(kStages, per_work) full
//   barriers of its first work item and issues their CTA-local TMA loads (W always, A too for
//   CN = 1); only the CN = 2 A multicast halves wait for the peer (after the cluster wait);
// - CS = 1: no producer tail wait (every arrive is CTA-local and the consumers outlive it).
// The 16 B store epilogue (StoreEpilogue16) is selected by the host together with TRIM.
//
// The body is a __forceinline__ device function shared by two __global__ entries:
// seg8_gemm_sm90_kernel (register StoreEpilogue, every pre-existing instance) and
// seg8_gemm_sm90_persist_tma_kernel (TmaStoreEpilogue as a __grid_constant__ parameter, for a
// capped persistent grid). Epi::kStaged selects the store path at compile time, so the
// StoreEpilogue instances compile exactly the code they had before.
// Shared memory: kStages x (A, B) stages | spill (CNT == 8, 64 KB; with a staged epilogue also the
// output staging tile) or staging tile (staged epilogue, CNT <= 4) | mbarriers.
// SPLIT_B (the fused gate/up launch, CM = 1, K-major W): the 128-row W tile of output columns
// [n0, n0 + 128) is two 64-row boxes of the packed w_gu [N, K] = cat[Wg; Wu]: rows n0 / 2 + [0, 64)
// (gate) into B rows [0, 64) and rows N / 2 + n0 / 2 + [0, 64) (up) into B rows [64, 128). The
// SW128 8-row atoms keep both halves exactly where one 128-row box puts them; only the global rows
// differ, so every output column is the seg8 arithmetic of its own W row.
// The split-B launch always runs the TRIM prologue (its W boxes are CTA-local).
// ONE_WG (M <= 64, unclustered, K-major operands, register epilogue, not TRIM): rows 64..127 of
// the single M-tile are all padding, so warpgroup 2 exits before any WGMMA and the A stage holds
// rows [0, 64) only (64-row TMA box, 24 KB stages, so more of them fit). Warpgroup 1 runs the
// identical m64n128k16 sequence, k order and tree on the same operand bytes.
// ---------------------------------------------------------------------------------------------
template <int CNT, int CM, int CN, class Epi, bool A_MN, bool B_MN, bool TRIM, bool SPLIT_B,
          bool ONE_WG>
__device__ __forceinline__ void seg8_gemm_sm90_mainloop(const CUtensorMap &tm_a,
                                                        const CUtensorMap &tm_b, const Epi &epi,
                                                        int M, int N, int seg_len, int m_groups,
                                                        int n_groups, int z_count) {
  using namespace seg8gu;
  static_assert((CM == 1 || CM == 2) && (CN == 1 || CN == 2), "cluster dims must be 1 or 2");
  static_assert(!TRIM || CM == 1, "TRIM issues the W tile CTA-locally: CM = 1 only");
  static_assert(!SPLIT_B || (CM == 1 && !A_MN && !B_MN), "split-B W tile: CM = 1, K-major only");
  static_assert(!SPLIT_B || TRIM, "the split-B launch runs the trimmed prologue");
  static_assert(!ONE_WG || (CM == 1 && CN == 1 && !A_MN && !B_MN && !TRIM && !Epi::kStaged),
                "the one-warpgroup instance runs unclustered on K-major operands (register "
                "epilogue, untrimmed)");
  constexpr int CS = CM * CN;          // CTAs per cluster
  constexpr int kStages = stages_for(CNT, Epi::kOutBytes, ONE_WG);
  constexpr int kStagingBytes = staging_bytes(CNT, Epi::kOutBytes);
  constexpr int kTileA = tile_bytes_a(ONE_WG);
  constexpr int kStage = stage_bytes(ONE_WG);
  constexpr int kConsumerWarps = ONE_WG ? 4 : 8;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sa0 = base;
  const uint32_t sb0 = base + kStages * kTileA;
  float *spill = reinterpret_cast<float *>(smem + kStages * kStage);
  const uint32_t bar0 = base + kStages * kStage + (CNT == 8 ? kSpillBytes : 0) + kStagingBytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };

  // Work item = (subtree z, cluster group). A cluster walks work items w = c, c + C, c + 2C, ...
  // (C = clusters in the grid; one item per cluster when the grid is not capped). Inside one z,
  // groups follow the grouped order (Triton style): kGroupM M-tiles (kGroupM / CM groups) share
  // each sweep of N-groups.
  const uint32_t rank = CS > 1 ? cluster_ctarank() : 0u;
  const int rm = static_cast<int>(rank) % CM, rn = static_cast<int>(rank) / CM;
  const int groups = m_groups * n_groups;
  const int total_work = groups * z_count;
  const int first_work = blockIdx.x / CS;
  const int work_stride = gridDim.x / CS;
  constexpr int kGroupG = kGroupM / CM;
  const int per_group = kGroupG * n_groups;
  struct Work { int m0, n0, z; };
  auto decode = [&](int w) {
    const int z = w / groups, g = w % groups;
    const int first_g = (g / per_group) * kGroupG;
    const int group_g = min(m_groups - first_g, kGroupG);
    const int gm = first_g + (g % per_group) % group_g;
    const int gn = (g % per_group) / group_g;
    // m0 >= M / n0 >= N only for the padding CTAs of an odd tile count: they load zero-filled
    // (out-of-bounds) halves for their peers, run the k-loop and store nothing.
    return Work{(gm * CM + rm) * kBM, (gn * CN + rn) * kBN, z};
  };
  const int tiles_per_seg = seg_len / kBK;  // host checks seg_len % kBK == 0
  const int per_work = CNT * tiles_per_seg;

  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  // A stage of this CTA is written by this CTA and by its A peer (CN = 2) and W peer (CM = 2),
  // so it is free once the consumer warps of all of them released it.
  constexpr int kWriters = 1 + (CN == 2) + (CM == 2);

  // TRIM only (CM = 1, so rm = 0 and the W tile is never multicast): k coordinate of k-tile j of
  // a work item, and the A / W loads of one k-tile into stage s (the same boxes as below).
  auto k_of = [&](const Work &wk, int j) {
    return (wk.z * CNT + j / tiles_per_seg) * seg_len + (j % tiles_per_seg) * kBK;
  };
  auto load_a = [&](int s, const Work &wk, int k) {
    if constexpr (A_MN) {
      if constexpr (CN == 2) {
        tma_load_2d_multicast(sa0 + s * kTileA + rn * kMnBoxBytes, &tm_a,
                              wk.m0 + rn * kMnBox, k, full_bar(s),
                              static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
      } else {
        tma_load_2d(sa0 + s * kTileA, &tm_a, wk.m0, k, full_bar(s));
        tma_load_2d(sa0 + s * kTileA + kMnBoxBytes, &tm_a, wk.m0 + kMnBox, k, full_bar(s));
      }
    } else if constexpr (CN == 2) {
      tma_load_2d_multicast(sa0 + s * kTileA + rn * (kTileA / 2), &tm_a, k,
                            wk.m0 + rn * (kBM / 2), full_bar(s),
                            static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
    } else {
      tma_load_2d(sa0 + s * kTileA, &tm_a, k, wk.m0, full_bar(s));
    }
  };
  auto load_b = [&](int s, const Work &wk, int k) {
    if constexpr (B_MN) {
      tma_load_2d(sb0 + s * kTileBytesB, &tm_b, wk.n0, k, full_bar(s));
      tma_load_2d(sb0 + s * kTileBytesB + kMnBoxBytes, &tm_b, wk.n0 + kMnBox, k, full_bar(s));
    } else if constexpr (SPLIT_B) {  // gate rows n0 / 2.., up rows N / 2 + n0 / 2..
      tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0 / 2, full_bar(s));
      tma_load_2d(sb0 + s * kTileBytesB + kTileBytesB / 2, &tm_b, k, N / 2 + wk.n0 / 2,
                  full_bar(s));
    } else {
      tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
    }
  };

  // TRIM: stages of the first work item armed (and CTA-locally loaded) up front.
  [[maybe_unused]] int pro = 0;
  if constexpr (TRIM) {
    pro = first_work < total_work ? min(kStages, per_work) : 0;
    if (threadIdx.x == 0) {
      prefetch_tmap(&tm_a);
      prefetch_tmap(&tm_b);
      for (int s = 0; s < kStages; ++s) {
        mbar_init(full_bar(s), 1);
        // one arrive per consumer warp of every writer
        mbar_init(empty_bar(s), kConsumerWarps * kWriters);
      }
      if constexpr (CS > 1) fence_barrier_init();  // the peer multicasts into / arrives on them
      fence_view_async_shared();                   // this thread's TMA below completes on them
    }
    if constexpr (CS > 1) cluster_arrive_relaxed();
    // Completion is counted in bytes (expect_tx), so the order in which this CTA's boxes and
    // the peer's multicast half land does not matter.
    if (threadIdx.x == 0 && pro > 0) {
      const Work wk = decode(first_work);
      for (int j = 0; j < pro; ++j) {
        const int k = k_of(wk, j);
        mbar_arrive_expect_tx(full_bar(j), kStage);
        if constexpr (CN == 1) load_a(j, wk, k);
        load_b(j, wk, k);
      }
    }
    if constexpr (CS > 1) cluster_wait();
    else __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      for (int s = 0; s < kStages; ++s) {
        mbar_init(full_bar(s), 1);
        // one arrive per consumer warp of every writer
        mbar_init(empty_bar(s), kConsumerWarps * kWriters);
      }
      fence_barrier_init();
    }
    if constexpr (CS > 1) cluster_sync();
    else __syncthreads();
  }

  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (threadIdx.x == 0) {
      if constexpr (!TRIM) {
        prefetch_tmap(&tm_a);
        prefetch_tmap(&tm_b);
      }
      int it = 0;
      for (int w = first_work; w < total_work; w += work_stride) {
        const Work wk = decode(w);
        for (int j = 0; j < per_work; ++j, ++it) {
          const int s = it % kStages;
          if constexpr (TRIM) {
            const int k = k_of(wk, j);
            if (it < pro) {  // armed (and, for CN = 1, fully issued) in the prologue
              if constexpr (CN == 2) load_a(s, wk, k);
              continue;
            }
            mbar_wait(empty_bar(s), ((it / kStages) & 1) ^ 1);
            mbar_arrive_expect_tx(full_bar(s), kStage);
            load_a(s, wk, k);
            load_b(s, wk, k);
            continue;  // the default path below is not reached by TRIM instances
          }
          const uint32_t ph = (it / kStages) & 1;
          mbar_wait(empty_bar(s), ph ^ 1);
          const int seg = wk.z * CNT + j / tiles_per_seg;
          const int k = seg * seg_len + (j % tiles_per_seg) * kBK;
          mbar_arrive_expect_tx(full_bar(s), kStage);
          if constexpr (A_MN) {  // box coords {m, k}; box h = rows [64 h, 64 h + 64) at +8 KB h
            if constexpr (CN == 2) {  // A peers: ranks rm and rm + CM; this CTA loads half rn
              tma_load_2d_multicast(sa0 + s * kTileA + rn * kMnBoxBytes, &tm_a,
                                    wk.m0 + rn * kMnBox, k, full_bar(s),
                                    static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
            } else {
              tma_load_2d(sa0 + s * kTileA, &tm_a, wk.m0, k, full_bar(s));
              tma_load_2d(sa0 + s * kTileA + kMnBoxBytes, &tm_a, wk.m0 + kMnBox, k,
                          full_bar(s));
            }
          } else if constexpr (CN == 2) {  // A peers: ranks rm and rm + CM
            tma_load_2d_multicast(sa0 + s * kTileA + rn * (kTileA / 2), &tm_a, k,
                                  wk.m0 + rn * (kBM / 2), full_bar(s),
                                  static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
          } else {
            tma_load_2d(sa0 + s * kTileA, &tm_a, k, wk.m0, full_bar(s));
          }
          if constexpr (B_MN) {  // box coords {n, k}; box h = cols [64 h, 64 h + 64) at +8 KB h
            if constexpr (CM == 2) {  // W peers: ranks CM rn and CM rn + 1; this CTA loads half rm
              tma_load_2d_multicast(sb0 + s * kTileBytesB + rm * kMnBoxBytes, &tm_b,
                                    wk.n0 + rm * kMnBox, k, full_bar(s),
                                    static_cast<uint16_t>(0x3u << (CM * rn)));
            } else {
              tma_load_2d(sb0 + s * kTileBytesB, &tm_b, wk.n0, k, full_bar(s));
              tma_load_2d(sb0 + s * kTileBytesB + kMnBoxBytes, &tm_b, wk.n0 + kMnBox, k,
                          full_bar(s));
            }
          } else if constexpr (CM == 2) {  // W peers: ranks CM rn and CM rn + 1
            tma_load_2d_multicast(sb0 + s * kTileBytesB + rm * (kTileBytesB / 2), &tm_b, k,
                                  wk.n0 + rm * (kBN / 2), full_bar(s),
                                  static_cast<uint16_t>(0x3u << (CM * rn)));
          } else {
            tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
          }
        }
      }
      if constexpr (!TRIM || CS > 1) {
        const int total = it;
        // Producer tail: wait until every stage was released for the last time, so no remote
        // arrive from a peer CTA can target this CTA after it exits. (TRIM with CS = 1: every
        // arrive is CTA-local and the consumers outlive this thread, so there is no tail.)
        for (int it = total; it < total + kStages; ++it) {
          mbar_wait(empty_bar(it % kStages), ((it / kStages) & 1) ^ 1);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  // ONE_WG: warpgroup 2 would only compute padding rows; it leaves before any WGMMA (the empty
  // barriers count warpgroup 1's four warps only).
  if constexpr (ONE_WG) {
    if (wg == 2) return;
  }
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int ct = threadIdx.x - 128;    // consumer thread 0..255
  // Staged epilogue only: the warpgroup's thread wt, its elected thread (issues and waits for
  // the warpgroup's TMA stores), its spill column (stride 128 floats) in the warpgroup's own
  // 32 KB half of the spill buffer, and its staging tile (CNT == 8: that same half). Each
  // warpgroup's staging tile then aliases only its own spill, so per-warpgroup named barriers
  // suffice.
  const int wt = threadIdx.x % 128;
  const bool elected = wt == 0;
  float *const my_spill = spill + cw * (kSpillBytes / 8) + wt;
  constexpr uint32_t kStagingWG =
      CNT == 8 ? kSpillBytes / 2 : static_cast<uint32_t>(kStagingBytes / 2);
  const uint32_t my_stage =
      base + kStages * kStage + static_cast<uint32_t>(cw) * kStagingWG;
  if constexpr (Epi::kStaged) {
    if (elected) epi.prefetch();
  }
  float acc[64], s0[64], s1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; s0[i] = 0.f; s1[i] = 0.f; }
  // Release a stage to every CTA that writes into it: this CTA, the A peer and the W peer.
  auto release = [&](int s) {
    if (lane == 0) {
      mbar_arrive(empty_bar(s));
      if constexpr (CN == 2) mbar_arrive_cluster(empty_bar(s), rm + CM * (1 - rn));
      if constexpr (CM == 2) mbar_arrive_cluster(empty_bar(s), (1 - rm) + CM * rn);
    }
  };

  // One WGMMA group stays in flight: after committing k-tile t, wait until tile t - 1 has
  // retired and release its stage. Each segment drains completely before it is folded. The
  // producer runs ahead into the next work item while this one folds and stores.
  int it = 0;
  for (int w = first_work; w < total_work; w += work_stride) {
    const Work wk = decode(w);
#pragma unroll
    for (int seg = 0; seg < CNT; ++seg) {
      int prev = -1;
      for (int t = 0; t < tiles_per_seg; ++t, ++it) {
        const int s = it % kStages;
        const uint32_t ph = (it / kStages) & 1;
        mbar_wait(full_bar(s), ph);
        if constexpr (A_MN || B_MN) {
          // Rows [64 cw, 64 cw + 64) of the A tile: 64 K-major rows of 128 B, or (MN-major)
          // box cw; both start 8 KB cw into the stage.
          const uint32_t a_tile = sa0 + s * kTileA + cw * kMnBoxBytes;
          const uint32_t b_tile = sb0 + s * kTileBytesB;
          const uint64_t da = A_MN ? desc_sw128_mn(a_tile) : desc_sw128(a_tile);
          const uint64_t db = B_MN ? desc_sw128_mn(b_tile) : desc_sw128(b_tile);
          constexpr uint64_t kStepA = A_MN ? kMnDescStep : 2, kStepB = B_MN ? kMnDescStep : 2;
          wgmma_fence();
#pragma unroll
          for (int kk = 0; kk < kBK / kInstrK; ++kk) {
            wgmma_m64n128k16_t<A_MN, B_MN>(acc, da + kStepA * kk, db + kStepB * kk,
                                           (t | kk) != 0);
          }
        } else {
          const uint64_t da = desc_sw128(sa0 + s * kTileA + cw * 64 * 128);
          const uint64_t db = desc_sw128(sb0 + s * kTileBytesB);
          wgmma_fence();
#pragma unroll
          for (int kk = 0; kk < kBK / kInstrK; ++kk) {
            wgmma_m64n128k16(acc, da + 2 * kk, db + 2 * kk, (t | kk) != 0);
          }
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (prev >= 0) release(prev);
        prev = s;
      }
      wgmma_wait<0>();
      fence_regs(acc);
      release(prev);
      if constexpr (Epi::kStaged) {
        if constexpr (CNT == 8) {
          // The seg-5 spill writes overwrite the staging tile: the previous item's TMA store
          // must have read it.
          if (seg == 5) {
            if (elected) bulk_wait_group_read<0>();
            named_bar_sync(1 + cw, 128);
          }
        }
        tree_fold<CNT, 128>(seg, acc, s0, s1, my_spill);
      } else {
        tree_fold<CNT>(seg, acc, s0, s1, spill + ct);
      }
      fence_regs(acc);
    }
    if constexpr (Epi::kStaged) {
      // Staging tile free: the previous TMA store has read it (CNT <= 4), and every thread of
      // the warpgroup has done its seg-7 spill read (CNT == 8). Then stage, make the writes
      // visible to the async proxy, and let the elected thread store; the store of this item
      // drains while the next item's mainloop runs (the producer has already loaded its first
      // stages: every stage of this item was released before the fold).
      if (elected) bulk_wait_group_read<0>();
      named_bar_sync(1 + cw, 128);
      epi.stage(s0, my_stage, (warp % 4) * 16 + lane / 4, lane);
      fence_proxy_async_smem();
      named_bar_sync(1 + cw, 128);
      if (elected) epi.issue(my_stage, wk.m0 + cw * 64, wk.n0, M, N);
    } else {
      epi(s0, wk.z, wk.m0 + cw * 64 + (warp % 4) * 16, wk.n0, lane, M, N);
    }
  }
  if constexpr (Epi::kStaged) {
    if (elected) bulk_wait_group<0>();  // shared memory stays valid until the stores completed
  }
}

template <int CNT, int CM, int CN, class Epi, bool A_MN = false, bool B_MN = false,
          bool TRIM = false, bool ONE_WG = false>
__global__ void __launch_bounds__(seg8gu::kThreads, 1)
    seg8_gemm_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                          const __grid_constant__ CUtensorMap tm_b, Epi epi, int M, int N,
                          int seg_len, int m_groups, int n_groups, int z_count) {
  static_assert(!Epi::kStaged, "staged epilogues use seg8_gemm_sm90_persist_tma_kernel");
  seg8_gemm_sm90_mainloop<CNT, CM, CN, Epi, A_MN, B_MN, TRIM, false, ONE_WG>(
      tm_a, tm_b, epi, M, N, seg_len, m_groups, n_groups, z_count);
}

// Capped persistent grid with the TMA-store epilogue (single-subtree launches, z_count == 1):
// a cluster walks work items c, c + C, c + 2C, ... of the grouped raster (static stride, no
// counters), stores item i by TMA while the mainloop of item i + 1 runs, and its producer loads
// the next item's first stages during the current fold and epilogue. Same instruction sequence,
// k order, tree and rounding as seg8_gemm_sm90_kernel: schedule and store path only. The output
// tensor map lives in the epilogue, so the epilogue is a __grid_constant__ parameter (a separate
// entry, so the register-epilogue instances keep their allocation).
template <int CNT, int CM, int CN, bool A_MN, bool B_MN, class OutT>
__global__ void __launch_bounds__(seg8gu::kThreads, 1)
    seg8_gemm_sm90_persist_tma_kernel(
        const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b,
        const __grid_constant__ TmaStoreEpilogue<std::is_same<OutT, float>::value> epi, int M,
        int N, int seg_len, int m_groups, int n_groups, int z_count) {
  static_assert(std::is_same<OutT, float>::value || std::is_same<OutT, bf16>::value,
                "output is FP32 or BF16");
  seg8_gemm_sm90_mainloop<CNT, CM, CN, TmaStoreEpilogue<std::is_same<OutT, float>::value>, A_MN,
                          B_MN, false, false, false>(tm_a, tm_b, epi, M, N, seg_len, m_groups,
                                                     n_groups, z_count);
}

// Fused gate/up launches (split-B W tile on the packed w_gu, CM = 1, TRIM prologue):
// SwigluTmaEpilogue (whole tree in the CTA) or StoreEpilogue<true> (FP32 subtree roots for the
// SwiGLU tree combine). The TMA-store epilogue carries its output tensor maps, so it is a
// __grid_constant__ parameter (TMA reads the maps from parameter space).
template <int CNT, int CN, class Epi>
__global__ void __launch_bounds__(seg8gu::kThreads, 1)
    seg8_gateup_swiglu_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                                   const __grid_constant__ CUtensorMap tm_b,
                                   const __grid_constant__ Epi epi, int M, int N, int seg_len,
                                   int m_groups, int n_groups, int z_count) {
  static_assert(!Epi::kStaged || CNT == 8, "the SwiGLU TMA epilogue stages in the CNT == 8 spill");
  seg8_gemm_sm90_mainloop<CNT, 1, CN, Epi, false, false, true, true, false>(
      tm_a, tm_b, epi, M, N, seg_len, m_groups, n_groups, z_count);
}

// ---------------------------------------------------------------------------------------------
// Tree combine of Z subtree roots (FP32 [Z, elems]) in the canonical order.
// ---------------------------------------------------------------------------------------------
template <int Z, bool OUT_F32>
__global__ void seg8_tree_combine_kernel(const float *__restrict__ part, void *__restrict__ out,
                                         int64_t elems) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= elems) return;
  float4 p[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) p[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + i);
  auto add4 = [](float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                       __fadd_rn(a.w, b.w));
  };
  float4 r;
  if constexpr (Z == 2) {
    r = add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    r = add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    r = add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
  if constexpr (OUT_F32) {
    *reinterpret_cast<float4 *>(static_cast<float *>(out) + i) = r;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(r.x, r.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(r.z, r.w);
    uint2 packed;
    packed.x = *reinterpret_cast<uint32_t *>(&lo);
    packed.y = *reinterpret_cast<uint32_t *>(&hi);
    *reinterpret_cast<uint2 *>(static_cast<bf16 *>(out) + i) = packed;
  }
}

// ---------------------------------------------------------------------------------------------
// Tree combine + F5 of the fused gate/up launch when CTAs fold only part of the tree (decode):
// Z FP32 subtree roots [Z, rows, 2 half] in tile column order (128-column block t = [gate
// columns 64 t.. | up columns 64 t..], the split-B tile). Each thread folds 4 consecutive gate
// columns (128 t + c) and the matching up columns (128 t + 64 + c) with the expression of
// seg8_tree_combine_kernel, rounds both to BF16 as seg8_tree_combine_kernel<Z, false> does, and
// applies the epilogue's F5: s at column 64 t + c (and, TRAIN, the packed gu).
// ---------------------------------------------------------------------------------------------
template <int Z>
__device__ __forceinline__ float4 tree_combine4(const float4 (&p)[Z]) {
  auto add4 = [](float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                       __fadd_rn(a.w, b.w));
  };
  if constexpr (Z == 2) {
    return add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    return add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    return add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
}

template <int Z, bool TRAIN>
__global__ void seg8_tree_combine_swiglu_kernel(const float *__restrict__ part,
                                                bf16 *__restrict__ s, bf16 *__restrict__ gu,
                                                int64_t rows, int half) {
  const int quads = half / 4;
  const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= rows * quads) return;
  const int64_t row = q / quads;
  const int n = static_cast<int>(q - row * quads) * 4;           // s column (4 | n, 64 | half)
  const int64_t width = 2 * static_cast<int64_t>(half);
  const int64_t elems = rows * width;
  const int64_t gcol = row * width + 2 * (n & ~63) + (n & 63);  // 128 t + c
  float4 pg[Z], pu[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) {
    pg[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + gcol);
    pu[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + gcol + 64);
  }
  const float4 rg = tree_combine4<Z>(pg), ru = tree_combine4<Z>(pu);
  const __nv_bfloat162 g01 = __floats2bfloat162_rn(rg.x, rg.y);
  const __nv_bfloat162 g23 = __floats2bfloat162_rn(rg.z, rg.w);
  const __nv_bfloat162 u01 = __floats2bfloat162_rn(ru.x, ru.y);
  const __nv_bfloat162 u23 = __floats2bfloat162_rn(ru.z, ru.w);
  auto pack = [](__nv_bfloat162 lo, __nv_bfloat162 hi) {
    uint2 p;
    p.x = bf162_bits(lo);
    p.y = bf162_bits(hi);
    return p;
  };
  *reinterpret_cast<uint2 *>(s + row * half + n) =
      pack(f5_swiglu_pair(g01, u01), f5_swiglu_pair(g23, u23));
  if constexpr (TRAIN) {
    *reinterpret_cast<uint2 *>(gu + row * width + n) = pack(g01, g23);
    *reinterpret_cast<uint2 *>(gu + row * width + half + n) = pack(u01, u23);
  }
}

// ---------------------------------------------------------------------------------------------
// Probe kernel (simulated reference): the same wgmma.m64n128k16 sequence per segment, one
// warpgroup per 64 x 128 tile, operands copied from global memory into an unswizzled
// core-matrix layout with ordinary stores (no TMA, no pipelining, one k-step at a time).
// Writes the FP32 segment partials [segments, M, N]; the tree is evaluated in PyTorch.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 1)
    seg8_probe_sm90_kernel(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                           float *__restrict__ out, int M, int N, int K, int seg_len) {
  using namespace seg8gu;
  __shared__ __align__(1024) uint16_t sA[64 * 16];
  __shared__ __align__(1024) uint16_t sB[128 * 16];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 64, seg = blockIdx.z;
  const uint16_t *a16 = reinterpret_cast<const uint16_t *>(A);
  const uint16_t *b16 = reinterpret_cast<const uint16_t *>(B);
  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;
  const int steps = seg_len / kInstrK;
  for (int step = 0; step < steps; ++step) {
    const int k0 = seg * seg_len + step * kInstrK;
    __syncthreads();
    // Core matrix (row group g, k half h) holds 8 rows x 8 k at ((g * 2 + h) * 64) elements.
    for (int i = tid; i < 64 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = m0 + r;
      sA[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < M ? a16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    for (int i = tid; i < 128 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = n0 + r;
      sB[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < N ? b16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint64_t da = desc_noswizzle(smem_u32(sA), 128, 256);
    const uint64_t db = desc_noswizzle(smem_u32(sB), 128, 256);
    fence_regs(d);
    wgmma_fence();
    wgmma_m64n128k16(d, da, db, step != 0);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(d);
  }
  const int w = tid / 32, l = tid % 32;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = m0 + 16 * w + l / 4 + 8 * h, col = n0 + 8 * j + 2 * (l % 4);
      if (row >= M || col >= N) continue;
      float *dst = out + (static_cast<int64_t>(seg) * M + row) * N + col;
      dst[0] = d[4 * j + 2 * h];
      dst[1] = d[4 * j + 2 * h + 1];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------------------------
// Row-major BF16 [rows, cols] tensor, SWIZZLE_128B boxes of box_cols (<= 64) x box_rows.
CUtensorMap encode_tmap_sw128(const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_cols,
                              uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * sizeof(bf16)};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled failed (", int(r), ")");
  return m;
}

// K-major operand [rows, K]: boxes of 64 K x box_rows rows.
CUtensorMap make_tmap_sw128(const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  return encode_tmap_sw128(ptr, rows, cols, static_cast<uint32_t>(seg8gu::kBK), box_rows);
}

// MN-major operand stored row-major [K, MN]: dims {MN, K}, boxes of 64 MN x 64 K (8 KB).
CUtensorMap make_tmap_sw128_mn(const void *ptr, uint64_t k_rows, uint64_t mn_cols) {
  return encode_tmap_sw128(ptr, k_rows, mn_cols, static_cast<uint32_t>(seg8gu::kMnBox),
                           static_cast<uint32_t>(seg8gu::kBK));
}

// One-warpgroup instance: every row of the single M-tile beyond 64 is padding (schedule only;
// K-major A only, and its tensor map box must then be 64 rows).
bool use_one_wg(int M, int cm, int cn) { return cm == 1 && cn == 1 && M <= seg8gu::kBM / 2; }

// Rows of the K-major A box: a 64-row half under N-multicast (each cluster CTA loads one half)
// and for the one-warpgroup instance; the whole 128-row tile otherwise.
uint32_t a_box_rows(int M, int cm, int cn) {
  return (cn == 2 || use_one_wg(M, cm, cn)) ? seg8gu::kBM / 2 : seg8gu::kBM;
}

// TRIM selects the trimmed kernel instance together with its 16 B store epilogue; ONE_WG the
// one-warpgroup instance (untrimmed only).
template <int CNT, int CM, int CN, bool OUT_F32, bool A_MN = false, bool B_MN = false,
          bool TRIM = false, bool ONE_WG = false>
void launch_main(const CUtensorMap &ta, const CUtensorMap &tb, void *out, int64_t z_stride,
                 int M, int N, int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  using namespace seg8gu;
  constexpr int CS = CM * CN;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int m_groups = (m_tiles + CM - 1) / CM, n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT, 0, ONE_WG);
  constexpr int smem =
      kStages * stage_bytes(ONE_WG) + (CNT == 8 ? kSpillBytes : 0) + 16 * kStages + 1024;
  static_assert(smem <= 227 * 1024, "seg8_gemm_sm90: shared memory exceeds the SM90 limit");
  using Epi = std::conditional_t<TRIM, StoreEpilogue16<OUT_F32>, StoreEpilogue<OUT_F32>>;
  auto kernel = seg8_gemm_sm90_kernel<CNT, CM, CN, Epi, A_MN, B_MN, TRIM, ONE_WG>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  Epi epi{out, z_stride};
  cudaLaunchConfig_t cfg = {};
  // One cluster per work item, or a persistent grid of at most max_ctas CTAs (schedule only).
  int64_t clusters = static_cast<int64_t>(m_groups) * n_groups * z_count;
  if (max_ctas > 0) clusters = std::min<int64_t>(clusters, std::max(1, max_ctas / CS));
  cfg.gridDim = dim3(static_cast<unsigned>(clusters * CS), 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, m_groups, n_groups,
                                    z_count));
}

template <bool OUT_F32, bool A_MN = false, bool B_MN = false, bool TRIM = false>
void launch_main_cnt(int cnt, int cm, int cn, const CUtensorMap &ta, const CUtensorMap &tb,
                     void *out, int64_t z_stride, int M, int N, int seg_len, int z_count,
                     int max_ctas, cudaStream_t stream) {
  // M <= 64 (unclustered, K-major, untrimmed): the one-warpgroup instance; the caller built `ta`
  // with a 64-row box (a_box_rows). The trimmed entry keeps its two-warpgroup instances.
  if constexpr (!A_MN && !B_MN && !TRIM) {
    if (use_one_wg(M, cm, cn)) {
#define SEG8_LAUNCH_ONE_WG(C)                                                                  \
  launch_main<C, 1, 1, OUT_F32, false, false, false, true>(ta, tb, out, z_stride, M, N,        \
                                                           seg_len, z_count, max_ctas, stream)
      switch (cnt) {
        case 1: SEG8_LAUNCH_ONE_WG(1); break;
        case 2: SEG8_LAUNCH_ONE_WG(2); break;
        case 4: SEG8_LAUNCH_ONE_WG(4); break;
        case 8: SEG8_LAUNCH_ONE_WG(8); break;
        default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
      }
#undef SEG8_LAUNCH_ONE_WG
      return;
    }
  }
#define SEG8_LAUNCH_CLUSTER(C, CMv, CNv)                                                      \
  launch_main<C, CMv, CNv, OUT_F32, A_MN, B_MN, TRIM>(ta, tb, out, z_stride, M, N, seg_len,   \
                                                      z_count, max_ctas, stream)
  // TRIM instances exist for CM = 1 only (the host entry fixes cluster_m = 1).
#define SEG8_LAUNCH(C)                                                                      \
  if constexpr (TRIM) {                                                                     \
    TORCH_CHECK(cm == 1, "seg8_gemm_sm90: trimmed instances are CM = 1 only");              \
    if (cn == 2) SEG8_LAUNCH_CLUSTER(C, 1, 2);                                              \
    else SEG8_LAUNCH_CLUSTER(C, 1, 1);                                                      \
  } else {                                                                                  \
    (cm == 2 ? (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 2, 2) : SEG8_LAUNCH_CLUSTER(C, 2, 1))      \
             : (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 1, 2) : SEG8_LAUNCH_CLUSTER(C, 1, 1)));    \
  }
  switch (cnt) {
    case 1: SEG8_LAUNCH(1); break;
    case 2: SEG8_LAUNCH(2); break;
    case 4: SEG8_LAUNCH(4); break;
    case 8: SEG8_LAUNCH(8); break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
#undef SEG8_LAUNCH
#undef SEG8_LAUNCH_CLUSTER
}

// TMA-store map of the [rows, cols] row-major output: 64-row boxes of 128 bytes, SWIZZLE_128B
// (the staging layout of TmaStoreEpilogue).
CUtensorMap make_tmap_out(void *ptr, uint64_t rows, uint64_t cols, bool f32) {
  CUtensorMap m;
  const uint64_t esz = f32 ? 4 : 2;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * esz};
  cuuint32_t box[2] = {static_cast<cuuint32_t>(128 / esz), 64};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims,
      strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled (out) failed (", int(r),
              ")");
  return m;
}

// Persistent TMA-store launch (z == 1): `clusters` clusters of CM x CN CTAs walk the work items
// with a static stride. out is [M, N] (BF16 or FP32).
template <int CNT, int CM, int CN, bool A_MN, bool B_MN, bool OUT_F32>
void launch_persist(const CUtensorMap &ta, const CUtensorMap &tb, void *out, int M, int N,
                    int seg_len, int64_t clusters, cudaStream_t stream) {
  using namespace seg8gu;
  using OutT = typename std::conditional<OUT_F32, float, bf16>::type;
  using Epi = TmaStoreEpilogue<OUT_F32>;
  constexpr int CS = CM * CN;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int m_groups = (m_tiles + CM - 1) / CM, n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT, Epi::kOutBytes);
  const int smem = kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0) +
                   staging_bytes(CNT, Epi::kOutBytes) + 16 * kStages + 1024;
  auto kernel = seg8_gemm_sm90_persist_tma_kernel<CNT, CM, CN, A_MN, B_MN, OutT>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  const Epi epi{make_tmap_out(out, M, N, OUT_F32)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(clusters * CS), 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, m_groups, n_groups,
                                    1));
}

// The persistent TMA-store entry is instantiated for CM = 1, CN = 2 (the clusters of the
// backward launches: cluster_m = 1, an N pair sharing the A tile), every subtree size and both
// output types.
template <bool A_MN, bool B_MN>
void launch_persist_cnt(int cnt, bool out_fp32, const CUtensorMap &ta, const CUtensorMap &tb,
                        void *out, int M, int N, int seg_len, int64_t clusters,
                        cudaStream_t stream) {
#define SEG8_PERSIST(C)                                                                      \
  (out_fp32 ? launch_persist<C, 1, 2, A_MN, B_MN, true>(ta, tb, out, M, N, seg_len, clusters, \
                                                         stream)                             \
            : launch_persist<C, 1, 2, A_MN, B_MN, false>(ta, tb, out, M, N, seg_len, clusters, \
                                                          stream))
  switch (cnt) {
    case 1: SEG8_PERSIST(1); break;
    case 2: SEG8_PERSIST(2); break;
    case 4: SEG8_PERSIST(4); break;
    case 8: SEG8_PERSIST(8); break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
#undef SEG8_PERSIST
}

// Grid of the persistent TMA-store schedule (schedule only): a static-stride persistent grid
// with at most kPersistMaxItems work items per CTA, so the per-item cost does not drift as the
// rounds grow (seg8 i1: 151 rounds per CTA drifted, <= ~75 did not). CTAs = max(SMs,
// ceil(tiles / kPersistMaxItems)), rounded up to a whole number of SM-count waves (a multiple of
// the cluster size): with more CTAs than SMs the CTAs run as back-to-back full waves of ~equal
// items rather than a full wave plus a partial one. Never more clusters than work items.
constexpr int kPersistMaxItems = 32;
int64_t persist_clusters(int64_t items, int cs, int sms) {
  const int64_t wave = std::max<int64_t>(cs, (sms / cs) * cs);   // CTAs per full wave
  const int64_t tiles = items * cs;                               // CTA work items
  const int64_t waves = (tiles + wave * kPersistMaxItems - 1) / (wave * kPersistMaxItems);
  return std::min<int64_t>(items, std::max<int64_t>(1, waves) * wave / cs);
}

template <bool OUT_F32>
void launch_combine(int z, const float *part, void *out, int64_t elems, cudaStream_t stream) {
  const int threads = 256;
  const int64_t blocks = (elems / 4 + threads - 1) / threads;
  switch (z) {
    case 2:
      seg8_tree_combine_kernel<2, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 4:
      seg8_tree_combine_kernel<4, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 8:
      seg8_tree_combine_kernel<8, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: subtree count must be 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// TMA-store map of a row-major BF16 output [rows, cols]: boxes of 64 columns (128 bytes) x 64
// rows, SWIZZLE_128B (the staging layout of SwigluTmaEpilogue).
CUtensorMap make_tmap_store_bf16(void *ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * sizeof(bf16)};
  cuuint32_t box[2] = {64, 64};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gateup_swiglu_sm90: cuTensorMapEncodeTiled (out) failed (",
              int(r), ")");
  return m;
}

// Launch of the fused gate/up kernel (split-B W tile, CM = 1) with epilogue `Epi`; N = 2 Ns.
template <int CNT, int CN, class Epi>
void launch_split_b(const CUtensorMap &ta, const CUtensorMap &tb, const Epi &epi, int M, int N,
                    int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  using namespace seg8gu;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = N / kBN;  // host checks N % 128 == 0
  const int m_groups = m_tiles, n_groups = (n_tiles + CN - 1) / CN;
  // The mainloop's layout: SwigluTmaEpilogue (CNT == 8) stages in the spill buffer (no staging
  // tile), StoreEpilogue<true> stores from registers; both give the plain stage counts.
  constexpr int kStages = stages_for(CNT, Epi::kOutBytes);
  const int smem = kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0) +
                   staging_bytes(CNT, Epi::kOutBytes) + 16 * kStages + 1024;
  auto kernel = seg8_gateup_swiglu_sm90_kernel<CNT, CN, Epi>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  cudaLaunchConfig_t cfg = {};
  // One cluster per work item, or a persistent grid of at most max_ctas CTAs (schedule only).
  int64_t clusters = static_cast<int64_t>(m_groups) * n_groups * z_count;
  if (max_ctas > 0) clusters = std::min<int64_t>(clusters, std::max(1, max_ctas / CN));
  cfg.gridDim = dim3(static_cast<unsigned>(clusters * CN), 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CN;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, m_groups, n_groups,
                                    z_count));
}

template <class Epi>
void launch_split_b_cn(int cn, const CUtensorMap &ta, const CUtensorMap &tb, const Epi &epi,
                       int cnt, int M, int N, int seg_len, int z_count, int max_ctas,
                       cudaStream_t stream) {
#define SEG8_SPLIT_B(C)                                                                         \
  (cn == 2 ? launch_split_b<C, 2>(ta, tb, epi, M, N, seg_len, z_count, max_ctas, stream)        \
           : launch_split_b<C, 1>(ta, tb, epi, M, N, seg_len, z_count, max_ctas, stream))
  if constexpr (Epi::kStaged) {
    TORCH_CHECK(cnt == 8, "seg8_gateup_swiglu_sm90: the SwiGLU TMA epilogue folds all 8 segments");
    SEG8_SPLIT_B(8);
  } else {
    switch (cnt) {
      case 1: SEG8_SPLIT_B(1); break;
      case 2: SEG8_SPLIT_B(2); break;
      case 4: SEG8_SPLIT_B(4); break;
      default: TORCH_CHECK(false, "seg8_gateup_swiglu_sm90: partial subtrees are 1, 2 or 4 segments");
    }
  }
#undef SEG8_SPLIT_B
}

template <bool TRAIN>
void launch_combine_swiglu(int z, const float *part, bf16 *s, bf16 *gu, int64_t rows, int half,
                           cudaStream_t stream) {
  const int threads = 256;
  const int64_t blocks = (rows * (half / 4) + threads - 1) / threads;
  switch (z) {
    case 2:
      seg8_tree_combine_swiglu_kernel<2, TRAIN><<<blocks, threads, 0, stream>>>(part, s, gu, rows,
                                                                               half);
      break;
    case 4:
      seg8_tree_combine_swiglu_kernel<4, TRAIN><<<blocks, threads, 0, stream>>>(part, s, gu, rows,
                                                                               half);
      break;
    case 8:
      seg8_tree_combine_swiglu_kernel<8, TRAIN><<<blocks, threads, 0, stream>>>(part, s, gu, rows,
                                                                               half);
      break;
    default: TORCH_CHECK(false, "seg8_gateup_swiglu_sm90: subtree count must be 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_sm90_device(int dev) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  TORCH_CHECK(major == 9, "seg8_fp32_sm90.v1 is scoped to SM90 (H100); device is sm_", major, "x");
}

void check_operands(const torch::Tensor &a, const torch::Tensor &w, int64_t segments) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda(), "seg8_gemm_sm90: inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == w.device(), "seg8_gemm_sm90: inputs must share one device");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "seg8_gemm_sm90: BF16 inputs only");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2, "seg8_gemm_sm90: a [M, K] and w [N, K]");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous(), "seg8_gemm_sm90: contiguous inputs only");
  TORCH_CHECK(a.size(1) == w.size(1), "seg8_gemm_sm90: K mismatch");
  TORCH_CHECK(segments == 1 || segments == 2 || segments == 4 || segments == 8,
              "seg8_gemm_sm90: segments must be 1, 2, 4 or 8");
  const int64_t K = a.size(1), N = w.size(0);
  TORCH_CHECK(K > 0 && K % segments == 0 && (K / segments) % seg8gu::kBK == 0,
              "seg8_gemm_sm90: K = ", K, " must split into ", segments,
              " segments that are multiples of 64 (contract v1)");
  TORCH_CHECK(N > 0 && N % 8 == 0, "seg8_gemm_sm90: N must be a positive multiple of 8");
  TORCH_CHECK(a.size(0) < (int64_t(1) << 31) && N < (int64_t(1) << 31), "seg8_gemm_sm90: size");
  check_sm90_device(a.get_device());
}

// Operands of the MN-major entry: a is [M, K] (a_mn false) or its row-major transpose storage
// [K, M] (a_mn true); w is [K, N] (b_mn). Read in place: no transposing copy is made.
// `k_total` (tail rule of the token reduction): 0 = the segments cut K itself, which must split into
// whole 64-wide k-tiles per segment; > 0 = mode (true, true) only (dW = dY^T @ X over K tokens):
// the segments cut k_total = round_up(K, segments * 64) and rows [K, k_total) of both operands are
// TMA out-of-bounds zero fill, so every byte equals the same call on copies zero-padded to k_total
// rows (k_total == K, a whole number of segment tiles, is the unpadded call itself).
void check_operands_mn(const torch::Tensor &a, const torch::Tensor &w, bool a_mn, bool b_mn,
                       int64_t segments, int64_t k_total = 0) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda(), "seg8_gemm_sm90_mn: inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == w.device(), "seg8_gemm_sm90_mn: inputs must share one device");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "seg8_gemm_sm90_mn: BF16 inputs only");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2, "seg8_gemm_sm90_mn: 2-D operands only");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous(),
              "seg8_gemm_sm90_mn: contiguous inputs only (operands are read in their stored layout)");
  const int64_t K = a_mn ? a.size(0) : a.size(1);
  const int64_t M = a_mn ? a.size(1) : a.size(0);
  const int64_t N = b_mn ? w.size(1) : w.size(0);
  TORCH_CHECK((b_mn ? w.size(0) : w.size(1)) == K, "seg8_gemm_sm90_mn: K mismatch");
  TORCH_CHECK(segments == 1 || segments == 2 || segments == 4 || segments == 8,
              "seg8_gemm_sm90_mn: segments must be 1, 2, 4 or 8");
  TORCH_CHECK(k_total >= 0, "seg8_gemm_sm90_mn: k_total must be >= 0");
  if (k_total > 0) {
    const int64_t unit = segments * seg8gu::kBK;
    TORCH_CHECK(a_mn && b_mn,
                "seg8_gemm_sm90_mn: k_total (zero-filled token tail) is for mode (true, true) only");
    TORCH_CHECK(K > 0 && k_total == (K + unit - 1) / unit * unit, "seg8_gemm_sm90_mn: k_total = ",
                k_total, " must be K = ", K, " rounded up to a multiple of ", unit);
  }
  const int64_t Kseg = k_total > 0 ? k_total : K;
  TORCH_CHECK(Kseg > 0 && Kseg % segments == 0 && (Kseg / segments) % seg8gu::kBK == 0,
              "seg8_gemm_sm90_mn: K = ", K, " must split into ", segments,
              " segments that are multiples of 64 (contract v1)");
  TORCH_CHECK(Kseg < (int64_t(1) << 31), "seg8_gemm_sm90_mn: size");
  TORCH_CHECK(N > 0 && N % 8 == 0, "seg8_gemm_sm90_mn: N must be a positive multiple of 8");
  // TMA: the row pitch of an MN-major operand is MN * 2 bytes and must be a multiple of 16.
  TORCH_CHECK(!a_mn || M % 8 == 0, "seg8_gemm_sm90_mn: MN-major A needs M % 8 == 0");
  TORCH_CHECK(M < (int64_t(1) << 31) && N < (int64_t(1) << 31) && K < (int64_t(1) << 31),
              "seg8_gemm_sm90_mn: size");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "seg8_gemm_sm90_mn: operands must be 16-byte aligned (TMA)");
  check_sm90_device(a.get_device());
}

// Cluster dims {cm, cn} (schedule only). Auto (0): with several M-tiles share A across an N pair
// (at least two N-tiles) and W across an M pair (an even M-tile count, or at least 8 M-tiles so
// the padding row costs <= 1/8); one M-tile (decode) streams W only and runs unclustered.
std::pair<int, int> pick_clusters(int M, int N, int64_t cluster_m, int64_t cluster_n) {
  TORCH_CHECK(cluster_n >= 0 && cluster_n <= 2, "seg8_gemm_sm90: cluster_n must be 0, 1 or 2");
  TORCH_CHECK(cluster_m >= 0 && cluster_m <= 2, "seg8_gemm_sm90: cluster_m must be 0, 1 or 2");
  const int m_tiles = (M + seg8gu::kBM - 1) / seg8gu::kBM;
  const int n_tiles = (N + seg8gu::kBN - 1) / seg8gu::kBN;
  const int cn = cluster_n != 0 ? static_cast<int>(cluster_n)
                                : (m_tiles >= 2 && n_tiles >= 2 ? seg8gu::kClusterN : 1);
  const int cm = cluster_m != 0
                     ? static_cast<int>(cluster_m)
                     : (m_tiles >= 2 && (m_tiles % 2 == 0 || m_tiles >= 8) ? seg8gu::kClusterM : 1);
  return {cm, cn};
}

// The main kernel over prepared tensor maps into out [M, N]; with z = segments / per_cta > 1
// subtrees it writes FP32 subtree roots to a workspace and the tree-combine kernel folds them.
template <bool A_MN, bool B_MN, bool TRIM = false>
void run_main(const CUtensorMap &ta, const CUtensorMap &tb, torch::Tensor &out, int M, int N,
              int seg_len, int per_cta, int z, bool out_fp32, int cm, int cn, int mc,
              cudaStream_t stream) {
  const int64_t elems = static_cast<int64_t>(M) * N;
  if (z == 1) {
    if (out_fp32)
      launch_main_cnt<true, A_MN, B_MN, TRIM>(per_cta, cm, cn, ta, tb, out.data_ptr(), 0, M, N,
                                              seg_len, 1, mc, stream);
    else
      launch_main_cnt<false, A_MN, B_MN, TRIM>(per_cta, cm, cn, ta, tb, out.data_ptr(), 0, M, N,
                                               seg_len, 1, mc, stream);
    return;
  }
  auto part = torch::empty({z, M, N}, out.options().dtype(at::kFloat));
  launch_main_cnt<true, A_MN, B_MN, TRIM>(per_cta, cm, cn, ta, tb, part.data_ptr(), elems, M, N,
                                          seg_len, z, mc, stream);
  if (out_fp32)
    launch_combine<true>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
  else
    launch_combine<false>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

bool seg8gu_gemm_sm90_compiled() {
#if defined(RL_KERNEL_ENABLE_SM90)
  return true;
#else
  return false;
#endif
}

// out = tree(segment partials) of a @ w^T. `segments` = number of K segments this call holds
// (8 at TP1, 8 / tp on a TP rank); `per_cta` = segments folded inside one CTA (schedule only).
// `cluster_m`, `cluster_n` (0 = auto, 1, 2): cluster CTAs along M sharing the W tile and along N
// sharing the A tile by TMA multicast. `max_ctas` (0 = one cluster per work item): cap of a
// persistent grid. All of them are schedule only.
torch::Tensor seg8gu_gemm_sm90(torch::Tensor a, torch::Tensor w, int64_t segments, int64_t per_cta,
                             bool out_fp32, int64_t cluster_n, int64_t max_ctas,
                             int64_t cluster_m) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90: per_cta must divide segments");
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  const int seg_len = K / static_cast<int>(segments);
  const int z = static_cast<int>(segments / per_cta);
  auto out = torch::empty({M, N}, a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (M == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto [cm, cn] = pick_clusters(M, N, cluster_m, cluster_n);
  // With a 2-CTA side each CTA loads one 64-row half of the shared tile (multicast to both); the
  // one-warpgroup instance (M <= 64, unclustered) loads rows [0, 64) only.
  const CUtensorMap ta = make_tmap_sw128(a.data_ptr(), M, K, a_box_rows(M, cm, cn));
  const CUtensorMap tb = make_tmap_sw128(w.data_ptr(), N, K, cm == 2 ? seg8gu::kBN / 2 : seg8gu::kBN);
  TORCH_CHECK(max_ctas >= 0 && max_ctas < (int64_t(1) << 31), "seg8_gemm_sm90: max_ctas");
  run_main<false, false>(ta, tb, out, M, N, seg_len, static_cast<int>(per_cta), z, out_fp32, cm,
                         cn, static_cast<int>(max_ctas), stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// Fused-consumer hook: the z = segments / per_cta FP32 subtree roots [z, M, N] of a @ w^T exactly
// as the production kernel stores them for seg8_tree_combine_kernel (root zz folds segments
// [zz per_cta, (zz + 1) per_cta) with the canonical subtree), left unfolded so that a fused
// consumer evaluates the remaining top levels of the same tree (seg8_tree_combine_swiglu_sm90).
// Arguments as in seg8_gemm_sm90 (all schedule only except `segments`).
torch::Tensor seg8_gemm_sm90_partials(torch::Tensor a, torch::Tensor w, int64_t segments,
                                      int64_t per_cta, int64_t cluster_n, int64_t max_ctas,
                                      int64_t cluster_m) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90_partials: per_cta must divide segments");
  TORCH_CHECK(max_ctas >= 0 && max_ctas < (int64_t(1) << 31), "seg8_gemm_sm90_partials: max_ctas");
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  const int seg_len = K / static_cast<int>(segments);
  const int z = static_cast<int>(segments / per_cta);
  auto part = torch::empty({z, M, N}, a.options().dtype(at::kFloat));
  if (M == 0) return part;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto [cm, cn] = pick_clusters(M, N, cluster_m, cluster_n);
  const CUtensorMap ta = make_tmap_sw128(a.data_ptr(), M, K, a_box_rows(M, cm, cn));
  const CUtensorMap tb = make_tmap_sw128(w.data_ptr(), N, K, cm == 2 ? seg8gu::kBN / 2 : seg8gu::kBN);
  launch_main_cnt<true>(static_cast<int>(per_cta), cm, cn, ta, tb, part.data_ptr(),
                        static_cast<int64_t>(M) * N, M, N, seg_len, z,
                        static_cast<int>(max_ctas), stream);
  return part;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// The same arithmetic with operands read in place in MN-major (transposed) layout, for the
// backward GEMMs without transposing copies: out [M, N] = tree(segment partials) of
// op(a) @ op(w)^T over K, where op(a) = a [M, K] (a_mn false) or a^T for a stored [K, M]
// (a_mn true), and op(w)^T = w stored [K, N] (b_mn true). Modes: (a_mn, b_mn) = (false, true)
// (dX = dY @ W, W [N_out, K_in] read in place) and (true, true) (dW = dY^T @ X over tokens).
// Contract requirement (bit-gated against the K-major call): every byte equals seg8_gemm_sm90
// on the transposed contiguous copies, since the instruction, k order and tree are the same.
// `segments`, `per_cta`, `cluster_n`, `cluster_m` as in seg8_gemm_sm90 (schedule only).
// `max_ctas` (schedule only): 0 = one cluster per work item with the register epilogue (the
// default); -1 = the capped persistent grid of persist_clusters() with the TMA-store epilogue;
// > 0 = a persistent grid of at most max_ctas CTAs with the TMA-store epilogue. The persistent
// TMA-store entry runs single-subtree launches (per_cta == segments) on 1 x 2 clusters; any other
// launch ignores a negative max_ctas and passes a positive one to the register-epilogue kernel.
torch::Tensor seg8_gemm_sm90_mn(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                int64_t segments, int64_t per_cta, bool out_fp32,
                                int64_t cluster_n, int64_t cluster_m, int64_t max_ctas,
                                int64_t k_total) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(b_mn,
              "seg8_gemm_sm90_mn: supported modes are (a_mn, b_mn) = (false, true) and (true, true); "
              "use seg8_gemm_sm90 for K-major operands");
  check_operands_mn(a, w, a_mn, b_mn, segments, k_total);
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90_mn: per_cta must divide segments");
  const c10::cuda::CUDAGuard guard(a.device());
  const int K = static_cast<int>(a_mn ? a.size(0) : a.size(1));
  const int M = static_cast<int>(a_mn ? a.size(1) : a.size(0));
  const int N = static_cast<int>(w.size(1));
  // The segments cut the (zero-filled) padded token range when k_total > 0; the tensor maps keep
  // the stored K rows, so TMA fills rows [K, k_total) with zeros.
  const int seg_len = static_cast<int>((k_total > 0 ? k_total : K) / segments);
  const int z = static_cast<int>(segments / per_cta);
  auto out = torch::empty({M, N}, a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (M == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto [cm, cn] = pick_clusters(M, N, cluster_m, cluster_n);
  // MN-major operands always load 64-wide boxes (two per 128-wide tile, one per CTA under
  // multicast); a K-major A keeps the forward's box rows.
  const CUtensorMap ta = a_mn ? make_tmap_sw128_mn(a.data_ptr(), K, M)
                              : make_tmap_sw128(a.data_ptr(), M, K,
                                                cn == 2 ? seg8gu::kBM / 2 : seg8gu::kBM);
  const CUtensorMap tb = make_tmap_sw128_mn(w.data_ptr(), K, N);
  TORCH_CHECK(max_ctas >= -1 && max_ctas < (int64_t(1) << 31), "seg8_gemm_sm90_mn: max_ctas");
  if (max_ctas != 0 && z == 1 && cm == 1 && cn == 2) {
    const int64_t m_groups = (M + seg8gu::kBM - 1) / seg8gu::kBM;
    const int64_t n_groups = ((N + seg8gu::kBN - 1) / seg8gu::kBN + 1) / 2;
    const int64_t items = m_groups * n_groups;  // cluster work items (z == 1)
    int64_t clusters = 0;
    if (max_ctas < 0) {
      int sms = 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, a.get_device()));
      clusters = persist_clusters(items, 2, sms);
    } else {
      clusters = std::min<int64_t>(items, std::max<int64_t>(1, max_ctas / 2));
    }
    if (a_mn)
      launch_persist_cnt<true, true>(static_cast<int>(per_cta), out_fp32, ta, tb, out.data_ptr(),
                                     M, N, seg_len, clusters, stream);
    else
      launch_persist_cnt<false, true>(static_cast<int>(per_cta), out_fp32, ta, tb, out.data_ptr(),
                                      M, N, seg_len, clusters, stream);
    return out;
  }
  const int mc = max_ctas > 0 ? static_cast<int>(max_ctas) : 0;
  if (a_mn)
    run_main<true, true>(ta, tb, out, M, N, seg_len, static_cast<int>(per_cta), z, out_fp32, cm,
                         cn, mc, stream);
  else
    run_main<false, true>(ta, tb, out, M, N, seg_len, static_cast<int>(per_cta), z, out_fp32, cm,
                          cn, mc, stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// The trimmed instances (kernel flag TRIM + the 16 B store epilogue): the same arithmetic as
// seg8_gemm_sm90 (modes (a_mn, b_mn) = (false, false), w [N, K]) and seg8_gemm_sm90_mn ((false,
// true) dX, (true, true) dW, w [K, N]) with a smaller per-work-item fixed cost: relaxed cluster
// start arrive, CTA-local TMA of the first stages before the start barrier, 16 B stores, no
// producer tail for unclustered launches. Instruction, k order, tree and rounding are unchanged,
// so every byte must equal the default instances (bit-gated against them). cluster_m is fixed to
// 1 (the W tile is loaded CTA-locally); `cluster_n` (0 = auto, 1, 2) and `per_cta` as in
// seg8_gemm_sm90 (schedule only).
torch::Tensor seg8_gemm_sm90_trim(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                  int64_t segments, int64_t per_cta, bool out_fp32,
                                  int64_t cluster_n, int64_t k_total) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(b_mn || !a_mn,
              "seg8_gemm_sm90_trim: supported modes are (a_mn, b_mn) = (false, false), "
              "(false, true) and (true, true)");
  if (b_mn) check_operands_mn(a, w, a_mn, b_mn, segments, k_total);
  else {
    TORCH_CHECK(k_total == 0, "seg8_gemm_sm90_trim: k_total is for mode (true, true) only");
    check_operands(a, w, segments);
  }
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90_trim: per_cta must divide segments");
  const c10::cuda::CUDAGuard guard(a.device());
  const int K = static_cast<int>(a_mn ? a.size(0) : a.size(1));
  const int M = static_cast<int>(a_mn ? a.size(1) : a.size(0));
  const int N = static_cast<int>(b_mn ? w.size(1) : w.size(0));
  const int seg_len = static_cast<int>((k_total > 0 ? k_total : K) / segments);
  const int z = static_cast<int>(segments / per_cta);
  auto out = torch::empty({M, N}, a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (M == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto [cm, cn] = pick_clusters(M, N, 1, cluster_n);
  // The same boxes as the default instances with cluster_m = 1: a K-major A loads 64-row halves
  // under CN = 2 multicast, a K-major W full 128-row tiles; MN-major operands 64-wide boxes.
  const CUtensorMap ta = a_mn ? make_tmap_sw128_mn(a.data_ptr(), K, M)
                              : make_tmap_sw128(a.data_ptr(), M, K,
                                                cn == 2 ? seg8gu::kBM / 2 : seg8gu::kBM);
  const CUtensorMap tb = b_mn ? make_tmap_sw128_mn(w.data_ptr(), K, N)
                              : make_tmap_sw128(w.data_ptr(), N, K, seg8gu::kBN);
  const int pc = static_cast<int>(per_cta);
  if (a_mn)
    run_main<true, true, true>(ta, tb, out, M, N, seg_len, pc, z, out_fp32, cm, cn, 0, stream);
  else if (b_mn)
    run_main<false, true, true>(ta, tb, out, M, N, seg_len, pc, z, out_fp32, cm, cn, 0, stream);
  else
    run_main<false, false, true>(ta, tb, out, M, N, seg_len, pc, z, out_fp32, cm, cn, 0, stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// Fused gate/up GEMM + F5 SwiGLU (target b) on the standard packed weight w_gu = cat[Wg; Wu]
// [2 Ns, K] (Ns % 64 == 0), read in place by the split-B W tile (no weight copy):
// s = F5(seg8(x, Wg), seg8(x, Wu)) [M, Ns] BF16; `train` also returns the packed gu [M, 2 Ns]
// (the merged gate/up GEMM bytes) for the backward. Gate/up is column-parallel, so K splits into
// 8 segments (a TP rank passes its rows of Wg and Wu, which gives the TP1 column slices).
// `per_cta` (schedule only): 8 runs the SwiGLU epilogue in the GEMM and stores s (and gu) by TMA;
// 1, 2 or 4 store FP32 subtree roots in tile column order and seg8_tree_combine_swiglu_kernel
// folds the top of the tree, rounds and applies F5. `cluster_n` (0 = auto, 1, 2): CTAs sharing
// the A tile by multicast; W is never multicast (cluster_m = 1). `max_ctas` (-1 = auto, 0 = one
// cluster per work item, > 0 = cap of a persistent grid). Auto: a persistent grid of one CTA per
// SM for 2-CTA-cluster launches of the SwiGLU epilogue with more CTAs than SMs and at most
// kSwigluPersistRounds rounds (the next item's mainloop overlaps the TMA store of the current one;
// seg8 i1 measured persistence slower at 151 rounds); one cluster per work item otherwise. All of
// them are schedule only.
constexpr int kSwigluPersistRounds = 40;

std::vector<torch::Tensor> seg8_gateup_swiglu_sm90(torch::Tensor x, torch::Tensor w_gu,
                                                   int64_t per_cta, bool train, int64_t cluster_n,
                                                   int64_t max_ctas) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(x, w_gu, seg8gu::kSegments);
  TORCH_CHECK(per_cta == 1 || per_cta == 2 || per_cta == 4 || per_cta == 8,
              "seg8_gateup_swiglu_sm90: per_cta must be 1, 2, 4 or 8");
  TORCH_CHECK(w_gu.size(0) % seg8gu::kBN == 0,
              "seg8_gateup_swiglu_sm90: w_gu = cat[Wg; Wu] needs Ns % 64 == 0 (2 Ns rows, ",
              w_gu.size(0), ")");
  TORCH_CHECK(cluster_n >= 0 && cluster_n <= 2,
              "seg8_gateup_swiglu_sm90: cluster_n must be 0, 1 or 2");
  TORCH_CHECK(max_ctas >= -1 && max_ctas < (int64_t(1) << 31),
              "seg8_gateup_swiglu_sm90: max_ctas");
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0)), N = static_cast<int>(w_gu.size(0));
  const int K = static_cast<int>(x.size(1));
  const int half = N / 2;
  const int seg_len = K / seg8gu::kSegments;
  const int z = seg8gu::kSegments / static_cast<int>(per_cta);
  auto s = torch::empty({M, half}, x.options());
  auto gu = train ? torch::empty({M, N}, x.options()) : torch::Tensor();
  std::vector<torch::Tensor> outs =
      train ? std::vector<torch::Tensor>{s, gu} : std::vector<torch::Tensor>{s};
  if (M == 0) return outs;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int cn = pick_clusters(M, N, /*cluster_m=*/1, cluster_n).second;
  const CUtensorMap ta = make_tmap_sw128(x.data_ptr(), M, K, cn == 2 ? seg8gu::kBM / 2 : seg8gu::kBM);
  // Split-B: each W tile is two 64-row boxes (gate rows, up rows) of the packed weight.
  const CUtensorMap tb = make_tmap_sw128(w_gu.data_ptr(), N, K, seg8gu::kBN / 2);
  int mc = static_cast<int>(max_ctas);
  if (mc < 0) {
    mc = 0;
    if (z == 1 && cn == 2) {
      const int sms = at::cuda::getDeviceProperties(x.get_device())->multiProcessorCount;
      const int64_t clusters = static_cast<int64_t>((M + seg8gu::kBM - 1) / seg8gu::kBM) *
                               ((N / seg8gu::kBN + 1) / 2);
      const int64_t slots = std::max(1, sms / 2);
      if (clusters > slots && (clusters + slots - 1) / slots <= kSwigluPersistRounds) mc = sms;
    }
  }
  bf16 *sp = reinterpret_cast<bf16 *>(s.data_ptr<at::BFloat16>());
  bf16 *gp = train ? reinterpret_cast<bf16 *>(gu.data_ptr<at::BFloat16>()) : nullptr;
  if (z == 1) {
    if (train) {
      const SwigluTmaEpilogue<true> epi{make_tmap_store_bf16(sp, M, half),
                                        make_tmap_store_bf16(gp, M, N)};
      launch_split_b_cn(cn, ta, tb, epi, 8, M, N, seg_len, 1, mc, stream);
    } else {
      SwigluTmaEpilogue<false> epi{};
      epi.tm_s = make_tmap_store_bf16(sp, M, half);
      launch_split_b_cn(cn, ta, tb, epi, 8, M, N, seg_len, 1, mc, stream);
    }
    return outs;
  }
  const int64_t elems = static_cast<int64_t>(M) * N;
  auto part = torch::empty({z, M, N}, x.options().dtype(at::kFloat));
  const StoreEpilogue<true> epi{part.data_ptr(), elems};
  launch_split_b_cn(cn, ta, tb, epi, static_cast<int>(per_cta), M, N, seg_len, z, mc, stream);
  if (train)
    launch_combine_swiglu<true>(z, part.data_ptr<float>(), sp, gp, M, half, stream);
  else
    launch_combine_swiglu<false>(z, part.data_ptr<float>(), sp, gp, M, half, stream);
  return outs;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// FP32 segment partials [segments, M, N] from the probe kernel (simulated reference).
torch::Tensor seg8gu_gemm_probe_sm90(torch::Tensor a, torch::Tensor w, int64_t segments) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  const int seg_len = K / static_cast<int>(segments);
  auto out = torch::empty({segments, M, N}, a.options().dtype(at::kFloat));
  if (M == 0) return out;
  dim3 grid((N + 127) / 128, (M + 63) / 64, static_cast<unsigned>(segments));
  seg8_probe_sm90_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16 *>(a.data_ptr<at::BFloat16>()),
      reinterpret_cast<const bf16 *>(w.data_ptr<at::BFloat16>()), out.data_ptr<float>(), M, N, K,
      seg_len);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// Lane-grouped MN-major call (fused gate/up backward). The reduced dimension K holds `lanes`
// independent reductions side by side: lane l is K rows [l K_lane, (l + 1) K_lane) of the stored
// operands (K_lane = K / lanes), cut into `seg_per_lane` contract segments of K_lane /
// seg_per_lane (8 / tp per lane on a TP rank). One launch of the existing seg8_gemm_mn instance
// with per_cta = seg_per_lane and subtree index z = lane folds each lane's whole subtree inside a
// CTA, so lane l's FP32 root has the bytes of seg8_gemm_sm90_mn on the lane alone (segments =
// per_cta = seg_per_lane, out_fp32): the same segments, k order, operand tiles and in-CTA tree,
// only more work items per launch. For the gate/up dX, a = d_gate_up [T, 2 N] (K-major) and
// w = w_gate_up [2 N, H] (MN-major): lane 0 is the gate tree and lane 1 the up tree.
// combine = false returns the FP32 lane roots [lanes, M, N] (a TP rank's (root_gate, root_up));
// combine = true (lanes = 2) returns bf16(root_0 + root_1), the lane sum in declared order in FP32
// rounded once, through the existing 2-subtree combine kernel. Schedule kwargs as seg8_gemm_sm90_mn.
// No new kernel instance: the main and combine kernels are the ones seg8_gemm_sm90_mn launches, or
// with `trim` (schedule only; cluster_m must be 0 or 1 and is fixed to 1) the MN-major instances
// of seg8_gemm_sm90_trim.
torch::Tensor seg8_gemm_sm90_mn_lanes(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                      int64_t lanes, int64_t seg_per_lane, bool combine,
                                      int64_t cluster_n, int64_t cluster_m, bool trim) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(b_mn,
              "seg8_gemm_sm90_mn_lanes: supported modes are (a_mn, b_mn) = (false, true) and "
              "(true, true)");
  // Every lane is a contract call of seg_per_lane segments (checked per lane below).
  check_operands_mn(a, w, a_mn, b_mn, seg_per_lane);
  TORCH_CHECK(lanes >= 1 && lanes <= 8, "seg8_gemm_sm90_mn_lanes: lanes must be in [1, 8]");
  TORCH_CHECK(!combine || lanes == 2, "seg8_gemm_sm90_mn_lanes: combine sums exactly 2 lanes");
  TORCH_CHECK(!trim || cluster_m == 0 || cluster_m == 1,
              "seg8_gemm_sm90_mn_lanes: the trimmed instances are cluster_m = 1 only");
  const int64_t K64 = a_mn ? a.size(0) : a.size(1);
  TORCH_CHECK(K64 % (lanes * seg_per_lane) == 0 &&
                  (K64 / (lanes * seg_per_lane)) % seg8gu::kBK == 0,
              "seg8_gemm_sm90_mn_lanes: K = ", K64, " must split into ", lanes, " lanes x ",
              seg_per_lane, " segments that are multiples of 64 (contract v1)");
  const c10::cuda::CUDAGuard guard(a.device());
  const int K = static_cast<int>(K64);
  const int M = static_cast<int>(a_mn ? a.size(1) : a.size(0));
  const int N = static_cast<int>(w.size(1));
  const int seg_len = static_cast<int>(K64 / (lanes * seg_per_lane));
  const int z = static_cast<int>(lanes);
  const int per_cta = static_cast<int>(seg_per_lane);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto [cm, cn] = pick_clusters(M, N, trim ? 1 : cluster_m, cluster_n);
  if (combine) {
    // bf16 [M, N]: FP32 lane roots in a [2, M, N] workspace, then bf16(root_0 + root_1).
    auto out = torch::empty({M, N}, a.options().dtype(at::kBFloat16));
    if (M == 0) return out;
    const CUtensorMap ta = a_mn ? make_tmap_sw128_mn(a.data_ptr(), K, M)
                                : make_tmap_sw128(a.data_ptr(), M, K,
                                                  cn == 2 ? seg8gu::kBM / 2 : seg8gu::kBM);
    const CUtensorMap tb = make_tmap_sw128_mn(w.data_ptr(), K, N);
    if (trim) {
      if (a_mn)
        run_main<true, true, true>(ta, tb, out, M, N, seg_len, per_cta, z, false, cm, cn, 0,
                                   stream);
      else
        run_main<false, true, true>(ta, tb, out, M, N, seg_len, per_cta, z, false, cm, cn, 0,
                                    stream);
    } else if (a_mn) {
      run_main<true, true>(ta, tb, out, M, N, seg_len, per_cta, z, false, cm, cn, 0, stream);
    } else {
      run_main<false, true>(ta, tb, out, M, N, seg_len, per_cta, z, false, cm, cn, 0, stream);
    }
    return out;
  }
  auto part = torch::empty({z, M, N}, a.options().dtype(at::kFloat));
  if (M == 0) return part;
  const CUtensorMap ta = a_mn ? make_tmap_sw128_mn(a.data_ptr(), K, M)
                              : make_tmap_sw128(a.data_ptr(), M, K,
                                                cn == 2 ? seg8gu::kBM / 2 : seg8gu::kBM);
  const CUtensorMap tb = make_tmap_sw128_mn(w.data_ptr(), K, N);
  const int64_t elems = static_cast<int64_t>(M) * N;
  if (trim) {
    if (a_mn)
      launch_main_cnt<true, true, true, true>(per_cta, cm, cn, ta, tb, part.data_ptr(), elems, M,
                                              N, seg_len, z, 0, stream);
    else
      launch_main_cnt<true, false, true, true>(per_cta, cm, cn, ta, tb, part.data_ptr(), elems, M,
                                               N, seg_len, z, 0, stream);
  } else if (a_mn) {
    launch_main_cnt<true, true, true>(per_cta, cm, cn, ta, tb, part.data_ptr(), elems, M, N,
                                      seg_len, z, 0, stream);
  } else {
    launch_main_cnt<true, false, true>(per_cta, cm, cn, ta, tb, part.data_ptr(), elems, M, N,
                                       seg_len, z, 0, stream);
  }
  return part;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
