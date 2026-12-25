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
#include <mutex>

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_gemm_sm90.cuh"

namespace {

using seg8::bf16;

// ---------------------------------------------------------------------------------------------
// Epilogue hook. A consumer warpgroup hands its FP32 64 x 128 subtree root (64 registers per
// thread, wgmma D-fragment layout) to the epilogue. Register r of thread (warp w, lane l)
// holds row 16 w + l / 4 + 8 ((r / 2) % 2) and column 8 (r / 4) + 2 (l % 4) + (r % 2) of the
// sub-tile. Fused epilogues (activation, norm, RoPE) replace StoreEpilogue.
// ---------------------------------------------------------------------------------------------
//
// Store grouping (data movement only; the values and the one BF16 rounding are unchanged).
// Segment (j, h) = row r0 + 8 h, columns [8 j, 8 j + 8) of the sub-tile; the 4 lanes of a quad
// (q = lane % 4) hold its columns 8 j + 2 q, + 1 as v[4 j + 2 h], v[4 j + 2 h + 1]. The quad
// exchanges values with __shfl_xor so that every lane issues 16 B stores:
// - BF16: per group of 4 segments (j = 4 g .. 4 g + 3, fixed h), a 4 x 4 transpose of the packed
//   bf16x2 words in two xor steps (1, 2); lane q then stores segment j = 4 g + q (8 x 16 B).
// - FP32: lane pairs (q, q ^ 1) swap one float2; even q stores columns [4 (q / 2), +4) of segment
//   (2 g, h), odd q those of (2 g + 1, h) (16 x 16 B).
// The row < M / col < N guards act per 16 B store; N % 8 == 0 (host check), so a segment is
// either inside or outside N, and every 16 B store is 16-byte aligned.
// Used by launches with several subtrees (FP32 roots for the tree-combine kernel) and by
// single-subtree launches that are not persistent because they are too long (see
// kPersistMaxRounds), where the 7 / 5-stage register-epilogue pipeline measured faster.
template <bool OUT_F32> struct StoreEpilogue {
  static constexpr bool kStaged = false;  // stores from registers, no staging tile
  static constexpr bool kTicket = false;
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
// TMA-store epilogue (single-subtree launches, z == 1). Each consumer warpgroup writes its 64 x 128
// root into a 1024-byte aligned staging tile in the TMA SWIZZLE_128B layout (BF16: two 64 x 64
// boxes, rounded with __floats2bfloat162_rn as in StoreEpilogue; FP32: four 64 x 32 boxes), one
// elected thread stores the boxes with cp.async.bulk.tensor, and the next work item's mainloop
// runs while the store drains. TMA clips rows >= M and columns >= N. Box row r keeps its 16-byte
// chunk c at c ^ (r % 8); a thread's rows are 16 w + 8 h + lane / 4, so r % 8 = lane / 4 and the
// eight rows of one store instruction hit eight different chunks (no bank conflicts).
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct TmaStoreEpilogue {
  static constexpr bool kStaged = true;
  static constexpr bool kTicket = false;
  static constexpr int kOutBytes = OUT_F32 ? 4 : 2;
  static constexpr int kBoxCols = 128 / kOutBytes;  // 128-byte box rows: 64 BF16 / 32 FP32
  static constexpr int kBoxes = seg8::kBN / kBoxCols;
  static constexpr int kBoxBytes = 64 * 128;         // 64 rows x 128 B
  CUtensorMap tm_out;  // [M, N] row-major, box {kBoxCols, 64}, SWIZZLE_128B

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
          seg8::st_shared_v2_f32(tile + (j / 4) * kBoxBytes + r * 128 + chunk * 16 + 8 * (lane % 2),
                                 x, y);
        } else {
          // column 8 j + 2 (l % 4): box j / 8, byte 16 (j % 8) + 4 (l % 4)
          const uint32_t chunk = static_cast<uint32_t>(j % 8) ^ sw;
          __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
          seg8::st_shared_b32(tile + (j / 8) * kBoxBytes + r * 128 + chunk * 16 + 4 * (lane % 4),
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
        if (x < N) seg8::tma_store_2d(&tm_out, tile + b * kBoxBytes, x, m0);
      }
    }
    seg8::bulk_commit_group();
  }
};

// ---------------------------------------------------------------------------------------------
// Ticket-fold epilogue (launches with Z = z_count > 1 subtrees; replaces StoreEpilogue<true> plus
// the seg8_tree_combine_kernel launch). Every CTA stores its FP32 subtree root to part[z]; one
// elected consumer thread takes the tile's 32-bit arrival ticket in g_seg8_tickets[slot]; the CTA
// that arrives last (old == Z - 1) folds the tile's Z roots with seg8::tree_top4 (the function the
// combine kernel calls, operands in z order), rounds once (or keeps FP32), writes out [M, N] and
// resets the ticket for the next (stream-ordered) launch. The ticket only decides WHICH CTA folds
// (schedule): no atomic touches data, so the bytes equal the GEMM + combine path.
//
// Root layout in registers (data movement only): quad lanes q, q ^ 1 swap one float2, so lane q
// holds own[2 g + h] = 4 consecutive FP32 of row r0 + 8 h, columns 8 (2 g + (q & 1)) + 2 (q & 2)
// + [0, 4) of the sub-tile (g = 0..7). N % 8 == 0 (host check): each 16 B chunk is either inside
// or outside N, and 16-byte aligned (so are the 8 B BF16 output chunks).
// Fold mapping: Z == 2: each lane folds its own chunks (own root from registers, the other root
// with one L2 load per chunk, all loads issued before the first add). Z >= 4: the T consumer
// threads of the CTA (256; 128 in the one-warpgroup instance) share the 16 B chunks of the tile's
// valid rows (rows < M) and load all Z roots from L2 straight into registers, B chunks per thread
// at a time (16 loads in flight): at decode M only a few lanes own valid rows, and their Z - 1
// loads per chunk would otherwise run as a chain of L2 round trips. No shared-memory scratch.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct TicketFoldEpilogue {
  static constexpr bool kStaged = false;  // register epilogue, no staging tile
  static constexpr bool kTicket = true;
  static constexpr int kOutBytes = 0;
  float *part;       // [Z, M, N] FP32 subtree roots (per-call workspace)
  void *out;         // [M, N]: BF16, or FP32 (rank root of seg8_linear_partial)
  int64_t z_stride;  // M * N
  int slot;          // ticket array of the launching stream, in [0, kTicketSlots)

  __device__ __forceinline__ static int chunk_col(int g, int col_base, int lane) {
    return col_base + 8 * (2 * g + (lane & 1)) + 2 * (lane & 2);
  }
  __device__ __forceinline__ static void pack(const float (&v)[64], float4 (&own)[16], int lane) {
    constexpr unsigned kFull = 0xffffffffu;
    const bool q0 = (lane & 1) != 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float ax = v[8 * g + 2 * h], ay = v[8 * g + 2 * h + 1];          // columns of 2 g
        const float bx = v[8 * g + 4 + 2 * h], by = v[8 * g + 4 + 2 * h + 1];  // columns of 2 g + 1
        const float rx = __shfl_xor_sync(kFull, q0 ? ax : bx, 1);
        const float ry = __shfl_xor_sync(kFull, q0 ? ay : by, 1);
        own[2 * g + h] = q0 ? make_float4(rx, ry, bx, by) : make_float4(ax, ay, rx, ry);
      }
    }
  }
  // `row_base` = first output row of the lane's warp (m0 + 64 cw + 16 (warp % 4)).
  __device__ __forceinline__ void store_root(const float4 (&own)[16], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    float *const pz = part + static_cast<int64_t>(z) * z_stride;
    const int r0 = row_base + lane / 4;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + 8 * h, col = chunk_col(g, col_base, lane);
        if (row < M && col < N) {
          seg8::st_global_v4_f32(pz + static_cast<int64_t>(row) * N + col, own[2 * g + h]);
        }
      }
    }
  }
  // Write 4 folded elements at element offset `off` of out (one BF16 rounding each, as in the
  // combine kernel).
  __device__ __forceinline__ void put(int64_t off, float4 r) const {
    if constexpr (OUT_F32) {
      seg8::st_global_v4_f32(static_cast<float *>(out) + off, r);
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(r.x, r.y);
      __nv_bfloat162 hi = __floats2bfloat162_rn(r.z, r.w);
      seg8::st_global_v2_b32(static_cast<bf16 *>(out) + off, *reinterpret_cast<uint32_t *>(&lo),
                             *reinterpret_cast<uint32_t *>(&hi));
    }
  }
  // Z == 2: the lane's own 16 chunks; the other root comes from L2.
  __device__ __forceinline__ void fold_own2(const float4 (&own)[16], int z_own, int row_base,
                                            int col_base, int lane, int M, int N) const {
    const float *const other = part + static_cast<int64_t>(1 - z_own) * z_stride;
    const int r0 = row_base + lane / 4;
    float4 o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int row = r0 + 8 * (i % 2), col = chunk_col(i / 2, col_base, lane);
      o[i] = seg8::ld_global_cg_v4_f32_if(other + static_cast<int64_t>(row) * N + col,
                                         row < M && col < N);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int row = r0 + 8 * (i % 2), col = chunk_col(i / 2, col_base, lane);
      if (row < M && col < N) {
        float4 p[2];
        p[0] = z_own == 0 ? own[i] : o[i];
        p[1] = z_own == 0 ? o[i] : own[i];
        put(static_cast<int64_t>(row) * N + col, seg8::tree_top4<2>(p));
      }
    }
  }
  // Z >= 4: consumer thread `ct` (0..T-1, T = consumer threads of the CTA) folds chunks ct + T j
  // of the tile's valid rows.
  template <int Z, int B, int T>
  __device__ __forceinline__ void fold_shared(int ct, int m0, int n0, int M, int N) const {
    const int total = min(seg8::kBM, M - m0) * (seg8::kBN / 4);
    for (int c0 = ct; c0 < total; c0 += B * T) {
      float4 p[B][Z];
      int64_t off[B];
      bool ok[B];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const int c = c0 + b * T;
        const int col = n0 + 4 * (c % (seg8::kBN / 4));
        ok[b] = c < total && col < N;
        off[b] = static_cast<int64_t>(m0 + c / (seg8::kBN / 4)) * N + col;
#pragma unroll
        for (int zz = 0; zz < Z; ++zz) {
          p[b][zz] = seg8::ld_global_cg_v4_f32_if(part + zz * z_stride + off[b], ok[b]);
        }
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        if (ok[b]) put(off[b], seg8::tree_top4<Z>(p[b]));
      }
    }
  }
  // Last CTA of the tile: fold its Z = z_count roots (ZMAX = segments / CNT bound of the kernel;
  // T = consumer threads of the CTA, `ct` in [0, T)).
  template <int ZMAX, int T>
  __device__ __forceinline__ void fold(const float4 (&own)[16], int z_own, int z_count, int ct,
                                       int row_base, int m0, int n0, int lane, int M,
                                       int N) const {
    if (z_count == 2) {
      fold_own2(own, z_own, row_base, n0, lane, M, N);
      return;
    }
    if constexpr (ZMAX >= 4) {
      if (z_count == 4) {
        fold_shared<4, 4, T>(ct, m0, n0, M, N);
        return;
      }
    }
    if constexpr (ZMAX >= 8) fold_shared<8, 2, T>(ct, m0, n0, M, N);
  }
};

// Arrival tickets of the ticket fold: [stream slot][output tile]. Zero at module load; each launch
// adds exactly Z per tile and its last arrival resets the tile to 0, so every stream-ordered
// launch starts from zero. Per device (one module instance per context).
static __device__ uint32_t g_seg8_tickets[seg8::kTicketSlots][seg8::kTicketTiles];

// ---------------------------------------------------------------------------------------------
// Production kernel: grid.x = output tiles (grouped rasterization), grid.y = subtrees of CNT
// segments. Warpgroup 0 issues TMA; warpgroups 1 and 2 run the WGMMA k-loop on rows [0, 64)
// and [64, 128) of the tile. With CN = 2 the two CTAs of a cluster own N-adjacent tiles of the
// same M rows; each loads one 64-row half of the shared A tile and multicasts it to both, which
// cuts the L2 -> SM traffic per k-tile from 32 KB to 24 KB. Data placement only: every CTA still
// sees exactly the same operand tiles in shared memory.
// Shared memory: kStages x (A, B) stages | spill (CNT == 8, 64 KB; also the output staging tile)
// or staging tile (TMA-store epilogue, CNT <= 4) | mbarriers | ticket flag (ticket fold, 16 B).
// ONE_WG (M <= 64, CN = 1, register epilogue): rows 64..127 of the single M-tile are all padding,
// so warpgroup 2 exits before any WGMMA and the A stage holds rows [0, 64) only (64-row TMA box,
// 24 KB stages). Warpgroup 1 runs the identical m64n128k16 sequence, k order and tree on the same
// operand bytes.
// ---------------------------------------------------------------------------------------------
template <int CNT, int CN, bool ONE_WG, class Epi>
__global__ void __launch_bounds__(seg8::kThreads, 1)
    seg8_gemm_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                          const __grid_constant__ CUtensorMap tm_b, const __grid_constant__ Epi epi,
                          int M, int N, int seg_len, int m_tiles, int n_groups, int z_count) {
  using namespace seg8;
  static_assert(CN == 1 || CN == 2, "cluster size along N must be 1 or 2");
  static_assert(!ONE_WG || (CN == 1 && !Epi::kStaged),
                "the one-warpgroup instance runs unclustered with the register epilogue");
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
  // Staging tile of consumer warpgroup cw: stage_tile0 + cw * kStagingWG (1024-byte aligned).
  // CNT == 8 stages in the warpgroup's own 32 KB half of the spill buffer.
  const uint32_t stage_tile0 = base + kStages * kStage;
  constexpr uint32_t kStagingWG =
      CNT == 8 ? kSpillBytes / 2 : static_cast<uint32_t>(kStagingBytes / 2);
  const uint32_t bar0 = base + kStages * kStage + (CNT == 8 ? kSpillBytes : 0) + kStagingBytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };
  // Ticket fold: the elected thread's "this CTA folds the tile" flag (16 bytes after the mbarriers).
  const uint32_t ticket_flag = bar0 + 16u * kStages;

  // Work item = (subtree z, CTA group). A cluster walks work items w = c, c + C, c + 2C, ...
  // (C = clusters in the grid; one item per cluster when the grid is not capped). Inside one z,
  // groups follow the grouped order (Triton style): kGroupM M-tiles share each sweep of
  // N-groups; a group is the CN N-adjacent tiles of one cluster.
  const uint32_t rank = CN == 2 ? cluster_ctarank() : 0u;
  const int groups = m_tiles * n_groups;
  const int total_work = groups * z_count;
  const int first_work = blockIdx.x / CN;
  const int work_stride = gridDim.x / CN;
  const int per_group = kGroupM * n_groups;
  struct Work { int m0, n0, z; };
  auto decode = [&](int w) {
    const int z = w / groups, pair = w % groups;
    const int first_m = (pair / per_group) * kGroupM;
    const int group_m = min(m_tiles - first_m, kGroupM);
    const int tm = first_m + (pair % per_group) % group_m;
    const int tn = ((pair % per_group) / group_m) * CN + static_cast<int>(rank);
    return Work{tm * kBM, tn * kBN, z};  // n0 >= N only for the padding CTA of an odd count
  };
  const int tiles_per_seg = seg_len / kBK;  // host checks seg_len % kBK == 0
  const int per_work = CNT * tiles_per_seg;

  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  // k coordinate of k-tile j of a work item.
  auto k_of = [&](const Work &wk, int j) {
    return (wk.z * CNT + j / tiles_per_seg) * seg_len + (j % tiles_per_seg) * kBK;
  };
  auto load_a = [&](int s, const Work &wk, int k) {
    if constexpr (CN == 2) {
      tma_load_2d_multicast(sa0 + s * kTileA + rank * (kTileA / 2), &tm_a, k,
                            wk.m0 + static_cast<int>(rank) * (kBM / 2), full_bar(s), 0x3);
    } else {
      tma_load_2d(sa0 + s * kTileA, &tm_a, k, wk.m0, full_bar(s));
    }
  };
  auto load_b = [&](int s, const Work &wk, int k) {
    tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
  };

  // Prologue: the first `pro` stages of this CTA's first work item are armed and their CTA-local
  // loads issued by thread 0 before the start barrier, so the first TMA latency overlaps it
  // (a persistent CTA does this for its first item only; `pro` <= per_work). With CN = 2 the A
  // halves are multicast into the peer CTA, whose barriers are initialised only once the cluster
  // wait returns, so they are issued after it. Completion is counted in bytes (expect_tx), so the
  // order in which the B box and the two A halves land does not matter.
  const int pro = first_work < total_work ? min(kStages, per_work) : 0;
  if (threadIdx.x == 0) {
    prefetch_tmap(&tm_a);
    prefetch_tmap(&tm_b);
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar(s), 1);
      // one arrive per consumer warp of every cluster CTA
      mbar_init(empty_bar(s), kConsumerWarps * CN);
    }
    fence_barrier_init();
    fence_proxy_async_smem();  // the inits before this thread's own TMA complete_tx (async proxy)
  }
  if constexpr (CN == 2) cluster_arrive_relaxed();
  if (threadIdx.x == 0 && pro > 0) {
    const Work wk = decode(first_work);
    for (int j = 0; j < pro; ++j) {
      const int k = k_of(wk, j);
      mbar_arrive_expect_tx(full_bar(j), kStage);
      if constexpr (CN == 1) load_a(j, wk, k);
      load_b(j, wk, k);
    }
  }
  if constexpr (CN == 2) cluster_wait();
  else __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (threadIdx.x == 0) {
      int it = 0;
      for (int w = first_work; w < total_work; w += work_stride) {
        const Work wk = decode(w);
        for (int j = 0; j < per_work; ++j, ++it) {
          const int s = it % kStages;
          const int k = k_of(wk, j);
          if (it < pro) {  // armed (and, for CN = 1, fully issued) in the prologue
            if constexpr (CN == 2) load_a(s, wk, k);
            continue;
          }
          const uint32_t ph = (it / kStages) & 1;
          mbar_wait(empty_bar(s), ph ^ 1);
          mbar_arrive_expect_tx(full_bar(s), kStage);
          load_a(s, wk, k);
          load_b(s, wk, k);
        }
      }
      if constexpr (CN == 2) {
        const int total = it;
        // Producer tail: wait until every stage was released for the last time, so no remote
        // arrive from the peer CTA can target this CTA after it exits. With CN = 1 every
        // arrive is CTA-local and the consumers outlive it, so there is no tail.
        for (int it = total; it < total + kStages; ++it) {
          mbar_wait(empty_bar(it % kStages), ((it / kStages) & 1) ^ 1);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  // ONE_WG: warpgroup 2 would only compute padding rows; it leaves before any WGMMA or barrier
  // (the empty barriers count warpgroup 1's four warps only).
  if constexpr (ONE_WG) {
    if (wg == 2) return;
  }
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int wt = threadIdx.x % 128;    // thread of the consumer warpgroup
  const bool elected = wt == 0;        // issues and waits for the warpgroup's TMA stores
  // This thread's spill column (stride 128 floats) in its warpgroup's 32 KB half of the buffer.
  float *const my_spill = spill + cw * (kSpillBytes / 8) + wt;
  const uint32_t my_stage = stage_tile0 + static_cast<uint32_t>(cw) * kStagingWG;
  if constexpr (Epi::kStaged) {
    if (elected) prefetch_tmap(&epi.tm_out);
  }
  float acc[64], s0[64], s1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; s0[i] = 0.f; s1[i] = 0.f; }
  auto release = [&](int s) {
    if (lane == 0) {
      if constexpr (CN == 2) {
        mbar_arrive_cluster(empty_bar(s), 0);
        mbar_arrive_cluster(empty_bar(s), 1);
      } else {
        mbar_arrive(empty_bar(s));
      }
    }
  };

  // One WGMMA group stays in flight: after committing k-tile t, wait until tile t - 1 has
  // retired and release its stage. Each segment drains completely before it is folded. The
  // producer runs ahead into the next work item while this one folds and stores.
  int it = 0;
  for (int w = first_work; w < total_work; w += work_stride) {
    const Work wk = decode(w);
    if constexpr (Epi::kTicket) {
      // The first k-step of every segment has scale-d = 0 (D is not read), so the previous item's
      // accumulator is dead after its last fold; restarting it here keeps those 64 registers free
      // during the ticket fold instead of carrying them around the loop. No bit changes.
#pragma unroll
      for (int i = 0; i < 64; ++i) acc[i] = 0.f;
    }
#pragma unroll
    for (int seg = 0; seg < CNT; ++seg) {
      int prev = -1;
      for (int t = 0; t < tiles_per_seg; ++t, ++it) {
        const int s = it % kStages;
        const uint32_t ph = (it / kStages) & 1;
        mbar_wait(full_bar(s), ph);
        const uint64_t da = desc_sw128(sa0 + s * kTileA + cw * 64 * 128);
        const uint64_t db = desc_sw128(sb0 + s * kTileBytesB);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < kBK / kInstrK; ++kk) {
          wgmma_m64n128k16(acc, da + 2 * kk, db + 2 * kk, (t | kk) != 0);
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (prev >= 0) release(prev);
        prev = s;
      }
      wgmma_wait<0>();
      fence_regs(acc);
      release(prev);
      if constexpr (Epi::kStaged && CNT == 8) {
        // The seg-5 spill writes overwrite the staging tile: the previous item's TMA store must
        // have read it.
        if (seg == 5) {
          if (elected) bulk_wait_group_read<0>();
          named_bar_sync(1 + cw, 128);
        }
      }
      tree_fold<CNT, 128>(seg, acc, s0, s1, my_spill);
      fence_regs(acc);
    }
    if constexpr (Epi::kStaged) {
      // Staging tile free: the previous TMA store has read it (CNT <= 4), and every thread of the
      // warpgroup has done its seg-7 spill read (CNT == 8).
      if (elected) bulk_wait_group_read<0>();
      named_bar_sync(1 + cw, 128);
      epi.stage(s0, my_stage, (warp % 4) * 16 + lane / 4, lane);
      fence_proxy_async_smem();
      named_bar_sync(1 + cw, 128);
      if (elected) epi.issue(my_stage, wk.m0 + cw * 64, wk.n0, M, N);
    } else if constexpr (Epi::kTicket) {
      // Consumer threads of the CTA: 256 (both warpgroups), or 128 in the one-warpgroup instance,
      // where warpgroup 2 has exited. The two ticket barriers and the Z >= 4 fold span exactly them.
      constexpr int kFoldThreads = kConsumerWarps * 32;
      // The padding CTA of an odd N-tile count (n0 >= N, CN = 2 only) owns no tile and takes no
      // ticket (CTA-uniform, so both consumer warpgroups skip the barriers together). The vote only
      // makes that uniformity visible to ptxas: with a plain `if (wk.n0 < N)` (n0 comes from
      // %cluster_ctarank) it put WARPSYNC.ALL into the first k-loop of the CN = 2 instances.
      if (CN == 1 || __all_sync(0xffffffffu, wk.n0 < N)) {
        const int row_base = wk.m0 + cw * 64 + (warp % 4) * 16;
        float4 own[16];
        Epi::pack(s0, own, lane);
        epi.store_root(own, wk.z, row_base, wk.n0, lane, M, N);
        named_bar_sync(kTicketBar, kFoldThreads);  // every root store of the CTA precedes the ticket
        // Elected: thread wt == 0 of consumer warpgroup 1 (present in both instances).
        if (threadIdx.x == 128) {
          const int tile = (wk.m0 / kBM) * ((N + kBN - 1) / kBN) + wk.n0 / kBN;
          uint32_t *const ticket = &g_seg8_tickets[epi.slot][tile];
          const bool last = ticket_arrive(ticket) == static_cast<uint32_t>(z_count - 1);
          if (last) ticket_reset(ticket);  // all Z arrivals of this launch are in
          st_shared_b32(ticket_flag, last ? 1u : 0u);
        }
        named_bar_sync(kTicketBar, kFoldThreads);
        if (ld_shared_b32(ticket_flag) != 0u) {
          epi.template fold<kSegments / CNT, kFoldThreads>(
              own, wk.z, z_count, static_cast<int>(threadIdx.x) - 128, row_base, wk.m0, wk.n0,
              lane, M, N);
        }
      }
    } else {
      epi(s0, wk.z, wk.m0 + cw * 64 + (warp % 4) * 16, wk.n0, lane, M, N);
    }
  }
  if constexpr (Epi::kStaged) {
    if (elected) bulk_wait_group<0>();  // shared memory stays valid until the stores completed
  }
}

// ---------------------------------------------------------------------------------------------
// Tree combine of Z subtree roots (FP32 [Z, elems]) in the canonical order: launches with several
// subtrees outside the ticket-fold rule (M > 8 with four or eight subtrees, or more CTAs than SMs),
// and the fallback of the ticket fold (more streams than ticket slots, more output tiles than one
// ticket array holds, fused_fold = false).
// ---------------------------------------------------------------------------------------------
template <int Z, bool OUT_F32>
__global__ void seg8_tree_combine_kernel(const float *__restrict__ part, void *__restrict__ out,
                                         int64_t elems) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= elems) return;
  float4 p[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) p[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + i);
  const float4 r = seg8::tree_top4<Z>(p);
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
// Probe kernel (simulated reference): the same wgmma.m64n128k16 sequence per segment, one
// warpgroup per 64 x 128 tile, operands copied from global memory into an unswizzled
// core-matrix layout with ordinary stores (no TMA, no pipelining, one k-step at a time).
// Writes the FP32 segment partials [segments, M, N]; the tree is evaluated in PyTorch.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 1)
    seg8_probe_sm90_kernel(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                           float *__restrict__ out, int M, int N, int K, int seg_len) {
  using namespace seg8;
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
CUtensorMap make_tmap_sw128(const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * sizeof(bf16)};
  cuuint32_t box[2] = {static_cast<cuuint32_t>(seg8::kBK), box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled failed (", int(r), ")");
  return m;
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

// One-warpgroup instance (schedule only): M <= 64 (one M-tile whose rows 64..127 are all padding),
// no cluster, register-store epilogue. The A tensor map of such a launch must use a 64-row box.
bool use_one_wg(int M, int cn, bool staged_epilogue) {
  return !staged_epilogue && cn == 1 && M <= seg8::kBM / 2;
}

template <int CNT, int CN, bool ONE_WG, class Epi>
void launch_main(const CUtensorMap &ta, const CUtensorMap &tb, const Epi &epi, int M, int N,
                 int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  using namespace seg8;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT, Epi::kOutBytes, ONE_WG);
  constexpr int smem = kStages * stage_bytes(ONE_WG) + (CNT == 8 ? kSpillBytes : 0) +
                       staging_bytes(CNT, Epi::kOutBytes) + 16 * kStages +
                       (Epi::kTicket ? 16 : 0) + 1024;
  static_assert(smem <= 227 * 1024, "seg8_gemm_sm90: shared memory exceeds the SM90 limit");
  auto kernel = seg8_gemm_sm90_kernel<CNT, CN, ONE_WG, Epi>;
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
  int64_t clusters = static_cast<int64_t>(m_tiles) * n_groups * z_count;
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
  C10_CUDA_CHECK(
      cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, m_tiles, n_groups, z_count));
}

// kCN1 = false: the call site only launches 2-CTA clusters (no 1-CTA instances are built).
template <class Epi, bool kCN1 = true>
void launch_main_cnt(int cnt, int cn, const CUtensorMap &ta, const CUtensorMap &tb,
                     const Epi &epi, int M, int N, int seg_len, int z_count, int max_ctas,
                     cudaStream_t stream) {
  // M <= 64, unclustered, register epilogue: the one-warpgroup instance (the caller built `ta`
  // with a 64-row box). TMA-store epilogues never instantiate it (kOneWg is false for them).
  constexpr bool kOneWg = !Epi::kStaged;
  const bool one_wg = use_one_wg(M, cn, Epi::kStaged);
#define SEG8_LAUNCH(C)                                                                          \
  do {                                                                                          \
    if (cn == 2) {                                                                              \
      launch_main<C, 2, false, Epi>(ta, tb, epi, M, N, seg_len, z_count, max_ctas, stream);     \
    } else if constexpr (kCN1) {                                                                \
      if (one_wg)                                                                               \
        launch_main<C, 1, kOneWg, Epi>(ta, tb, epi, M, N, seg_len, z_count, max_ctas, stream);  \
      else                                                                                      \
        launch_main<C, 1, false, Epi>(ta, tb, epi, M, N, seg_len, z_count, max_ctas, stream);   \
    } else {                                                                                    \
      TORCH_CHECK(false, "seg8_gemm_sm90: this epilogue runs 2-CTA clusters only");             \
    }                                                                                           \
  } while (0)
  switch (cnt) {
    case 1: SEG8_LAUNCH(1); break;
    case 2: SEG8_LAUNCH(2); break;
    case 4: SEG8_LAUNCH(4); break;
    case 8:
      if constexpr (!Epi::kTicket) {
        SEG8_LAUNCH(8);
      } else {
        TORCH_CHECK(false, "seg8_gemm_sm90: the ticket fold needs several subtrees");
      }
      break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
#undef SEG8_LAUNCH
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

// Ticket slot of `stream` on device `dev` (host-only, no device call): the first kTicketSlots
// streams that launch a ticket fold on a device get their own ticket array; -1 = no slot left
// (the call uses GEMM + seg8_tree_combine_kernel; same bytes). Launches that share a slot are
// stream-ordered, so a tile's ticket counts the arrivals of one launch at a time.
int ticket_slot(int dev, cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  static std::mutex mu;
  static cudaStream_t streams[kMaxDevices][seg8::kTicketSlots];
  static int used[kMaxDevices] = {};
  if (dev < 0 || dev >= kMaxDevices) return -1;
  const std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < used[dev]; ++i) {
    if (streams[dev][i] == stream) return i;
  }
  if (used[dev] == seg8::kTicketSlots) return -1;
  streams[dev][used[dev]] = stream;
  return used[dev]++;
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
  TORCH_CHECK(K > 0 && K % segments == 0 && (K / segments) % seg8::kBK == 0,
              "seg8_gemm_sm90: K = ", K, " must split into ", segments,
              " segments that are multiples of 64 (contract v1)");
  TORCH_CHECK(N > 0 && N % 8 == 0, "seg8_gemm_sm90: N must be a positive multiple of 8");
  TORCH_CHECK(a.size(0) < (int64_t(1) << 31) && N < (int64_t(1) << 31), "seg8_gemm_sm90: size");
  int dev = a.get_device();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  TORCH_CHECK(major == 9, "seg8_fp32_sm90.v1 is scoped to SM90 (H100); device is sm_", major, "x");
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

bool seg8_gemm_sm90_compiled() {
#if defined(RL_KERNEL_ENABLE_SM90)
  return true;
#else
  return false;
#endif
}

// out = tree(segment partials) of a @ w^T. `segments` = number of K segments this call holds
// (8 at TP1, 8 / tp on a TP rank); `per_cta` = segments folded inside one CTA (schedule only).
// `cluster_n` (0 = auto, 1, 2): CTAs per cluster along N sharing the A tile by multicast.
// `max_ctas` (-1 = auto, 0 = one CTA per work item, > 0 = cap of a persistent grid). Auto: a
// persistent grid of one CTA per SM for 2-CTA-cluster launches of at most kPersistMaxKTiles
// k-tiles per work item with more CTAs than SMs and at most kPersistMaxRounds items per CTA
// (ceil(CTAs / SMs); the next item's loads and mainloop overlap the TMA store of the current
// one); one CTA per work item otherwise (1-CTA launches and long-K items measured slower
// persistent, and so did longer launches: their per-item cost grew with the number of rounds).
// Single-subtree launches store the root with TMA, except those left non-persistent by the
// rounds cap, which use the register epilogue (16 B stores, 7 / 5 stages: measured faster
// there). `fused_fold` (default true): launches with several subtrees fold the roots inside the
// GEMM (ticket fold) for M <= kTicketFoldMaxM, or for two subtrees on at most one wave of CTAs
// (ceil(CTAs / SMs) == 1); the other launches, a stream without a ticket slot and launches with
// more than kTicketTiles output tiles use GEMM + seg8_tree_combine_kernel; false forces the combine
// kernel. All of them are schedule only.
constexpr int kPersistMaxKTiles = 104;
constexpr int kPersistMaxRounds = 40;
constexpr int kTicketFoldMaxM = 8;

torch::Tensor seg8_gemm_sm90(torch::Tensor a, torch::Tensor w, int64_t segments, int64_t per_cta,
                             bool out_fp32, int64_t cluster_n, int64_t max_ctas, bool fused_fold) {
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
  // With a 2-CTA cluster each CTA loads one 64-row half of the A tile (multicast to both).
  TORCH_CHECK(cluster_n >= 0 && cluster_n <= 2, "seg8_gemm_sm90: cluster_n must be 0, 1 or 2");
  // Auto: share A across a CTA pair when there are several M-tiles (A traffic matters) and at
  // least two N-tiles; one M-tile (decode) streams W only and runs unclustered.
  const int n_tiles = (N + seg8::kBN - 1) / seg8::kBN;
  const int cn = cluster_n != 0 ? static_cast<int>(cluster_n)
                                : (M > seg8::kBM && n_tiles >= 2 ? seg8::kClusterN : 1);
  // Single-subtree launches (z == 1) use the TMA-store epilogue, the others the register one.
  const bool staged_epilogue = z == 1;
  // 64-row A box with a 2-CTA cluster (one half each) and for the one-warpgroup instance
  // (the same rule launch_main_cnt applies).
  const bool half_a_box = cn == 2 || use_one_wg(M, cn, staged_epilogue);
  const CUtensorMap ta =
      make_tmap_sw128(a.data_ptr(), M, K, half_a_box ? seg8::kBM / 2 : seg8::kBM);
  const CUtensorMap tb = make_tmap_sw128(w.data_ptr(), N, K, seg8::kBN);
  const int64_t elems = static_cast<int64_t>(M) * N;
  TORCH_CHECK(max_ctas >= -1 && max_ctas < (int64_t(1) << 31), "seg8_gemm_sm90: max_ctas");
  int mc = static_cast<int>(max_ctas);
  // CTAs of the one-CTA-per-work-item grid, and the SM count (queried only when a rule needs it).
  const int64_t ctas = static_cast<int64_t>((M + seg8::kBM - 1) / seg8::kBM) *
                       ((n_tiles + cn - 1) / cn) * cn * z;
  int sms = 0;
  auto sm_count = [&]() {
    if (sms == 0) {
      C10_CUDA_CHECK(
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, a.get_device()));
    }
    return static_cast<int64_t>(sms);
  };
  bool too_long = false;  // auto grid: a persistent-eligible launch over kPersistMaxRounds
  if (mc < 0) {
    mc = 0;
    if (cn == 2 && static_cast<int64_t>(per_cta) * seg_len / seg8::kBK <= kPersistMaxKTiles) {
      const int64_t n_sm = sm_count();
      if (ctas > n_sm) {
        if ((ctas + n_sm - 1) / n_sm <= kPersistMaxRounds) mc = static_cast<int>(n_sm);
        else too_long = true;
      }
    }
  }
  if (z == 1 && too_long) {
    // One CTA per work item, register epilogue (2-CTA clusters only: too_long implies cn == 2).
    if (out_fp32) {
      const StoreEpilogue<true> epi{out.data_ptr(), 0};
      launch_main_cnt<StoreEpilogue<true>, false>(per_cta, cn, ta, tb, epi, M, N, seg_len, 1, mc,
                                                  stream);
    } else {
      const StoreEpilogue<false> epi{out.data_ptr(), 0};
      launch_main_cnt<StoreEpilogue<false>, false>(per_cta, cn, ta, tb, epi, M, N, seg_len, 1,
                                                   mc, stream);
    }
    return out;
  }
  if (staged_epilogue) {
    if (out_fp32) {
      const TmaStoreEpilogue<true> epi{make_tmap_out(out.data_ptr(), M, N, true)};
      launch_main_cnt(per_cta, cn, ta, tb, epi, M, N, seg_len, 1, mc, stream);
    } else {
      const TmaStoreEpilogue<false> epi{make_tmap_out(out.data_ptr(), M, N, false)};
      launch_main_cnt(per_cta, cn, ta, tb, epi, M, N, seg_len, 1, mc, stream);
    }
    return out;
  }
  auto part = torch::empty({z, M, N}, a.options().dtype(at::kFloat));
  // Several subtrees: fold their roots inside the GEMM (ticket fold) for decode M <= kTicketFoldMaxM
  // and for two subtrees on at most one wave of CTAs; the other launches (M = 64 with four or eight
  // subtrees, more CTAs than SMs: the ticket fold measured 1-2% slower there), a stream without a
  // ticket slot and launches with more output tiles than a ticket array holds use the combine
  // kernel (same bytes).
  const bool ticket_rule = M <= kTicketFoldMaxM || (z == 2 && ctas <= sm_count());
  const int64_t tiles = static_cast<int64_t>((M + seg8::kBM - 1) / seg8::kBM) * n_tiles;
  const int slot = fused_fold && ticket_rule && tiles <= seg8::kTicketTiles
                       ? ticket_slot(a.get_device(), stream)
                       : -1;
  if (slot >= 0) {
    if (out_fp32) {
      const TicketFoldEpilogue<true> epi{part.data_ptr<float>(), out.data_ptr(), elems, slot};
      launch_main_cnt(per_cta, cn, ta, tb, epi, M, N, seg_len, z, mc, stream);
    } else {
      const TicketFoldEpilogue<false> epi{part.data_ptr<float>(), out.data_ptr(), elems, slot};
      launch_main_cnt(per_cta, cn, ta, tb, epi, M, N, seg_len, z, mc, stream);
    }
    return out;
  }
  const StoreEpilogue<true> epi{part.data_ptr(), elems};
  launch_main_cnt(per_cta, cn, ta, tb, epi, M, N, seg_len, z, mc, stream);
  if (out_fp32)
    launch_combine<true>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
  else
    launch_combine<false>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// FP32 segment partials [segments, M, N] from the probe kernel (simulated reference).
torch::Tensor seg8_gemm_probe_sm90(torch::Tensor a, torch::Tensor w, int64_t segments) {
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
