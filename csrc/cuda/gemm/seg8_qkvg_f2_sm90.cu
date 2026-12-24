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

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_qkvg_base_sm90.cuh"
#include "seg8_qkvg_f2_epilogue.cuh"

namespace {

using seg8qk::bf16;

// ---------------------------------------------------------------------------------------------
// Epilogue hook. A consumer warpgroup hands its FP32 64 x 128 subtree root (64 registers per
// thread, wgmma D-fragment layout) to the epilogue. Register r of thread (warp w, lane l)
// holds row 16 w + l / 4 + 8 ((r / 2) % 2) and column 8 (r / 4) + 2 (l % 4) + (r % 2) of the
// sub-tile. Fused epilogues (activation, norm, RoPE) replace StoreEpilogue.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct StoreEpilogue {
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
// Tail split (TAIL, z_count == 1; schedule only): the last `tail_groups` cluster groups of the
// grouped order do not run as full CNT-segment items. They follow the main items as `tail_z`
// subtree items each (subtree zt = segments [zt * CNT / tail_z, (zt + 1) * CNT / tail_z)), so the
// short last wave of full tiles becomes tail_groups * tail_z short items. The same tree_fold
// cases leave the exact subtree root in s0, which goes to `epi.tail(...)` (FP32, for a combine
// kernel that folds the tail_z roots with the top of the canonical tree). Bytes are unchanged.
// ---------------------------------------------------------------------------------------------
template <int CNT, int CM, int CN, class Epi, bool TAIL = false>
__global__ void __launch_bounds__(seg8qk::kThreads, 1)
    seg8_gemm_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                          const __grid_constant__ CUtensorMap tm_b, Epi epi, int M, int N,
                          int seg_len, int m_groups, int n_groups, int z_count,
                          int tail_groups, int tail_z) {
  using namespace seg8qk;
  static_assert((CM == 1 || CM == 2) && (CN == 1 || CN == 2), "cluster dims must be 1 or 2");
  constexpr int CS = CM * CN;          // CTAs per cluster
  constexpr int kStages = stages_for(CNT);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sa0 = base;
  const uint32_t sb0 = base + kStages * kTileBytesA;
  float *spill = reinterpret_cast<float *>(smem + kStages * kStageBytes);
  const uint32_t bar0 = base + kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0);
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };

  // Work item = (subtree z, cluster group). A cluster walks work items w = c, c + C, c + 2C, ...
  // (C = clusters in the grid; one item per cluster when the grid is not capped). Inside one z,
  // groups follow the grouped order (Triton style): kGroupM M-tiles (kGroupM / CM groups) share
  // each sweep of N-groups.
  const uint32_t rank = CS > 1 ? cluster_ctarank() : 0u;
  const int rm = static_cast<int>(rank) % CM, rn = static_cast<int>(rank) / CM;
  const int groups = m_groups * n_groups;
  const int main_groups = TAIL ? groups - tail_groups : groups;
  const int main_work = main_groups * z_count;
  const int total_work = TAIL ? main_work + tail_groups * tail_z : main_work;
  const int first_work = blockIdx.x / CS;
  const int work_stride = gridDim.x / CS;
  constexpr int kGroupG = kGroupM / CM;
  // seg0 / cnt: first segment and segment count of the item; slot >= 0 marks a tail item (its
  // CTA index among the tail CTAs, cluster-rank minor).
  struct Work { int m0, n0, z, seg0, cnt, slot; };
  auto decode = [&](int w) {
    int z, g, cnt = CNT, slot = -1;
    if (TAIL && w >= main_work) {
      const int t = w - main_work;
      z = t / tail_groups;
      g = main_groups + t % tail_groups;
      cnt = CNT / tail_z;
      slot = (t % tail_groups) * CS + static_cast<int>(rank);
    } else {
      z = w / main_groups;
      g = w % main_groups;
    }
    const int2 gc = grouped_coords(g, m_groups, n_groups, kGroupG);
    // m0 >= M / n0 >= N only for the padding CTAs of an odd tile count: they load zero-filled
    // (out-of-bounds) halves for their peers, run the k-loop and store nothing.
    return Work{(gc.x * CM + rm) * kBM, (gc.y * CN + rn) * kBN, z, z * cnt, cnt, slot};
  };
  const int tiles_per_seg = seg_len / kBK;  // host checks seg_len % kBK == 0

  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  // A stage of this CTA is written by this CTA and by its A peer (CN = 2) and W peer (CM = 2),
  // so it is free once the consumer warps of all of them released it.
  constexpr int kWriters = 1 + (CN == 2) + (CM == 2);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 8 * kWriters);  // one arrive per consumer warp of every writer
    }
    fence_barrier_init();
  }
  if constexpr (CS > 1) cluster_sync();
  else __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (threadIdx.x == 0) {
      prefetch_tmap(&tm_a);
      prefetch_tmap(&tm_b);
      int it = 0;
      for (int w = first_work; w < total_work; w += work_stride) {
        const Work wk = decode(w);
        const int per_work = wk.cnt * tiles_per_seg;
        for (int j = 0; j < per_work; ++j, ++it) {
          const int s = it % kStages;
          const uint32_t ph = (it / kStages) & 1;
          mbar_wait(empty_bar(s), ph ^ 1);
          const int seg = wk.seg0 + j / tiles_per_seg;
          const int k = seg * seg_len + (j % tiles_per_seg) * kBK;
          mbar_arrive_expect_tx(full_bar(s), kStageBytes);
          if constexpr (CN == 2) {  // A peers: ranks rm and rm + CM
            tma_load_2d_multicast(sa0 + s * kTileBytesA + rn * (kTileBytesA / 2), &tm_a, k,
                                  wk.m0 + rn * (kBM / 2), full_bar(s),
                                  static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
          } else {
            tma_load_2d(sa0 + s * kTileBytesA, &tm_a, k, wk.m0, full_bar(s));
          }
          if constexpr (CM == 2) {  // W peers: ranks CM rn and CM rn + 1
            tma_load_2d_multicast(sb0 + s * kTileBytesB + rm * (kTileBytesB / 2), &tm_b, k,
                                  wk.n0 + rm * (kBN / 2), full_bar(s),
                                  static_cast<uint16_t>(0x3u << (CM * rn)));
          } else {
            tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
          }
        }
      }
      const int total = it;
      // Producer tail: wait until every stage was released for the last time, so no remote
      // arrive from a peer CTA can target this CTA after it exits.
      for (int it = total; it < total + kStages; ++it) {
        mbar_wait(empty_bar(it % kStages), ((it / kStages) & 1) ^ 1);
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int ct = threadIdx.x - 128;    // consumer thread 0..255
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
      // Tail items fold only their first cnt cases (CTA-uniform exit: wgmma stays unpredicated).
      if constexpr (TAIL) {
        if (seg >= wk.cnt) break;
      }
      int prev = -1;
      for (int t = 0; t < tiles_per_seg; ++t, ++it) {
        const int s = it % kStages;
        const uint32_t ph = (it / kStages) & 1;
        mbar_wait(full_bar(s), ph);
        const uint64_t da = desc_sw128(sa0 + s * kTileBytesA + cw * 64 * 128);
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
      tree_fold<CNT>(seg, acc, s0, s1, spill + ct);
      fence_regs(acc);
    }
    if constexpr (TAIL) {
      if (wk.slot >= 0) {  // FP32 subtree root zt of tail CTA `slot`, rows of this warp
        epi.tail(s0, wk.z, wk.slot, cw * 64 + (warp % 4) * 16, lane);
        continue;
      }
    }
    epi(s0, wk.z, wk.m0 + cw * 64 + (warp % 4) * 16, wk.n0, lane, M, N);
  }
}

// ---------------------------------------------------------------------------------------------
// Consumer k-loop of one K segment into `d`: `tiles` k-tiles, 4 k-steps each, ascending k; the
// first k-step starts the accumulator (scale-d = 0). One WGMMA group stays in flight: after
// committing k-tile t, wait until the group before it has retired and release that group's stage
// (`prev`, -1 if none; it may be the last k-tile of the previous segment, whose group is retired
// by this segment's first wait). On return the segment's last group is still in flight and `prev`
// is its stage. `tiles` >= 1 (the host checks seg_len is a positive multiple of kBK): a do-while
// has no zero-trip path, whose accumulator phi copies would land inside the WGMMA pipeline of
// the previous segment (ptxas C7515); no peeling, so scale-d stays the runtime (t | kk) != 0.
// ---------------------------------------------------------------------------------------------
template <int kStages, class FullBar, class Release>
__device__ __forceinline__ void run_segment(float (&d)[64], int &it, int &prev, int tiles,
                                            uint32_t sa, uint32_t sb, const FullBar &full_bar,
                                            const Release &release) {
  using namespace seg8qk;
  int t = 0;
#pragma unroll 1
  do {
    const int s = it % kStages;
    const uint32_t ph = (it / kStages) & 1;
    mbar_wait(full_bar(s), ph);
    const uint64_t da = desc_sw128(sa + s * kTileBytesA);
    const uint64_t db = desc_sw128(sb + s * kTileBytesB);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < kBK / kInstrK; ++kk) {
      wgmma_m64n128k16(d, da + 2 * kk, db + 2 * kk, (t | kk) != 0);
    }
    wgmma_commit();
    wgmma_wait<1>();
    if (prev >= 0) release(prev);
    prev = s;
    ++it;
  } while (++t < tiles);
}

// Calls f(std::integral_constant<int, I>{}) for I = 0 .. N-1 (compile-time segment index).
template <int N, int I = 0, class F> __device__ __forceinline__ void static_for(const F &f) {
  if constexpr (I < N) {
    f(std::integral_constant<int, I>{});
    static_for<N, I + 1>(f);
  }
}

// ---------------------------------------------------------------------------------------------
// Staged persistent kernel: single-subtree launches (z_count == 1, 8-segment subtrees, CM == 1)
// with the epilogue on separate epilogue warps. Same operand tiles, same per-segment WGMMA k-loops
// and the same canonical tree as seg8_gemm_sm90_kernel (bytes identical); it changes the schedule
// only (port of the seg8 persistence + direct segment accumulation mainloop):
// * Persistent grid (optional): a cluster walks work items w = c, c + C, ... (C clusters in the
//   grid), so the next item's loads and k-loop run while the epilogue warps finish the current one.
// * Direct segment accumulation (seg8qk::tree_slot / tree_fold_direct): no partial is copied; even
//   segments leave their last WGMMA group in flight and only odd segments drain (4 per item).
// * Epilogue warps: warps 1..3 of the producer warpgroup (idle in the base mainloop) run the
//   epilogue, so the consumer warpgroups go back to the next item's k-loop after a 32 KB shared-
//   memory hand-off instead of running it. Each consumer warpgroup owns one 32 KB half of the 64 KB
//   fold buffer: its spill columns (stride 128 floats) during the fold, then the item's FP32 root
//   (row-major 64 x 128, 512-byte rows, 16-byte chunk c of row r at chunk c ^ root_swizzle(r):
//   conflict-free 8-byte fragment stores per half-warp and 16-byte row reads per quarter-warp).
//   Two mbarriers per half order it: root_full[cw] (count 4, lane 0 of each consumer warp after
//   __syncwarp) publishes the root, root_empty[cw] (count kEpiWarps, lane 0 of each epilogue warp
//   after its reads) returns the half. Consumers: named barrier 1 + cw (every seg-7 spill read of
//   the warpgroup is done), root stores, arrive root_full; the next item's seg-5 spill waits for
//   root_empty of the previous hand-off (one thread, parity trick: the first wait passes on the
//   fresh barrier), then named barrier 1 + cw releases the warpgroup.
//   Epilogue warps: walk the same main items, wait root_full[0], read + F2 + store half 0, arrive
//   root_empty[0], then half 1. Bytes are those of the register epilogue (same F2 ops per element).
// * Tail split (TAIL): the main items run in a first loop; the `tail_groups * tail_z` tail items
//   (subtree zt = segments [zt * 8 / tail_z, (zt + 1) * 8 / tail_z)) follow in a second loop with a
//   compile-time subtree size (CTA-uniform switch on tail_z, outside the main loop, so the main
//   k-loops keep their codegen); their FP32 roots go to epi.tail(...) for the combine kernel. A
//   cluster walks w upwards, so every main item of a cluster precedes its tail items. Tail items
//   neither spill nor touch the fold buffer.
// Epilogue hook (Epi): kEpiWarps, rows_prefetch(row0, n0, ew, lane, M) and rows(read_row, pre,
// row0, n0, ew, lane, M) (epilogue warp ew, one 64-row half), tail(...) (consumer threads).
// ---------------------------------------------------------------------------------------------
// FP32 root hand-off layout (one 32 KB half): rotate the low 3 row bits left by one, so the eight
// fragment rows of one 8-byte store instruction (r % 8 = lane / 4) give each half-warp eight
// distinct chunks mod 8 (4 rows x 2 chunks), and a row read (lane l: logical chunk l) stays a
// permutation.
__device__ __forceinline__ uint32_t root_swizzle(uint32_t r) {
  r &= 7u;
  return ((r << 1) | (r >> 2)) & 7u;
}
__device__ __forceinline__ float4 root_lds(uint32_t half, int r, int lane) {
  const uint32_t addr = half + static_cast<uint32_t>(r) * 512u +
                        ((static_cast<uint32_t>(lane) ^ root_swizzle(r)) << 4);
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr));
  return v;
}
// Consumer thread (warp w of the warpgroup, lane l): its 64 root values (fragment register r = row
// 16 w + l / 4 + 8 ((r / 2) % 2), column 8 (r / 4) + 2 (l % 4) + (r % 2)) as 32 8-byte stores.
// Logical chunk 2 j + (l % 4) / 2 of row wg_row + 8 h sits at physical chunk (2 j) ^ k with
// k = (l % 4) / 2 ^ root_swizzle(l / 4) (2 j is even; + 8 h keeps r % 8), i.e. at 8 (j / 4) +
// ((2 (j % 4)) ^ k) since k < 8: four base addresses (one per j % 4) plus immediate offsets
// 128 (j / 4) + 4096 h, so the stores carry no per-store address arithmetic.
__device__ __forceinline__ void root_sts(uint32_t half, const float (&x)[64], int wg_row,
                                         int lane) {
  const uint32_t k =
      (static_cast<uint32_t>(lane % 4) / 2) ^ root_swizzle(static_cast<uint32_t>(lane / 4));
  const uint32_t row = half + static_cast<uint32_t>(wg_row) * 512u + 8u * (lane % 2);
  uint32_t b[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) b[q] = row + (((2u * q) ^ k) << 4);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      seg8qk::st_shared_v2_f32(b[j % 4] + 128u * (j / 4) + 4096u * h, x[4 * j + 2 * h],
                             x[4 * j + 2 * h + 1]);
    }
  }
}

template <int CN, class Epi, bool TAIL>
__global__ void __launch_bounds__(seg8qk::kThreads, 1)
    seg8_gemm_sm90_staged_kernel(const __grid_constant__ CUtensorMap tm_a,
                                 const __grid_constant__ CUtensorMap tm_b,
                                 const __grid_constant__ Epi epi, int M, int N, int seg_len,
                                 int tiles_per_seg, int m_groups, int n_groups, int main_work,
                                 int total_work, int tail_groups, int tail_z) {
  using namespace seg8qk;
  static_assert(CN == 1 || CN == 2, "cluster size along N must be 1 or 2");
  constexpr int CNT = 8, CS = CN;      // 1 x CN clusters
  constexpr int kStages = stages_for(CNT);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sa0 = base;
  const uint32_t sb0 = base + kStages * kTileBytesA;
  // kStages x (A, B) stages | 64 KB fold buffer (two 32 KB warpgroup halves: spill columns, then
  // the FP32 root hand-off) | mbarriers (full, empty, root_full[2], root_empty[2]).
  float *spill = reinterpret_cast<float *>(smem + kStages * kStageBytes);
  const uint32_t half0 = base + kStages * kStageBytes;
  constexpr uint32_t kHalfBytes = kSpillBytes / 2;
  constexpr int kEpiWarps = Epi::kEpiWarps;
  static_assert(kEpiWarps >= 1 && kEpiWarps <= 3, "epilogue warps are warps 1..3 of warpgroup 0");
  const uint32_t bar0 = base + kStages * kStageBytes + kSpillBytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };
  auto root_full = [&](int cw) { return bar0 + 8u * (2 * kStages + cw); };
  auto root_empty = [&](int cw) { return bar0 + 8u * (2 * kStages + 2 + cw); };

  // Work items (host): main_work = m_groups * n_groups - tail_groups, total_work = main_work +
  // tail_groups * tail_z (== main_work without TAIL); tiles_per_seg = seg_len / kBK. Kernel
  // parameters, not derived values: the loop bounds stay in the constant bank instead of
  // occupying (or spilling, in the local F2 epilogue) a register for the whole kernel.
  const uint32_t rank = CS > 1 ? cluster_ctarank() : 0u;
  const int first_work = blockIdx.x / CS;
  const int work_stride = gridDim.x / CS;
  // Main item w: cluster group w (grouped order). Tail item t = w - main_work: subtree t /
  // tail_groups of group main_work + t % tail_groups; slot = its CTA index among the tail CTAs.
  struct Work { int m0, n0, z, seg0, cnt, slot; };
  auto decode = [&](int w) {
    int z = 0, g = w, cnt = CNT, slot = -1;
    if (TAIL && w >= main_work) {
      const int t = w - main_work;
      z = t / tail_groups;
      g = main_work + t % tail_groups;
      cnt = CNT / tail_z;
      slot = (t % tail_groups) * CS + static_cast<int>(rank);
    }
    const int2 gc = grouped_coords(g, m_groups, n_groups, kGroupM);
    // n0 >= N only for the padding CTA of an odd tile count: it loads a zero-filled A half for its
    // peer, runs the k-loop and stores nothing.
    return Work{gc.x * kBM, (gc.y * CN + static_cast<int>(rank)) * kBN, z, z * cnt, cnt, slot};
  };
  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  // A stage of this CTA is written by this CTA and by its A peer (CN = 2), so it is free once the
  // consumer warps of both released it.
  constexpr int kWriters = 1 + (CN == 2);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 8 * kWriters);  // one arrive per consumer warp of every writer
    }
#pragma unroll
    for (int cw = 0; cw < 2; ++cw) {
      mbar_init(root_full(cw), 4);             // lane 0 of each consumer warp of warpgroup 1 + cw
      mbar_init(root_empty(cw), kEpiWarps);    // lane 0 of each epilogue warp
    }
    fence_barrier_init();
  }
  if constexpr (CS > 1) cluster_sync();
  else __syncthreads();

  // n0 < N is CTA-uniform (false only for the padding CTA of an odd tile count, CN = 2); voted so
  // ptxas sees it warp-uniform (LESSONS seg8 i3-v1 / i3-v6), always true for CN = 1.
  auto tile_stored = [&](int n0) { return CN == 1 || __all_sync(0xffffffffu, n0 < N); };

  if (wg == 0) {
    // 56 registers: warp 0 issues TMA, warps 1..3 run the F2 epilogue (40 spills in the local
    // instances; the consumers need 224: at 216 they spill KBs and ptxas serializes the wgmma).
    // The register pool balances: (56 + 224 + 224) x 128 = 168 x 384.
    setmaxnreg_dec<56>();
    if (threadIdx.x == 0) {
      prefetch_tmap(&tm_a);
      prefetch_tmap(&tm_b);
      int it = 0;
      for (int w = first_work; w < total_work; w += work_stride) {
        const Work wk = decode(w);
        const int per_work = wk.cnt * tiles_per_seg;
        for (int j = 0; j < per_work; ++j, ++it) {
          const int s = it % kStages;
          const uint32_t ph = (it / kStages) & 1;
          mbar_wait(empty_bar(s), ph ^ 1);
          const int seg = wk.seg0 + j / tiles_per_seg;
          const int k = seg * seg_len + (j % tiles_per_seg) * kBK;
          mbar_arrive_expect_tx(full_bar(s), kStageBytes);
          if constexpr (CN == 2) {  // A peers: ranks 0 and 1
            tma_load_2d_multicast(sa0 + s * kTileBytesA + rank * (kTileBytesA / 2), &tm_a, k,
                                  wk.m0 + static_cast<int>(rank) * (kBM / 2), full_bar(s), 0x3);
          } else {
            tma_load_2d(sa0 + s * kTileBytesA, &tm_a, k, wk.m0, full_bar(s));
          }
          tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
        }
      }
      const int total = it;
      // Producer tail: wait until every stage was released for the last time, so no remote
      // arrive from the peer CTA can target this CTA after it exits.
      for (int it = total; it < total + kStages; ++it) {
        mbar_wait(empty_bar(it % kStages), ((it / kStages) & 1) ^ 1);
      }
    } else if (warp >= 1 && warp <= kEpiWarps) {
      // Epilogue warp ew: the main items of this CTA in the consumers' order; per item half 0, then
      // half 1 (hand-off n of a half completes phase n of its barriers).
      const int ew = warp - 1;
      // Own read of the CTA index, so the entry-time first_work is not live into this branch:
      // shared with this 56-register region it was spilled, and ptxas then coalesced the consumers'
      // loop-carried work index into its stack slot (one LDL + STL per item in the consumer loop).
      uint32_t cta;
      asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta));
      uint32_t n = 0;  // hand-offs so far
      for (int w = static_cast<int>(cta) / CS; w < main_work; w += work_stride) {
        const int2 gc = grouped_coords(w, m_groups, n_groups, kGroupM);
        const int m0 = gc.x * kBM, n0 = (gc.y * CN + static_cast<int>(rank)) * kBN;
        if (!tile_stored(n0)) continue;  // padding CTA: no hand-off
        const int pre0 = epi.rows_prefetch(m0, n0, ew, lane, M);
        const int pre1 = epi.rows_prefetch(m0 + 64, n0, ew, lane, M);
#pragma unroll
        for (int cw = 0; cw < 2; ++cw) {
          const uint32_t half = half0 + static_cast<uint32_t>(cw) * kHalfBytes;
          mbar_wait(root_full(cw), n & 1);
          epi.rows([&](int r) { return root_lds(half, r, lane); }, cw ? pre1 : pre0,
                   m0 + 64 * cw, n0, ew, lane, M);
          __syncwarp();
          if (lane == 0) mbar_arrive(root_empty(cw));
        }
        ++n;
      }
    }
    return;
  }

  setmaxnreg_inc<224>();
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int wt = threadIdx.x % 128;    // thread of the consumer warpgroup
  const int wg_row = (warp % 4) * 16 + lane / 4;  // this thread's first row of the 64
  // This thread's spill column (stride 128 floats) in its warpgroup's 32 KB half of the buffer,
  // and the warpgroup's root hand-off tile (the same half).
  float *const my_spill = spill + cw * (kHalfBytes / 4) + wt;
  const uint32_t my_half = half0 + static_cast<uint32_t>(cw) * kHalfBytes;
  float acc[64], s0[64], s1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; s0[i] = 0.f; s1[i] = 0.f; }
  // The mainloop's shared-memory addresses are link-time constants; pinned in registers here,
  // LLVM does not rematerialize them inside every k-loop (S2UR + 4 uniform ops per k-tile).
  uint32_t sa_wg = sa0 + static_cast<uint32_t>(cw) * (64 * 128);  // this warpgroup's A rows
  uint32_t sb_c = sb0, bar_c = bar0;
  asm volatile("" : "+r"(sa_wg), "+r"(sb_c), "+r"(bar_c));
  auto c_full_bar = [&](int s) { return bar_c + 8u * s; };
  const uint32_t peer = 1u - rank;
  // Release a stage to every CTA that writes into it: this CTA and the A peer.
  auto release = [&](int s) {
    const uint32_t bar = bar_c + 8u * (kStages + s);  // empty_bar(s)
    if (lane == 0) {
      mbar_arrive(bar);
      if constexpr (CN == 2) mbar_arrive_cluster(bar, peer);
    }
  };

  uint32_t handoffs = 0;  // FP32 roots this warpgroup handed to the epilogue warps

  // One subtree of SUB segments (8: a main item; 8 / tail_z: a tail item) accumulated straight
  // into its tree register sets; s0 holds the subtree root on return. Each segment accumulates
  // into seg8qk::tree_slot<SUB>(seg); one WGMMA group stays in flight across the whole subtree
  // (run_segment): an even segment leaves its last group in flight and the next segment's first
  // wait retires it and releases its stage. Only odd segments (and the single SUB == 1 segment)
  // drain (wait_group 0) and fold. The first SUB cases of the 8-segment tree leave exactly the
  // subtree root (SUB = 4: (p0+p1)+(p2+p3), 2: p0+p1, 1: p0).
  int it = 0;
  auto subtree = [&](auto sub_c) {
    constexpr int SUB = decltype(sub_c)::value;
    int prev = -1;  // stage of the WGMMA group in flight (-1: none)
    static_for<SUB>([&](auto seg_c) {
      constexpr int seg = decltype(seg_c)::value;
      float(&d)[64] = tree_set<tree_slot<SUB>(seg)>(acc, s0, s1);
      fence_regs(d);
      run_segment<kStages>(d, it, prev, tiles_per_seg, sa_wg, sb_c, c_full_bar, release);
      if constexpr (seg % 2 == 0 && seg + 1 < SUB) {
        fence_regs(d);  // last group still in flight; retired by the next segment's first wait
      } else {
        wgmma_wait<0>();
        fence_regs(d);
        release(prev);
        prev = -1;
        if constexpr (SUB > 1) {
          tree_fold_direct<SUB, seg, 128>(acc, s0, s1, my_spill, [&] {
            if constexpr (SUB == 8) {
              // The seg-5 spill writes overwrite this warpgroup's half: the epilogue warps must
              // have read the previous hand-off (phase handoffs - 1; on the fresh barrier the
              // parity-1 wait of the first item passes at once). One thread waits, the named
              // barrier releases the warpgroup: without the barrier ptxas no longer proves the
              // following k-loops warp-uniform (R2UR 8 -> 16 per k-loop, +16 instructions).
              if (wt == 0) mbar_wait(bar_c + 8u * (2 * kStages + 2 + cw), (handoffs & 1) ^ 1);
              named_bar_sync(1 + cw, 128);
            }
          });
          // Pin the fold results here, s0 (the last one computed) first: without it LLVM sinks the
          // adds past the next (in-flight) segment and copies an accumulator set inside the WGMMA
          // pipeline (ptxas C7515, every WGMMA serialised). acc is not re-pinned: a new acc value
          // defined while the adds still read the old one forces the same copies.
          fence_regs(s0);
          if constexpr (SUB >= 4) fence_regs(s1);
        }
      }
    });
  };

  int w = first_work;
  for (; w < main_work; w += work_stride) {
    const int2 gc = grouped_coords(w, m_groups, n_groups, kGroupM);
    const int n0 = (gc.y * CN + static_cast<int>(rank)) * kBN;
    subtree(std::integral_constant<int, CNT>{});
    if (tile_stored(n0)) {  // padding CTA of an odd tile count: no hand-off
      // Half free: the epilogue warps read the previous hand-off (waited before the seg-5 spill)
      // and every thread of the warpgroup has done its seg-7 spill read (this barrier).
      named_bar_sync(1 + cw, 128);
      root_sts(my_half, s0, wg_row, lane);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_c + 8u * (2 * kStages + cw));  // root_full
      ++handoffs;
    }
  }
  if constexpr (TAIL) {
    // Tail items: FP32 subtree root zt of tail CTA `slot`, rows of this warp. No shared-memory
    // staging (subtrees <= 4 segments neither spill nor stage).
    auto tail_loop = [&](auto sub_c) {
      for (; w < total_work; w += work_stride) {
        const int t = w - main_work;
        subtree(sub_c);
        epi.tail(s0, t / tail_groups, (t % tail_groups) * CS + static_cast<int>(rank),
                 cw * 64 + (warp % 4) * 16, lane);
      }
    };
    switch (tail_z) {  // kernel argument: CTA-uniform
      case 2: tail_loop(std::integral_constant<int, CNT / 2>{}); break;
      case 4: tail_loop(std::integral_constant<int, CNT / 4>{}); break;
      default: tail_loop(std::integral_constant<int, CNT / 8>{}); break;
    }
  }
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
// Probe kernel (simulated reference): the same wgmma.m64n128k16 sequence per segment, one
// warpgroup per 64 x 128 tile, operands copied from global memory into an unswizzled
// core-matrix layout with ordinary stores (no TMA, no pipelining, one k-step at a time).
// Writes the FP32 segment partials [segments, M, N]; the tree is evaluated in PyTorch.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 1)
    seg8_probe_sm90_kernel(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                           float *__restrict__ out, int M, int N, int K, int seg_len) {
  using namespace seg8qk;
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
  cuuint32_t box[2] = {static_cast<cuuint32_t>(seg8qk::kBK), box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled failed (", int(r), ")");
  return m;
}

template <int CNT, int CM, int CN, bool OUT_F32>
void launch_main(const CUtensorMap &ta, const CUtensorMap &tb, void *out, int64_t z_stride,
                 int M, int N, int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  using namespace seg8qk;
  constexpr int CS = CM * CN;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int m_groups = (m_tiles + CM - 1) / CM, n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT);
  const int smem = kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0) + 16 * kStages + 1024;
  auto kernel = seg8_gemm_sm90_kernel<CNT, CM, CN, StoreEpilogue<OUT_F32>>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  StoreEpilogue<OUT_F32> epi{out, z_stride};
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
                                    z_count, 0, 1));
}

template <bool OUT_F32>
void launch_main_cnt(int cnt, int cm, int cn, const CUtensorMap &ta, const CUtensorMap &tb,
                     void *out, int64_t z_stride, int M, int N, int seg_len, int z_count,
                     int max_ctas, cudaStream_t stream) {
#define SEG8_LAUNCH_CLUSTER(C, CMv, CNv)                                                    \
  launch_main<C, CMv, CNv, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, max_ctas, \
                                    stream)
#define SEG8_LAUNCH(C)                                                                      \
  (cm == 2 ? (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 2, 2) : SEG8_LAUNCH_CLUSTER(C, 2, 1))        \
           : (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 1, 2) : SEG8_LAUNCH_CLUSTER(C, 1, 1)))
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
  TORCH_CHECK(K > 0 && K % segments == 0 && (K / segments) % seg8qk::kBK == 0,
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

// The plain seg8 entry points (seg8_gemm_sm90, seg8_gemm_probe_sm90) live in
// seg8_gemm_sm90.cu (gen2/seg8, kv2/seg8_gemm 43061265); this translation unit carries only the
// fused qkvg op, in its own namespace seg8qk (copied from kernel/qkvg-f2 b4f16ea2).

// =============================================================================================
// Fused q|k|v|gate projection + F2 epilogue (docs/contracts/seg8-qkvg-f2.md): seg8_fp32_sm90.v1
// then the strict F2 forward, bitwise equal to the unfused composition. Device code:
// seg8_qkvg_f2_epilogue.cuh (the epilogue hook of seg8_gemm_sm90_staged_kernel and the combine
// kernel).
// =============================================================================================
#if defined(RL_KERNEL_ENABLE_SM90)
namespace {

// Subtree size 8 (the full root in one CTA): F2 on the epilogue warps of the staged (optionally
// persistent) seg8 mainloop, from the FP32 root the consumers hand over in shared memory. With
// tail_groups > 0 the last tail_groups cluster groups run as tail_z subtree items after the main
// items (TAIL instance; schedule only, see the kernel).
// `clusters`: grid size in clusters (<= work items; fewer = a persistent grid).
template <int CN, bool LOCAL, bool TAIL>
void launch_qkvg_staged(const CUtensorMap &ta, const CUtensorMap &tb,
                        const seg8qk::qkvg::Epilogue<LOCAL> &epi, int M, int N, int seg_len,
                        int tail_groups, int tail_z, int64_t clusters, cudaStream_t stream) {
  using namespace seg8qk;
  constexpr int CNT = 8, CS = CN;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int m_groups = m_tiles, n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT);
  // + 4 hand-off mbarriers (root_full[2], root_empty[2]) after the full / empty barriers.
  const int smem = kStages * kStageBytes + kSpillBytes + 16 * kStages + 32 + 1024;
  auto kernel = seg8_gemm_sm90_staged_kernel<CN, seg8qk::qkvg::Epilogue<LOCAL>, TAIL>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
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
  const int main_work = m_groups * n_groups - tail_groups;
  const int total_work = main_work + (TAIL ? tail_groups * tail_z : 0);
  const int tiles_per_seg = seg_len / kBK;  // >= 1: the host checks seg_len % kBK == 0, K > 0
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, tiles_per_seg,
                                    m_groups, n_groups, main_work, total_work, tail_groups,
                                    tail_z));
}

// Multiprocessors of `dev` (cached; schedule only).
int sm_count(int dev) {
  static int cached[64] = {};
  if (dev >= 0 && dev < 64 && cached[dev] > 0) return cached[dev];
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  if (dev >= 0 && dev < 64) cached[dev] = sms;
  return sms;
}

template <bool LOCAL, bool TAIL>
void launch_qkvg_combine(int z, const float *part, int64_t z_stride, const seg8qk::qkvg::Out &o,
                         int M, int N, seg8qk::qkvg::TailMap tm, int items, cudaStream_t stream) {
  using namespace seg8qk::qkvg;
  const int blocks = (items + 7) / 8;  // 8 warps per block, one warp per (row, tile)
  switch (z) {
    case 2:
      qkvg_f2_combine_kernel<2, LOCAL, TAIL><<<blocks, 256, 0, stream>>>(part, z_stride, o, M, N,
                                                                         tm, items);
      break;
    case 4:
      qkvg_f2_combine_kernel<4, LOCAL, TAIL><<<blocks, 256, 0, stream>>>(part, z_stride, o, M, N,
                                                                         tm, items);
      break;
    case 8:
      qkvg_f2_combine_kernel<8, LOCAL, TAIL><<<blocks, 256, 0, stream>>>(part, z_stride, o, M, N,
                                                                         tm, items);
      break;
    default: TORCH_CHECK(false, "seg8_qkvg_f2: subtree count must be 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

// q, k, v, gate = F2(split(h @ w^T)) for w = q | k | v | gate rows. `per_cta` (8, 4, 2, 1),
// `cluster_n` (1, 2), `tail_groups` / `tail_z` (tail split; 0 / 1 = off) and `max_ctas` (grid of
// the per_cta == 8 launch: -1 auto, 0 one cluster per work item, > 0 persistent cap) are the
// schedule, chosen by the Python backend; none of them changes a byte. Local layers: positions [M] int64 into the
// shared BF16 cos / sin table [P, 64], bounds-checked on the device (no host sync).
std::vector<torch::Tensor> seg8_qkvg_f2_sm90(torch::Tensor h, torch::Tensor w,
                                             c10::optional<torch::Tensor> positions,
                                             c10::optional<torch::Tensor> cosine,
                                             c10::optional<torch::Tensor> sine, bool is_local,
                                             int64_t q_heads, int64_t kv_heads, int64_t per_cta,
                                             int64_t cluster_n, int64_t tail_groups,
                                             int64_t tail_z, int64_t max_ctas) {
#if defined(RL_KERNEL_ENABLE_SM90)
  using namespace seg8qk;
  check_operands(h, w, kSegments);
  TORCH_CHECK(q_heads > 0 && kv_heads > 0 && q_heads <= 4096 && kv_heads <= 4096,
              "seg8_qkvg_f2: invalid head counts");
  const int64_t nq = q_heads * qkvg::kHeadDim, nkv = kv_heads * qkvg::kHeadDim;
  TORCH_CHECK(w.size(0) == 2 * nq + 2 * nkv,
              "seg8_qkvg_f2: weight rows must be q | k | v | gate = ", 2 * nq + 2 * nkv, ", got ",
              w.size(0));
  TORCH_CHECK(per_cta == 1 || per_cta == 2 || per_cta == 4 || per_cta == 8,
              "seg8_qkvg_f2: per_cta must be 1, 2, 4 or 8");
  TORCH_CHECK(cluster_n == 1 || cluster_n == 2, "seg8_qkvg_f2: cluster_n must be 1 or 2");
  const c10::cuda::CUDAGuard guard(h.device());
  const int M = static_cast<int>(h.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(h.size(1));
  const int seg_len = K / kSegments;
  const int cn = static_cast<int>(cluster_n);
  auto opts = h.options();
  auto q = torch::empty({M, q_heads, qkvg::kHeadDim}, opts);
  auto k = torch::empty({M, kv_heads, qkvg::kHeadDim}, opts);
  auto v = torch::empty({M, kv_heads, qkvg::kHeadDim}, opts);
  auto g = torch::empty({M, nq}, opts);
  qkvg::Out o{};
  o.q = reinterpret_cast<bf16 *>(q.data_ptr<at::BFloat16>());
  o.k = reinterpret_cast<bf16 *>(k.data_ptr<at::BFloat16>());
  o.v = reinterpret_cast<bf16 *>(v.data_ptr<at::BFloat16>());
  o.g = reinterpret_cast<bf16 *>(g.data_ptr<at::BFloat16>());
  o.nq = static_cast<int>(nq);
  o.nkv = static_cast<int>(nkv);
  if (is_local) {
    TORCH_CHECK(positions.has_value() && cosine.has_value() && sine.has_value(),
                "seg8_qkvg_f2: local layers require positions and tables");
    const auto &pos = *positions;
    const auto &cos = *cosine;
    const auto &sin = *sine;
    TORCH_CHECK(pos.device() == h.device() && pos.scalar_type() == at::kLong &&
                    pos.is_contiguous() && pos.dim() == 1 && pos.size(0) == M,
                "seg8_qkvg_f2: positions must be contiguous int64 [M] on the input device");
    TORCH_CHECK(cos.dim() == 2 && cos.size(1) == 64 && cos.sizes() == sin.sizes() &&
                    cos.size(0) <= 131072,
                "seg8_qkvg_f2: tables require matching [P, 64], P <= 131072");
    TORCH_CHECK(cos.device() == h.device() && sin.device() == h.device() &&
                    cos.scalar_type() == at::kBFloat16 && sin.scalar_type() == at::kBFloat16 &&
                    cos.is_contiguous() && sin.is_contiguous(),
                "seg8_qkvg_f2: tables must be contiguous BF16 on the input device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(cos.data_ptr()) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(sin.data_ptr()) % 8 == 0,
                "seg8_qkvg_f2: tables must be 8-byte aligned");
    o.pos = pos.data_ptr<int64_t>();
    o.cos = reinterpret_cast<const bf16 *>(cos.data_ptr<at::BFloat16>());
    o.sin = reinterpret_cast<const bf16 *>(sin.data_ptr<at::BFloat16>());
    o.table_rows = cos.size(0);
  }
  if (M == 0) return {q, k, v, g};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const CUtensorMap ta = make_tmap_sw128(h.data_ptr(), M, K, cn == 2 ? kBM / 2 : kBM);
  const CUtensorMap tb = make_tmap_sw128(w.data_ptr(), N, K, kBN);
  const int z = kSegments / static_cast<int>(per_cta);
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = N / kBN;
  const int n_groups = (n_tiles + cn - 1) / cn, groups = m_tiles * n_groups;
  if (z == 1) {
    TORCH_CHECK(tail_groups >= 0 && tail_groups < groups,
                "seg8_qkvg_f2: tail_groups must be in [0, cluster groups)");
    TORCH_CHECK(tail_groups == 0 || tail_z == 2 || tail_z == 4 || tail_z == 8,
                "seg8_qkvg_f2: tail_z must be 2, 4 or 8");
    const int tg = static_cast<int>(tail_groups), tz = tg > 0 ? static_cast<int>(tail_z) : 1;
    const int slots = tg * cn;
    const int64_t zstride = static_cast<int64_t>(slots) * kBM * kBN;
    torch::Tensor ws;
    if (tg > 0) ws = torch::empty({tz, slots, kBM, kBN}, opts.dtype(at::kFloat));
    float *wsp = tg > 0 ? ws.data_ptr<float>() : nullptr;
    // Grid (schedule only): max_ctas < 0 = auto: a persistent grid of one CTA per SM for 2-CTA
    // clusters when the work items need more CTAs than SMs (the next item's mainloop overlaps the
    // current item's epilogue), else one cluster per work item; 0 = one cluster per work item;
    // > 0 = a persistent grid of at most max_ctas CTAs.
    const int64_t items = static_cast<int64_t>(groups) - tg + static_cast<int64_t>(tg) * tz;
    int64_t clusters = items;
    if (max_ctas < 0) {
      const int sms = sm_count(h.get_device());
      if (cn == 2 && items * cn > sms) clusters = std::max(1, sms / cn);
    } else if (max_ctas > 0) {
      clusters = std::min<int64_t>(items, std::max<int64_t>(1, max_ctas / cn));
    }
#define QKVG_STAGED(CNv, LOC, TL)                                                             \
  launch_qkvg_staged<CNv, LOC, TL>(ta, tb, qkvg::Epilogue<LOC>{o, wsp, zstride}, M, N, seg_len, \
                                   tg, tz, clusters, stream)
#define QKVG_STAGED_TAIL(CNv, LOC)                                                          \
  (tg > 0 ? QKVG_STAGED(CNv, LOC, true) : QKVG_STAGED(CNv, LOC, false))
    if (is_local) {
      if (cn == 2) QKVG_STAGED_TAIL(2, true);
      else QKVG_STAGED_TAIL(1, true);
    } else {
      if (cn == 2) QKVG_STAGED_TAIL(2, false);
      else QKVG_STAGED_TAIL(1, false);
    }
#undef QKVG_STAGED_TAIL
#undef QKVG_STAGED
    if (tg > 0) {
      const qkvg::TailMap tm{m_tiles, n_groups, groups - tg, 1, cn};
      if (is_local)
        launch_qkvg_combine<true, true>(tz, wsp, zstride, o, M, N, tm, slots * kBM, stream);
      else
        launch_qkvg_combine<false, true>(tz, wsp, zstride, o, M, N, tm, slots * kBM, stream);
    }
    return {q, k, v, g};
  }
  TORCH_CHECK(tail_groups == 0, "seg8_qkvg_f2: the tail split needs per_cta == 8");
  const int64_t elems = static_cast<int64_t>(M) * N;
  TORCH_CHECK(static_cast<int64_t>(M) * n_tiles < (int64_t(1) << 31), "seg8_qkvg_f2: size");
  auto part = torch::empty({z, M, N}, opts.dtype(at::kFloat));
  launch_main_cnt<true>(static_cast<int>(per_cta), 1, cn, ta, tb, part.data_ptr(), elems, M, N,
                        seg_len, z, 0, stream);
  if (is_local)
    launch_qkvg_combine<true, false>(z, part.data_ptr<float>(), elems, o, M, N, qkvg::TailMap{},
                                     M * n_tiles, stream);
  else
    launch_qkvg_combine<false, false>(z, part.data_ptr<float>(), elems, o, M, N, qkvg::TailMap{},
                                      M * n_tiles, stream);
  return {q, k, v, g};
#else
  TORCH_CHECK(false, "seg8_qkvg_f2 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
