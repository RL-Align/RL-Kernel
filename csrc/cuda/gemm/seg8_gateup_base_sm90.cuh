// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Device primitives of contract seg8_fp32_sm90.v1 (docs/contracts/seg8-fp32-sm90.md):
// TMA, mbarrier, WGMMA m64n128k16 and the fixed FP32 canonical segment tree.
// SM90 (sm_90a) only. Everything bit-relevant lives here so that fused epilogues
// built on the same mainloop share one arithmetic definition.

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace seg8gu {

using bf16 = __nv_bfloat16;

// ---------------------------------------------------------------------------------------------
// Contract constants (rl_engine/contracts/operators/seg8_gemm.py mirrors them).
// ---------------------------------------------------------------------------------------------
constexpr int kSegments = 8;        // canonical TP8 shards = K segments of the TP1 product
constexpr int kInstrK = 16;         // one wgmma.m64n128k16 k-step
constexpr int kBM = 128;            // CTA tile rows (2 consumer warpgroups x 64)
constexpr int kBN = 128;            // CTA tile columns = the wgmma N
constexpr int kBK = 64;             // TMA k-tile (4 k-steps); 128 B rows -> SWIZZLE_128B
constexpr int kThreads = 384;       // 1 producer + 2 consumer warpgroups
constexpr int kGroupM = 16;         // grouped rasterization (schedule only; no effect on bits)
// Clusters of CM x CN CTAs (CM, CN in {1, 2}; schedule only). The CN CTAs of one M row share the
// A tile and the CM CTAs of one N column share the W tile: each loads one 64-row half of the
// shared tile and multicasts it.
constexpr int kClusterM = 2;
constexpr int kClusterN = 2;
constexpr int kTileBytesA = kBM * kBK * 2;
constexpr int kTileBytesB = kBN * kBK * 2;
constexpr int kStageBytes = kTileBytesA + kTileBytesB;
// One-warpgroup instance (M <= 64, one M-tile whose rows 64..127 are all padding): only consumer
// warpgroup 1 runs, on rows [0, 64) of the tile; the A stage holds those 64 rows only (24 KB
// stages). Same instructions, operands and order for every valid row: schedule only.
constexpr int tile_bytes_a(bool one_wg) { return one_wg ? kTileBytesA / 2 : kTileBytesA; }
constexpr int stage_bytes(bool one_wg) { return tile_bytes_a(one_wg) + kTileBytesB; }
// TMA pipeline depth: as many stages as fit (227 KB) next to the CNT == 8 spill buffer (64 KB), or
// next to the output staging tile of the TMA-store epilogue (`out_bytes` = 2 BF16 / 4 FP32 per
// element: 32 / 64 KB; an 8-segment subtree stages in its spill buffer). `out_bytes` = 0: the
// epilogue stores from registers and needs no staging. 32 KB stages: 5 / 7 (CNT <= 4 with a
// staging tile: 6 / 5); 24 KB stages (one warpgroup, register epilogue only): 6 / 9.
constexpr int stages_for(int cnt, int out_bytes = 0, bool one_wg = false) {
  return one_wg ? (cnt == 8 ? 6 : 9)
                : (cnt == 8 ? 5 : (out_bytes == 0 ? 7 : (out_bytes == 2 ? 6 : 5)));
}
constexpr int kConsumerThreads = 256;
constexpr int kSpillBytes = kConsumerThreads * 64 * 4;  // one FP32 tile partial (64 regs/thread)
// Dedicated output staging tile (bytes) of the TMA-store epilogue; CNT == 8 stages in the spill.
constexpr int staging_bytes(int cnt, int out_bytes) {
  return (cnt == 8 || out_bytes == 0) ? 0 : kBM * kBN * out_bytes;
}
// MN-major (transposed) operand mode: the operand is stored row-major as [K, MN], so a 128-wide
// operand tile is two TMA boxes of 64 MN (one 128-byte swizzle row) x 64 K, each 8 KB.
constexpr int kMnBox = 64;
constexpr int kMnBoxBytes = kMnBox * kBK * 2;

// ---------------------------------------------------------------------------------------------
// PTX wrappers
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
               "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  } while (!done);
}

__device__ __forceinline__ void prefetch_tmap(const CUtensorMap *tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(tmap)) : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *tmap, int x, int y,
                                            uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(tmap)), "r"(x), "r"(y), "r"(bar)
      : "memory");
}

// Multicast variant: the box lands at the same CTA-relative offset `dst` in every CTA of
// `cta_mask` and completes `bytes` on the mbarrier at offset `bar` of each destination CTA.
__device__ __forceinline__ void tma_load_2d_multicast(uint32_t dst, const CUtensorMap *tmap,
                                                      int x, int y, uint32_t bar,
                                                      uint16_t cta_mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      ".multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(tmap)), "r"(x), "r"(y), "r"(bar), "h"(cta_mask)
      : "memory");
}

// TMA store of one box from CTA shared memory (bulk-group completion).
__device__ __forceinline__ void tma_store_2d(const CUtensorMap *tmap, uint32_t src, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(
          reinterpret_cast<uint64_t>(tmap)),
      "r"(src), "r"(x), "r"(y)
      : "memory");
}
__device__ __forceinline__ void bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
// Wait until at most N bulk groups of this thread are pending their shared-memory reads.
template <int N> __device__ __forceinline__ void bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}
// Wait until at most N bulk groups of this thread are pending (fully complete).
template <int N> __device__ __forceinline__ void bulk_wait_group() {
  asm volatile("cp.async.bulk.wait_group %0;" ::"n"(N) : "memory");
}
// Make this thread's generic-proxy shared-memory writes visible to the async proxy (TMA).
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// Named barrier `id` (1..15) over `count` threads (whole warps).
__device__ __forceinline__ void named_bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void st_shared_b32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void st_shared_v2_f32(uint32_t addr, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(addr), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;"
               ::: "memory");
}

// Kernel-start cluster barrier split in two (CUTLASS pattern), used by the trimmed (TRIM)
// instances. The mbarrier inits are published to the peer CTAs by fence.mbarrier_init.release
// .cluster, so the arrive can be relaxed: `.release` lowers to MEMBAR.ALL.GPU + ERRBAR +
// CGAERRBAR on every CTA. The wait keeps its default acquire semantics. All threads of the CTA
// execute both (`.aligned`); work that touches only this CTA may sit between them.
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Orders this thread's prior shared-memory operations (here: mbarrier.init) before its later
// async-proxy operations (TMA complete_tx on those barriers).
__device__ __forceinline__ void fence_view_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Arrive on the mbarrier at CTA-relative offset `bar` of cluster CTA `cta`. Default semantics
// (release at CTA scope), as CUTLASS does: `.release.cluster` lowers to MEMBAR.ALL.GPU before
// every arrive, which measured 3x slower. The stage being released was only read by WGMMA,
// which has retired (wgmma.wait_group) before the arrive.
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar, uint32_t cta) {
  asm volatile(
      "{\n.reg .b32 remote;\n"
      "mapa.shared::cluster.u32 remote, %0, %1;\n"
      "mbarrier.arrive.shared::cluster.b64 _, [remote];\n}\n" ::"r"(bar),
      "r"(cta)
      : "memory");
}

template <uint32_t N> __device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
}
template <uint32_t N> __device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// Pin the accumulator registers at this program point (keeps ordinary instructions that read
// or write them from being scheduled across wgmma issue / wait).
__device__ __forceinline__ void fence_regs(float (&d)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

// Shared-memory matrix descriptor: K-major operand, 128-byte swizzle, 8-row core groups
// 1024 bytes apart. The tile base must be 1024-byte aligned; k-steps inside the 64-wide
// swizzle row advance the start address by 32 bytes (+2 in the encoded field).
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;           // leading byte offset (unused for SW128 K-major)
  d |= static_cast<uint64_t>(1024 >> 4) << 32;   // stride byte offset
  d |= static_cast<uint64_t>(1) << 62;           // layout type 1 = SWIZZLE_128B
  return d;
}

// Shared-memory matrix descriptor: MN-major (transposed) operand, 128-byte swizzle. This is
// CUTLASS make_gmma_desc<Major::MN> for the B128 canonical layout
// ((8,n),(8,k)):((1,LBO),(8,SBO)) in 16-byte units: 64 MN elements (one 128-byte swizzle row)
// per K row, K rows 128 bytes apart, 8 K rows = one 1024-byte swizzle atom. SBO = 1024 bytes
// (the next 8 K rows); LBO = 8192 bytes (the next 64-wide MN block = the next TMA box). The tile
// base must be 1024-byte aligned; a k16 step spans two atoms, so it advances the start address
// by 2048 bytes (+128 in the encoded field).
constexpr uint32_t kMnDescStep = (16 * kMnBox * 2) >> 4;
__device__ __forceinline__ uint64_t desc_sw128_mn(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(kMnBoxBytes >> 4) << 16;  // leading byte offset: next MN block
  d |= static_cast<uint64_t>(1024 >> 4) << 32;         // stride byte offset: next 8 K rows
  d |= static_cast<uint64_t>(1) << 62;                 // layout type 1 = SWIZZLE_128B
  return d;
}

// Shared-memory matrix descriptor: K-major operand without swizzle (probe layout). Core
// matrices (8 rows x 16 bytes) are stored contiguously, K-neighbours `lbo` bytes apart and
// row-group neighbours `sbo` bytes apart.
__device__ __forceinline__ uint64_t desc_noswizzle(uint32_t smem_addr, uint32_t lbo,
                                                   uint32_t sbo) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>((lbo & 0x3FFFF) >> 4) << 16;
  d |= static_cast<uint64_t>((sbo & 0x3FFFF) >> 4) << 32;
  return d;  // layout type 0 = no swizzle
}

// D[64x128] (+)= A[64x16] * B[128x16]^T, BF16 inputs, FP32 accumulate. scale_d == 0 starts a
// fresh accumulation (D = A*B); 1 accumulates into D. Both operands K-major (no transpose).
__device__ __forceinline__ void wgmma_m64n128k16(float (&d)[64], uint64_t da, uint64_t db,
                                                 int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
      "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
      "%55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
        "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]),
        "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
        "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]),
        "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}

// The same instruction with the operand-major immediates: TA / TB = 1 reads A / B MN-major
// (imm-trans-a / imm-trans-b), 0 K-major. <0, 0> emits exactly wgmma_m64n128k16.
template <int TA, int TB>
__device__ __forceinline__ void wgmma_m64n128k16_t(float (&d)[64], uint64_t da, uint64_t db,
                                                   int scale_d) {
  static_assert((TA == 0 || TA == 1) && (TB == 0 || TB == 1), "trans immediates are 0 or 1");
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
      "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
      "%55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, %67, %68;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
        "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]),
        "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
        "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]),
        "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d), "n"(TA), "n"(TB));
}

// ---------------------------------------------------------------------------------------------
// Canonical FP32 segment tree. Segment partials p_i (i = 0..CNT-1, relative to an aligned
// subtree) are folded as ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7)) (CNT = 8), (p0+p1)+(p2+p3)
// (CNT = 4), p0+p1 (CNT = 2), p0 (CNT = 1). All adds are FP32 round-to-nearest-even; FP32
// addition is commutative, so p6 + p7 == p7 + p6 bit for bit.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void copy64(float (&dst)[64], const float (&src)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) dst[i] = src[i];
}
__device__ __forceinline__ void add64(float (&dst)[64], const float (&src)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) dst[i] = __fadd_rn(dst[i], src[i]);
}

// Fold segment partial `acc` (relative index i) into the running subtree. On return after the
// last segment, `s0` holds the subtree root. `spill` is this thread's private FP32 column in
// shared memory (stride STRIDE floats), used only by CNT == 8: (p0+p1)+(p2+p3) waits there while
// p6 and p7 are accumulated, which keeps at most three 64-register sets live. Where the column
// lives never changes a bit.
template <int CNT, int STRIDE = kConsumerThreads>
__device__ __forceinline__ void tree_fold(int i, float (&acc)[64], float (&s0)[64],
                                          float (&s1)[64], float *spill) {
  if constexpr (CNT == 1) {
    copy64(s0, acc);
  } else if constexpr (CNT == 2) {
    if (i == 0) copy64(s0, acc);
    else add64(s0, acc);
  } else if constexpr (CNT == 4) {
    switch (i) {
      case 0: copy64(s0, acc); break;
      case 1: add64(s0, acc); break;
      case 2: copy64(s1, acc); break;
      default: add64(s1, acc); add64(s0, s1); break;
    }
  } else {
    static_assert(CNT == 8, "subtree size must be 1, 2, 4 or 8 segments");
    switch (i) {
      case 0: copy64(s0, acc); break;                     // s0 = p0
      case 1: add64(s0, acc); break;                      // s0 = p0+p1
      case 2: copy64(s1, acc); break;                     // s1 = p2
      case 3: add64(s1, acc); add64(s0, s1); break;       // s0 = t0123 = (p0+p1)+(p2+p3)
      case 4: copy64(s1, acc); break;                     // s1 = p4
      case 5:                                             // s1 = p4+p5; spill = t0123
        add64(s1, acc);
#pragma unroll
        for (int r = 0; r < 64; ++r) spill[r * STRIDE] = s0[r];
        break;
      case 6: copy64(s0, acc); break;                     // s0 = p6
      default:                                            // s0 = t0123 + ((p4+p5)+(p6+p7))
        add64(s0, acc);
        add64(s1, s0);
#pragma unroll
        for (int r = 0; r < 64; ++r) s0[r] = __fadd_rn(spill[r * STRIDE], s1[r]);
        break;
    }
  }
}

}  // namespace seg8gu
