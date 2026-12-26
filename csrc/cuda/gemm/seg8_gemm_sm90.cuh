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

namespace seg8 {

using bf16 = __nv_bfloat16;

// ---------------------------------------------------------------------------------------------
// Contract constants (rl_engine/contracts/operators/seg8_gemm.py mirrors them).
// ---------------------------------------------------------------------------------------------
constexpr int kSegments = 8;        // canonical TP8 shards = K segments of the TP1 product
constexpr int kInstrK = 16;         // one wgmma.m64n128k16 k-step
constexpr int kBM = 128;            // CTA tile rows (2 consumer warpgroups x 64)
constexpr int kBN = 128;            // CTA tile columns = the wgmma N
constexpr int kBK = 64;             // TMA k-tile (4 k-steps); 128 B rows -> SWIZZLE_128B
// TMA pipeline depth: as many 32 KB stages as fit next to the CNT == 8 spill buffer (64 KB), or
// next to the output staging tile of the TMA-store epilogue (`out_bytes` = 2 BF16 / 4 FP32 per
// element: 32 / 64 KB; an 8-segment subtree stages in its spill buffer). `out_bytes` = 0: the
// epilogue stores from registers and needs no staging. One-warpgroup instance (`one_wg`, register
// epilogue only): 24 KB stages, 9 within 227 KB, or 6 next to the 64 KB fold buffer.
constexpr int stages_for(int cnt, int out_bytes = 0, bool one_wg = false) {
  return one_wg ? (cnt == 8 ? 6 : 9)
                : (cnt == 8 ? 5 : (out_bytes == 0 ? 7 : (out_bytes == 2 ? 6 : 5)));
}
constexpr int kThreads = 384;       // 1 producer + 2 consumer warpgroups
constexpr int kGroupM = 16;         // grouped rasterization (schedule only; no effect on bits)
constexpr int kClusterN = 2;        // CTA pair along N shares the A tile (TMA multicast)
constexpr int kTileBytesA = kBM * kBK * 2;
constexpr int kTileBytesB = kBN * kBK * 2;
constexpr int kStageBytes = kTileBytesA + kTileBytesB;
// One-warpgroup instance (M <= 64 without clusters, register epilogue): rows 64..127 of the single
// M-tile are all padding, so only consumer warpgroup 1 runs, on rows [0, 64) of the tile, and the A
// stage holds those 64 rows only (8 KB; 24 KB stages). Same instructions, operands and order for
// every valid row: schedule only.
constexpr int tile_bytes_a(bool one_wg) { return one_wg ? kTileBytesA / 2 : kTileBytesA; }
constexpr int stage_bytes(bool one_wg) { return tile_bytes_a(one_wg) + kTileBytesB; }
constexpr int kConsumerThreads = 256;
constexpr int kSpillBytes = kConsumerThreads * 64 * 4;  // one FP32 tile partial (64 regs/thread)
// Dedicated output staging tile (bytes) of the TMA-store epilogue; CNT == 8 reuses the spill buffer.
constexpr int staging_bytes(int cnt, int out_bytes) {
  return (cnt == 8 || out_bytes == 0) ? 0 : kBM * kBN * out_bytes;
}
// In-GEMM tree fold of launches with several subtrees (schedule only): one 32-bit arrival ticket
// per output tile and launching stream elects the CTA that folds the tile's subtree roots.
constexpr int kTicketSlots = 8;       // streams per device with their own ticket array
constexpr int kTicketTiles = 32768;   // output tiles per launch one ticket array covers
constexpr uint32_t kTicketBar = 3;    // named barrier over the 256 consumer threads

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
__device__ __forceinline__ uint32_t ld_shared_b32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}

// Explicit global-space accesses of the ticket fold (volatile: never hoisted above the ticket
// barriers; explicit .global so a by-value epilogue struct cannot turn them into generic ST.E).
__device__ __forceinline__ void st_global_v4_f32(float *p, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void st_global_v2_b32(void *p, uint32_t x, uint32_t y) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(p), "r"(x), "r"(y) : "memory");
}
// L2-only load (cache at global level; the roots of the other CTAs were written through to L2),
// predicated on `pred` with zeros otherwise. The outputs are defined on every path: a load under a
// C++ `if` leaves its registers possibly undefined, and ptxas then keeps them live from kernel
// entry through the whole mainloop (measured: 176-644 B of mainloop spills).
__device__ __forceinline__ float4 ld_global_cg_v4_f32_if(const float *p, bool pred) {
  float4 v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
      "mov.f32 %0, 0f00000000;\nmov.f32 %1, 0f00000000;\n"
      "mov.f32 %2, 0f00000000;\nmov.f32 %3, 0f00000000;\n"
      "@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(p), "r"(static_cast<int>(pred))
      : "memory");
  return v;
}
// Arrival ticket: GPU-scope acquire-release fetch-add. Release: every root store of this CTA is
// ordered before it by the preceding CTA barrier (cumulativity); acquire: the roots released by
// the CTAs that arrived earlier are visible after it (and, through the next CTA barrier, to every
// thread of the CTA). Same pattern as CUTLASS's semaphore / generic barrier.
__device__ __forceinline__ uint32_t ticket_arrive(uint32_t *p) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}
__device__ __forceinline__ void ticket_reset(uint32_t *p) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(0u) : "memory");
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

// Kernel-start cluster barrier, split (CUTLASS pattern). The mbarrier inits are ordered before
// the arrive by fence.mbarrier_init.release.cluster, so the arrive can be relaxed:
// `.release` lowers to MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR on every CTA. All threads of the CTA
// execute both (`.aligned`); work that touches only this CTA may sit between them.
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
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

// Top of the canonical tree over the Z subtree roots r_0..r_{Z-1} of one call (aligned runs of
// segments / Z segments): Z = 2: r0+r1; Z = 4: (r0+r1)+(r2+r3); Z = 8:
// ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)). Four independent elements per call. The only definition of
// this fold: seg8_tree_combine_kernel and the in-GEMM ticket fold both call it.
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                     __fadd_rn(a.w, b.w));
}
template <int Z> __device__ __forceinline__ float4 tree_top4(const float4 (&p)[Z]) {
  if constexpr (Z == 2) {
    return add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    return add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "subtree count must be 2, 4 or 8");
    return add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
}

}  // namespace seg8
