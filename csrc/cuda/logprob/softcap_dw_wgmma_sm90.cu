// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Hopper (SM90) TMA + WGMMA weight gradient for the Muse soft-capped LM-head backward.
//
// Contract lm-head-softcap-logprob-bf16-target-excluded-v3 (SM90 scope), dW part:
//   dW[v, d] = FP32 sum over 256-row token blocks in ascending block order. Each block is
//   one K-ascending chain of BF16 k16 tensor-core steps that starts from +0 registers
//   with scale-d = 1 (the Triton _det_gemm_fp32_kernel issues every wgmma with scale-d
//   true on a zeroed accumulator; scale-d = 0 on the first step could flip a -0) and
//   issues exactly 2 * ceil(rows / 32) steps (rows past the end of the block are zero,
//   like the masked BLOCK_K = 32 loads). The first block is stored, later blocks are
//   added with add.rn, and the sum is rounded to BF16 once.
// That is what the shared backward computed with one Triton GEMM per row block, an FP32
// `dw += update` per block and one `dw.to(bfloat16)`, without the FP32 [V, D] round trips.
//
// Row-chunked calls (kCarry, bounded backward scratch): the fold can be split at 256-row block
// boundaries. A call with carry_in starts the fold from an FP32 carry [Vt, D] instead of storing
// its first block (res = carry, then res = res + block for every block, add.rn); a call without
// final_store writes the unrounded FP32 fold back to the carry instead of the BF16 output. A
// chain of calls over consecutive row chunks (every chunk but the last a multiple of 256 rows)
// therefore performs exactly the single call's adds in the same order: same BF16 bits.
// dW is a batch sum: batch invariance does not apply to it; the order is fixed by N alone.
//
// Operands, both read MN-major in place (K = tokens is their row index, so no transposing
// copy is made): A = dX [N, Vt] BF16 (vocabulary contiguous), B = X [N, D] BF16 (hidden
// contiguous); the wgmma transpose immediates (imm-trans-a = imm-trans-b = 1) select the
// MN-major shared-memory layout. The instruction, the k order, the fold and the store are
// the same as with K-major operands: only the shared-memory descriptors differ.
// CTA = 1 TMA producer warpgroup + 2 consumer warpgroups; CTA tile 128 vocabulary rows x
// 192 hidden columns (one wgmma.m64n192k16 chain per consumer), 64 tokens per stage,
// 128-byte swizzle. A stage holds the A tile as two boxes of 64 vocabulary rows x 64 tokens
// (one per consumer warpgroup) and the B tile as three boxes of 64 hidden columns x 64 tokens.
// A 256-row block is four stages; the producer streams across block boundaries, and each
// consumer folds a finished block into a second register set.
//
// 2-CTA clusters along the vocabulary (schedule only): the two CTAs of a cluster own adjacent
// 128-row vocabulary tiles over the same 192 hidden columns, so they need the same B tile.
// CTA rank r loads token half r (32 rows) of each of the three B boxes and multicasts it to
// both CTAs; each CTA loads its own A tile. Every CTA still sees exactly the same operand
// tiles in shared memory, so the bits do not depend on the cluster.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int DW_BV = 128;             // vocabulary rows per CTA (2 consumer warpgroups x m64)
constexpr int DW_BD = 192;             // hidden columns per CTA (wgmma n192)
constexpr int DW_BK = 64;              // tokens per stage
constexpr int DW_STAGES = 5;
constexpr int DW_THREADS = 384;        // producer WG + 2 consumer WGs
constexpr int DW_ROWS = 256;           // contract row block (ROW_TILE)
constexpr int DW_CLUSTER = 2;          // CTAs per cluster: adjacent vocabulary tiles
constexpr int DW_GROUP_VP = 6;         // raster group in vocabulary tile pairs (performance only)
constexpr int DW_ACC = DW_BD / 2;      // FP32 accumulators per thread for m64n192
constexpr int DW_MN_BOX = 64;          // MN elements per TMA box = one 128-byte swizzle row
constexpr int DW_BOX_BYTES = DW_MN_BOX * DW_BK * 2;   // 64 MN x 64 tokens, 8 KB
constexpr int DW_HALF_K = DW_BK / DW_CLUSTER;         // tokens per multicast B box (32)
constexpr int DW_HALF_BYTES = DW_HALF_K * DW_MN_BOX * 2;   // 4 KB = 4 swizzle atoms
constexpr int DW_A_BYTES = DW_BV * DW_BK * 2;
constexpr int DW_B_BYTES = DW_BD * DW_BK * 2;
constexpr int DW_SMEM = DW_STAGES * (DW_A_BYTES + DW_B_BYTES) + 2 * DW_STAGES * 8 + 1024;
// A k16 step is 16 token rows of 128 bytes = two 1 KiB swizzle atoms (+128 in the encoded
// start address).
constexpr uint64_t DW_DESC_STEP = (16 * DW_MN_BOX * 2) >> 4;
static_assert(DW_ROWS % DW_BK == 0, "a row block must be whole stages");
static_assert(DW_BV == 2 * DW_MN_BOX && DW_BD == 3 * DW_MN_BOX, "tiles are whole 64-wide boxes");
static_assert(DW_A_BYTES % 1024 == 0 && DW_B_BYTES % 1024 == 0, "SW128 tiles need 1 KiB alignment");
static_assert(DW_HALF_BYTES % 1024 == 0, "a multicast half box must be whole swizzle atoms");

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void bar_init(uint32_t bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void bar_expect_tx(uint32_t bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void bar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

// Arrive on the mbarrier at CTA-relative offset `bar` of cluster CTA `cta`. Default
// semantics, as CUTLASS does: `.release.cluster` lowers to MEMBAR.ALL.GPU before every
// arrive (measured 3x slower in seg8). The stage being released was only read by WGMMA,
// which has retired (wgmma.wait_group) before the arrive.
__device__ __forceinline__ void bar_arrive_remote(uint32_t bar, uint32_t cta) {
    asm volatile(
        "{\n.reg .b32 remote;\n"
        "mapa.shared::cluster.u32 remote, %0, %1;\n"
        "mbarrier.arrive.shared::cluster.b64 _, [remote];\n}\n" ::"r"(bar),
        "r"(cta)
        : "memory");
}

__device__ __forceinline__ void bar_wait(uint32_t bar, int phase) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "WAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n"
        "@!P1 bra.uni WAIT_%=;\n"
        "}" ::"r"(bar),
        "r"(phase), "r"(0x989680)
        : "memory");
}

__device__ __forceinline__ uint32_t cluster_ctarank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ uint32_t cluster_id_x() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r));
    return r;
}

// Cluster-wide barrier after the mbarrier init. The init is published by
// fence.mbarrier_init.release.cluster, so the arrive itself can be relaxed (CUTLASS
// cluster_arrive_relaxed + cluster_wait); the default release arrive lowers to
// MEMBAR.ALL.CTA + MEMBAR.ALL.GPU.
__device__ __forceinline__ void cluster_sync_after_init() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n"
                 "barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int x, int y,
                                            uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
        "l"(map), "r"(x), "r"(y), "r"(bar)
        : "memory");
}

// The box lands at the CTA-relative offset `dst` in every CTA of `cta_mask` and completes its
// bytes on the mbarrier at CTA-relative offset `bar` of each destination CTA.
__device__ __forceinline__ void tma_load_2d_multicast(uint32_t dst, const CUtensorMap *map, int x,
                                                      int y, uint32_t bar, uint16_t cta_mask) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        ".multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
        "l"(map), "r"(x), "r"(y), "r"(bar), "h"(cta_mask)
        : "memory");
}

// MN-major operand, 128-byte swizzle (CUTLASS make_gmma_desc<Major::MN>, B128 canonical layout
// ((8,n),(8,k)):((1,LBO),(8,SBO)) in 16-byte units): 64 MN elements (one 128-byte swizzle row)
// per token row, token rows 128 bytes apart, 8 token rows = one 1 KiB swizzle atom. SBO = 1 KiB
// (the next 8 token rows); LBO = 8 KiB (the next 64-wide MN block = the next TMA box). The tile
// base must be 1 KiB aligned.
__device__ __forceinline__ uint64_t desc_sw128_mn(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(DW_BOX_BYTES >> 4) << 16;   // leading byte offset: next MN block
    d |= static_cast<uint64_t>(1024 >> 4) << 32;           // stride byte offset: next 8 tokens
    d |= static_cast<uint64_t>(1) << 62;                   // SWIZZLE_128B
    return d;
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
__device__ __forceinline__ void fence_reg(float &r) { asm volatile("" : "+f"(r)::"memory"); }

// Both operands MN-major: imm-trans-a = imm-trans-b = 1.
__device__ __forceinline__ void wgmma_m64n192k16_mn(float (&d)[96], uint64_t desc_a,
                                                    uint64_t desc_b) {
    // scale-d = 1 on every step (the chain starts from +0 registers, like Triton).
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %98, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
        "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
        "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
        "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
        "%84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
        "}, "
        "%96, %97, p, 1, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
          "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
          "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
          "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
          "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),
          "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]),
          "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
          "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]),
          "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "l"(desc_a), "l"(desc_b), "n"(1));
}

// Release a stage to both CTAs that write into it (this CTA's A tile and B half, the peer's
// B half): one local and one remote arrive per consumer warpgroup.
__device__ __forceinline__ void dw_release(uint32_t bar, uint32_t peer) {
    bar_arrive(bar);
    bar_arrive_remote(bar, peer);
}

// One 256-row block (or the shorter last block): n_full stages of four k16 steps, then, if
// kTailStage, one stage of two k16 steps. The chain starts from +0 registers read with
// scale-d = 1. The +0 comes from a runtime float argument (acc_zero == +0.0f): with a literal
// 0.0f ptxas folds "zeroed accumulator, scale-d = 1" into scale-d = 0 (HGMMA ... RZ, !UPT), and
// scale-d = 0 is not the Triton chain (an all -0 product step would then give -0, not +0).
// It is a float (not __int_as_float of an int): a bitcast lets LLVM retype the loop-carried
// accumulator as i32 and copy in-flight wgmma outputs, which makes ptxas serialize (C7514).
// All stages issued here are released before returning; kb is the global stage counter
// shared with the producer.
template <bool kTailStage>
__device__ __forceinline__ void dw_row_block(float (&acc)[DW_ACC], int n_full, int &kb,
                                             uint32_t sA, uint32_t sB, uint32_t full,
                                             uint32_t empty, int cw, bool lead, uint32_t peer,
                                             float zero) {
#pragma unroll
    for (int i = 0; i < DW_ACC; ++i)
        acc[i] = zero;
    for (int f = 0; f < n_full; ++f, ++kb) {
        const int s = kb % DW_STAGES;
        bar_wait(full + 8 * s, (kb / DW_STAGES) & 1);
        // Box cw of the A tile (vocabulary rows [64 cw, 64 cw + 64)); the whole B tile.
        const uint64_t da = desc_sw128_mn(sA + s * DW_A_BYTES + cw * DW_BOX_BYTES);
        const uint64_t db = desc_sw128_mn(sB + s * DW_B_BYTES);
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            fence_reg(acc[i]);
        wgmma_fence();
        wgmma_m64n192k16_mn(acc, da, db);
        wgmma_m64n192k16_mn(acc, da + DW_DESC_STEP, db + DW_DESC_STEP);
        wgmma_m64n192k16_mn(acc, da + 2 * DW_DESC_STEP, db + 2 * DW_DESC_STEP);
        wgmma_m64n192k16_mn(acc, da + 3 * DW_DESC_STEP, db + 3 * DW_DESC_STEP);
        wgmma_commit();
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            fence_reg(acc[i]);
        wgmma_wait<1>();
        if (f > 0 && lead)
            dw_release(empty + 8 * ((kb - 1) % DW_STAGES), peer);
    }
    if constexpr (kTailStage) {
        const int s = kb % DW_STAGES;
        bar_wait(full + 8 * s, (kb / DW_STAGES) & 1);
        const uint64_t da = desc_sw128_mn(sA + s * DW_A_BYTES + cw * DW_BOX_BYTES);
        const uint64_t db = desc_sw128_mn(sB + s * DW_B_BYTES);
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            fence_reg(acc[i]);
        wgmma_fence();
        wgmma_m64n192k16_mn(acc, da, db);
        wgmma_m64n192k16_mn(acc, da + DW_DESC_STEP, db + DW_DESC_STEP);
        wgmma_commit();
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            fence_reg(acc[i]);
        wgmma_wait<1>();
        if (n_full > 0 && lead)
            dw_release(empty + 8 * ((kb - 1) % DW_STAGES), peer);
        ++kb;
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < DW_ACC; ++i)
        fence_reg(acc[i]);
    if (lead)
        dw_release(empty + 8 * ((kb - 1) % DW_STAGES), peer);
}

// kTail: the last row block issues an odd number of 32-row steps (N % 64 in (0, 32]), so it
// ends with a two-step stage. Separate instantiation keeps the wgmma issue unpredicated.
// kCarry: row-chunked call (see top); carry_in / final_store are runtime flags. kCarry = false
// is the single-call kernel, unchanged.
template <bool kTail, bool kCarry = false>
__global__ void __cluster_dims__(DW_CLUSTER, 1, 1) __launch_bounds__(DW_THREADS, 1)
    softcap_dw_wgmma_sm90_kernel(const __grid_constant__ CUtensorMap a_map,
                                 const __grid_constant__ CUtensorMap b_map,
                                 nv_bfloat16 *__restrict__ out, int64_t ld_out, int N, int D,
                                 int Vt, int num_v, int num_d, float acc_zero,
                                 float *__restrict__ carry = nullptr, int64_t ld_carry = 0,
                                 int carry_in = 0, int final_store = 1) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = smem_u32(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sA = base;
    const uint32_t sB = base + DW_STAGES * DW_A_BYTES;
    const uint32_t full = sB + DW_STAGES * DW_B_BYTES;
    const uint32_t empty = full + DW_STAGES * 8;

    // Cluster = vocabulary tiles 2 vp (rank 0) and 2 vp + 1 (rank 1) over hidden block d_blk.
    // Grouped raster over clusters (performance only): DW_GROUP_VP tile pairs share each
    // X tile in L2. v_blk == num_v only for the padding CTA of an odd tile count: it loads a
    // zero-filled (out-of-bounds) A tile and its half of the shared B tile for its peer, runs
    // the k-loop and stores nothing.
    const uint32_t rank = cluster_ctarank();
    const uint32_t peer = rank ^ 1u;
    const int cid = static_cast<int>(cluster_id_x());
    const int num_vp = (num_v + 1) / 2;
    const int per_group = DW_GROUP_VP * num_d;
    const int first_vp = (cid / per_group) * DW_GROUP_VP;
    const int group_rows = min(num_vp - first_vp, DW_GROUP_VP);
    const int in_group = cid % per_group;
    const int vp = first_vp + in_group % group_rows;
    const int d_blk = in_group / group_rows;
    const int v_blk = 2 * vp + static_cast<int>(rank);
    const int v0 = v_blk * DW_BV;
    const int d0 = d_blk * DW_BD;
    const int kb_count = (N + DW_BK - 1) / DW_BK;

    const int tid = threadIdx.x;
    const int wg = tid / 128;
    if (tid == 0) {
        for (int s = 0; s < DW_STAGES; ++s) {
            bar_init(full + 8 * s, 1);
            // A stage is written by this CTA (A tile, B half) and by the peer (B half): it is
            // free once the two consumer warpgroups of both CTAs released it.
            bar_init(empty + 8 * s, 2 * DW_CLUSTER);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // Both CTAs' barriers exist before any multicast or remote arrive can target them.
    cluster_sync_after_init();

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (tid == 0) {
            // Tokens past N are TMA zero fill (both operands), like the masked Triton loads;
            // so are vocabulary rows past Vt and hidden columns past D.
            const uint32_t b_half = static_cast<uint32_t>(rank) * DW_HALF_BYTES;
            const int k_half = static_cast<int>(rank) * DW_HALF_K;
            for (int kb = 0; kb < kb_count; ++kb) {
                const int s = kb % DW_STAGES;
                if (kb >= DW_STAGES)
                    bar_wait(empty + 8 * s, ((kb / DW_STAGES) + 1) & 1);
                const int k = kb * DW_BK;
                const uint32_t a_st = sA + s * DW_A_BYTES;
                const uint32_t b_st = sB + s * DW_B_BYTES;
                bar_expect_tx(full + 8 * s, DW_A_BYTES + DW_B_BYTES);
                tma_load_2d(a_st, &a_map, v0, k, full + 8 * s);
                tma_load_2d(a_st + DW_BOX_BYTES, &a_map, v0 + DW_MN_BOX, k, full + 8 * s);
#pragma unroll
                for (int j = 0; j < DW_BD / DW_MN_BOX; ++j)
                    tma_load_2d_multicast(b_st + j * DW_BOX_BYTES + b_half, &b_map,
                                          d0 + j * DW_MN_BOX, k + k_half, full + 8 * s,
                                          static_cast<uint16_t>((1u << DW_CLUSTER) - 1u));
            }
            // Producer tail: wait until both CTAs' consumers released every stage for the last
            // time, so no remote arrive from the peer can target this CTA after it exits (and
            // every multicast this CTA issued has landed in the peer).
            for (int kb = kb_count; kb < kb_count + DW_STAGES; ++kb)
                bar_wait(empty + 8 * (kb % DW_STAGES), ((kb / DW_STAGES) + 1) & 1);
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");

    const int cw = wg - 1;   // consumer warpgroup: vocabulary rows [64 cw, 64 cw + 64)
    const bool lead = (tid % 128) == 0;
    const int n_blocks = (N + DW_ROWS - 1) / DW_ROWS;
    const int last_rows = N - (n_blocks - 1) * DW_ROWS;   // 1..256
    const int last_full = ((last_rows + 31) / 32) / 2;    // whole 64-row stages of the last block

    const float zero = acc_zero;   // +0, opaque to ptxas (see dw_row_block)
    float res[DW_ACC];
    float acc[DW_ACC];
    // Thread (warp w, lane l) owns vocabulary rows 16 w + l/4 (+8) and, per 8-column group j,
    // hidden columns 8 j + 2 (l % 4) + {0, 1} (the wgmma m64nNk16 accumulator layout).
    const int lane = tid % 32;
    const int warp = (tid / 32) % 4;
    const int q = lane % 4;
    // kCarry with carry_in: the fold continues from the FP32 carry of the previous row chunk,
    // so every block of this call is added (the first one too). Elements outside the tile are
    // never stored; they start from +0.
    bool carried = false;
    if constexpr (kCarry) {
        if (carry_in) {
            carried = true;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int v = v0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
                const float *row = carry + static_cast<int64_t>(v < Vt ? v : 0) * ld_carry;
#pragma unroll
                for (int j = 0; j < DW_ACC / 4; ++j) {
                    const int d = d0 + 8 * j + 2 * q;
                    const bool ok = v < Vt && d < D;
                    const float2 pair = ok ? *reinterpret_cast<const float2 *>(row + d)
                                           : make_float2(0.0f, 0.0f);
                    res[j * 4 + h * 2] = pair.x;
                    res[j * 4 + h * 2 + 1] = pair.y;
                }
            }
        }
    }
    int kb = 0;
    for (int blk = 0; blk + 1 < n_blocks; ++blk) {
        dw_row_block<false>(acc, DW_ROWS / DW_BK, kb, sA, sB, full, empty, cw, lead, peer, zero);
        if (blk == 0 && !carried) {
#pragma unroll
            for (int i = 0; i < DW_ACC; ++i)
                res[i] = acc[i];
        } else {
#pragma unroll
            for (int i = 0; i < DW_ACC; ++i)
                res[i] = __fadd_rn(res[i], acc[i]);
        }
    }
    dw_row_block<kTail>(acc, last_full, kb, sA, sB, full, empty, cw, lead, peer, zero);
    if (n_blocks == 1 && !carried) {
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            res[i] = acc[i];
    } else {
#pragma unroll
        for (int i = 0; i < DW_ACC; ++i)
            res[i] = __fadd_rn(res[i], acc[i]);
    }

    if constexpr (kCarry) {
        if (!final_store) {
            // Not the last row chunk: keep the unrounded FP32 fold for the next call.
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int v = v0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
                if (v < Vt) {
                    float *row = carry + static_cast<int64_t>(v) * ld_carry;
#pragma unroll
                    for (int j = 0; j < DW_ACC / 4; ++j) {
                        const int d = d0 + 8 * j + 2 * q;
                        if (d < D)
                            *reinterpret_cast<float2 *>(row + d) =
                                make_float2(res[j * 4 + h * 2], res[j * 4 + h * 2 + 1]);
                    }
                }
            }
            return;
        }
    }
    // Epilogue: thread (warp w, lane l) holds vocabulary rows 16 w + l/4 (+8) and, per
    // 8-column group j, hidden columns 8 j + 2 (l % 4) + {0, 1}. One BF16 rounding (RNE).
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int v = v0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
        if (v < Vt) {
            nv_bfloat16 *row = out + static_cast<int64_t>(v) * ld_out;
#pragma unroll
            for (int j = 0; j < DW_ACC / 4; ++j) {
                const int d = d0 + 8 * j + 2 * q;
                if (d < D) {  // D is even, so the column pair is whole
                    __nv_bfloat162 pair;
                    pair.x = __float2bfloat16_rn(res[j * 4 + h * 2]);
                    pair.y = __float2bfloat16_rn(res[j * 4 + h * 2 + 1]);
                    *reinterpret_cast<__nv_bfloat162 *>(row + d) = pair;
                }
            }
        }
    }
}

// Row-major rows x cols BF16 with row pitch ld elements, read MN-major: boxes of 64 columns
// (one 128-byte swizzle row) x box_rows rows, 128-byte swizzle.
void encode_mn_sw128(CUtensorMap *map, const void *ptr, uint64_t rows, uint64_t cols, uint64_t ld,
                     uint32_t box_rows) {
    const uint64_t size[2] = {cols, rows};
    const uint64_t stride[1] = {ld * sizeof(nv_bfloat16)};
    const uint32_t box[2] = {static_cast<uint32_t>(DW_MN_BOX), box_rows};
    const uint32_t elem[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), size, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed for the softcap dW kernel: ",
                static_cast<int>(res));
}

} // namespace

// out[Vt, D] (BF16, rows contiguous) = BF16(dW) for one vocabulary tile, where
// dW = sum over 256-row blocks of dx[block, :Vt]^T @ x[block, :] (FP32 fold, see top).
// dx: [>= n_rows, >= Vt] BF16, x: [>= n_rows, D] BF16, both row-major (unit column stride)
// with a row pitch that is a multiple of 8 elements (TMA), read in place. Only the first
// n_rows rows and the first Vt columns of dx are read.
// Row-chunked use (bounded scratch): carry is an FP32 [>= Vt, D] row-major buffer; carry_in
// continues the fold from it, final_store = false stores the FP32 fold to it instead of out.
// A non-final chunk must hold a whole number of 256-row blocks.
torch::Tensor softcap_dw_wgmma_sm90(torch::Tensor dx, torch::Tensor x, torch::Tensor out,
                                    int64_t n_rows, c10::optional<torch::Tensor> carry,
                                    bool carry_in, bool final_store) {
    TORCH_CHECK(dx.is_cuda() && x.is_cuda() && out.is_cuda(),
                "softcap dW operands must be CUDA tensors");
    TORCH_CHECK(x.device() == dx.device() && out.device() == dx.device(),
                "softcap dW operands must share a device");
    c10::cuda::CUDAGuard device_guard(dx.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(dx.get_device())->major == 9,
                "softcap dW WGMMA kernel requires SM90");
    TORCH_CHECK(dx.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 &&
                    out.scalar_type() == at::kBFloat16,
                "softcap dW operands and output must be bfloat16");
    TORCH_CHECK(dx.dim() == 2 && x.dim() == 2 && out.dim() == 2,
                "softcap dW operands must be 2-D");
    const int64_t Vt = out.size(0);
    const int64_t D = out.size(1);
    TORCH_CHECK(n_rows >= 0 && n_rows <= dx.size(0) && n_rows <= x.size(0),
                "n_rows exceeds the dW operand rows");
    TORCH_CHECK(n_rows <= INT_MAX - DW_ROWS, "too many rows for the softcap dW kernel");
    TORCH_CHECK(Vt <= dx.size(1), "output has more vocabulary rows than dx has columns");
    TORCH_CHECK(x.size(1) == D, "x columns must equal the hidden size");
    TORCH_CHECK(Vt <= INT_MAX - 2 * DW_BV && D <= INT_MAX - DW_BD, "dW tile too large");
    TORCH_CHECK(D % 2 == 0, "softcap dW kernel stores BF16 column pairs; D must be even");
    if (Vt == 0 || D == 0)
        return out;
    TORCH_CHECK(out.stride(1) == 1 && out.stride(0) >= D && out.stride(0) % 2 == 0,
                "dW output rows must be contiguous with an even pitch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0,
                "dW output must be 4-byte aligned");
    const bool chunked = carry_in || !final_store;
    float *carry_ptr = nullptr;
    int64_t ld_carry = 0;
    if (chunked) {
        TORCH_CHECK(carry.has_value() && carry->defined(),
                    "carry_in / final_store=False need an FP32 carry buffer");
        const torch::Tensor &c = *carry;
        TORCH_CHECK(c.is_cuda() && c.device() == dx.device(), "carry must be on the operand device");
        TORCH_CHECK(c.scalar_type() == at::kFloat && c.dim() == 2, "carry must be a 2-D FP32 tensor");
        TORCH_CHECK(c.size(0) >= Vt && c.size(1) == D, "carry must be [>= Vt, D]");
        TORCH_CHECK(c.stride(1) == 1 && c.stride(0) >= D && c.stride(0) % 2 == 0,
                    "carry rows must be contiguous with an even pitch");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(c.data_ptr()) % 8 == 0,
                    "carry must be 8-byte aligned");
        TORCH_CHECK(n_rows > 0, "a row-chunked dW call needs at least one row");
        TORCH_CHECK(final_store || n_rows % DW_ROWS == 0,
                    "a non-final row chunk must hold whole 256-row blocks");
        carry_ptr = c.data_ptr<float>();
        ld_carry = c.stride(0);
    }
    if (n_rows == 0) {
        out.zero_();
        return out;
    }
    TORCH_CHECK(dx.stride(1) == 1 && x.stride(1) == 1,
                "dW operands must be row-major (unit vocabulary / hidden stride)");
    TORCH_CHECK(dx.stride(0) >= Vt && x.stride(0) >= D,
                "dW operand row pitch must cover the read columns");
    TORCH_CHECK(dx.stride(0) % 8 == 0 && x.stride(0) % 8 == 0,
                "dW operand row pitch must be a multiple of 16 bytes (TMA)");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(dx.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "TMA operands require 16-byte-aligned storage");

    const int N = static_cast<int>(n_rows);
    CUtensorMap a_map, b_map;
    encode_mn_sw128(&a_map, dx.data_ptr(), N, Vt, dx.stride(0), DW_BK);
    encode_mn_sw128(&b_map, x.data_ptr(), N, D, x.stride(0), DW_HALF_K);

    const int n_blocks = (N + DW_ROWS - 1) / DW_ROWS;
    const int last_rows = N - (n_blocks - 1) * DW_ROWS;
    const bool tail = (((last_rows + 31) / 32) & 1) != 0;
    auto kernel = chunked ? (tail ? softcap_dw_wgmma_sm90_kernel<true, true>
                                  : softcap_dw_wgmma_sm90_kernel<false, true>)
                          : (tail ? softcap_dw_wgmma_sm90_kernel<true, false>
                                  : softcap_dw_wgmma_sm90_kernel<false, false>);
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DW_SMEM));
    const int num_v = static_cast<int>((Vt + DW_BV - 1) / DW_BV);
    const int num_d = static_cast<int>((D + DW_BD - 1) / DW_BD);
    // One cluster per vocabulary tile pair and hidden block (__cluster_dims__(2, 1, 1)).
    const int64_t blocks = static_cast<int64_t>(DW_CLUSTER) * ((num_v + 1) / 2) * num_d;
    TORCH_CHECK(blocks <= INT_MAX, "softcap dW grid too large");
    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<static_cast<unsigned>(blocks), DW_THREADS, DW_SMEM, stream>>>(
        a_map, b_map, reinterpret_cast<nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), out.stride(0),
        N, static_cast<int>(D), static_cast<int>(Vt), num_v, num_d, /*acc_zero=*/0.0f, carry_ptr,
        ld_carry, carry_in ? 1 : 0, final_store ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
