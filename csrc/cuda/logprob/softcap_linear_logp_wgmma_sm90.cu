// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Hopper (SM90) WGMMA forward for the Muse soft-capped LM-head selected log-prob.
//
// Same reduction contract as fused_softcap_linear_logp_sm90 (contract
// lm-head-softcap-logprob-bf16-target-excluded-v3, SM90 scope); only the GEMM
// engine changes:
//   * projection: one FP32 accumulator per (row, column), a K-ascending chain of
//     BF16 k16 tensor-core steps that starts from +0 (wgmma.m64n256k16 here,
//     mma.sync.m16n8k16 in the original kernel; both are the SM90 k16 step,
//     verified bitwise by the lmhead_logp probe and the contract gates). No
//     split-K; the tile shape, raster and launch never depend on N.
//   * epilogue (bit-relevant, unchanged): BF16 store of the projection, then the
//     multiplier, /cap, tanh and *cap each end with a BF16 store; per canonical
//     128-column tile the max (fmaxf), the target-excluded shifted exp sum with the
//     half-pairing tree inside each 64-column subtile (32,16,8,4,2,1), the two
//     subtiles folded in ascending order, and the target score.
// CTA = 1 producer warpgroup (TMA) + 2 consumer warpgroups; CTA tile 128 rows x
// 256 vocabulary columns (two canonical tiles) x 64 K per stage, 128B swizzle.
// Tokens only move along M: tile position never changes a row's arithmetic.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <torch/extension.h>

#include "softcap_target_ids.cuh"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

std::vector<torch::Tensor> merge_softcap_linear_logp_sm90(
    torch::Tensor part_max, torch::Tensor part_sum, torch::Tensor part_zt);

namespace {

constexpr int SW_BM = 128;               // rows per CTA (2 consumer warpgroups x m64)
constexpr int SW_BN = 256;               // vocabulary columns per CTA (2 canonical tiles)
constexpr int SW_BK = 64;                // K elements per stage = one 128-byte swizzle row
constexpr int SW_STAGES = 4;
constexpr int SW_THREADS = 384;          // producer WG + 2 consumer WGs
constexpr int SW_CANON = 128;            // canonical vocabulary tile (contract)
constexpr int SW_SUB = 64;               // internal subtile (contract)
constexpr int SW_GROUP_M = 16;           // raster group (performance only)
constexpr int SW_A_BYTES = SW_BM * SW_BK * 2;
constexpr int SW_B_BYTES = SW_BN * SW_BK * 2;

// Fast epilogue (bit-identical to softcap_chain on its domain; device gate:
// softcap_wgmma_epilogue_selftest_sm90).
//  * /cap -> *rn32(1/cap): bf16(rn32(s / 20)) == bf16(rn32(s * 0x1.99999ap-5)) for every
//    non-NaN BF16 s (the product differs before the BF16 store, never after it). The host
//    requires softcap == 20.
//  * bf16(tanhf(x)) for BF16 x: |x| < 2^-4 (bits 0x3D80) gives x, |x| >= 4 (0x4080) gives 1,
//    and the 768 magnitudes in between come from a shared-memory table that each CTA fills with
//    the very same expression. tanhf takes the magnitude and ORs the sign back, so one sign is
//    stored; entry SPAN (x = 4) is 1 and serves every larger magnitude (and +inf).
//  * A warp whose accumulators include one that does not round to a finite BF16 (inf / NaN,
//    |acc| >= 2^127 here) runs the original exact epilogue, so NaN never enters the fast path.
constexpr float SW_INV_CAP = 0x1.99999ap-5f;  // rn32(1 / 20)
constexpr uint32_t SW_TANH_LO = 0x3D80u;
constexpr uint32_t SW_TANH_SPAN = 0x4080u - SW_TANH_LO;
constexpr int SW_LUT_BYTES = ((SW_TANH_SPAN + 1) * 4 + 127) / 128 * 128;
constexpr float SW_FAST_ACC_BOUND = 0x1p127f;
constexpr int SW_SMEM =
    SW_STAGES * (SW_A_BYTES + SW_B_BYTES) + 2 * SW_STAGES * 8 + SW_LUT_BYTES + 1024;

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

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int x, int y,
                                            uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
        "l"(map), "r"(x), "r"(y), "r"(bar)
        : "memory");
}

// K-major operand, 128-byte swizzle: rows of 64 BF16, 8-row core groups 1024 B apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(1) << 16;           // leading byte offset (unused when swizzled)
    d |= static_cast<uint64_t>(1024 >> 4) << 32;   // stride byte offset
    d |= static_cast<uint64_t>(1) << 62;           // SWIZZLE_128B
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

__device__ __forceinline__ void wgmma_m64n256k16(float (&d)[128], uint64_t desc_a,
                                                 uint64_t desc_b) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
        "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
        "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
        "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
        "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
        "%84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
        "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, "
        "%108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127"
        "}, "
        "%128, %129, p, 1, 1, 0, 0;\n"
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
          "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]),
          "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]),
          "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]),
          "+f"(d[126]), "+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(1));
}

__device__ __forceinline__ float softcap_chain(float acc, float multiplier, float cap) {
    // Five model stores: projection, *multiplier, /cap, tanh, *cap (contract v3).
    float v = __bfloat162float(__float2bfloat16_rn(acc));
    v = __bfloat162float(__float2bfloat16_rn(__fmul_rn(v, multiplier)));
    v = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(v, cap)));
    v = __bfloat162float(__float2bfloat16_rn(tanhf(v)));
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(v, cap)));
}

// Entry i = float bits of bf16(tanhf(x)) for x with BF16 bits SW_TANH_LO + i.
__device__ __forceinline__ void fill_tanh_table(uint32_t *table, int first, int step) {
    for (int i = first; i <= static_cast<int>(SW_TANH_SPAN); i += step) {
        const float x = __uint_as_float((SW_TANH_LO + static_cast<uint32_t>(i)) << 16);
        table[i] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(tanhf(x))))
                   << 16;
    }
}

// Paired round-to-nearest-even FP32 -> BF16 (one F2FP): lo in bits 0-15, hi in bits 16-31.
// Equal to two __float2bfloat16_rn per lane (device gate softcap_pack_selftest_kernel).
__device__ __forceinline__ uint32_t cvt_bf16x2_rn(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ float bf16x2_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16x2_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// bf16(tanhf(n)) for a BF16-valued, non-NaN n. Below SW_TANH_LO the index wraps and clamps to
// the entry 1, and min() keeps |n| (< 1); inside the table bf16(tanhf(x)) <= x, so min() keeps
// the entry; from 4 on the clamp entry is 1 <= |n|. The sign comes from n.
__device__ __forceinline__ float tanh_bf16_fast(float n, const uint32_t *table) {
    const uint32_t bits = __float_as_uint(n);
    const uint32_t mag = bits & 0x7fffffffu;
    // Byte offset of entry (mag >> 16) - SW_TANH_LO, clamped to entry SW_TANH_SPAN.
    const uint32_t off = min((mag >> 14) - (SW_TANH_LO << 2), SW_TANH_SPAN << 2);
    const uint32_t entry =
        *reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(table) + off);
    return __uint_as_float(min(mag, entry) | (bits & 0x80000000u));
}

// The five model stores for two adjacent columns, from their paired first store (the rounded
// projections, as packed BF16 bits): two roundings per F2FP. Equal to softcap_chain on each
// lane when both projections are finite.
__device__ __forceinline__ float2 softcap_pair_fast(uint32_t proj, float multiplier, float cap,
                                                    const uint32_t *table) {
    uint32_t r = cvt_bf16x2_rn(__fmul_rn(bf16x2_lo(proj), multiplier),
                               __fmul_rn(bf16x2_hi(proj), multiplier));
    r = cvt_bf16x2_rn(__fmul_rn(bf16x2_lo(r), SW_INV_CAP), __fmul_rn(bf16x2_hi(r), SW_INV_CAP));
    const float t0 = tanh_bf16_fast(bf16x2_lo(r), table);
    const float t1 = tanh_bf16_fast(bf16x2_hi(r), table);
    r = cvt_bf16x2_rn(__fmul_rn(t0, cap), __fmul_rn(t1, cap));
    return make_float2(bf16x2_lo(r), bf16x2_hi(r));
}

// Branch-free target handling for column offset K of this lane: one compare selects the target
// score (mine = z) and excludes its exponential (e = +0, as in subtile_exact).
__device__ __forceinline__ void exclude_target(int d, int k, float ex, float z, float &e,
                                               float &mine) {
    asm("{\n"
        ".reg .pred p;\n"
        "setp.eq.s32 p, %2, %3;\n"
        "selp.f32 %0, 0f00000000, %4, p;\n"
        "selp.f32 %1, %5, %1, p;\n"
        "}"
        : "=f"(e), "+f"(mine)
        : "r"(d), "r"(k), "f"(ex), "f"(z));
}

// Thread (warp w, lane l) of a consumer warpgroup holds rows 16 w + l/4 (+8 for h = 1) and, per
// 8-column group j, columns 8 j + 2 (l % 4) + {0, 1}: acc[4 j + 2 h + b].
struct SubtileArgs {
    int col_sub, q, quad_base, row, tgt, V;
    bool row_ok;
    float multiplier, cap;
};

// Original epilogue of one 64-column subtile: per-column col < V checks and the exact chain.
template <bool kSaveProj>
__device__ __forceinline__ void subtile_exact(const float (&acc)[128], const int jbase,
                                              const int h, const SubtileArgs &s,
                                              nv_bfloat16 *__restrict__ projection,
                                              float &canon_max, float &canon_sum,
                                              float &target_z) {
    constexpr unsigned FULL = 0xffffffffu;
    float z[16];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int j = jbase + jj;
            const int col = s.col_sub + 8 * jj + 2 * s.q + b;
            const float a = acc[j * 4 + h * 2 + b];
            float v = -CUDART_INF_F;
            if (col < s.V) {
                if (kSaveProj && s.row_ok)
                    projection[static_cast<int64_t>(s.row) * s.V + col] = __float2bfloat16_rn(a);
                v = softcap_chain(a, s.multiplier, s.cap);
            }
            z[jj * 2 + b] = v;
        }
    }
    // Target score: owner lane of the quad, selected without dynamic indexing.
    const int toff = s.tgt - s.col_sub;
    const bool owns = toff >= 0 && toff < SW_SUB;
    const int tj = (toff >> 3) & 7;
    const int tb = toff & 1;
    const int tq = (toff >> 1) & 3;
    float mine = 0.0f;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            mine = (jj == tj && b == tb) ? z[jj * 2 + b] : mine;
    const float got = __shfl_sync(FULL, mine, s.quad_base + tq);
    if (owns)
        target_z = got;

    float m = z[0];
#pragma unroll
    for (int i = 1; i < 16; ++i)
        m = fmaxf(m, z[i]);
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 1));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 2));
    const float new_max = fmaxf(canon_max, m);

    // Target-excluded exp terms, then the contract's half-pairing tree:
    // c+32, c+16, c+8 inside the thread; c+4, c+2 across the quad; c+1.
    float e[16];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int col = s.col_sub + 8 * jj + 2 * s.q + b;
            e[jj * 2 + b] = (col < s.V && col != s.tgt) ? expf(__fsub_rn(z[jj * 2 + b], new_max))
                                                        : 0.0f;
        }
    float s0[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        float l1[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
            l1[jj] = __fadd_rn(e[jj * 2 + b], e[(jj + 4) * 2 + b]);
        const float l2a = __fadd_rn(l1[0], l1[2]);
        const float l2b = __fadd_rn(l1[1], l1[3]);
        float l3 = __fadd_rn(l2a, l2b);
        l3 = __fadd_rn(l3, __shfl_xor_sync(FULL, l3, 2));
        l3 = __fadd_rn(l3, __shfl_xor_sync(FULL, l3, 1));
        s0[b] = l3;
    }
    const float tile_sum = new_max != -CUDART_INF_F ? __fadd_rn(s0[0], s0[1]) : 0.0f;
    canon_sum = __fadd_rn(__fmul_rn(canon_sum, expf(__fsub_rn(canon_max, new_max))), tile_sum);
    canon_max = new_max;
}

// Same arithmetic for a full subtile (col_sub + 64 <= V) whose warp has only finite
// projections: no per-column checks, paired roundings, the multiply by rn32(1/cap) and the tanh
// table. The max, the exponentials, the tree and the fold are those of subtile_exact; the target
// column is found from one lane-relative offset (d == 8 jj + b) that also excludes it.
template <bool kSaveProj>
__device__ __forceinline__ void subtile_fast(const float (&acc)[128], const int jbase,
                                             const int h, const SubtileArgs &s,
                                             const uint32_t *table,
                                             nv_bfloat16 *__restrict__ projection,
                                             float &canon_max, float &canon_sum,
                                             float &target_z) {
    constexpr unsigned FULL = 0xffffffffu;
    float z[16];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        const int j = jbase + jj;
        const uint32_t proj = cvt_bf16x2_rn(acc[j * 4 + h * 2 + 0], acc[j * 4 + h * 2 + 1]);
        if (kSaveProj && s.row_ok) {
            const int64_t at = static_cast<int64_t>(s.row) * s.V + s.col_sub + 8 * jj + 2 * s.q;
            auto *out = reinterpret_cast<unsigned short *>(projection);
            out[at] = static_cast<unsigned short>(proj & 0xffffu);
            out[at + 1] = static_cast<unsigned short>(proj >> 16);
        }
        const float2 v = softcap_pair_fast(proj, s.multiplier, s.cap, table);
        z[jj * 2 + 0] = v.x;
        z[jj * 2 + 1] = v.y;
    }
    float m = z[0];
#pragma unroll
    for (int i = 1; i < 16; ++i)
        m = fmaxf(m, z[i]);
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 1));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 2));
    const float new_max = fmaxf(canon_max, m);

    // Every z is finite here, so each exponential is computed and the target's is replaced by
    // +0 with a select; the same compare picks this lane's target score.
    const int toff = s.tgt - s.col_sub;
    const bool owns = toff >= 0 && toff < SW_SUB;
    const int tq = (toff >> 1) & 3;
    const int d = toff - 2 * s.q;  // == 8 jj + b exactly at this lane's target column
    float mine = 0.0f;
    float e[16];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
        for (int b = 0; b < 2; ++b)
            exclude_target(d, 8 * jj + b, expf(__fsub_rn(z[jj * 2 + b], new_max)), z[jj * 2 + b],
                           e[jj * 2 + b], mine);
    }
    const float got = __shfl_sync(FULL, mine, s.quad_base + tq);
    if (owns)
        target_z = got;
    float s0[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        float l1[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
            l1[jj] = __fadd_rn(e[jj * 2 + b], e[(jj + 4) * 2 + b]);
        const float l2a = __fadd_rn(l1[0], l1[2]);
        const float l2b = __fadd_rn(l1[1], l1[3]);
        float l3 = __fadd_rn(l2a, l2b);
        l3 = __fadd_rn(l3, __shfl_xor_sync(FULL, l3, 2));
        l3 = __fadd_rn(l3, __shfl_xor_sync(FULL, l3, 1));
        s0[b] = l3;
    }
    const float tile_sum = new_max != -CUDART_INF_F ? __fadd_rn(s0[0], s0[1]) : 0.0f;
    canon_sum = __fadd_rn(__fmul_rn(canon_sum, expf(__fsub_rn(canon_max, new_max))), tile_sum);
    canon_max = new_max;
}

// kTail: D % 64 == 32 adds one two-step block (test widths). Separate instantiation so the
// D % 64 == 0 kernel keeps its wgmma pipeline unserialized. kSaveProj: also store the BF16
// projection (the cache for the backward); a template so the default path has no store branch.
// kProjOnly (softcap_projection_wgmma_sm90, the bounded backward's projection recompute): the
// same mainloop, tile and K-ascending chain; the epilogue only stores bf16(acc) to
// projection[row * V + col] (the kSaveProj store's words), no softcap, exp or partials.
template <bool kTail, bool kSaveProj, bool kProjOnly = false>
__global__ void __launch_bounds__(SW_THREADS, 1) softcap_linear_logp_wgmma_sm90_kernel(
    const __grid_constant__ CUtensorMap h_map, const __grid_constant__ CUtensorMap w_map,
    const int *__restrict__ target, float *__restrict__ part_max, float *__restrict__ part_sum,
    float *__restrict__ part_zt, nv_bfloat16 *__restrict__ projection, int N, int D, int V,
    int num_m, int num_n, float multiplier, float cap) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = smem_u32(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sA = base;
    const uint32_t sB = base + SW_STAGES * SW_A_BYTES;
    const uint32_t full = sB + SW_STAGES * SW_B_BYTES;
    const uint32_t empty = full + SW_STAGES * 8;
    uint32_t *tanh_table = reinterpret_cast<uint32_t *>(smem_raw + (empty + SW_STAGES * 8 - raw));

    // Grouped raster (performance only): GROUP_M row blocks share each W tile in L2.
    const int pid = blockIdx.x;
    const int per_group = SW_GROUP_M * num_n;
    const int first_m = (pid / per_group) * SW_GROUP_M;
    const int group_rows = min(num_m - first_m, SW_GROUP_M);
    const int in_group = pid % per_group;
    const int m_blk = first_m + in_group % group_rows;
    const int n_blk = in_group / group_rows;
    const int m0 = m_blk * SW_BM;
    const int n0 = n_blk * SW_BN;
    const int kb_count = (D + SW_BK - 1) / SW_BK;

    const int tid = threadIdx.x;
    const int wg = tid / 128;
    if (tid == 0) {
        for (int s = 0; s < SW_STAGES; ++s) {
            bar_init(full + 8 * s, 1);
            bar_init(empty + 8 * s, 2);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (tid == 0) {
            for (int kb = 0; kb < kb_count; ++kb) {
                const int s = kb % SW_STAGES;
                if (kb >= SW_STAGES)
                    bar_wait(empty + 8 * s, ((kb / SW_STAGES) + 1) & 1);
                bar_expect_tx(full + 8 * s, SW_A_BYTES + SW_B_BYTES);
                tma_load_2d(sA + s * SW_A_BYTES, &h_map, kb * SW_BK, m0, full + 8 * s);
                tma_load_2d(sB + s * SW_B_BYTES, &w_map, kb * SW_BK, n0, full + 8 * s);
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");

    // Fill the tanh table while the first TMA stages are in flight (consumers only; read after
    // the named barrier below).
    fill_tanh_table(tanh_table, tid - 128, 2 * 128);

    const int cw = wg - 1;                  // consumer warpgroup: rows [64 cw, 64 cw + 64)
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i)
        acc[i] = 0.0f;

    // Full 64-wide K blocks issue four k16 steps; a D % 64 == 32 tail issues two.
    // Either way every accumulator walks k16 steps in ascending K order.
    const int full_blocks = D / SW_BK;
    for (int kb = 0; kb < full_blocks; ++kb) {
        const int s = kb % SW_STAGES;
        bar_wait(full + 8 * s, (kb / SW_STAGES) & 1);
        const uint32_t a_tile = sA + s * SW_A_BYTES + cw * (64 * 128);
        const uint32_t b_tile = sB + s * SW_B_BYTES;
#pragma unroll
        for (int i = 0; i < 128; ++i)
            fence_reg(acc[i]);
        wgmma_fence();
        wgmma_m64n256k16(acc, desc_sw128(a_tile), desc_sw128(b_tile));
        wgmma_m64n256k16(acc, desc_sw128(a_tile + 32), desc_sw128(b_tile + 32));
        wgmma_m64n256k16(acc, desc_sw128(a_tile + 64), desc_sw128(b_tile + 64));
        wgmma_m64n256k16(acc, desc_sw128(a_tile + 96), desc_sw128(b_tile + 96));
        wgmma_commit();
#pragma unroll
        for (int i = 0; i < 128; ++i)
            fence_reg(acc[i]);
        wgmma_wait<1>();
        if (kb > 0 && (tid % 128) == 0)
            bar_arrive(empty + 8 * ((kb - 1) % SW_STAGES));
    }
    if constexpr (kTail) {
        const int kb = full_blocks;
        const int s = kb % SW_STAGES;
        bar_wait(full + 8 * s, (kb / SW_STAGES) & 1);
        const uint32_t a_tile = sA + s * SW_A_BYTES + cw * (64 * 128);
        const uint32_t b_tile = sB + s * SW_B_BYTES;
#pragma unroll
        for (int i = 0; i < 128; ++i)
            fence_reg(acc[i]);
        wgmma_fence();
        wgmma_m64n256k16(acc, desc_sw128(a_tile), desc_sw128(b_tile));
        wgmma_m64n256k16(acc, desc_sw128(a_tile + 32), desc_sw128(b_tile + 32));
        wgmma_commit();
#pragma unroll
        for (int i = 0; i < 128; ++i)
            fence_reg(acc[i]);
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < 128; ++i)
        fence_reg(acc[i]);

    // Both consumer warpgroups (256 threads) have filled their table entries.
    asm volatile("bar.sync 1, 256;" ::: "memory");

    // Epilogue. Thread (warp w, lane l) of this warpgroup holds rows
    // 16 w + l/4 (+8) and, per 8-column group j, columns 8 j + 2 (l % 4) + {0, 1}.
    const int lane = tid % 32;
    const int warp = (tid / 32) % 4;
    const int q = lane % 4;
    if constexpr (kProjOnly) {
        // One RN BF16 rounding per accumulator (as the kSaveProj store). Column pairs
        // (2q, 2q + 1) start even: with an even pitch V each pair is one bf16x2 store; an odd
        // pitch stores per element. TMA zero-fill rows / columns past N / V are not stored.
        const bool paired = (V & 1) == 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
            if (row >= N)
                continue;
            nv_bfloat16 *dst = projection + static_cast<int64_t>(row) * V;
#pragma unroll
            for (int j = 0; j < SW_BN / 8; ++j) {
                const int col = n0 + 8 * j + 2 * q;
                const float a0 = acc[j * 4 + h * 2];
                const float a1 = acc[j * 4 + h * 2 + 1];
                if (paired) {
                    if (col < V)
                        *reinterpret_cast<__nv_bfloat162 *>(dst + col) =
                            __halves2bfloat162(__float2bfloat16_rn(a0), __float2bfloat16_rn(a1));
                } else {
                    if (col < V)
                        dst[col] = __float2bfloat16_rn(a0);
                    if (col + 1 < V)
                        dst[col + 1] = __float2bfloat16_rn(a1);
                }
            }
        }
        return;
    }
    const int quad_base = lane & ~3;
    constexpr unsigned FULL = 0xffffffffu;
    // A warp runs the fast subtiles only if every accumulator of every lane rounds to a finite
    // BF16 projection (TMA zero fill rows and columns are 0). Warp-uniform, like every branch
    // below, so each shuffle has all 32 lanes.
    bool special = false;
#pragma unroll
    for (int i = 0; i < 128; ++i)
        special |= !(fabsf(acc[i]) < SW_FAST_ACC_BOUND);
    const bool warp_exact = __any_sync(FULL, special);
    // Rows past N are TMA zero fill: skip an 8-row half when it holds no real row.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (m0 + cw * 64 + warp * 16 + 8 * h >= N)
            continue;
        SubtileArgs sa;
        sa.row = m0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
        sa.row_ok = sa.row < N;
        sa.tgt = sa.row_ok ? target[sa.row] : -1;
        sa.q = q;
        sa.quad_base = quad_base;
        sa.V = V;
        sa.multiplier = multiplier;
        sa.cap = cap;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int canon_base = n0 + c * SW_CANON;
            if (canon_base < V) {
                float canon_max = -CUDART_INF_F;
                float canon_sum = 0.0f;
                float target_z = 0.0f;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    sa.col_sub = canon_base + sub * SW_SUB;
                    if (sa.col_sub < V) {
                        if (!warp_exact && sa.col_sub + SW_SUB <= V)
                            subtile_fast<kSaveProj>(acc, c * 16 + sub * 8, h, sa, tanh_table,
                                                    projection, canon_max, canon_sum, target_z);
                        else
                            subtile_exact<kSaveProj>(acc, c * 16 + sub * 8, h, sa, projection,
                                                     canon_max, canon_sum, target_z);
                    }
                }
                if (q == 0 && sa.row_ok) {
                    const int64_t index = static_cast<int64_t>(canon_base / SW_CANON) * N + sa.row;
                    part_max[index] = canon_max;
                    part_sum[index] = canon_sum;
                    part_zt[index] = target_z;
                }
            }
        }
    }
}

// Device gate for the fast epilogue (exhaustive over every input of each replaced step; it uses
// the production device functions). counts:
//   [0] bf16(x / cap) != bf16(x * rn32(1/cap)), non-NaN BF16 x            (must be 0)
//   [1] the same for NaN x                                     (information; never on the fast path)
//   [2] tanh_bf16_fast(x) != bf16(tanhf(x)), non-NaN BF16 x: identity range, table, saturation
//       and the sign taken from x                                            (must be 0)
//   [3] the same for NaN x                                     (information; never on the fast path)
//   [4] softcap_pair_fast != softcap_chain for every finite BF16 projection x (paired with -x)
//       and each multiplier                                                  (must be 0)
//   [5] bf16(tanhf(-x)) != -bf16(tanhf(x)), non-NaN x                        (must be 0)
__global__ void softcap_epilogue_selftest_kernel(const float *__restrict__ multipliers,
                                                 int n_mult, float cap,
                                                 unsigned long long *__restrict__ counts) {
    __shared__ uint32_t table[SW_TANH_SPAN + 1];
    fill_tanh_table(table, threadIdx.x, blockDim.x);
    __syncthreads();
    unsigned long long div_bad = 0, div_nan = 0, tanh_bad = 0, tanh_nan = 0, chain_bad = 0,
                       odd_bad = 0;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < 65536; b += gridDim.x * blockDim.x) {
        const float x = __uint_as_float(static_cast<uint32_t>(b) << 16);
        const bool nan = isnan(x);
        const unsigned short d_old = __bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(x, cap)));
        const unsigned short d_new =
            __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(x, SW_INV_CAP)));
        const unsigned short t_old = __bfloat16_as_ushort(__float2bfloat16_rn(tanhf(x)));
        const unsigned short t_new =
            __bfloat16_as_ushort(__float2bfloat16_rn(tanh_bf16_fast(x, table)));
        if (nan) {
            div_nan += d_old != d_new;
            tanh_nan += t_old != t_new;
            continue;
        }
        div_bad += d_old != d_new;
        tanh_bad += t_old != t_new;
        const unsigned short t_neg = __bfloat16_as_ushort(__float2bfloat16_rn(tanhf(-x)));
        odd_bad += t_neg != static_cast<unsigned short>(t_old ^ 0x8000u);
        if (isfinite(x)) {
            const uint32_t proj = cvt_bf16x2_rn(x, -x);
            for (int m = 0; m < n_mult; ++m) {
                const float2 fast = softcap_pair_fast(proj, multipliers[m], cap, table);
                const float e0 = softcap_chain(x, multipliers[m], cap);
                const float e1 = softcap_chain(-x, multipliers[m], cap);
                chain_bad += (__float_as_uint(fast.x) != __float_as_uint(e0)) +
                             (__float_as_uint(fast.y) != __float_as_uint(e1));
            }
        }
    }
    if (div_bad) atomicAdd(&counts[0], div_bad);
    if (div_nan) atomicAdd(&counts[1], div_nan);
    if (tanh_bad) atomicAdd(&counts[2], tanh_bad);
    if (tanh_nan) atomicAdd(&counts[3], tanh_nan);
    if (chain_bad) atomicAdd(&counts[4], chain_bad);
    if (odd_bad) atomicAdd(&counts[5], odd_bad);
}

// Paired rounding (F2FP) == two single roundings (F2F) for every FP32 bit pattern in both lanes.
// counts[0]: non-NaN mismatches (must be 0); counts[1]: NaN mismatches (information).
__global__ void softcap_pack_selftest_kernel(unsigned long long *__restrict__ counts) {
    unsigned long long bad = 0, bad_nan = 0;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t u = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         u < (1ull << 32); u += stride) {
        const float lo = __uint_as_float(static_cast<uint32_t>(u));
        const float hi = __uint_as_float(~static_cast<uint32_t>(u));
        const uint32_t p = cvt_bf16x2_rn(lo, hi);
        const bool lo_bad = (p & 0xffffu) != __bfloat16_as_ushort(__float2bfloat16_rn(lo));
        const bool hi_bad = (p >> 16) != __bfloat16_as_ushort(__float2bfloat16_rn(hi));
        if (lo_bad) {
            if (isnan(lo)) ++bad_nan; else ++bad;
        }
        if (hi_bad) {
            if (isnan(hi)) ++bad_nan; else ++bad;
        }
    }
    if (bad)
        atomicAdd(&counts[0], bad);
    if (bad_nan)
        atomicAdd(&counts[1], bad_nan);
}

void encode_sw128(CUtensorMap *map, const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
    const uint64_t size[2] = {cols, rows};
    const uint64_t stride[1] = {cols * sizeof(nv_bfloat16)};
    const uint32_t box[2] = {static_cast<uint32_t>(SW_BK), box_rows};
    const uint32_t elem[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), size, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed for the softcap WGMMA kernel: ",
                static_cast<int>(res));
}

} // namespace

// Same interface and outputs as fused_softcap_linear_logp_sm90 (bias-free only).
// Strict decode graphs (plan item 25): the sampled ids of a replayed decode step are range-checked
// on the device by the caller (an error flag read at the post-sampling sync), so the forward may
// narrow them on the device instead of the host read below. Off by default; the caller scopes it.
static std::atomic<bool> g_softcap_wgmma_device_targets{false};

void softcap_wgmma_set_device_targets(bool on) { g_softcap_wgmma_device_targets.store(on); }

std::vector<torch::Tensor> fused_softcap_linear_logp_wgmma_sm90_forward(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor target,
    torch::optional<torch::Tensor> bias, double output_multiplier, double softcap, bool partials_only,
    bool save_projection) {
#if defined(RL_KERNEL_USE_FAST_MATH)
    TORCH_CHECK(false, "softcap LM-head was built with fast math; rebuild with KERNEL_ALIGN_USE_FAST_MATH=0");
#endif
    TORCH_CHECK(!bias.has_value(), "the WGMMA softcap LM-head kernel is bias-free (Muse has no bias)");
    TORCH_CHECK(!save_projection || partials_only, "projection cache requires shard partials");
    TORCH_CHECK(hidden.is_cuda() && weight.is_cuda(), "hidden and weight must be CUDA tensors");
    TORCH_CHECK(weight.device() == hidden.device(), "lm_head_weight must be on the hidden device");
    c10::cuda::CUDAGuard device_guard(hidden.device());
    TORCH_CHECK(hidden.dim() == 2 && weight.dim() == 2, "hidden/weight must be 2-D tensors");
    TORCH_CHECK(hidden.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "hidden and weight must be bfloat16");
    TORCH_CHECK(at::cuda::getDeviceProperties(hidden.get_device())->major == 9,
                "softcap WGMMA kernel requires SM90");
    TORCH_CHECK(hidden.size(0) <= INT_MAX - 256 && hidden.size(1) <= INT_MAX &&
                    weight.size(0) <= 65535LL * SW_CANON,
                "dimensions exceed the supported launch range");
    const int N = hidden.size(0);
    const int D = hidden.size(1);
    const int V = weight.size(0);
    TORCH_CHECK(weight.size(1) == D, "hidden/weight hidden-dim mismatch");
    TORCH_CHECK(D > 0 && V > 0, "hidden dimension and vocab must be positive");
    TORCH_CHECK(D % 32 == 0, "D must be a multiple of 32 for the SM90 softcap kernel");
    TORCH_CHECK(target.dim() == 1 && target.numel() == N, "target must have one id per token");
    TORCH_CHECK(target.scalar_type() == at::kInt || target.scalar_type() == at::kLong,
                "target must be int32 or int64");
    TORCH_CHECK(target.device() == hidden.device(), "target must be on the hidden device");
    TORCH_CHECK(std::isfinite(output_multiplier) && std::abs(output_multiplier) <= 0x1.fffffep+127,
                "output multiplier must be finite and in float32 range");
    TORCH_CHECK(softcap == 20.0, "Muse LM-head requires softcap=20.0, got ", softcap);

    auto opts_f = hidden.options().dtype(torch::kFloat);
    const int n_tiles = (V + SW_CANON - 1) / SW_CANON;
    torch::Tensor projection;
    if (save_projection)
        projection = torch::empty({N, V}, hidden.options());
    if (N == 0) {
        if (save_projection)
            return {torch::empty({n_tiles, 0}, opts_f), torch::empty({n_tiles, 0}, opts_f),
                    torch::empty({n_tiles, 0}, opts_f), projection};
        if (partials_only)
            return {torch::empty({n_tiles, 0}, opts_f), torch::empty({n_tiles, 0}, opts_f),
                    torch::empty({n_tiles, 0}, opts_f)};
        return {torch::empty({0}, opts_f), torch::empty({0}, opts_f)};
    }
    TORCH_CHECK(hidden.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(hidden.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "TMA inputs require 16-byte-aligned storage");

    const int min_id = partials_only ? -1 : 0;
    torch::Tensor target_i;
    if (!softcap_stream_is_capturing() && !g_softcap_wgmma_device_targets.load()) {
        // Eager: host range check (ValueError contract), then narrow.
        const int64_t target_min = N == 1 ? target.item<int64_t>() : target.min().item<int64_t>();
        const int64_t target_max = N == 1 ? target_min : target.max().item<int64_t>();
        TORCH_CHECK(target_min >= min_id && target_max < V, "target_ids out of range: expected [",
                    min_id, ", ", V - 1, "], got [", target_min, ", ", target_max, "]");
        target_i = target.to(torch::kInt32).contiguous();
    } else {
        // Graph capture: no host sync; out-of-range ids saturate to -2 on the device.
        target_i = softcap_narrow_target_ids_on_device(target, min_id, V);
    }

    CUtensorMap h_map, w_map;
    encode_sw128(&h_map, hidden.data_ptr(), N, D, SW_BM);
    encode_sw128(&w_map, weight.data_ptr(), V, D, SW_BN);

    auto part_max = torch::empty({n_tiles, N}, opts_f);
    auto part_sum = torch::empty({n_tiles, N}, opts_f);
    auto part_zt = torch::empty({n_tiles, N}, opts_f);

    const bool tail = D % SW_BK != 0;
    auto kernel = tail ? (save_projection ? softcap_linear_logp_wgmma_sm90_kernel<true, true>
                                          : softcap_linear_logp_wgmma_sm90_kernel<true, false>)
                       : (save_projection ? softcap_linear_logp_wgmma_sm90_kernel<false, true>
                                          : softcap_linear_logp_wgmma_sm90_kernel<false, false>);
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SW_SMEM));
    const int num_m = (N + SW_BM - 1) / SW_BM;
    const int num_n = (V + SW_BN - 1) / SW_BN;
    const int64_t blocks = static_cast<int64_t>(num_m) * num_n;
    TORCH_CHECK(blocks <= INT_MAX, "softcap WGMMA grid too large");
    kernel<<<static_cast<unsigned>(blocks), SW_THREADS, SW_SMEM, at::cuda::getCurrentCUDAStream()>>>(
        h_map, w_map, target_i.data_ptr<int>(), part_max.data_ptr<float>(),
        part_sum.data_ptr<float>(), part_zt.data_ptr<float>(),
        save_projection ? reinterpret_cast<nv_bfloat16 *>(projection.data_ptr<at::BFloat16>())
                        : nullptr,
        N, D, V, num_m, num_n, static_cast<float>(output_multiplier), static_cast<float>(softcap));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (save_projection)
        return {part_max, part_sum, part_zt, projection};
    if (partials_only)
        return {part_max, part_sum, part_zt};
    return merge_softcap_linear_logp_sm90(part_max, part_sum, part_zt);
}

// Exhaustive device gate of the fast epilogue (see softcap_epilogue_selftest_kernel and
// softcap_pack_selftest_kernel). Returns int64 counts on the CPU:
// [div, div_nan_info, tanh, tanh_nan_info, chain, tanh_odd, pack, pack_nan_info].
torch::Tensor softcap_wgmma_epilogue_selftest_sm90(std::vector<double> multipliers,
                                                   double softcap) {
    TORCH_CHECK(softcap == 20.0, "the fast epilogue is defined for softcap=20.0 only");
    const int device = at::cuda::current_device();
    TORCH_CHECK(at::cuda::getDeviceProperties(device)->major == 9,
                "softcap WGMMA epilogue self-test requires SM90");
    for (double m : multipliers)
        TORCH_CHECK(std::isfinite(m) && std::abs(m) <= 0x1.fffffep+127,
                    "multipliers must be finite float32 values");
    auto opts = torch::TensorOptions().device(torch::kCUDA, device);
    std::vector<float> mult_f(multipliers.begin(), multipliers.end());
    auto mult = torch::from_blob(mult_f.data(), {static_cast<int64_t>(mult_f.size())},
                                 torch::kFloat)
                    .to(opts.dtype(torch::kFloat));
    auto counts = torch::zeros({8}, opts.dtype(torch::kLong));
    auto *c = reinterpret_cast<unsigned long long *>(counts.data_ptr<int64_t>());
    auto stream = at::cuda::getCurrentCUDAStream();
    softcap_epilogue_selftest_kernel<<<64, 256, 0, stream>>>(
        mult.data_ptr<float>(), static_cast<int>(mult_f.size()), static_cast<float>(softcap), c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int sms = at::cuda::getDeviceProperties(device)->multiProcessorCount;
    softcap_pack_selftest_kernel<<<sms * 8, 256, 0, stream>>>(c + 6);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts.cpu();
}

// out[N, Vt] = the BF16 projection hidden[N, D] @ w_tile[Vt, D]^T on the forward's TMA + WGMMA
// engine (kProjOnly): per element the forward's FP32 accumulator (K-ascending k16 steps), one RN
// BF16 store, i.e. the words save_projection caches. w_tile is a vocabulary slice weight[v0:v1]
// (rows contiguous). No host sync (graph-capturable). Bounded backward scratch: called on
// [row chunk, vocabulary slice] blocks.
torch::Tensor softcap_projection_wgmma_sm90(torch::Tensor hidden, torch::Tensor w_tile,
                                            torch::Tensor out) {
#if defined(RL_KERNEL_USE_FAST_MATH)
    TORCH_CHECK(false, "softcap LM-head was built with fast math; rebuild with KERNEL_ALIGN_USE_FAST_MATH=0");
#endif
    TORCH_CHECK(hidden.is_cuda() && w_tile.is_cuda() && out.is_cuda(),
                "softcap projection operands must be CUDA tensors");
    TORCH_CHECK(w_tile.device() == hidden.device() && out.device() == hidden.device(),
                "softcap projection operands must share a device");
    c10::cuda::CUDAGuard device_guard(hidden.device());
    TORCH_CHECK(hidden.dim() == 2 && w_tile.dim() == 2 && out.dim() == 2,
                "softcap projection operands must be 2-D");
    TORCH_CHECK(hidden.scalar_type() == at::kBFloat16 && w_tile.scalar_type() == at::kBFloat16 &&
                    out.scalar_type() == at::kBFloat16,
                "softcap projection operands and output must be bfloat16");
    TORCH_CHECK(at::cuda::getDeviceProperties(hidden.get_device())->major == 9,
                "softcap projection WGMMA kernel requires SM90");
    TORCH_CHECK(hidden.size(0) <= INT_MAX - 256 && hidden.size(1) <= INT_MAX &&
                    w_tile.size(0) <= INT_MAX - SW_BN,
                "dimensions exceed the supported launch range");
    const int N = hidden.size(0);
    const int D = hidden.size(1);
    const int V = w_tile.size(0);
    TORCH_CHECK(w_tile.size(1) == D, "hidden/w_tile hidden-dim mismatch");
    TORCH_CHECK(out.size(0) == N && out.size(1) == V, "out must be [hidden rows, w_tile rows]");
    TORCH_CHECK(D > 0 && D % 32 == 0, "D must be a positive multiple of 32 for the SM90 kernel");
    if (N == 0 || V == 0)
        return out;
    TORCH_CHECK(hidden.is_contiguous() && w_tile.is_contiguous() && out.is_contiguous(),
                "softcap projection operands and output must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(hidden.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(w_tile.data_ptr()) % 16 == 0,
                "TMA inputs require 16-byte-aligned storage");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0,
                "projection output must be 4-byte aligned (bf16x2 stores)");

    CUtensorMap h_map, w_map;
    encode_sw128(&h_map, hidden.data_ptr(), N, D, SW_BM);
    encode_sw128(&w_map, w_tile.data_ptr(), V, D, SW_BN);

    const bool tail = D % SW_BK != 0;
    auto kernel = tail ? softcap_linear_logp_wgmma_sm90_kernel<true, false, true>
                       : softcap_linear_logp_wgmma_sm90_kernel<false, false, true>;
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SW_SMEM));
    const int num_m = (N + SW_BM - 1) / SW_BM;
    const int num_n = (V + SW_BN - 1) / SW_BN;
    const int64_t blocks = static_cast<int64_t>(num_m) * num_n;
    TORCH_CHECK(blocks <= INT_MAX, "softcap projection WGMMA grid too large");
    kernel<<<static_cast<unsigned>(blocks), SW_THREADS, SW_SMEM, at::cuda::getCurrentCUDAStream()>>>(
        h_map, w_map, /*target=*/nullptr, /*part_max=*/nullptr, /*part_sum=*/nullptr,
        /*part_zt=*/nullptr, reinterpret_cast<nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), N, D,
        V, num_m, num_n, /*multiplier=*/1.0f, /*cap=*/20.0f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
