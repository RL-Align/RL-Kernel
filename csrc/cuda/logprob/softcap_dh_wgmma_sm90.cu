// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Hopper (SM90) TMA + WGMMA hidden gradient for the Muse soft-capped LM-head backward.
//
// Contract lm-head-softcap-logprob-bf16-target-excluded-v3 (SM90 scope), dHidden part:
//   gh[t, d] = FP32 sum over 16384-column vocabulary tiles in ascending tile order, starting
//   from +0 (gh = add.rn(gh, p_tile) per tile), rounded to BF16 once. p_tile is one
//   K-ascending chain of BF16 k16 tensor-core steps over the tile's vocabulary columns that
//   starts from +0 registers with scale-d = 1 and issues exactly 2 * ceil(Vt / 32) steps
//   (columns past Vt are zero, like the masked BLOCK_K = 32 loads of the Triton
//   _det_gemm_fp32_kernel, which issues every wgmma with scale-d true on a zeroed accumulator).
// That is what the shared backward computed with one Triton GEMM per tile, an FP32 `gh += p`
// on a zeroed gh and one `gh.to(bfloat16)`; here the add and the final cast are the epilogue:
//   first & !last : gh  = add.rn(+0, p)          (gh = zeros; gh += p, including -0 -> +0)
//   !first & !last: gh  = add.rn(gh, p)          (FP32 read-modify-write)
//   !first & last : out = bf16(add.rn(gh, p))    (no FP32 store and no separate cast)
//   first & last  : out = bf16(add.rn(+0, p))
// dHidden is row-local: a token row depends on its own dX row only, and the chain order never
// depends on the number of rows (batch invariant).
//
// Operands: A = dX [N, Vt] BF16, K-major (K = vocabulary columns); B = W[v0:v1] [Vt, D] BF16,
// read MN-major in place (imm-trans-b = 1): 64-column SW128 TMA boxes, LBO 8192 B (next 64
// hidden columns), SBO 1024 B (next 8 vocabulary rows), k16 step +2048 B.
// CTA = 1 TMA producer warpgroup + 2 consumer warpgroups; CTA tile 128 token rows x 192 hidden
// columns (one wgmma.m64n192k16 chain per consumer), 64 vocabulary columns per stage, 5 stages,
// 128-byte swizzle. One accumulator set; the FP32 fold is the epilogue.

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

constexpr int DH_BM = 128;             // token rows per CTA (2 consumer warpgroups x m64)
constexpr int DH_BN = 192;             // hidden columns per CTA (wgmma n192 = 3 MN boxes)
constexpr int DH_BK = 64;              // vocabulary columns per stage = one 128-byte swizzle row
constexpr int DH_STAGES = 5;
constexpr int DH_THREADS = 384;        // producer WG + 2 consumer WGs
constexpr int DH_GROUP_M = 16;         // raster group (performance only)
constexpr int DH_ACC = DH_BN / 2;      // FP32 accumulators per thread for m64n192
constexpr int DH_MN_BOX = 64;          // hidden columns per MN-major TMA box (128 bytes)
constexpr int DH_MN_BOX_BYTES = DH_MN_BOX * DH_BK * 2;
constexpr int DH_N_BOXES = DH_BN / DH_MN_BOX;
constexpr int DH_A_BYTES = DH_BM * DH_BK * 2;
constexpr int DH_B_BYTES = DH_BN * DH_BK * 2;
constexpr int DH_SMEM = DH_STAGES * (DH_A_BYTES + DH_B_BYTES) + 2 * DH_STAGES * 8 + 1024;
static_assert(DH_BN % DH_MN_BOX == 0, "the B tile must be whole MN boxes");
static_assert(DH_A_BYTES % 1024 == 0 && DH_MN_BOX_BYTES % 1024 == 0,
              "SW128 tiles need 1 KiB alignment");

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

// K-major operand (A = dX), 128-byte swizzle: rows of 64 BF16, 8-row core groups 1024 B apart.
// A k16 step advances the start address by 32 bytes (+2 in the encoded field).
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(1) << 16;           // leading byte offset (unused when swizzled)
    d |= static_cast<uint64_t>(1024 >> 4) << 32;   // stride byte offset
    d |= static_cast<uint64_t>(1) << 62;           // SWIZZLE_128B
    return d;
}

// MN-major operand (B = W rows read in place), 128-byte swizzle: the CUTLASS B128 canonical
// layout ((8,n),(8,k)):((1,LBO),(8,SBO)) in 16-byte units. Each vocabulary row of a box holds
// 64 hidden columns (one 128-byte swizzle row), rows 128 B apart, 8 rows = one 1024-byte atom:
// SBO = 1024 B (next 8 vocabulary rows), LBO = 8192 B (next 64 hidden columns = next box).
// A k16 step spans two atoms: +2048 bytes (+128 in the encoded field).
constexpr uint64_t DH_MN_DESC_STEP = (16 * DH_MN_BOX * 2) >> 4;
constexpr uint64_t DH_K_DESC_STEP = 32 >> 4;
__device__ __forceinline__ uint64_t desc_sw128_mn(uint32_t addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(DH_MN_BOX_BYTES >> 4) << 16;  // leading byte offset: next box
    d |= static_cast<uint64_t>(1024 >> 4) << 32;             // stride byte offset: next 8 rows
    d |= static_cast<uint64_t>(1) << 62;                     // SWIZZLE_128B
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

// Epilogue memory ops as predicated volatile asm, so that all loads of a row are issued before
// its first store and overlap (with C++ ifs LLVM merged each load with the store under the same
// predicate), and every load destination is defined on both paths.
__device__ __forceinline__ float2 ld_f32x2_if(const float *p, bool pred) {
    float2 v;
    asm volatile(
        "{\n"
        ".reg .pred q;\n"
        "setp.ne.b32 q, %3, 0;\n"
        "mov.f32 %0, 0f00000000;\n"
        "mov.f32 %1, 0f00000000;\n"
        "@q ld.global.v2.f32 {%0, %1}, [%2];\n"
        "}\n"
        : "=f"(v.x), "=f"(v.y)
        : "l"(p), "r"(static_cast<int>(pred)));
    return v;
}
__device__ __forceinline__ void st_f32x2_if(float *p, float2 v, bool pred) {
    asm volatile(
        "{\n"
        ".reg .pred q;\n"
        "setp.ne.b32 q, %3, 0;\n"
        "@q st.global.v2.f32 [%0], {%1, %2};\n"
        "}\n" ::"l"(p),
        "f"(v.x), "f"(v.y), "r"(static_cast<int>(pred))
        : "memory");
}
__device__ __forceinline__ void st_bf16x2_if(nv_bfloat16 *p, float x, float y, bool pred) {
    __nv_bfloat162 pair;
    pair.x = __float2bfloat16_rn(x);   // RNE, as torch's float -> bfloat16 cast on SM90
    pair.y = __float2bfloat16_rn(y);
    const uint32_t bits = *reinterpret_cast<const uint32_t *>(&pair);
    asm volatile(
        "{\n"
        ".reg .pred q;\n"
        "setp.ne.b32 q, %2, 0;\n"
        "@q st.global.b32 [%0], %1;\n"
        "}\n" ::"l"(p),
        "r"(bits), "r"(static_cast<int>(pred))
        : "memory");
}

// D[64x192] += A[64x16] (K-major) * B[16x192] (MN-major, imm-trans-b = 1), FP32 accumulate,
// scale-d = 1 on every step (the chain starts from +0 registers, like Triton).
__device__ __forceinline__ void wgmma_m64n192k16_tb(float (&d)[96], uint64_t desc_a,
                                                    uint64_t desc_b) {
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
        "%96, %97, p, 1, 1, 0, 1;\n"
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

// One stage: wait for the TMA, issue kSteps k16 steps (4 = the whole stage, 2 = the odd last
// 32-column step of the chain), commit, keep one group in flight, release the previous stage.
template <int kSteps>
__device__ __forceinline__ void dh_stage(float (&acc)[DH_ACC], int kb, uint32_t sA, uint32_t sB,
                                         uint32_t full, uint32_t empty, int cw, bool lead) {
    const int s = kb % DH_STAGES;
    bar_wait(full + 8 * s, (kb / DH_STAGES) & 1);
    // Rows [64 cw, 64 cw + 64) of the K-major A tile start 8 KiB cw into the stage.
    const uint64_t da = desc_sw128(sA + s * DH_A_BYTES + cw * (64 * 128));
    const uint64_t db = desc_sw128_mn(sB + s * DH_B_BYTES);
#pragma unroll
    for (int i = 0; i < DH_ACC; ++i)
        fence_reg(acc[i]);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < kSteps; ++kk)
        wgmma_m64n192k16_tb(acc, da + DH_K_DESC_STEP * kk, db + DH_MN_DESC_STEP * kk);
    wgmma_commit();
#pragma unroll
    for (int i = 0; i < DH_ACC; ++i)
        fence_reg(acc[i]);
    wgmma_wait<1>();
    if (kb > 0 && lead)
        bar_arrive(empty + 8 * ((kb - 1) % DH_STAGES));
}

// kTail: the chain issues an odd number of 32-column steps (Vt % 64 in (0, 32]), so it ends
// with a two-step stage. kFirst / kLast select the epilogue (see top). Separate instances keep
// the wgmma issue unpredicated and the epilogue free of runtime mode branches.
template <bool kTail, bool kFirst, bool kLast>
__global__ void __launch_bounds__(DH_THREADS, 1) softcap_dh_wgmma_sm90_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const float *gh_in, float *gh_out, int64_t ld_gh, nv_bfloat16 *__restrict__ out,
    int64_t ld_out, int N, int D, int Vt, int num_m, int num_d, float acc_zero) {
    // gh_in == gh_out (in-place fold; each element is read and then written by one thread). They
    // are separate arguments so that ptxas cannot prove the loads and stores disjoint: when it
    // could (one pointer), it sank the gh loads into batches of 6 between the stores.
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = smem_u32(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sA = base;
    const uint32_t sB = base + DH_STAGES * DH_A_BYTES;
    const uint32_t full = sB + DH_STAGES * DH_B_BYTES;
    const uint32_t empty = full + DH_STAGES * 8;

    // Grouped raster (performance only): DH_GROUP_M row tiles share each W column slab in L2.
    const int pid = blockIdx.x;
    const int per_group = DH_GROUP_M * num_d;
    const int first_m = (pid / per_group) * DH_GROUP_M;
    const int group_rows = min(num_m - first_m, DH_GROUP_M);
    const int in_group = pid % per_group;
    const int m_blk = first_m + in_group % group_rows;
    const int d_blk = in_group / group_rows;
    const int m0 = m_blk * DH_BM;
    const int d0 = d_blk * DH_BN;
    const int kb_count = (Vt + DH_BK - 1) / DH_BK;

    const int tid = threadIdx.x;
    const int wg = tid / 128;
    if (tid == 0) {
        for (int s = 0; s < DH_STAGES; ++s) {
            bar_init(full + 8 * s, 1);
            bar_init(empty + 8 * s, 2);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (tid == 0) {
            // Vocabulary columns past Vt and token rows past N are TMA zero fill. A box that lies
            // wholly past D is not loaded: it only feeds accumulator columns that are never
            // stored (an output column depends on its own B column only).
            const int n_boxes = min(DH_N_BOXES, (D - d0 + DH_MN_BOX - 1) / DH_MN_BOX);
            const int stage_bytes = DH_A_BYTES + n_boxes * DH_MN_BOX_BYTES;
            for (int kb = 0; kb < kb_count; ++kb) {
                const int s = kb % DH_STAGES;
                if (kb >= DH_STAGES)
                    bar_wait(empty + 8 * s, ((kb / DH_STAGES) + 1) & 1);
                bar_expect_tx(full + 8 * s, stage_bytes);
                tma_load_2d(sA + s * DH_A_BYTES, &a_map, kb * DH_BK, m0, full + 8 * s);
                for (int h = 0; h < n_boxes; ++h)
                    tma_load_2d(sB + s * DH_B_BYTES + h * DH_MN_BOX_BYTES, &b_map,
                                d0 + h * DH_MN_BOX, kb * DH_BK, full + 8 * s);
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");

    const int cw = wg - 1;   // consumer warpgroup: token rows [64 cw, 64 cw + 64) of the tile
    const bool lead = (tid % 128) == 0;
    // The chain starts from +0 registers read with scale-d = 1. The +0 is a runtime float
    // argument (acc_zero == +0.0f): with a literal 0.0f ptxas folds "zeroed accumulator,
    // scale-d = 1" into scale-d = 0 (HGMMA ... RZ, !UPT), which is not the Triton chain. It is
    // a float, not __int_as_float of an int (that made LLVM carry the accumulator as i32 and
    // ptxas serialize every wgmma, C7514).
    const float zero = acc_zero;
    float acc[DH_ACC];
#pragma unroll
    for (int i = 0; i < DH_ACC; ++i)
        acc[i] = zero;
    const int n_full = kTail ? kb_count - 1 : kb_count;
    int kb = 0;
    for (; kb < n_full; ++kb)
        dh_stage<4>(acc, kb, sA, sB, full, empty, cw, lead);
    if constexpr (kTail) {
        dh_stage<2>(acc, kb, sA, sB, full, empty, cw, lead);
        ++kb;
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < DH_ACC; ++i)
        fence_reg(acc[i]);
    if (lead && kb > 0)
        bar_arrive(empty + 8 * ((kb - 1) % DH_STAGES));

    // Epilogue: thread (warp w, lane l) holds token rows 16 w + l/4 (+8) and, per 8-column group
    // j, hidden columns 8 j + 2 (l % 4) + {0, 1}. D is even, so a column pair is whole. All 24
    // gh loads of a row are issued before its first add and store.
    const int lane = tid % 32;
    const int warp = (tid / 32) % 4;
    const int c0 = d0 + 2 * (lane % 4);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = m0 + cw * 64 + warp * 16 + lane / 4 + 8 * h;
        if (row >= N)
            continue;
        float2 sum[DH_ACC / 4];
        if constexpr (kFirst) {
#pragma unroll
            for (int j = 0; j < DH_ACC / 4; ++j) {
                sum[j].x = __fadd_rn(zero, acc[j * 4 + h * 2]);
                sum[j].y = __fadd_rn(zero, acc[j * 4 + h * 2 + 1]);
            }
        } else {
            const float *src = gh_in + static_cast<int64_t>(row) * ld_gh + c0;
            float2 prev[DH_ACC / 4];
#pragma unroll
            for (int j = 0; j < DH_ACC / 4; ++j)
                prev[j] = ld_f32x2_if(src + 8 * j, c0 + 8 * j < D);
#pragma unroll
            for (int j = 0; j < DH_ACC / 4; ++j) {
                sum[j].x = __fadd_rn(prev[j].x, acc[j * 4 + h * 2]);
                sum[j].y = __fadd_rn(prev[j].y, acc[j * 4 + h * 2 + 1]);
            }
        }
        if constexpr (kLast) {
            nv_bfloat16 *dst = out + static_cast<int64_t>(row) * ld_out + c0;
#pragma unroll
            for (int j = 0; j < DH_ACC / 4; ++j)
                st_bf16x2_if(dst + 8 * j, sum[j].x, sum[j].y, c0 + 8 * j < D);
        } else {
            float *dst = gh_out + static_cast<int64_t>(row) * ld_gh + c0;
#pragma unroll
            for (int j = 0; j < DH_ACC / 4; ++j)
                st_f32x2_if(dst + 8 * j, sum[j], c0 + 8 * j < D);
        }
    }
}

// rows x cols BF16 with row pitch ld elements; box box_cols (<= 64) x box_rows, 128-byte swizzle.
void encode_sw128(CUtensorMap *map, const void *ptr, uint64_t rows, uint64_t cols, uint64_t ld,
                  uint32_t box_cols, uint32_t box_rows) {
    const uint64_t size[2] = {cols, rows};
    const uint64_t stride[1] = {ld * sizeof(nv_bfloat16)};
    const uint32_t box[2] = {box_cols, box_rows};
    const uint32_t elem[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), size, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed for the softcap dH kernel: ",
                static_cast<int>(res));
}

using DhKernel = void (*)(CUtensorMap, CUtensorMap, const float *, float *, int64_t, nv_bfloat16 *,
                          int64_t, int, int, int, int, int, float);

template <bool kTail> DhKernel pick_mode(bool first, bool last) {
    if (first)
        return last ? softcap_dh_wgmma_sm90_kernel<kTail, true, true>
                    : softcap_dh_wgmma_sm90_kernel<kTail, true, false>;
    return last ? softcap_dh_wgmma_sm90_kernel<kTail, false, true>
                : softcap_dh_wgmma_sm90_kernel<kTail, false, false>;
}

void check_row_major(const torch::Tensor &t, int64_t rows, int64_t cols, at::ScalarType dtype,
                     int64_t align, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype && t.dim() == 2, name,
                " must be a 2-D CUDA tensor of the expected dtype");
    TORCH_CHECK(t.size(0) == rows && t.size(1) == cols, name, " has the wrong shape");
    TORCH_CHECK(t.stride(1) == 1 && t.stride(0) >= cols && t.stride(0) % 2 == 0, name,
                " rows must be contiguous with an even pitch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, name,
                " is not aligned for paired stores");
}

} // namespace

// One vocabulary tile of the dHidden fold (see top): p = dx[:, :Vt] @ w_tile (Vt = w_tile rows),
//   first & !last: gh_f32 = +0 + p;  !first & !last: gh_f32 += p (add.rn);
//   !first & last: out_bf16 = bf16(gh_f32 + p);  first & last: out_bf16 = bf16(+0 + p).
// dx: [N, >= Vt] BF16 (columns past Vt are never read), w_tile: [Vt, D] BF16, both with unit
// column stride, a row pitch that is a multiple of 8 elements and 16-byte-aligned storage (TMA).
// gh_f32 [N, D] FP32 is used unless first & last; out_bf16 [N, D] BF16 only when last.
// Returns the tensor written (out_bf16 when last, else gh_f32).
torch::Tensor softcap_dh_wgmma_sm90(torch::Tensor dx, torch::Tensor w_tile, torch::Tensor gh_f32,
                                    torch::Tensor out_bf16, bool first, bool last) {
    TORCH_CHECK(dx.is_cuda() && w_tile.is_cuda(), "softcap dH operands must be CUDA tensors");
    TORCH_CHECK(w_tile.device() == dx.device(), "softcap dH operands must share a device");
    c10::cuda::CUDAGuard device_guard(dx.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(dx.get_device())->major == 9,
                "softcap dH WGMMA kernel requires SM90");
    TORCH_CHECK(dx.scalar_type() == at::kBFloat16 && w_tile.scalar_type() == at::kBFloat16,
                "softcap dH operands must be bfloat16");
    TORCH_CHECK(dx.dim() == 2 && w_tile.dim() == 2, "softcap dH operands must be 2-D");
    const int64_t N = dx.size(0);
    const int64_t Vt = w_tile.size(0);
    const int64_t D = w_tile.size(1);
    TORCH_CHECK(Vt >= 1 && Vt <= dx.size(1), "dx must hold at least Vt >= 1 columns");
    TORCH_CHECK(D % 2 == 0, "softcap dH kernel stores column pairs; D must be even");
    TORCH_CHECK(N <= INT_MAX - DH_BM && D <= INT_MAX - DH_BN && Vt <= INT_MAX - DH_BK,
                "softcap dH tile too large");
    const bool uses_gh = !(first && last);
    if (uses_gh) {
        TORCH_CHECK(gh_f32.device() == dx.device(), "gh_f32 must be on the operand device");
        check_row_major(gh_f32, N, D, at::kFloat, 8, "gh_f32");
    }
    if (last) {
        TORCH_CHECK(out_bf16.device() == dx.device(), "out_bf16 must be on the operand device");
        check_row_major(out_bf16, N, D, at::kBFloat16, 4, "out_bf16");
    }
    torch::Tensor result = last ? out_bf16 : gh_f32;
    if (N == 0 || D == 0)
        return result;
    TORCH_CHECK(dx.stride(1) == 1 && w_tile.stride(1) == 1,
                "dH operands must have unit column stride");
    TORCH_CHECK(dx.stride(0) % 8 == 0 && w_tile.stride(0) % 8 == 0,
                "dH operand row pitch must be a multiple of 16 bytes (TMA)");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(dx.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(w_tile.data_ptr()) % 16 == 0,
                "TMA operands require 16-byte-aligned storage");

    CUtensorMap a_map, b_map;
    // A: K-major dX, boxes of 64 vocabulary columns x 128 token rows.
    encode_sw128(&a_map, dx.data_ptr(), N, Vt, dx.stride(0), DH_BK, DH_BM);
    // B: W rows [Vt, D] read MN-major in place, boxes of 64 hidden columns x 64 vocabulary rows.
    encode_sw128(&b_map, w_tile.data_ptr(), Vt, D, w_tile.stride(0), DH_MN_BOX, DH_BK);

    const int64_t steps32 = (Vt + 31) / 32;
    const bool tail = (steps32 & 1) != 0;
    DhKernel kernel = tail ? pick_mode<true>(first, last) : pick_mode<false>(first, last);
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DH_SMEM));
    const int num_m = static_cast<int>((N + DH_BM - 1) / DH_BM);
    const int num_d = static_cast<int>((D + DH_BN - 1) / DH_BN);
    const int64_t blocks = static_cast<int64_t>(num_m) * num_d;
    TORCH_CHECK(blocks <= INT_MAX, "softcap dH grid too large");
    float *gh_ptr = uses_gh ? gh_f32.data_ptr<float>() : nullptr;
    const int64_t ld_gh = uses_gh ? gh_f32.stride(0) : 0;
    nv_bfloat16 *out_ptr =
        last ? reinterpret_cast<nv_bfloat16 *>(out_bf16.data_ptr<at::BFloat16>()) : nullptr;
    const int64_t ld_out = last ? out_bf16.stride(0) : 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<static_cast<unsigned>(blocks), DH_THREADS, DH_SMEM, stream>>>(
        a_map, b_map, gh_ptr, gh_ptr, ld_gh, out_ptr, ld_out, static_cast<int>(N),
        static_cast<int>(D), static_cast<int>(Vt), num_m, num_d, /*acc_zero=*/0.0f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
