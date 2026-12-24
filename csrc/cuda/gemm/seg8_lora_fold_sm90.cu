// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Contract seg8_lora_fp32_sm90.v1 (docs/contracts/seg8-lora-fp32-sm90.md): the fold point of
// unmerged LoRA on GEMM contract seg8_fp32_sm90.v1.
//
// The base seg8 launch (seg8_gemm_sm90_foldpoint) leaves Z FP32 subtree planes of the base
// product and of the small LoRA operand (u = R(x, A) forward, v_root = R(g, Bbd^T) for dX). This
// light kernel is the point where they fold: per 64 x 128 output tile it
//   (a) folds the Z base planes with the top of the canonical tree. The plane loads are row-major
//       and coalesced: lane c4 owns the 16-byte column chunk n0 + 4 c4, warp w the rows
//       m0 + 4 i + w (i = 0..15), so one warp reads a whole 512-byte plane row per float4 load
//       (rows past M are warp-uniformly predicated off: at M = 1 only warp 0 loads). The rows go
//       in batches of RB = 16 / Z rows x Z planes (16 float4 per thread); the first batch is issued
//       at kernel entry, before (b)-(d), and batch b + 1 is issued before batch b is folded,
//   (b) folds the small-operand planes for its rows and LoRA slice and rounds them to BF16
//       (dX: v = bf16(s * v_root), also written out for dA; forward training: u is written for dB),
//   (c) stores that operand zero-padded to 64 (pad64) in the probe's unswizzled core-matrix layout
//       and TMA-loads the 128 x 64 tile of pad64(B) (forward) or pad64(A^T) (dX), SWIZZLE_128B,
//   (d) runs 4 x wgmma.m64n128k16 (scale-d = 0 first, ascending k) = R(pad64(u_i), pad64(B_i), 1)
//       and moves l (forward: fl32(s * l)) from the D fragments to a row-major FP32 shared tile,
//   (e) y = bf16(root + s * l) (forward, one FP32 multiply and one FP32 add, no FMA) or
//       dX = bf16(root + l), stored as 8-byte bf16x4 (a warp writes 256 contiguous bytes per row).
// (d) is the instruction sequence of the probe kernel and of a K = 64 seg8 launch; shared-memory
// placement does not change WGMMA results, so l is bitwise R(pad64(u_i), pad64(B_i), 1). The
// thread-to-element mapping of (a) and (e) is a schedule choice only: every output element sees
// the same canonical tree, multiply, add and single rounding.
//
// Light configuration: one warpgroup per tile, __launch_bounds__(128, 3) (<= 168 registers),
// ~59 KB dynamic shared memory, 3 CTAs per SM, no cluster. SM90 only; non-SM90 builds compile host
// stubs that fail closed.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <vector>

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_lora_base_sm90.cuh"

namespace {

using seg8lb::bf16;

constexpr int kFoldRows = 64;                                // rows per tile (one warpgroup)
constexpr int kFoldThreads = 128;
constexpr int kLoraK = 64;                                   // pad64(rank): one k-tile, 4 k-steps
constexpr int kTileBytesL = seg8lb::kBN * kLoraK * 2;          // 16 KB pad64(B) tile, SWIZZLE_128B
constexpr int kStepBytesU = kFoldRows * seg8lb::kInstrK * 2;   // 2 KB per k-step (probe layout)
constexpr int kLdL = seg8lb::kBN + 8;                          // l tile row stride (floats): 544 B
constexpr int kTileBytesLf = kFoldRows * kLdL * 4;           // 34 KB row-major FP32 l tile
constexpr int kOffL = kTileBytesL + 4 * kStepBytesU;         // l tile offset (16-byte aligned)
constexpr int kOffBar = kOffL + kTileBytesLf;
constexpr int kFoldSmem = kOffBar + 16 + 1024;
static_assert(kOffL % 16 == 0 && (kLdL * 4) % 16 == 0, "float4 reads of the l tile");

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                     __fadd_rn(a.w, b.w));
}

// 16-byte L2 load of a plane chunk, predicated on `pred`, zeros otherwise. The outputs are
// defined on every path (a load under a C++ `if` leaves them possibly undefined and ptxas then
// keeps them live from kernel entry: LESSONS 13:15 seg8 i2-v2), and .cg (LDG.STRONG.GPU) keeps the
// loads where the source issues them (weak loads were sunk past the first consumer: LESSONS 12:49).
__device__ __forceinline__ float4 ld_cg_v4_if(const float *p, bool pred) {
  float4 v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
      "mov.f32 %0, 0f00000000;\nmov.f32 %1, 0f00000000;\n"
      "mov.f32 %2, 0f00000000;\nmov.f32 %3, 0f00000000;\n"
      "@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(p), "r"(static_cast<int>(pred)));
  return v;
}
// 8-byte streaming store (bf16x4), predicated on `pred`.
__device__ __forceinline__ void st_cs_v2_if(void *p, uint32_t x, uint32_t y, bool pred) {
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n"
      "@q st.global.cs.v2.b32 [%0], {%1, %2};\n}\n" ::"l"(p),
      "r"(x), "r"(y), "r"(static_cast<int>(pred)));
}

// Canonical tree over ZU subtree roots of the small operand (compile-time ZU).
template <int ZU> __device__ __forceinline__ float4 fold_small(const float4 (&p)[ZU]) {
  if constexpr (ZU == 1) {
    return p[0];
  } else if constexpr (ZU == 2) {
    return add4(p[0], p[1]);
  } else if constexpr (ZU == 4) {
    return add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(ZU == 8, "ZU must be 1, 2, 4 or 8");
    return add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
}

// (b) + (c): fold the small operand of this tile's rows and LoRA slice (columns [win0, win0 +
// win) of `up`), round it once (dX: after one FP32 multiply by s), place it in the probe's
// core-matrix layout (k-step k / 16: core matrix (r / 8, (k % 16) / 8) of 8 x 8 elements), and
// write it to v_out when v_tile. The window's 64 x win / 4 float4 groups are spread over all
// threads (win / 8 per thread); the pad64 columns [win, 64) are whole k-steps of zeros (win is 32
// or 64), stored separately. Loads are predicated and issued in chunks of <= 8 float4.
template <int ZU, bool SCALE_L, bool WRITE_V>
__device__ __forceinline__ void stage_small(uint16_t *su_ptr, const float *__restrict__ up,
                                            int64_t up_zs, int up_ld, bf16 *__restrict__ v_out,
                                            bool v_tile, float s, int M, int m0, int win0, int win,
                                            int u_cols, int tid) {
  // pad64 zeros: k-steps win / 16 .. 3 (+0.0 BF16)
#pragma unroll
  for (int step = 2; step < kLoraK / seg8lb::kInstrK; ++step) {
    if (step * seg8lb::kInstrK >= win) {
      reinterpret_cast<uint4 *>(su_ptr + step * (kStepBytesU / 2))[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  constexpr int kMaxIters = (kFoldRows * kLoraK / 4) / kFoldThreads;  // 8 (win = 64)
  constexpr int IC = ZU == 1 ? 8 : (ZU == 2 ? 4 : (ZU == 4 ? 2 : 1));
  const int cg = win / 4;                   // float4 groups per row
  const int iters = (kFoldRows * cg) / kFoldThreads;  // 4 (win = 32) or 8 (win = 64)
#pragma unroll
  for (int ib = 0; ib < kMaxIters; ib += IC) {
    if (ib >= iters) break;  // CTA-uniform
    float4 q[IC][ZU];
#pragma unroll
    for (int ii = 0; ii < IC; ++ii) {
      const int g = tid + (ib + ii) * kFoldThreads;
      const int r = g / cg, k = 4 * (g % cg);
      const int row = m0 + r;
      const bool ok = ib + ii < iters && row < M;
      const float *src = up + static_cast<int64_t>(row) * up_ld + win0 + k;
#pragma unroll
      for (int z = 0; z < ZU; ++z) {
        q[ii][z] = ok ? *reinterpret_cast<const float4 *>(src + z * up_zs)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int ii = 0; ii < IC; ++ii) {
      if (ib + ii >= iters) break;  // CTA-uniform
      const int g = tid + (ib + ii) * kFoldThreads;
      const int r = g / cg, k = 4 * (g % cg);
      const int row = m0 + r;
      const bool ok = row < M;
      float4 t = fold_small<ZU>(q[ii]);
      if constexpr (!SCALE_L) {  // dX: v = bf16(fl32(s * v_root))
        t = make_float4(__fmul_rn(s, t.x), __fmul_rn(s, t.y), __fmul_rn(s, t.z), __fmul_rn(s, t.w));
      }
      const __nv_bfloat162 lo = __floats2bfloat162_rn(t.x, t.y);
      const __nv_bfloat162 hi = __floats2bfloat162_rn(t.z, t.w);
      uint2 packed;  // rows past the batch: +0.0 (never stored)
      packed.x = ok ? *reinterpret_cast<const uint32_t *>(&lo) : 0u;
      packed.y = ok ? *reinterpret_cast<const uint32_t *>(&hi) : 0u;
      if constexpr (WRITE_V) {
        if (v_tile && ok) {
          *reinterpret_cast<uint2 *>(v_out + static_cast<int64_t>(row) * u_cols + win0 + k) = packed;
        }
      }
      const int step = k / seg8lb::kInstrK, kk = k % seg8lb::kInstrK;
      const int off = step * (kStepBytesU / 2) + ((r / 8) * 2 + kk / 8) * 64 + (r % 8) * 8 + (kk % 8);
      *reinterpret_cast<uint2 *>(su_ptr + off) = packed;
    }
  }
}

// Canonical tree over Z base subtree roots (compile-time Z), per element of a 4-column chunk.
template <int Z> __device__ __forceinline__ float4 fold_base(const float4 (&p)[Z]) {
  if constexpr (Z == 1) {
    return p[0];
  } else if constexpr (Z == 2) {
    return add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    return add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 1, 2, 4 or 8");
    return add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
}

// (a) row-major plane mapping: rows per batch (RB x Z = 16 float4 loads per thread in flight).
template <int Z> struct PlaneBatch {
  static constexpr int RB = 16 / Z;          // rows per batch
  static constexpr int NB = 16 / RB;         // batches (16 rows per thread: m0 + 4 i + warp)
};

// Issue batch b: rows i = b RB .. b RB + RB - 1 of this thread (row m0 + 4 i + warp, columns
// col .. col + 3), every plane z. `src` points at (row m0 + warp, col) of plane 0.
template <int Z>
__device__ __forceinline__ void load_batch(float4 (&p)[PlaneBatch<Z>::RB][Z],
                                           const float *__restrict__ src, int64_t row4_ld,
                                           int64_t root_zs, int rows_left, bool col_ok, int b) {
  constexpr int RB = PlaneBatch<Z>::RB;
#pragma unroll
  for (int j = 0; j < RB; ++j) {
    const int i = b * RB + j;
    const bool ok = col_ok && 4 * i < rows_left;  // warp-uniform row test (col_ok: n_out % 4 tail)
    const float *s = src + i * row4_ld;
#pragma unroll
    for (int z = 0; z < Z; ++z) p[j][z] = ld_cg_v4_if(s + z * root_zs, ok);
  }
}

// grid = (ceil(n_out / 128), ceil(M / 64)). root: [Z, M, root_ld] FP32, columns [0, n_out);
// up: [zu, M, up_ld] FP32 (the small operand starts at column 0 of `up`; the host offsets the
// pointer); the tile n0 uses LoRA slice n0 / ns, i.e. small-operand columns [win0, win0 + win),
// win0 = (n0 / ns) * win, zero-padded to 64. tm_l: pad64 LoRA operand [n_out, 64] BF16.
template <int Z, bool SCALE_L, bool WRITE_V>
__global__ void __launch_bounds__(kFoldThreads, 3)
    seg8_lora_fold_kernel(const __grid_constant__ CUtensorMap tm_l, const float *__restrict__ root,
                          int64_t root_zs, int root_ld, const float *__restrict__ up,
                          int64_t up_zs, int up_ld, int zu, bf16 *__restrict__ y,
                          bf16 *__restrict__ v_out, float s, int M, int n_out, int ns, int win,
                          int u_cols) {
  using namespace seg8lb;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sl = base;                      // pad64(B) tile, 1024-byte aligned (SW128)
  const uint32_t su = base + kTileBytesL;        // 4 k-steps of the 64 x 16 operand tile
  uint16_t *su_ptr = reinterpret_cast<uint16_t *>(smem + kTileBytesL);
  float *lt = reinterpret_cast<float *>(smem + kOffL);  // row-major FP32 l tile [64][kLdL]
  const uint32_t bar = base + kOffBar;

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * kBN, m0 = blockIdx.y * kFoldRows;

  if (tid == 0) {
    prefetch_tmap(&tm_l);
    mbar_init(bar, 1);
    fence_barrier_init();
    mbar_arrive_expect_tx(bar, kTileBytesL);
    tma_load_2d(sl, &tm_l, 0, n0, bar);
  }

  // (a), first batch: issued now so that its round trip overlaps (b)-(d).
  constexpr int RB = PlaneBatch<Z>::RB, NB = PlaneBatch<Z>::NB;
  const int warp = tid / 32, lane = tid % 32;
  const int col = n0 + 4 * lane;  // this lane's 16-byte column chunk
  const bool col_ok = col < n_out;
  const int rows_left = M - (m0 + warp);  // row m0 + 4 i + warp is valid iff 4 i < rows_left
  const float *psrc = root + static_cast<int64_t>(m0 + warp) * root_ld + col;
  const int64_t row4_ld = 4 * static_cast<int64_t>(root_ld);
  float4 p[NB > 1 ? 2 : 1][RB][Z];
  load_batch<Z>(p[0], psrc, row4_ld, root_zs, rows_left, col_ok, 0);

  // (b) + (c): the small operand of this tile's slice, rounded once, placed as pad64.
  const int win0 = (n0 / ns) * win;
  const bool v_tile = WRITE_V && (n0 % ns == 0);  // the first tile of a slice writes its window
#define SEG8_STAGE_SMALL(ZUv)                                                                 \
  stage_small<ZUv, SCALE_L, WRITE_V>(su_ptr, up, up_zs, up_ld, v_out, v_tile, s, M, m0, win0, win, \
                                     u_cols, tid)
  switch (zu) {  // CTA-uniform
    case 1: SEG8_STAGE_SMALL(1); break;
    case 2: SEG8_STAGE_SMALL(2); break;
    case 4: SEG8_STAGE_SMALL(4); break;
    default: SEG8_STAGE_SMALL(8); break;
  }
#undef SEG8_STAGE_SMALL
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();

  // (d): l = R(pad64(u_i), pad64(B_i), 1): 4 k-steps, scale-d = 0 first.
  mbar_wait(bar, 0);
  float l[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) l[i] = 0.f;
  const uint64_t db = desc_sw128(sl);
  fence_regs(l);
  wgmma_fence();
#pragma unroll
  for (int kk = 0; kk < kLoraK / kInstrK; ++kk) {
    wgmma_m64n128k16(l, desc_noswizzle(su + kk * kStepBytesU, 128, 256), db + 2 * kk, kk != 0);
  }
  wgmma_commit();
  wgmma_wait<0>();
  fence_regs(l);

  // l (forward: fl32(s * l)) to the row-major tile. Register r of thread (warp w, lane) is row
  // 16 w + lane / 4 + 8 ((r / 2) % 2), column 8 (r / 4) + 2 (lane % 4) + r % 2; row stride
  // kLdL = 136 floats makes each half-warp's float2 stores cover the 32 banks once.
  {
    float *lrow = lt + (16 * warp + lane / 4) * kLdL + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float tx = l[4 * j + 2 * h], ty = l[4 * j + 2 * h + 1];
        if constexpr (SCALE_L) {  // forward: fl32(s * l)
          tx = __fmul_rn(s, tx);
          ty = __fmul_rn(s, ty);
        }
        *reinterpret_cast<float2 *>(lrow + 8 * h * kLdL + 8 * j) = make_float2(tx, ty);
      }
    }
  }
  __syncthreads();

  // (a) + (e): fold the base planes, add the LoRA term, round once. Batch b + 1 is in flight
  // while batch b is folded and stored.
  bf16 *ydst = y + static_cast<int64_t>(m0 + warp) * n_out + col;
  const int64_t row4_y = 4 * static_cast<int64_t>(n_out);
  const float *lsrc = lt + warp * kLdL + 4 * lane;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    if constexpr (NB > 1) {
      if (b + 1 < NB) load_batch<Z>(p[(b + 1) & 1], psrc, row4_ld, root_zs, rows_left, col_ok, b + 1);
    }
#pragma unroll
    for (int j = 0; j < RB; ++j) {
      const int i = b * RB + j;  // tile row 4 i + warp
      const float4 rt = fold_base<Z>(p[NB > 1 ? (b & 1) : 0][j]);
      const float4 t = *reinterpret_cast<const float4 *>(lsrc + 4 * i * kLdL);
      const __nv_bfloat162 lo = __floats2bfloat162_rn(__fadd_rn(rt.x, t.x), __fadd_rn(rt.y, t.y));
      const __nv_bfloat162 hi = __floats2bfloat162_rn(__fadd_rn(rt.z, t.z), __fadd_rn(rt.w, t.w));
      st_cs_v2_if(ydst + i * row4_y, *reinterpret_cast<const uint32_t *>(&lo),
                  *reinterpret_cast<const uint32_t *>(&hi), col_ok && 4 * i < rows_left);
    }
  }
}

template <int Z, bool SCALE_L, bool WRITE_V>
void launch_fold(const CUtensorMap &tm, const float *root, int64_t root_zs, int root_ld,
                 const float *up, int64_t up_zs, int up_ld, int zu, bf16 *y, bf16 *v, float s,
                 int M, int n_out, int ns, int win, int u_cols, cudaStream_t stream) {
  const dim3 grid((n_out + seg8lb::kBN - 1) / seg8lb::kBN, (M + kFoldRows - 1) / kFoldRows);
  static bool configured[64] = {};  // > 48 KB dynamic smem: per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(seg8_lora_fold_kernel<Z, SCALE_L, WRITE_V>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kFoldSmem));
    if (dev < 64) configured[dev] = true;
  }
  seg8_lora_fold_kernel<Z, SCALE_L, WRITE_V><<<grid, kFoldThreads, kFoldSmem, stream>>>(
      tm, root, root_zs, root_ld, up, up_zs, up_ld, zu, y, v, s, M, n_out, ns, win, u_cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool SCALE_L, bool WRITE_V>
void launch_fold_z(int z, const CUtensorMap &tm, const float *root, int64_t root_zs, int root_ld,
                   const float *up, int64_t up_zs, int up_ld, int zu, bf16 *y, bf16 *v, float s,
                   int M, int n_out, int ns, int win, int u_cols, cudaStream_t stream) {
#define SEG8_FOLD(Zv)                                                                       \
  launch_fold<Zv, SCALE_L, WRITE_V>(tm, root, root_zs, root_ld, up, up_zs, up_ld, zu, y, v, s, \
                                    M, n_out, ns, win, u_cols, stream)
  switch (z) {
    case 1: SEG8_FOLD(1); break;
    case 2: SEG8_FOLD(2); break;
    case 4: SEG8_FOLD(4); break;
    case 8: SEG8_FOLD(8); break;
    default: TORCH_CHECK(false, "seg8_lora_fold_sm90: plane count must be 1, 2, 4 or 8");
  }
#undef SEG8_FOLD
}

bool is_tree_size(int64_t z) { return z == 1 || z == 2 || z == 4 || z == 8; }

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

// Fold point of contract seg8_lora_fp32_sm90.v1.
//   planes [Zb, M, ld] FP32: base subtree roots in columns [0, n_out);
//   up [Zu, M, up_ld] FP32: small-operand subtree roots in columns [u_col0, u_col0 + u_cols)
//     (the same tensor as `planes` when the operand rode the base launch);
//   lw [n_out, 64] BF16 with its cached map lw_map (pad64(B) forward, pad64(A^T) dX);
//   slice of output column n: n / ns; its operand window: [(n / ns) * win, + win), padded to 64.
// scale_l = true: forward, y = bf16(root + s * l), small operand u = bf16(root_u);
// scale_l = false: dX, dX = bf16(root + l), small operand v = bf16(s * root_v).
// write_v: also return the rounded small operand [M, u_cols] (u for dB, v for dA).
std::vector<torch::Tensor> seg8_lora_fold_sm90(torch::Tensor planes, int64_t n_out,
                                               torch::Tensor up, int64_t u_col0, int64_t u_cols,
                                               torch::Tensor lw, torch::Tensor lw_map, double s,
                                               int64_t ns, int64_t win, bool scale_l,
                                               bool write_v) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(planes.is_cuda() && planes.scalar_type() == at::kFloat && planes.dim() == 3 &&
                  planes.is_contiguous(),
              "seg8_lora_fold_sm90: planes must be contiguous FP32 [Z, M, ld]");
  TORCH_CHECK(up.is_cuda() && up.device() == planes.device() && up.scalar_type() == at::kFloat &&
                  up.dim() == 3 && up.is_contiguous() && up.size(1) == planes.size(1),
              "seg8_lora_fold_sm90: up must be contiguous FP32 [Zu, M, up_ld] on planes' device");
  TORCH_CHECK(lw.is_cuda() && lw.device() == planes.device() && lw.scalar_type() == at::kBFloat16 &&
                  lw.dim() == 2 && lw.is_contiguous() && lw.size(0) == n_out && lw.size(1) == 64,
              "seg8_lora_fold_sm90: lw must be the contiguous BF16 pad64 operand [n_out, 64]");
  TORCH_CHECK(lw_map.device().is_cpu() && lw_map.scalar_type() == at::kByte &&
                  lw_map.is_contiguous() &&
                  lw_map.numel() == static_cast<int64_t>(sizeof(seg8lb::TmapRecord)),
              "seg8_lora_fold_sm90: lw_map must come from seg8_tmap_sw128_sm90");
  seg8lb::TmapRecord rec;
  std::memcpy(&rec, lw_map.data_ptr(), sizeof rec);
  TORCH_CHECK(rec.ptr == reinterpret_cast<uint64_t>(lw.data_ptr()) && rec.rows == lw.size(0) &&
                  rec.cols == lw.size(1) && rec.box_rows == seg8lb::kBN,
              "seg8_lora_fold_sm90: lw_map was encoded for another tensor or box");
  const int64_t zb = planes.size(0), M = planes.size(1), ld = planes.size(2);
  const int64_t zu = up.size(0), up_ld = up.size(2);
  TORCH_CHECK(is_tree_size(zb) && is_tree_size(zu), "seg8_lora_fold_sm90: Z must be 1, 2, 4 or 8");
  TORCH_CHECK(n_out > 0 && n_out % 8 == 0 && n_out <= ld && ld % 4 == 0,
              "seg8_lora_fold_sm90: n_out must be a positive multiple of 8 within the plane row "
              "(plane row a multiple of 4 floats)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(planes.data_ptr()) % 16 == 0,
              "seg8_lora_fold_sm90: planes must be 16-byte aligned (float4 plane loads)");
  TORCH_CHECK(u_cols > 0 && u_cols <= 64 && u_cols % 4 == 0 && u_col0 >= 0 && u_col0 % 4 == 0 &&
                  u_col0 + u_cols <= up_ld && up_ld % 4 == 0,
              "seg8_lora_fold_sm90: small operand window must be 16-byte aligned, <= 64 columns");
  TORCH_CHECK(ns > 0 && n_out % ns == 0 && (win == 32 || win == 64),
              "seg8_lora_fold_sm90: slice width ns must divide n_out; win (rank window) 32 or 64");
  const int64_t slices = n_out / ns;
  TORCH_CHECK(slices * win <= u_cols, "seg8_lora_fold_sm90: slices x win exceeds the operand");
  TORCH_CHECK(slices == 1 || ns % seg8lb::kBN == 0,
              "seg8_lora_fold_sm90: with several slices every 128-column tile must lie in one slice");
  TORCH_CHECK(!write_v || slices * win == u_cols,
              "seg8_lora_fold_sm90: write_v needs the slice windows to cover the operand");
  TORCH_CHECK(scale_l || write_v, "seg8_lora_fold_sm90: dX (scale_l = false) always writes v");
  TORCH_CHECK(M < (int64_t(1) << 31) && static_cast<int64_t>(zb) * M * ld < (int64_t(1) << 62),
              "seg8_lora_fold_sm90: size");
  TORCH_CHECK((M + kFoldRows - 1) / kFoldRows <= 65535, "seg8_lora_fold_sm90: M too large");
  const c10::cuda::CUDAGuard guard(planes.device());
  auto y = torch::empty({M, n_out}, planes.options().dtype(at::kBFloat16));
  auto v = torch::empty({write_v ? M : 0, u_cols}, planes.options().dtype(at::kBFloat16));
  if (M == 0) return {y, v};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float *root = planes.data_ptr<float>();
  const float *upp = up.data_ptr<float>() + u_col0;
  bf16 *yp = reinterpret_cast<bf16 *>(y.data_ptr<at::BFloat16>());
  bf16 *vp = write_v ? reinterpret_cast<bf16 *>(v.data_ptr<at::BFloat16>()) : nullptr;
  const float sf = static_cast<float>(s);
  const int64_t root_zs = M * ld, up_zs = M * up_ld;
  const int iz = static_cast<int>(zb), izu = static_cast<int>(zu);
#define SEG8_FOLD_ARGS                                                                        \
  iz, rec.map, root, root_zs, static_cast<int>(ld), upp, up_zs, static_cast<int>(up_ld), izu, \
      yp, vp, sf, static_cast<int>(M), static_cast<int>(n_out), static_cast<int>(ns),         \
      static_cast<int>(win), static_cast<int>(u_cols), stream
  if (scale_l) {
    if (write_v) launch_fold_z<true, true>(SEG8_FOLD_ARGS);
    else launch_fold_z<true, false>(SEG8_FOLD_ARGS);
  } else {
    launch_fold_z<false, true>(SEG8_FOLD_ARGS);
  }
#undef SEG8_FOLD_ARGS
  return {y, v};
#else
  TORCH_CHECK(false, "seg8_lora_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
