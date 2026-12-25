// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict gate/up projection + F5 SwiGLU (target b) on GEMM contract seg8_fp32_sm90.v1: the
// decode tail. SM90 builds only (the input comes from the seg8 SM90 GEMM).
//
// When the seg8 schedule folds only part of the canonical tree inside a CTA (per_cta < 8: one
// M-tile, i.e. decode), the merged gate/up GEMM on w_gu = cat[Wg; Wu] [2 H, K] leaves
// z = 8 / per_cta FP32 subtree roots [z, M, 2 H] (seg8_gemm_sm90_partials). The strict
// composition then runs seg8_tree_combine_kernel<z, BF16> (top of the tree, one BF16 rounding ->
// gu [M, 2 H]) and swiglu_packed_forward_kernel (F5 on gu -> s [M, H]). The kernel below does both
// in one pass, without the BF16 gu round trip: for gate column c and up column H + c it evaluates
// the same top-of-tree expression, rounds each root with the same conversion as the combine
// (cvt.rn.bf16x2.f32), and applies the F5 expression of csrc/cuda/activation/activation.cu to the
// two BF16 values, rounding s with the same conversion as F5 (c10::BFloat16(float) =
// cvt.rn.bf16.f32 on SM80+). Every byte of s therefore equals the composition.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#if defined(RL_KERNEL_ENABLE_SM90)

namespace {

using bf16 = __nv_bfloat16;

constexpr int kCombineThreads = 128;  // threads per block; each thread owns 8 s columns of a row

// csrc/cuda/activation/activation.cu silu_f32, verbatim. Every CUDA source of the extension is
// compiled with the same nvcc flags (no fast math: accurate expf, IEEE division), so the
// instruction sequence is the one swiglu_packed_forward_kernel runs.
__device__ __forceinline__ float f5_silu_f32(float x) {
  const float s = 1.0f / (1.0f + expf(-x));
  return x * s;
}

// Top of the canonical tree over Z subtree roots: the expression of seg8_tree_combine_kernel
// (csrc/cuda/gemm/seg8_gemm_sm90.cu), element by element.
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                     __fadd_rn(a.w, b.w));
}
template <int Z>
__device__ __forceinline__ float4 tree_top4(const float4 (&p)[Z]) {
  if constexpr (Z == 2) {
    return add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    return add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    return add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
}

// Two adjacent columns: gate roots (g0, g1) and up roots (u0, u1) round to BF16 exactly as
// seg8_tree_combine_kernel<Z, false> writes gu; then F5 per element exactly as
// swiglu_packed_forward_kernel: s = bf16(silu_f32(float(g)) * float(u)). Returns the bf16x2 bits.
__device__ __forceinline__ uint32_t swiglu2(float g0, float g1, float u0, float u1) {
  const __nv_bfloat162 g = __floats2bfloat162_rn(g0, g1);
  const __nv_bfloat162 u = __floats2bfloat162_rn(u0, u1);
  const bf16 lo = __float2bfloat16_rn(f5_silu_f32(__low2float(g)) * __low2float(u));
  const bf16 hi = __float2bfloat16_rn(f5_silu_f32(__high2float(g)) * __high2float(u));
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// One weak 16-byte global store (a plain uint4 assignment may be split into 4-byte stores).
__device__ __forceinline__ void st_global_v4(void *p, uint32_t a, uint32_t b, uint32_t c,
                                             uint32_t d) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c),
               "r"(d)
               : "memory");
}

// part: FP32 [Z, rows, 2 half] subtree roots in w_gu column order (gate cols [0, half), up cols
// [half, 2 half)); s: BF16 [rows, half]. Thread (x, row) owns s columns [8 x, 8 x + 8) of `row`:
// it loads the Z gate and Z up roots of those columns (4 x Z 16-byte loads), folds, rounds,
// applies F5 and writes one 16-byte vector. half % 8 == 0 (host-checked). Rows beyond gridDim.y
// are walked with a fixed stride (no data-dependent control flow).
template <int Z>
__global__ void __launch_bounds__(kCombineThreads)
    seg8_tree_combine_swiglu_kernel(const float *__restrict__ part, bf16 *__restrict__ s,
                                    int rows, int half) {
  const int n = (blockIdx.x * kCombineThreads + threadIdx.x) * 8;
  if (n >= half) return;
  const int64_t width = 2 * static_cast<int64_t>(half);
  const int64_t elems = static_cast<int64_t>(rows) * width;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const float *pr = part + static_cast<int64_t>(row) * width + n;
    float4 g0[Z], g1[Z], u0[Z], u1[Z];
#pragma unroll
    for (int zz = 0; zz < Z; ++zz) {
      const float *p = pr + zz * elems;
      g0[zz] = *reinterpret_cast<const float4 *>(p);
      g1[zz] = *reinterpret_cast<const float4 *>(p + 4);
      u0[zz] = *reinterpret_cast<const float4 *>(p + half);
      u1[zz] = *reinterpret_cast<const float4 *>(p + half + 4);
    }
    const float4 rg0 = tree_top4<Z>(g0), rg1 = tree_top4<Z>(g1);
    const float4 ru0 = tree_top4<Z>(u0), ru1 = tree_top4<Z>(u1);
    st_global_v4(s + static_cast<int64_t>(row) * half + n,
                 swiglu2(rg0.x, rg0.y, ru0.x, ru0.y), swiglu2(rg0.z, rg0.w, ru0.z, ru0.w),
                 swiglu2(rg1.x, rg1.y, ru1.x, ru1.y), swiglu2(rg1.z, rg1.w, ru1.z, ru1.w));
  }
}

template <int Z>
void launch_combine_swiglu(const float *part, bf16 *s, int rows, int half, cudaStream_t stream) {
  const int octets = half / 8;
  const dim3 grid((octets + kCombineThreads - 1) / kCombineThreads, std::min(rows, 65535), 1);
  seg8_tree_combine_swiglu_kernel<Z><<<grid, kCombineThreads, 0, stream>>>(part, s, rows, half);
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

// s [M, H] (BF16) = F5(gate, up) of the merged gate/up GEMM's FP32 subtree roots
// part [z, M, 2 H] (seg8_gemm_sm90_partials on w_gu = cat[Wg; Wu], z in {2, 4, 8}): the top of
// the canonical tree, one BF16 rounding per gate / up element, then the strict F5. Byte-identical
// to swiglu_packed_forward(seg8_tree_combine<z, BF16>(part)). No host synchronisation:
// CUDA-graph capturable.
torch::Tensor seg8_tree_combine_swiglu_sm90(torch::Tensor part) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(part.is_cuda() && part.scalar_type() == at::kFloat && part.dim() == 3 &&
                  part.is_contiguous(),
              "seg8_tree_combine_swiglu_sm90: part must be a contiguous FP32 CUDA [z, M, 2 H] tensor");
  const int64_t z = part.size(0), rows = part.size(1), width = part.size(2);
  TORCH_CHECK(z == 2 || z == 4 || z == 8,
              "seg8_tree_combine_swiglu_sm90: subtree count must be 2, 4 or 8");
  TORCH_CHECK(width > 0 && width % 16 == 0,
              "seg8_tree_combine_swiglu_sm90: the packed gate/up width 2 H needs H % 8 == 0");
  TORCH_CHECK(rows < (int64_t(1) << 31) && width < (int64_t(1) << 31),
              "seg8_tree_combine_swiglu_sm90: size");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0,
              "seg8_tree_combine_swiglu_sm90: part must be 16-byte aligned");
  const c10::cuda::CUDAGuard guard(part.device());
  const int half = static_cast<int>(width / 2);
  auto s = torch::empty({rows, static_cast<int64_t>(half)}, part.options().dtype(at::kBFloat16));
  if (rows == 0) return s;
  const float *pp = part.data_ptr<float>();
  bf16 *sp = reinterpret_cast<bf16 *>(s.data_ptr<at::BFloat16>());
  const int r = static_cast<int>(rows);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (z) {
    case 2: launch_combine_swiglu<2>(pp, sp, r, half, stream); break;
    case 4: launch_combine_swiglu<4>(pp, sp, r, half, stream); break;
    default: launch_combine_swiglu<8>(pp, sp, r, half, stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return s;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
