// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM100 (Blackwell) GEMM on contracts seg8_fp32_sm100.v1 and seg8_lora_fp32_sm100.v1
// (docs/contracts/seg8-fp32-sm100.md), instances of the kernel template of seg8_sm100.cuh:
//
//   seg8_gemm_sm100         a @ w^T, BF16 or FP32 root (forward, dX, token reductions)
//   seg8_lora_sm100         the same with the LoRA term added at the FP32 root (y and dX)
//   seg8_gemm_probe_sm100   simulated reference: the segment partials from mma.sync

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

#include "seg8_sm100_host.cuh"

namespace {

using namespace seg8s;

// ---------------------------------------------------------------------------------------------
// Simulated reference: the segment partials from another instruction and data path. One warp per
// 16 x 8 tile runs mma.sync.m16n8k16 (BF16 -> FP32) over the segment in ascending k with operands
// loaded from global memory; on SM100 it gives the bits of tcgen05.mma.kind::f16. The accumulator
// starts from the first product (scale-d = 0 of the kernel): a zero register plus the product,
// with the sign of an all-negative-zero product restored by the first step's own result.
// ---------------------------------------------------------------------------------------------
__global__ void seg8_probe_sm100_kernel(const uint16_t *__restrict__ A,
                                        const uint16_t *__restrict__ B, float *__restrict__ out,
                                        int M, int N, int K, int seg_len) {
  const int lane = threadIdx.x, g = lane / 4, q = lane % 4;
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 8, seg = blockIdx.z;
  auto a_at = [&](int r, int k) -> uint32_t {
    return m0 + r < M ? A[static_cast<int64_t>(m0 + r) * K + k] : 0;
  };
  auto b_at = [&](int r, int k) -> uint32_t {
    return n0 + r < N ? B[static_cast<int64_t>(n0 + r) * K + k] : 0;
  };
  float c[4] = {-0.0f, -0.0f, -0.0f, -0.0f};  // -0 is the additive identity: D = A * B
  for (int s = 0; s < seg_len / kInstrK; ++s) {
    const int k0 = seg * seg_len + s * kInstrK + 2 * q;
    const uint32_t a0 = a_at(g, k0) | a_at(g, k0 + 1) << 16;
    const uint32_t a1 = a_at(g + 8, k0) | a_at(g + 8, k0 + 1) << 16;
    const uint32_t a2 = a_at(g, k0 + 8) | a_at(g, k0 + 9) << 16;
    const uint32_t a3 = a_at(g + 8, k0 + 8) | a_at(g + 8, k0 + 9) << 16;
    const uint32_t b0 = b_at(g, k0) | b_at(g, k0 + 1) << 16;
    const uint32_t b1 = b_at(g, k0 + 8) | b_at(g, k0 + 9) << 16;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = m0 + g + 8 * (i / 2), n = n0 + 2 * q + i % 2;
    if (r < M && n < N) out[(static_cast<int64_t>(seg) * M + r) * N + n] = c[i];
  }
}

}  // namespace

// out [M, N] = op(a) @ op(w)^T over `segments` segments of K. a [M, K] (a_mn: stored [K, M]);
// w [N, K] (b_mn: stored [K, N]); 2-D with unit column stride and any row pitch. `k_total` > K:
// the segments cut k_total and rows / columns past K are zero (token reductions). `per_cta`
// (0 = auto) and `cta_group` (0 = auto) are schedule only.
torch::Tensor seg8_gemm_sm100(torch::Tensor a, torch::Tensor w, int64_t segments, bool out_fp32,
                              bool a_mn, bool b_mn, double scale, bool plus_zero, int64_t k_total,
                              int64_t per_cta, int64_t cta_group) {
  const c10::cuda::CUDAGuard guard(a.device());
  Launch l("seg8_gemm_sm100", a, w, segments, a_mn, b_mn, k_total);
  auto out = torch::empty({l.p.M, l.p.N}, a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (l.p.M == 0) return out;
  l.narrow();
  l.schedule(per_cta, cta_group);
  const OutMap om = out_map(out.data_ptr(), l.p.M, l.p.N, out_fp32);
  if (out_fp32) run(l, StoreEpi<true>{{}, om, static_cast<float>(scale), plus_zero, nullptr, 0});
  else run(l, StoreEpi<false>{{}, om, static_cast<float>(scale), plus_zero, nullptr, 0});
  return out;
}

// Sets the promise of seg8s::constant_weights for this thread; returns the previous value.
bool seg8_sm100_constant_weights(bool on) {
  return std::exchange(constant_weights(), on);
}

// bf16(root + fl32(scale * l)): root as in seg8_gemm_sm100 (A K-major), l = R(pad64(la_i),
// pad64(lb), 1) with la [M, slices * r] and output columns [i Ns, (i + 1) Ns) of slice i. lb is
// [N, r], or stored [r, N] (lb_mn: A of the adapter, in dX).
torch::Tensor seg8_lora_sm100(torch::Tensor a, torch::Tensor w, int64_t segments, bool b_mn,
                              torch::Tensor la, torch::Tensor lb, bool lb_mn, int64_t slices,
                              double scale, int64_t per_cta, int64_t cta_group) {
  const c10::cuda::CUDAGuard guard(a.device());
  Launch l("seg8_lora_sm100", a, w, segments, false, b_mn, 0);
  auto out = torch::empty({l.p.M, l.p.N}, a.options());
  if (l.p.M == 0) return out;
  l.lora(la, lb, lb_mn, slices, static_cast<float>(scale));
  l.narrow();
  l.schedule(per_cta, cta_group);
  run(l, StoreEpi<false>{{}, out_map(out.data_ptr(), l.p.M, l.p.N, false), 1.0f, false, nullptr, 0});
  return out;
}

// FP32 segment partials [segments, M, N] of a [M, K] @ w [N, K]^T from mma.sync (reference).
torch::Tensor seg8_gemm_probe_sm100(torch::Tensor a, torch::Tensor w, int64_t segments) {
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous(), "seg8_gemm_probe_sm100: contiguous inputs");
  const c10::cuda::CUDAGuard guard(a.device());
  Launch l("seg8_gemm_probe_sm100", a, w, segments, false, false, 0);
  auto out = torch::empty({segments, l.p.M, l.p.N}, a.options().dtype(at::kFloat));
  if (l.p.M == 0) return out;
  const dim3 grid((l.p.N + 7) / 8, (l.p.M + 15) / 16, static_cast<unsigned>(segments));
  seg8_probe_sm100_kernel<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint16_t *>(a.data_ptr()),
      reinterpret_cast<const uint16_t *>(w.data_ptr()), out.data_ptr<float>(), l.p.M, l.p.N,
      static_cast<int>(a.size(1)), static_cast<int>(a.size(1) / segments));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
