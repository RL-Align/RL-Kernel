// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM100 (Blackwell) gate | up projection with the F5 SwiGLU epilogue on contract
// seg8_fp32_sm100.v1. No new arithmetic: the bytes equal seg8_gemm_sm100 (BF16) followed by
// swiglu_packed_forward.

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
// gate | up + F5 (csrc/cuda/activation/activation.cu): split B tile, lane box 0 = 64 gate columns,
// box 1 = the up columns of the same output columns. s = bf16(silu(g) * u) on the BF16-rounded
// roots; TRAIN also stores the packed BF16 gate | up.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float f5_silu_f32(float x) {
  const float s = 1.0f / (1.0f + expf(-x));
  return x * s;
}

template <bool TRAIN> struct SwigluEpi : EpiBase {
  OutMap s, gu;

  // F5 of the two FP32 roots of one output column, before the last rounding.
  __device__ __forceinline__ static float pair(float g, float u) {
    return f5_silu_f32(__bfloat162float(__float2bfloat16_rn(g))) *
           __bfloat162float(__float2bfloat16_rn(u));
  }
  __device__ __forceinline__ void run(const Item &it) const {
    uint32_t x[64];  // BF16 gate columns [0, 64), up columns [64, 128), two per register
#pragma unroll
    for (int i = 0; i < 64; ++i) x[i] = pack_bf16x2(it.v[2 * i], it.v[2 * i + 1]);
    uint32_t y[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const uint32_t g = x[i], u = x[32 + i];
      const bf16 lo = __float2bfloat16_rn(f5_silu_f32(bf16_lo(g)) * bf16_lo(u));
      const bf16 hi = __float2bfloat16_rn(f5_silu_f32(bf16_hi(g)) * bf16_hi(u));
      y[i] = static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
    }
    it.put(y, &s, it.col(0), true);
    if constexpr (TRAIN) {
      it.put(x, &gu, it.col(0), true);
      it.put(x + 32, &gu, it.col(1), true);
    }
  }
  __device__ __forceinline__ void fold(const Unit &u) const {
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = pair(u.x[i], u.x[4 + i]);
    u.put<false>(y, s, u.col(0));
    if constexpr (TRAIN) {
      u.put<false>(u.x, gu, u.col(0));
      u.put<false>(u.x + 4, gu, u.col(1));
    }
  }
};

}  // namespace

// s [M, Ns] = F5(x @ Wg^T, x @ Wu^T) for w_gu = cat[Wg; Wu] [2 Ns, K]; train also returns the
// packed BF16 gate | up [M, 2 Ns].
std::vector<torch::Tensor> seg8_gateup_swiglu_sm100(torch::Tensor x, torch::Tensor w_gu, bool train,
                                                    int64_t per_cta, int64_t cta_group) {
  const c10::cuda::CUDAGuard guard(x.device());
  Launch l("seg8_gateup_swiglu_sm100", x, w_gu, 8, false, false, 0);
  const int64_t M = l.p.M, ns = l.p.N / 2;
  TORCH_CHECK(l.p.N % 128 == 0, "seg8_gateup_swiglu_sm100: Ns must be a multiple of 64");
  auto s = torch::empty({M, ns}, x.options());
  auto gu = torch::empty({train ? M : 0, 2 * ns}, x.options());
  if (M == 0) return {s, gu};
  l.split();
  const OutMap sm = out_map(s.data_ptr(), M, ns, false);
  if (!train && per_cta == 0 && cta_group == 0 && l.columns(w_gu)) {
    launch_columns(l, SwigluEpi<false>{{}, sm, sm});
    return {s, gu};
  }
  l.schedule(per_cta, cta_group);
  if (train) run(l, SwigluEpi<true>{{}, sm, out_map(gu.data_ptr(), M, 2 * ns, false)});
  else run(l, SwigluEpi<false>{{}, sm, sm});
  return {s, gu};
}
