// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM100 (Blackwell) q | k | v | gate projection with the strict F2 epilogue (qk-norm, q scale,
// RoPE) on contract seg8_fp32_sm100.v1. No new arithmetic: the bytes equal seg8_gemm_sm100 (BF16)
// followed by f2_forward.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

#include "seg8_sm100_host.cuh"

#include "seg8_qkvg_f2_epilogue.cuh"  // F2 scalar arithmetic (one definition for both contracts)

namespace {

using namespace seg8s;

// ---------------------------------------------------------------------------------------------
// q | k | v | gate + F2: 128 lane columns are exactly one q head, k head, 128 v or 128 gate columns, so
// a lane holds the whole head of its row. Same operations and order as f2_forward
// (csrc/cuda/rope/qknorm_scaled_rope.cu): BF16 root; FP32 squares summed by the pair tree
// 64/32/16/8/4/2/1; rsqrt(sum / 128 + eps); BF16 after the norm and after the q scale; local layers
// rotate-half with the shared BF16 table.
// ---------------------------------------------------------------------------------------------
struct QkvgEpi : EpiBase {
  OutMap q, k, v, g;
  int nq, nkv;
  const int64_t *pos;
  const bf16 *cos, *sin;
  int64_t table_rows;
  bool local;

  // Output of w row n0 (0 q, 1 k, 2 v, 3 gate), n0 -> its column there.
  __device__ __forceinline__ const OutMap *target(int &n0, int &kind) const {
    kind = 0;
    if (n0 >= nq) { n0 -= nq; kind = 1; }
    if (kind == 1 && n0 >= nkv) { n0 -= nkv; kind = 2; }
    if (kind == 2 && n0 >= nkv) { n0 -= nkv; kind = 3; }
    return kind == 0 ? &q : kind == 1 ? &k : kind == 2 ? &v : &g;
  }

  __device__ __forceinline__ void run(const Item &it) const {
    int n0 = it.col(0), kind;
    const OutMap *out = target(n0, kind);

    uint32_t x[64];  // the row's 128 BF16 values, two per register
#pragma unroll
    for (int i = 0; i < 64; ++i) x[i] = pack_bf16x2(it.v[2 * i], it.v[2 * i + 1]);
    if (kind < 2 && it.warp_ok()) f2_row(it, kind == 0, x);
#pragma unroll
    for (int h = 0; h < 2; ++h) it.put(x + 32 * h, out, n0 + kBoxN * h, true);
  }

  __device__ __forceinline__ void fold(const Unit &u) const {
    namespace f2 = seg8qk::qkvg;
    int n0 = u.col(0), kind;
    const OutMap *out = target(n0, kind);
    float(&x)[8] = u.x;  // columns d = c + i and d + 64, i < 4
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = f2::round_bf16(x[i]);
    // The pair tree 64/32/16/8/4/2/1: 64 in the thread, 32..4 across the 16 threads, 2 and 1 here.
    float t[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) t[i] = __fadd_rn(__fmul_rn(x[i], x[i]), __fmul_rn(x[4 + i], x[4 + i]));
#pragma unroll
    for (int s = 8; s >= 1; s /= 2)
#pragma unroll
      for (int i = 0; i < 4; ++i) t[i] = __fadd_rn(t[i], __shfl_xor_sync(0xffffffffu, t[i], s));
    if (kind < 2 && u.ok) {
      const float rs = f2::f2_rstd(__fadd_rn(__fadd_rn(t[0], t[2]), __fadd_rn(t[1], t[3])));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        x[i] = f2::round_bf16(__fmul_rn(x[i], rs));
        if (kind == 0) x[i] = f2::round_bf16(__fmul_rn(x[i], f2::kQScale));
      }
      if (local) {  // an out-of-table position fails the launch and reads table row 0
        int64_t p = pos[u.m];
        const bool bad = p < 0 || p >= table_rows;
        f2::fail_launch_if(bad);
        if (bad) p = 0;
        const uint2 cq = __ldg(reinterpret_cast<const uint2 *>(cos + p * 64 + u.c));
        const uint2 sq = __ldg(reinterpret_cast<const uint2 *>(sin + p * 64 + u.c));
        const float ct[4] = {bf16_lo(cq.x), bf16_hi(cq.x), bf16_lo(cq.y), bf16_hi(cq.y)};
        const float st[4] = {bf16_lo(sq.x), bf16_hi(sq.x), bf16_lo(sq.y), bf16_hi(sq.y)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float lo = x[i], hi = x[4 + i];
          x[i] = f2::rope_term(lo, ct[i], -hi, st[i]);
          x[4 + i] = f2::rope_term(hi, ct[i], lo, st[i]);
        }
      }
    }
    u.put<false>(x, *out, n0);
    u.put<false>(x + 4, *out, n0 + kBoxN);
  }

  __device__ __forceinline__ void f2_row(const Item &it, bool is_q, uint32_t (&x)[64]) const {
    namespace f2 = seg8qk::qkvg;
    // s = 64 then s = 32: t[d] = (sq[d] + sq[d + 64]) + (sq[d + 32] + sq[d + 96]), d < 32.
    float t[32];
    auto sq2 = [](uint32_t a, uint32_t b, float &lo, float &hi) {
      lo = __fadd_rn(__fmul_rn(bf16_lo(a), bf16_lo(a)), __fmul_rn(bf16_lo(b), bf16_lo(b)));
      hi = __fadd_rn(__fmul_rn(bf16_hi(a), bf16_hi(a)), __fmul_rn(bf16_hi(b), bf16_hi(b)));
    };
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float a, b, c, d;
      sq2(x[i], x[i + 32], a, b);
      sq2(x[i + 16], x[i + 48], c, d);
      t[2 * i] = __fadd_rn(a, c);
      t[2 * i + 1] = __fadd_rn(b, d);
    }
#pragma unroll
    for (int s = 16; s >= 1; s /= 2) {
#pragma unroll
      for (int d = 0; d < s; ++d) t[d] = __fadd_rn(t[d], t[d + s]);
    }
    const float rs = f2::f2_rstd(t[0]);
    auto norm = [&](float v) {
      float y = f2::round_bf16(__fmul_rn(v, rs));
      if (is_q) y = f2::round_bf16(__fmul_rn(y, f2::kQScale));
      return y;
    };
#pragma unroll
    for (int i = 0; i < 64; ++i) x[i] = pack_bf16x2(norm(bf16_lo(x[i])), norm(bf16_hi(x[i])));
    if (!local) return;
    // One table row per lane; an out-of-table position fails the launch and reads table row 0.
    int64_t p = it.row_ok() ? pos[it.m0 + it.row] : 0;
    const bool bad = p < 0 || p >= table_rows;
    f2::fail_launch_if(bad);
    if (bad) p = 0;
    const uint4 *ct = reinterpret_cast<const uint4 *>(cos + p * 64);
    const uint4 *st = reinterpret_cast<const uint4 *>(sin + p * 64);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint4 cq = __ldg(ct + b), sq = __ldg(st + b);
      const uint32_t cw[4] = {cq.x, cq.y, cq.z, cq.w}, sw[4] = {sq.x, sq.y, sq.z, sq.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint32_t lo = x[4 * b + e], hi = x[32 + 4 * b + e];  // columns d and d + 64
        const float c0 = bf16_lo(cw[e]), c1 = bf16_hi(cw[e]), s0 = bf16_lo(sw[e]),
                    s1 = bf16_hi(sw[e]);
        x[4 * b + e] = pack_bf16x2(f2::rope_term(bf16_lo(lo), c0, -bf16_lo(hi), s0),
                                   f2::rope_term(bf16_hi(lo), c1, -bf16_hi(hi), s1));
        x[32 + 4 * b + e] = pack_bf16x2(f2::rope_term(bf16_lo(hi), c0, bf16_lo(lo), s0),
                                        f2::rope_term(bf16_hi(hi), c1, bf16_hi(lo), s1));
      }
    }
  }
};

}  // namespace

// (q [M, Hq, 128], k [M, Hk, 128], v [M, Hk, 128], gate [M, Hq * 128]) of h [M, K] and
// w = q | k | v | gate [2 (Hq + Hk) 128, K]; local layers take int64 positions [M] and the BF16
// cos / sin tables [P, 64].
std::vector<torch::Tensor> seg8_qkvg_f2_sm100(torch::Tensor h, torch::Tensor w,
                                              c10::optional<torch::Tensor> positions,
                                              c10::optional<torch::Tensor> cos,
                                              c10::optional<torch::Tensor> sin, bool is_local,
                                              int64_t q_heads, int64_t kv_heads, int64_t per_cta,
                                              int64_t cta_group) {
  const c10::cuda::CUDAGuard guard(h.device());
  Launch l("seg8_qkvg_f2_sm100", h, w, 8, false, false, 0);
  const int64_t M = l.p.M, nq = q_heads * 128, nkv = kv_heads * 128;
  TORCH_CHECK(q_heads >= 1 && kv_heads >= 1 && 2 * (nq + nkv) == l.p.N,
              "seg8_qkvg_f2_sm100: w rows must be q | k | v | gate");
  auto opt = h.options();
  auto q = torch::empty({M, q_heads, 128}, opt), k = torch::empty({M, kv_heads, 128}, opt);
  auto v = torch::empty({M, kv_heads, 128}, opt), g = torch::empty({M, nq}, opt);
  if (M == 0) return {q, k, v, g};
  QkvgEpi epi{{},
              out_map(q.data_ptr(), M, nq, false),
              out_map(k.data_ptr(), M, nkv, false),
              out_map(v.data_ptr(), M, nkv, false),
              out_map(g.data_ptr(), M, nq, false),
              static_cast<int>(nq),
              static_cast<int>(nkv),
              nullptr,
              nullptr,
              nullptr,
              0,
              is_local};
  if (is_local) {
    TORCH_CHECK(positions.has_value() && cos.has_value() && sin.has_value(),
                "seg8_qkvg_f2_sm100: local layers need positions, cos and sin");
    TORCH_CHECK(positions->is_cuda() && positions->scalar_type() == at::kLong &&
                    positions->dim() == 1 && positions->size(0) == M && positions->is_contiguous(),
                "seg8_qkvg_f2_sm100: positions must be a contiguous int64 CUDA [M]");
    for (const auto &t : {*cos, *sin})
      TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 &&
                      t.size(1) == 64 && t.size(0) == cos->size(0) && t.is_contiguous() &&
                      reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                  "seg8_qkvg_f2_sm100: cos / sin must be contiguous BF16 [P, 64], 16-byte aligned");
    epi.pos = positions->data_ptr<int64_t>();
    epi.cos = reinterpret_cast<const bf16 *>(cos->data_ptr<at::BFloat16>());
    epi.sin = reinterpret_cast<const bf16 *>(sin->data_ptr<at::BFloat16>());
    epi.table_rows = cos->size(0);
  }
  l.schedule(per_cta, cta_group);
  run(l, epi);
  return {q, k, v, g};
}
