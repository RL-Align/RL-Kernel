// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 MoE combine / fan-in (SM80+): for each token t and S dispatched rows
// (16 routed experts, then the shared experts),
//   out[t] = cast(((rows[inv[t,0]] + rows[inv[t,1]]) + ...) + rows[inv[t,S-1]])
// in FP32, ascending slot, the slot-0 row copied (not added to zero), every add a
// round-to-nearest __fadd_rn, then rounded once to the output dtype (RNE).
// moe_slot_sum.cu is the top-6 DSv4 variant (its slot count is a compile-time 6 and
// it carries the DSv4 shared/residual epilogue); this one takes any slot count up to
// 32 so 16 routed + 2 shared rows are one fixed-order chain, and the same kernel
// serves the backward fan-in (dx rows of the same slots).
// Each thread owns 8 consecutive columns of one token: no cross-thread reduction, and the
// rows are reached through the inverse table, so the bytes of a token depend only on its
// own rows, never on the dispatch order, the batch, or an expert-parallel partition.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "k31_moe_combine.cu must not be built with --use_fast_math"
#endif

namespace {

constexpr int kMaxSlots = 32;
constexpr int kThreads = 128;  // 7 blocks cover H = 7168; 128 threads and 3 loads were fastest on H20
constexpr int kVec = 8;
constexpr int kBatch = 3;  // row loads kept in flight per thread (3: best occupancy vs ILP)

__device__ __forceinline__ void load8(const float* p, float (&v)[kVec]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[kVec]) {
  const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ void store8(float* p, const float (&v)[kVec]) {
  reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void store8(__nv_bfloat16* p, const float (&v)[kVec]) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i]));
    const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i + 1]));
    o[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint4*>(p) = make_uint4(o[0], o[1], o[2], o[3]);
}

template <typename RowT, typename OutT>
__global__ void __launch_bounds__(kThreads)
    combine_kernel(const RowT* __restrict__ rows, int64_t row_stride, int64_t row_count,
                   const int64_t* __restrict__ inv, int slots, int hidden,
                   OutT* __restrict__ out, int64_t out_stride) {
  const int64_t t = blockIdx.x;
  const int col = (blockIdx.y * kThreads + threadIdx.x) * kVec;
  if (col >= hidden) return;
  const int64_t* idx = inv + t * slots;
  for (int s = 0; s < slots; ++s) {
    CUDA_KERNEL_ASSERT(idx[s] >= 0 && idx[s] < row_count);
  }
  float acc[kVec], v[kBatch][kVec];
  load8(rows + idx[0] * row_stride + col, acc);
  for (int s0 = 1; s0 < slots; s0 += kBatch) {
    const int n = min(kBatch, slots - s0);
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      if (j < n) load8(rows + idx[s0 + j] * row_stride + col, v[j]);
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      if (j < n) {
#pragma unroll
        for (int i = 0; i < kVec; ++i) acc[i] = __fadd_rn(acc[i], v[j][i]);
      }
    }
  }
  store8(out + t * out_stride + col, acc);
}

void check_2d(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.stride(1) == 1 &&
                  (t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kBFloat16),
              "k31_moe_combine: ", name, " must be FP32/BF16 [n, H] with unit column stride");
  const int64_t align = t.scalar_type() == torch::kFloat32 ? 4 : 8;
  TORCH_CHECK(t.size(0) == 0 || (t.stride(0) % align == 0 &&
                                 reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0),
              "k31_moe_combine: ", name, " rows must be 16-byte aligned");
}

template <typename RowT, typename OutT>
void launch(const torch::Tensor& rows, const torch::Tensor& inv, torch::Tensor& out,
            cudaStream_t stream) {
  const int64_t tokens = inv.size(0);
  const int hidden = static_cast<int>(out.size(1));
  const dim3 grid(static_cast<unsigned>(tokens),
                  static_cast<unsigned>((hidden + kThreads * kVec - 1) / (kThreads * kVec)));
  combine_kernel<RowT, OutT><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const RowT*>(rows.data_ptr()), rows.stride(0), rows.size(0), inv.data_ptr<int64_t>(),
      static_cast<int>(inv.size(1)), hidden, reinterpret_cast<OutT*>(out.data_ptr()),
      out.stride(0));
}

template <typename RowT>
void dispatch_out(const torch::Tensor& rows, const torch::Tensor& inv, torch::Tensor& out,
                  cudaStream_t stream) {
  if (out.scalar_type() == torch::kFloat32) {
    launch<RowT, float>(rows, inv, out, stream);
  } else {
    launch<RowT, __nv_bfloat16>(rows, inv, out, stream);
  }
}

}  // namespace

void k31_moe_combine(torch::Tensor rows, torch::Tensor inv, torch::Tensor out) {
  check_2d(rows, "rows");
  check_2d(out, "out");
  TORCH_CHECK(rows.device() == out.device() && inv.device() == out.device(),
              "k31_moe_combine: buffers must share a CUDA device");
  TORCH_CHECK(inv.is_cuda() && inv.scalar_type() == torch::kInt64 && inv.is_contiguous() &&
                  inv.dim() == 2 && inv.size(1) >= 1 && inv.size(1) <= kMaxSlots,
              "k31_moe_combine: inv must be contiguous int64 [T, S] with 1 <= S <= 32");
  const int64_t tokens = inv.size(0);
  TORCH_CHECK(out.size(0) == tokens && out.size(1) == rows.size(1) && out.size(1) % kVec == 0,
              "k31_moe_combine: out must be [T, H] with H % 8 == 0 and H equal to rows'");
  if (tokens == 0) return;
  const c10::cuda::CUDAGuard guard(out.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (rows.scalar_type() == torch::kFloat32) {
    dispatch_out<float>(rows, inv, out, stream);
  } else {
    dispatch_out<__nv_bfloat16>(rows, inv, out, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
