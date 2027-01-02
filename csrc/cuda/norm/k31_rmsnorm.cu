// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 RMSNorm, numeric profile ``k31-rmsnorm-v1`` (RFC #924 item 08), and the deterministic
// embedding weight-gradient segment fold.
//
// RMSNorm. One row of H BF16 values is owned by TPR = row_threads(H / 8) threads (32/64/128/256,
// a function of H only). Thread t loads the 16-byte vectors v = t + k * TPR (k = 0..7) once and
// keeps them in registers. The FP32 statistic is fixed by H alone:
//   acc_t   = left fold over (k ascending, element ascending) of x * x
//   warp    = butterfly __shfl_xor 16, 8, 4, 2, 1 of acc_t
//   sum     = left fold of the row's warp results in warp order
//   rstd    = 1 / sqrt(sum / H + eps)       (correctly rounded sqrt and divisions, no rsqrtf)
// so a row's bytes never depend on other rows, the row count or the row's position. Every
// operation is an explicit round-to-nearest intrinsic (no FMA contraction), which lets the PyTorch
// golden ``rl_engine.reference.norm.k31_rmsnorm`` reproduce the result bit for bit on CPU or GPU.
//   fp32_epilogue:     y = bf16(x * rstd * w)
//   round_then_weight: y = bf16(bf16(x * rstd) * w)
// Backward dx is row-local with the same tree: g = dy * w (rounded to BF16 for
// round_then_weight), xh = x * rstd, c = sum(g * xh) / H, dx = bf16((g - xh * c) * rstd).
//
// Embedding dW. Token positions are stably sorted by id on the host side; for each distinct id
// one thread per column left-folds its occurrences in token order in FP32 (starting from the first
// value, as the reference does) and writes one BF16 row. Memory is O(tokens * H) instead of the
// reference's padded [unique, max_count, H] FP32 buffer, and the bytes are identical.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_rmsnorm requires precise FP32 math (do not build with --use_fast_math)"
#endif

namespace k31_rmsnorm {

constexpr int kBlock = 256;
constexpr int kVec = 8;     // BF16 values per 16-byte vector
constexpr int kMaxVpt = 8;  // vectors per thread

inline int row_threads(int64_t nvec) {
  return nvec <= 128 ? 32 : (nvec <= 256 ? 64 : (nvec <= 1024 ? 128 : 256));
}

__device__ __forceinline__ void unpack(const uint4& v, float f[kVec]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < kVec / 2; ++i) {
    const float2 t = __bfloat1622float2(p[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack(const float f[kVec]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < kVec / 2; ++i) p[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return v;
}

__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// Fixed-order row reduction. Every thread of the block must call it (it may __syncthreads).
template <int TPR>
__device__ __forceinline__ float row_sum(float v, float* smem) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  if constexpr (TPR == 32) {
    return v;
  } else {
    constexpr int kWarps = TPR / 32;
    float* row_smem = smem + (threadIdx.x / TPR) * kWarps;
    if ((threadIdx.x & 31) == 0) row_smem[(threadIdx.x % TPR) >> 5] = v;
    __syncthreads();
    float s = row_smem[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) s = __fadd_rn(s, row_smem[i]);
    return s;
  }
}

template <int TPR, bool RTW>
__global__ void __launch_bounds__(kBlock)
    fwd_kernel(const uint4* __restrict__ x, const uint4* __restrict__ w, uint4* __restrict__ y,
               float* __restrict__ rstd, int64_t rows, int nvec, float h, float eps) {
  __shared__ float smem[kBlock / 32];
  const int t = threadIdx.x % TPR;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (kBlock / TPR) + threadIdx.x / TPR;
  const bool valid = row < rows;
  const uint4* xr = x + (valid ? row : 0) * nvec;
  uint4 xv[kMaxVpt];
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < kMaxVpt; ++k) {
    const int v = t + k * TPR;
    if (valid && v < nvec) {
      xv[k] = __ldg(xr + v);
      float f[kVec];
      unpack(xv[k], f);
#pragma unroll
      for (int e = 0; e < kVec; ++e) acc = __fadd_rn(acc, __fmul_rn(f[e], f[e]));
    }
  }
  const float sum = row_sum<TPR>(acc, smem);
  if (!valid) return;
  const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, h), eps)));
  if (t == 0) rstd[row] = r;
  uint4* yr = y + row * nvec;
#pragma unroll
  for (int k = 0; k < kMaxVpt; ++k) {
    const int v = t + k * TPR;
    if (v < nvec) {
      float f[kVec], g[kVec], o[kVec];
      unpack(xv[k], f);
      unpack(__ldg(w + v), g);
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        float n = __fmul_rn(f[e], r);
        if constexpr (RTW) n = round_bf16(n);
        o[e] = __fmul_rn(n, g[e]);
      }
      yr[v] = pack(o);
    }
  }
}

template <int TPR, bool RTW>
__global__ void __launch_bounds__(kBlock)
    bwd_dx_kernel(const uint4* __restrict__ dy, const uint4* __restrict__ x,
                  const uint4* __restrict__ w, const float* __restrict__ rstd,
                  uint4* __restrict__ dx, int64_t rows, int nvec, float h) {
  __shared__ float smem[kBlock / 32];
  const int t = threadIdx.x % TPR;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (kBlock / TPR) + threadIdx.x / TPR;
  const bool valid = row < rows;
  const int64_t base = (valid ? row : 0) * nvec;
  const float r = valid ? rstd[row] : 0.0f;
  uint4 xv[kMaxVpt], dv[kMaxVpt];
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < kMaxVpt; ++k) {
    const int v = t + k * TPR;
    if (valid && v < nvec) {
      xv[k] = __ldg(x + base + v);
      dv[k] = __ldg(dy + base + v);
      float fx[kVec], fd[kVec], fw[kVec];
      unpack(xv[k], fx);
      unpack(dv[k], fd);
      unpack(__ldg(w + v), fw);
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        float g = __fmul_rn(fd[e], fw[e]);
        if constexpr (RTW) g = round_bf16(g);
        acc = __fadd_rn(acc, __fmul_rn(g, __fmul_rn(fx[e], r)));
      }
    }
  }
  const float dot = row_sum<TPR>(acc, smem);
  if (!valid) return;
  const float c = __fdiv_rn(dot, h);
  uint4* out = dx + base;
#pragma unroll
  for (int k = 0; k < kMaxVpt; ++k) {
    const int v = t + k * TPR;
    if (v < nvec) {
      float fx[kVec], fd[kVec], fw[kVec], o[kVec];
      unpack(xv[k], fx);
      unpack(dv[k], fd);
      unpack(__ldg(w + v), fw);
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        float g = __fmul_rn(fd[e], fw[e]);
        if constexpr (RTW) g = round_bf16(g);
        const float xh = __fmul_rn(fx[e], r);
        o[e] = __fmul_rn(__fsub_rn(g, __fmul_rn(xh, c)), r);
      }
      out[v] = pack(o);
    }
  }
}

__global__ void __launch_bounds__(kBlock)
    embedding_dw_fold_kernel(const __nv_bfloat16* __restrict__ grad,
                             const int64_t* __restrict__ order, const int64_t* __restrict__ starts,
                             const int64_t* __restrict__ counts, const int64_t* __restrict__ ids,
                             __nv_bfloat16* __restrict__ out, int64_t hidden, int64_t tokens,
                             int64_t order_len, int64_t vocab) {
  const int64_t u = blockIdx.x;
  const int64_t col = static_cast<int64_t>(blockIdx.y) * kBlock + threadIdx.x;
  if (col >= hidden) return;
  // Defensive bounds: the Python caller validates ids and builds starts/counts/order itself,
  // but the binding is exported, so a malformed group writes nothing instead of reading or
  // writing out of bounds.
  const int64_t s = starts[u];
  const int64_t n = counts[u];
  const int64_t id = ids[u];
  if (n <= 0 || s < 0 || s > order_len - n || id < 0 || id >= vocab) return;
  float acc = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t pos = order[s + i];
    if (pos < 0 || pos >= tokens) return;
    const float v = __bfloat162float(grad[pos * hidden + col]);
    acc = i == 0 ? v : __fadd_rn(acc, v);  // start from the first value, as the reference does
  }
  out[id * hidden + col] = __float2bfloat16_rn(acc);
}

void check_bf16(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16, "k31_rmsnorm: ",
              name, " must be a contiguous CUDA bfloat16 tensor");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "k31_rmsnorm: ", name,
              " must be 16-byte aligned");
}

int64_t check_rows(const torch::Tensor& x, const torch::Tensor& w) {
  check_bf16(x, "x");
  check_bf16(w, "weight");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && w.size(0) == x.size(1),
              "k31_rmsnorm: x must be [rows, H] and weight [H]");
  TORCH_CHECK(w.device() == x.device(), "k31_rmsnorm: weight must be on the device of x");
  const int64_t hidden = x.size(1);
  TORCH_CHECK(hidden > 0 && hidden % kVec == 0 && hidden <= 16384,
              "k31_rmsnorm: H must be a positive multiple of 8 and at most 16384, got ", hidden);
  return hidden / kVec;
}

template <bool RTW>
void launch_fwd(int tpr, const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& y,
                torch::Tensor& rstd, int nvec, float eps, cudaStream_t stream) {
  const int64_t rows = x.size(0);
  const int64_t blocks = (rows + kBlock / tpr - 1) / (kBlock / tpr);
  const auto* xp = reinterpret_cast<const uint4*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint4*>(w.data_ptr());
  auto* yp = reinterpret_cast<uint4*>(y.data_ptr());
  float* rp = rstd.data_ptr<float>();
  const float h = static_cast<float>(x.size(1));
#define K31_FWD(T) \
  fwd_kernel<T, RTW><<<blocks, kBlock, 0, stream>>>(xp, wp, yp, rp, rows, nvec, h, eps)
  switch (tpr) {
    case 32: K31_FWD(32); break;
    case 64: K31_FWD(64); break;
    case 128: K31_FWD(128); break;
    default: K31_FWD(256); break;
  }
#undef K31_FWD
}

template <bool RTW>
void launch_bwd(int tpr, const torch::Tensor& dy, const torch::Tensor& x, const torch::Tensor& w,
                const torch::Tensor& rstd, torch::Tensor& dx, int nvec, cudaStream_t stream) {
  const int64_t rows = x.size(0);
  const int64_t blocks = (rows + kBlock / tpr - 1) / (kBlock / tpr);
  const auto* dp = reinterpret_cast<const uint4*>(dy.data_ptr());
  const auto* xp = reinterpret_cast<const uint4*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint4*>(w.data_ptr());
  const float* rp = rstd.data_ptr<float>();
  auto* op = reinterpret_cast<uint4*>(dx.data_ptr());
  const float h = static_cast<float>(x.size(1));
#define K31_BWD(T) \
  bwd_dx_kernel<T, RTW><<<blocks, kBlock, 0, stream>>>(dp, xp, wp, rp, op, rows, nvec, h)
  switch (tpr) {
    case 32: K31_BWD(32); break;
    case 64: K31_BWD(64); break;
    case 128: K31_BWD(128); break;
    default: K31_BWD(256); break;
  }
#undef K31_BWD
}

}  // namespace k31_rmsnorm

std::vector<torch::Tensor> k31_rmsnorm_forward_cuda(torch::Tensor x, torch::Tensor weight,
                                                    double eps, bool round_then_weight) {
  using namespace k31_rmsnorm;
  const int64_t nvec = check_rows(x, weight);
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({x.size(0)}, x.options().dtype(at::kFloat));
  if (x.size(0) == 0) return {y, rstd};
  const int tpr = row_threads(nvec);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (round_then_weight) {
    launch_fwd<true>(tpr, x, weight, y, rstd, static_cast<int>(nvec), static_cast<float>(eps),
                     stream);
  } else {
    launch_fwd<false>(tpr, x, weight, y, rstd, static_cast<int>(nvec), static_cast<float>(eps),
                      stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, rstd};
}

torch::Tensor k31_rmsnorm_backward_dx_cuda(torch::Tensor dy, torch::Tensor x, torch::Tensor weight,
                                           torch::Tensor rstd, bool round_then_weight) {
  using namespace k31_rmsnorm;
  const int64_t nvec = check_rows(x, weight);
  check_bf16(dy, "dy");
  TORCH_CHECK(dy.sizes() == x.sizes(), "k31_rmsnorm: dy must have the shape of x");
  TORCH_CHECK(dy.device() == x.device() && rstd.device() == x.device(),
              "k31_rmsnorm: dy and rstd must be on the device of x");
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.scalar_type() == at::kFloat &&
                  rstd.dim() == 1 && rstd.size(0) == x.size(0),
              "k31_rmsnorm: rstd must be a contiguous CUDA float32 [rows] tensor");
  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = torch::empty_like(x);
  if (x.size(0) == 0) return dx;
  const int tpr = row_threads(nvec);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (round_then_weight) {
    launch_bwd<true>(tpr, dy, x, weight, rstd, dx, static_cast<int>(nvec), stream);
  } else {
    launch_bwd<false>(tpr, dy, x, weight, rstd, dx, static_cast<int>(nvec), stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

void k31_embedding_dw_fold_cuda(torch::Tensor grad, torch::Tensor order, torch::Tensor starts,
                                torch::Tensor counts, torch::Tensor ids, torch::Tensor out) {
  using namespace k31_rmsnorm;
  TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.scalar_type() == at::kBFloat16 &&
                  grad.dim() == 2,
              "k31_embedding_dw_fold: grad must be a contiguous CUDA bfloat16 [tokens, H] tensor");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(1) == grad.size(1),
              "k31_embedding_dw_fold: out must be a contiguous CUDA bfloat16 [vocab, H] tensor");
  TORCH_CHECK(out.device() == grad.device(),
              "k31_embedding_dw_fold: out must be on the device of grad");
  for (const auto* t : {&order, &starts, &counts, &ids}) {
    TORCH_CHECK(
        t->is_cuda() && t->is_contiguous() && t->scalar_type() == at::kLong && t->dim() == 1,
        "k31_embedding_dw_fold: index tensors must be contiguous CUDA int64 vectors");
    TORCH_CHECK(t->device() == grad.device(),
                "k31_embedding_dw_fold: index tensors must be on the device of grad");
  }
  const int64_t unique = ids.size(0);
  TORCH_CHECK(starts.size(0) == unique && counts.size(0) == unique,
              "k31_embedding_dw_fold: starts/counts/ids length mismatch");
  if (unique == 0) return;
  const int64_t hidden = grad.size(1);
  TORCH_CHECK(hidden > 0, "k31_embedding_dw_fold: H must be positive");
  const c10::cuda::CUDAGuard guard(grad.device());
  const dim3 grid(static_cast<unsigned>(unique),
                  static_cast<unsigned>((hidden + kBlock - 1) / kBlock));
  TORCH_CHECK(grid.y <= 65535, "k31_embedding_dw_fold: H too large");
  embedding_dw_fold_kernel<<<grid, kBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(grad.data_ptr()), order.data_ptr<int64_t>(),
      starts.data_ptr<int64_t>(), counts.data_ptr<int64_t>(), ids.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hidden, grad.size(0), order.size(0),
      out.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
