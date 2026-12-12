// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi K3.1 strict grouped projections. One thread owns a full scalar dot.
// Both directions read the same packed storage, including its original K scales.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#if defined(__USE_FAST_MATH__) || defined(__FAST_MATH__)
#error "K31 grouped experts require precise FP32 math"
#endif

std::vector<at::Tensor> mxfp8_act_quant_forward_cuda(at::Tensor x, bool check_finite);

namespace {
using at::Tensor;
using Optional = std::optional<Tensor>;
using BF = __nv_bfloat16;
constexpr int kThreads = 128;
constexpr int kWidth = 3584;
constexpr int kHidden = 3072;
constexpr int kSlots = 16;
constexpr int64_t kMax = std::numeric_limits<int>::max();

void check(const Tensor& x, const Tensor& t, at::ScalarType dtype, int dim) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.scalar_type() == dtype &&
              t.dim() == dim && t.is_contiguous() && !t.is_neg() && t.layout() == at::kStrided,
              "K31 requires contiguous, resolved CUDA tensors of the specified type and rank");
}

void matrix(const Tensor& x, at::ScalarType dtype = at::kBFloat16) {
  check(x, x, dtype, 2);
  const auto* prop = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(prop->major == 9 && prop->minor == 0, "K31 requires Hopper SM90");
  TORCH_CHECK(x.size(0) <= kMax && x.size(1) > 0 && x.size(1) <= kMax, "invalid K31 shape");
}

int blocks(int64_t num, int threads = kThreads) {
  TORCH_CHECK(num > 0 && num <= kMax * threads, "K31 grid.x limit exceeded");
  return static_cast<int>((num - 1) / threads + 1);
}

const BF* bf(const Tensor& x) {
  return reinterpret_cast<const BF*>(x.const_data_ptr<at::BFloat16>());
}
BF* dest(Tensor& x) {
  return reinterpret_cast<BF*>(x.mutable_data_ptr<at::BFloat16>());
}
__device__ __forceinline__ float scale(uint8_t c) {
  return __uint_as_float(c == 0 ? 0x00400000u : static_cast<unsigned>(c) << 23);
}

// One byte per magnitude for bits 29..22 of the positive FP32 value.
// A selector nibble in __byte_perm uses its low three bits. Bits 3 and 2
// of E2M1 supply the sign and bit 30 directly, including for negative zero.
__device__ __forceinline__ unsigned fp4_fields(unsigned codes) {
  return __byte_perm(0xfffefc00u, 0x03020100u, codes);
}

__device__ __forceinline__ float fp4(unsigned codes, unsigned fields, int i) {
  const unsigned hi = ((codes >> (4 * i)) & 12u) << 28;
  const unsigned lo = ((fields >> (8 * i)) & 255u) << 22;
  return __uint_as_float(hi | lo);
}

__device__ __forceinline__ int64_t tid() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// ids is the device-resident expansion of the expert offsets. Guard the
// descriptor value before doing any pointer arithmetic, also on graph replay.
__device__ __forceinline__ int expert(const int* ids, int row, int count) {
  const int id = ids[row];
  CUDA_KERNEL_ASSERT(id >= 0 && id < count);
  return id >= 0 && id < count ? id : 0;
}

// One CTA per candidate row and output tile. Within each 16-row window
// only the first row of a contiguous expert run owns work. Every thread
// sees the same row, so the branches around barriers are uniform.
constexpr int kRows = 16;
static_assert(kWidth % (2 * kThreads) == 0 && kHidden % (2 * kThreads) == 0);
__device__ __forceinline__ int run_length(const int* ids, int row, int m, int id) {
  if (row % kRows && ids[row - 1] == id) return 0;
  const int limit = min(m - row, kRows - row % kRows);
  int length = 1;
  while (length < limit && ids[row + length] == id) ++length;
  return length;
}

template <int Rows, bool MX>
__device__ __forceinline__ void stage(float (&a)[Rows][32], const BF* x, const uint8_t* q,
                                      int row, int length, int width, int b) {
#pragma unroll
  for (int t = threadIdx.x; t < Rows * 32; t += kThreads) {
    // Repeat the last input for unused registers. No padded output is written.
    const int r = row + min(t / 32, length - 1);
    const int64_t off = static_cast<int64_t>(r) * width + b * 32 + t % 32;
    if constexpr (MX) {
      a[t / 32][t % 32] = __half2float(__nv_cvt_fp8_to_halfraw(q[off], __NV_E4M3));
    } else {
      a[t / 32][t % 32] = __bfloat162float(x[off]);
    }
  }
}

template <int Rows, bool MX>
__device__ __forceinline__ void forward_dot(const BF* x, const uint8_t* q, const uint8_t* qs,
    const uint8_t* w, const uint8_t* ws, float* out, int64_t wr, int row, int length, int n, int k) {
  __shared__ float a[Rows][32];
  __shared__ float sa[Rows];
  float acc[Rows] = {};
  for (int b = 0; b < k / 32; ++b) {
    const int64_t pos = wr * (k / 32) + b;
    uint4 bytes;
    // Misaligned buffers always take the single-row path.
    if (Rows == 1 && (reinterpret_cast<uintptr_t>(w) & 15)) {
      memcpy(&bytes, w + pos * 16, sizeof(bytes));
    } else {
      bytes = reinterpret_cast<const uint4*>(w)[pos];
    }
    const float sw = scale(ws[pos]);
    const unsigned words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
    __syncthreads();
    stage<Rows, MX>(a, x, q, row, length, k, b);
    if constexpr (MX) {
      if (threadIdx.x < Rows) {
        const int r = row + min(static_cast<int>(threadIdx.x), length - 1);
        sa[threadIdx.x] = scale(qs[static_cast<int64_t>(r) * (k / 32) + b]);
      }
    }
    __syncthreads();
    float partial[Rows] = {};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const unsigned codes = words[g / 2] >> (16 * (g % 2));
      const unsigned fields = fp4_fields(codes);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float raw = fp4(codes, fields, i);
        const float value = MX ? raw : __fmul_rn(raw, sw);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const float prod = __fmul_rn(a[r][4 * g + i], value);
          if constexpr (MX) partial[r] = __fadd_rn(partial[r], prod);
          else acc[r] = __fadd_rn(acc[r], prod);
        }
      }
    }
    if constexpr (MX) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        acc[r] = __fadd_rn(acc[r], __fmul_rn(__fmul_rn(partial[r], sa[r]), sw));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r < length) out[tid() + r * n] = acc[r];
  }
}

template <bool MX>
__global__ void forward_kernel(const BF* x, const uint8_t* q, const uint8_t* qs,
                               const uint8_t* w, const uint8_t* ws, const int* ids,
                               float* out, int experts, int n, int k, int m) {
  const int row = tid() / n;
  const int id = expert(ids, row, experts);
  const int len = (reinterpret_cast<uintptr_t>(w) & 15) ? 1 : run_length(ids, row, m, id);
  if (!len) return;
  const int64_t wr = static_cast<int64_t>(id) * n + tid() % n;
  if (len == 1) forward_dot<1, MX>(x, q, qs, w, ws, out, wr, row, len, n, k);
  else if (len <= 4) forward_dot<4, MX>(x, q, qs, w, ws, out, wr, row, len, n, k);
  else if (len <= 8) forward_dot<8, MX>(x, q, qs, w, ws, out, wr, row, len, n, k);
  else forward_dot<16, MX>(x, q, qs, w, ws, out, wr, row, len, n, k);
}

// Adjacent K columns share one packed byte and one original scale.
// Each lane keeps two independent accumulators in ascending N order.
template <int K, int Rows>
__device__ __forceinline__ void dx_dot(const BF* g, const uint8_t* w, const uint8_t* ws,
                                       float* dx, int64_t first, int row, int col, int len, int n) {
  __shared__ float a[Rows][32];
  float acc[Rows][2] = {};
  for (int b = 0; b < n / 32; ++b) {
    __syncthreads();
    stage<Rows, false>(a, g, nullptr, row, len, n, b);
    __syncthreads();
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int64_t p = first + b * 32 + j;
      const unsigned codes = w[p * (K / 2) + col / 2];
      const unsigned fields = fp4_fields(codes);
      const float sw = scale(ws[p * (K / 32) + col / 32]);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float v = __fmul_rn(fp4(codes, fields, c), sw);
        const float weight = __bfloat162float(__float2bfloat16_rn(v));
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          acc[r][c] = __fadd_rn(acc[r][c], __fmul_rn(a[r][j], weight));
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r < len) {
      float* ptr = dx + static_cast<int64_t>(row + r) * K + col;
      ptr[0] = acc[r][0];
      ptr[1] = acc[r][1];
    }
  }
}

template <int K>
__global__ void dx_kernel(const BF* g, const uint8_t* w, const uint8_t* ws,
                          const int* ids, float* dx, int experts, int n, int m) {
  const int row = tid() / (K / 2);
  const int col = (tid() % (K / 2)) * 2;
  const int id = expert(ids, row, experts);
  const int len = run_length(ids, row, m, id);
  if (!len) return;
  const int64_t first = static_cast<int64_t>(id) * n;
  if (len <= 2) dx_dot<K, 2>(g, w, ws, dx, first, row, col, len, n);
  else if (len <= 8) dx_dot<K, 8>(g, w, ws, dx, first, row, col, len, n);
  else dx_dot<K, 16>(g, w, ws, dx, first, row, col, len, n);
}

void projection(const Tensor& x, const Tensor& w, const Tensor& s, const Tensor& ids,
                bool transpose) {
  matrix(x);
  check(x, w, at::kByte, 3);
  check(x, s, at::kByte, 3);
  check(x, ids, at::kInt, 1);
  const auto n = w.size(1);
  const auto k = n == 2 * kHidden ? kWidth : kHidden;
  TORCH_CHECK((n == 2 * kHidden || n == kWidth) && w.size(0) > 0 && w.size(0) <= 896 &&
              w.size(2) == k / 2 && s.size(0) == w.size(0) && s.size(1) == n &&
              s.size(2) == k / 32 && x.size(1) == (transpose ? n : k) &&
              ids.numel() == x.size(0), "invalid K31 packed projection or descriptor");
}

__global__ void combine(const BF* rows, const float* p, BF* out) {
  const int64_t i = tid();
  const int64_t first = i / kWidth * kSlots;
  const int64_t start = first * kWidth + i % kWidth;
  float v = __bfloat162float(rows[start]);
  if (p) v = __fmul_rn(v, p[first]);
#pragma unroll
  for (int s = 1; s < kSlots; ++s) {
    const float y = __bfloat162float(rows[start + s * kWidth]);
    v = __fadd_rn(v, p ? __fmul_rn(y, p[first + s]) : y);
  }
  out[i] = __float2bfloat16_rn(v);
}

__global__ void combine_bwd(const BF* rows, const float* p, const BF* g, BF* dy, float* dp) {
  const int64_t row = tid() / 32;
  const int lane = threadIdx.x % 32;
  float acc[4] = {};
#pragma unroll 4
  for (int j = 0; j < kWidth / 128; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 128 * j + 4 * lane + i;
      const int64_t idx = row * kWidth + d;
      const float v = __bfloat162float(g[(row / kSlots) * kWidth + d]);
      dy[idx] = __float2bfloat16_rn(p ? __fmul_rn(v, p[row]) : v);
      if (p) acc[i] = __fadd_rn(acc[i], __fmul_rn(v, __bfloat162float(rows[idx])));
    }
  }
  if (!p) return;
  float z = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
#pragma unroll
  for (int stride = 16; stride; stride >>= 1) {
    const float rhs = __shfl_down_sync(0xffffffffu, z, stride);
    if (lane < stride) z = __fadd_rn(z, rhs);
  }
  if (!lane) dp[row] = z;
}

void home(const Tensor& x, const Optional& p) {
  matrix(x);
  TORCH_CHECK(x.size(1) == kWidth && x.size(0) % kSlots == 0, "expected 16 complete slots");
  if (p) {
    check(x, *p, at::kFloat, 2);
    TORCH_CHECK(p->size(0) == x.size(0) / kSlots && p->size(1) == kSlots, "invalid p");
  }
}

// SiTU-GLU v1. The same 256 logical partial sums are used at every M.
template <bool Backward>
__global__ void situ(const BF* z, const float* p, const BF* dh, BF* out, float* dp) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int64_t begin = static_cast<int64_t>(row) * kHidden;
  float acc = 0.f;
  for (int group = lane; group < kHidden / 8; group += 256) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i = group * 8 + j;
      const int64_t gate = begin * 2 + i;
      const float g = __bfloat162float(z[gate]);
      const float u = __bfloat162float(z[gate + kHidden]);
      const float tg = tanhf(__fdiv_rn(g, 4.f));
      const float tu = tanhf(__fdiv_rn(u, 25.f));
      const float sig = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g)));
      const float a = __fmul_rn(__fmul_rn(4.f, tg), sig);
      const float b = __fmul_rn(25.f, tu);
      if constexpr (Backward) {
        const float v = __bfloat162float(dh[begin + i]);
        const float d = p ? __fmul_rn(v, p[row]) : v;
        const float da = __fadd_rn(__fmul_rn(__fsub_rn(1.f, __fmul_rn(tg, tg)), sig),
                                   __fmul_rn(a, __fsub_rn(1.f, sig)));
        const float db = __fsub_rn(1.f, __fmul_rn(tu, tu));
        out[gate] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(d, b), da));
        out[gate + kHidden] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(d, a), db));
        if (p) acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(v, a), b));
      } else {
        const float h = __fmul_rn(a, b);
        out[begin + i] = __float2bfloat16_rn(p ? __fmul_rn(h, p[row]) : h);
      }
    }
  }
  if (Backward && p) {
    __shared__ float sums[256];
    sums[lane] = acc;
    for (int stride = 128; stride; stride >>= 1) {
      __syncthreads();
      if (lane < stride) sums[lane] = __fadd_rn(sums[lane], sums[lane + stride]);
    }
    if (lane == 0) dp[row] = sums[0];
  }
}

// LoRA A uses the 32-lane, eight-column sequence of k31-lora-v1.
// B and both input VJPs instead require a serial inner dimension.
template <bool Down, bool Transpose>
__global__ void linear(const BF* x, const float* d, const BF* w, const int* ids, float* out,
                       int64_t size, int banks, int cols, int inner) {
  const int64_t index = Down ? tid() / 32 : tid();
  if (index >= size) return;
  const int row = index / cols;
  const int j = index % cols;
  const int64_t bank = banks == 1 ? 0 : expert(ids, row, banks);
  const int64_t start = static_cast<int64_t>(row) * inner;
  w += bank * cols * inner;
  float acc = 0.f;
  if constexpr (Down) {
    const int lane = threadIdx.x % 32;
    for (int64_t group = lane * 8; group < inner; group += 256) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __bfloat162float(x[start + group + i]);
        const float b = __bfloat162float(w[static_cast<int64_t>(j) * inner + group + i]);
        acc = __fadd_rn(acc, __fmul_rn(a, b));
      }
    }
    float total = 0.f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      total = __fadd_rn(total, __shfl_sync(0xffffffffu, acc, l));
    }
    if (lane == 0) out[index] = total;
  } else {
    for (int64_t i = 0; i < inner; ++i) {
      const float a = Transpose ? d[start + i] : __bfloat162float(x[start + i]);
      const float b = __bfloat162float(w[Transpose ? i * cols + j : j * inner + i]);
      acc = __fadd_rn(acc, __fmul_rn(a, b));
    }
    out[index] = acc;
  }
}

// Rows are in canonical key order for each segment. One accumulator owns a
// complete parameter gradient across all microbatches, including empty banks.
__global__ void param_grad(const BF* x, const float* d, const int* offsets, BF* out,
                           int64_t size, int m, int n, int k) {
  const int64_t i = tid();
  if (i >= size) return;
  const int e = i / k / n;
  const int begin = offsets[e], end = offsets[e + 1];
  CUDA_KERNEL_ASSERT(0 <= begin && begin <= end && end <= m);
  if (begin < 0 || end > m) return;
  float sum = 0.f;
  for (int64_t row = begin; row < end; ++row) {
    sum = __fadd_rn(sum, __fmul_rn(d[row * n + i / k % n], __bfloat162float(x[row * k + i % k])));
  }
  out[i] = __float2bfloat16_rn(sum);
}
}  // namespace

const char* k31_mxfp4_grouped_gemm_kernel_id() {
  return "k31-mxfp4-tile16x128-sm90-v2";
}

Tensor k31_mxfp4_grouped_gemm_fwd(const Tensor& x, const Tensor& w, const Tensor& s,
                                   const Tensor& ids, bool mx) {
  projection(x, w, s, ids, false);
  const c10::cuda::CUDAGuard guard(x.device());
  auto acc = at::empty({x.size(0), w.size(1)}, x.options().dtype(at::kFloat));
  if (!x.size(0)) return acc;
  const int grid = blocks(acc.numel());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (mx) {
    auto q = mxfp8_act_quant_forward_cuda(x, true);
    at::_assert_async(q[2].eq(0).all(), "non-finite K31 MXFP8 activation");
    forward_kernel<true><<<grid, kThreads, 0, stream>>>(
        nullptr, q[0].data_ptr<uint8_t>(), q[1].data_ptr<uint8_t>(), w.data_ptr<uint8_t>(),
        s.data_ptr<uint8_t>(), ids.data_ptr<int>(), acc.data_ptr<float>(),
        w.size(0), w.size(1), x.size(1), x.size(0));
  } else {
    forward_kernel<false><<<grid, kThreads, 0, stream>>>(
        bf(x), nullptr, nullptr, w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(),
        ids.data_ptr<int>(), acc.data_ptr<float>(), w.size(0), w.size(1), x.size(1), x.size(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return acc;
}

Tensor k31_mxfp4_grouped_gemm_bwd_dx(const Tensor& g, const Tensor& w, const Tensor& s,
                                      const Tensor& ids) {
  projection(g, w, s, ids, true);
  const c10::cuda::CUDAGuard guard(g.device());
  auto dx = at::empty({g.size(0), w.size(2) * 2}, g.options().dtype(at::kFloat));
  if (!g.size(0)) return dx;
  const int grid = blocks(dx.numel() / 2);
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel) {
    kernel<<<grid, kThreads, 0, stream>>>(bf(g), w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(),
                                         ids.data_ptr<int>(), dx.data_ptr<float>(),
                                         w.size(0), g.size(1), g.size(0));
  };
  if (dx.size(1) == kWidth) launch(dx_kernel<kWidth>);
  else launch(dx_kernel<kHidden>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

Tensor k31_mxfp4_ep_combine_fwd(const Tensor& rows, const Optional& p) {
  home(rows, p);
  const c10::cuda::CUDAGuard guard(rows.device());
  auto y = at::empty({rows.size(0) / kSlots, kWidth}, rows.options());
  if (!rows.size(0)) return y;
  combine<<<blocks(y.numel()), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(rows), p ? p->data_ptr<float>() : nullptr, dest(y));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<Tensor> k31_mxfp4_ep_combine_bwd(const Tensor& rows, const Optional& p,
                                             const Tensor& g) {
  home(rows, p);
  check(rows, g, at::kBFloat16, 2);
  TORCH_CHECK(g.size(0) == rows.size(0) / kSlots && g.size(1) == kWidth, "invalid d_comb");
  const c10::cuda::CUDAGuard guard(rows.device());
  auto dy = at::empty_like(rows);
  auto dp = p ? at::empty_like(*p) : at::empty({0}, g.options().dtype(at::kFloat));
  if (!rows.size(0)) return {dy, dp};
  combine_bwd<<<blocks(rows.size(0), 4), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(rows), p ? p->data_ptr<float>() : nullptr, bf(g), dest(dy), dp.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dy, dp};
}

std::vector<Tensor> k31_mxfp4_situ(const Tensor& z, const Optional& p, const Optional& dh) {
  matrix(z);
  const int64_t m = z.size(0);
  TORCH_CHECK(z.size(1) == 2 * kHidden, "expected packed gate and up");
  if (p) {
    check(z, *p, at::kFloat, 1);
    TORCH_CHECK(p->size(0) == m, "invalid owner weights");
  }
  if (dh) {
    check(z, *dh, at::kBFloat16, 2);
    TORCH_CHECK(dh->size(0) == m && dh->size(1) == kHidden, "invalid dh");
  }
  const c10::cuda::CUDAGuard guard(z.device());
  auto out = at::empty({m, dh ? 2 * kHidden : kHidden}, z.options());
  auto dp = dh && p ? at::empty_like(*p) : at::empty({0}, z.options().dtype(at::kFloat));
  if (!m) return {out, dp};
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (dh) {
    situ<true><<<m, 256, 0, stream>>>(bf(z), p ? p->data_ptr<float>() : nullptr,
                                      bf(*dh), dest(out), dp.data_ptr<float>());
  } else {
    situ<false><<<m, 256, 0, stream>>>(bf(z), p ? p->data_ptr<float>() : nullptr,
                                       nullptr, dest(out), nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, dp};
}

Tensor k31_mxfp4_lora_linear(const Tensor& x, const Tensor& w, const Tensor& ids,
                              bool down, bool transpose) {
  matrix(x, transpose ? at::kFloat : at::kBFloat16);
  check(x, w, at::kBFloat16, 3);
  check(x, ids, at::kInt, 1);
  const int64_t cols = w.size(transpose ? 2 : 1);
  TORCH_CHECK(w.size(0) > 0 && w.size(0) <= 896 && cols > 0 && cols <= kMax &&
              w.size(transpose ? 1 : 2) == x.size(1) && ids.numel() == x.size(0) &&
              (!down || (!transpose && x.size(1) % 8 == 0)), "invalid K31 adapter");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty({x.size(0), cols}, x.options().dtype(at::kFloat));
  if (!x.size(0)) return y;
  const int grid = blocks(y.numel(), down ? 4 : kThreads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel, const BF* v, const float* d) {
    kernel<<<grid, kThreads, 0, stream>>>(v, d, bf(w), ids.data_ptr<int>(), y.data_ptr<float>(),
                                         y.numel(), w.size(0), cols, x.size(1));
  };
  if (transpose) launch(linear<false, true>, nullptr, x.data_ptr<float>());
  else if (down) launch(linear<true, false>, bf(x), nullptr);
  else launch(linear<false, false>, bf(x), nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

Tensor k31_mxfp4_lora_grad(const Tensor& x, const Tensor& d, const Tensor& offsets) {
  matrix(x);
  check(x, d, at::kFloat, 2);
  check(x, offsets, at::kInt, 1);
  TORCH_CHECK(d.size(0) == x.size(0) && d.size(1) > 0 && d.size(1) <= kMax &&
              offsets.numel() >= 2 && offsets.numel() <= 897, "invalid K31 adapter reduction");
  const c10::cuda::CUDAGuard guard(x.device());
  auto result = at::empty({offsets.numel() - 1, d.size(1), x.size(1)}, x.options());
  param_grad<<<blocks(result.numel()), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), d.data_ptr<float>(), offsets.data_ptr<int>(), dest(result),
      result.numel(), x.size(0), d.size(1), x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}
