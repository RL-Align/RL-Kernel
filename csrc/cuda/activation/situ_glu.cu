// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict SiTU-GLU activation, numeric profile ``situ-glu-cuda-v1`` (Kimi-K3.1-Pro,
// RFC #924 work item 23 ``situ_glu_activation``).
//
//     out[r, c] = beta * tanh(g / beta) * sigmoid(g) * up(u) * w[r]
//
// x is [rows, 2*I]: gate g = x[:, :I], up u = x[:, I:]. up(u) = lb * tanh(u / lb) when a
// linear beta lb is given, else u. w is an optional FP32 per-row routing weight (MoE).
//
// Frozen arithmetic (FP32 throughout, every rounding explicit, strictly left to right)
// ------------------------------------------------------------------------------------
// Forward (elementwise; no cross-element reduction):
//     a = __fmul_rn(beta, tanhf(__fdiv_rn(g, beta)))
//     s = __fdiv_rn(1, __fadd_rn(1, expf(-g)))
//     p = __fmul_rn(a, s)
//     U = lb ? __fmul_rn(lb, tanhf(__fdiv_rn(u, lb))) : u
//     out = __fmul_rn(p, U);  out = __fmul_rn(out, w[r])   (the last only with w)
//     out is rounded to the dtype of x (RN).
// Backward (recomputes a, s, p, U exactly as the forward; tg = tanhf(g / beta),
// tu = tanhf(u / lb)):
//     omt = __fsub_rn(1, __fmul_rn(tg, tg))
//     dpdg = __fadd_rn(__fmul_rn(omt, s), __fmul_rn(p, __fsub_rn(1, s)))
//     dg = ((dout * w) * U) * dpdg                  (without w: (dout * U) * dpdg)
//     du = ((dout * w) * p) * (1 - tu * tu)         (without lb: (dout * w) * p)
//     dx is rounded to the dtype of x; dout has the dtype of x.
//     dw[r] = sum_c ((dout * p) * U)                (FP32, only with w)
// dw reduction order (a function of I only: independent of the number of rows, of the
// other rows and of pointer alignment):
//     VEC = 8 if I % 8 == 0 else 1. One block of kThreads = 256 threads per row; thread t
//     owns the column groups v = t, t + 256, t + 512, ... < I / VEC, each the VEC
//     consecutive columns [v * VEC, (v + 1) * VEC). It keeps one running sum
//         acc = 0; for each owned group in ascending v, for j = 0..VEC-1:
//             acc = __fadd_rn(acc, (dout * p) * U at column v * VEC + j)
//     stores it to shared[t], then a tree: for s = 128, 64, ..., 1:
//     shared[t] = shared[t] + shared[t + s] for t < s (barrier after each level);
//     dw[r] = shared[0].
// Alignment only selects 16-byte vector or scalar memory instructions, never the order.
// No atomics anywhere, so results are bitwise deterministic and a row's result does not
// depend on the other rows of the batch.
// tanhf/expf are the accurate CUDA libm routines; fast math is rejected below.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>

#if defined(__USE_FAST_MATH__)
#error "situ_glu.cu requires precise FP32 math (tanhf/expf); do not build with --use_fast_math"
#endif

namespace rl_situ {

constexpr int kThreads = 256;  // backward block size: fixed, part of the dw reduction order
constexpr int kFwdThreads = 128;

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }

// VEC consecutive elements, as 16-byte transactions when ALIGNED (VEC * sizeof(T) is then
// a multiple of 16), else element by element. Values and order are identical either way.
template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void load_vec(const T* __restrict__ p, float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    uint4 raw[N];
#pragma unroll
    for (int i = 0; i < N; ++i) raw[i] = reinterpret_cast<const uint4*>(p)[i];
    const T* e = reinterpret_cast<const T*>(raw);
#pragma unroll
    for (int j = 0; j < VEC; ++j) f[j] = to_f32<T>(e[j]);
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) f[j] = to_f32<T>(p[j]);
  }
}

template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void store_vec(T* __restrict__ p, const float (&f)[VEC]) {
  if constexpr (ALIGNED) {
    constexpr int N = VEC * sizeof(T) / 16;
    uint4 raw[N];
    T* e = reinterpret_cast<T*>(raw);
#pragma unroll
    for (int j = 0; j < VEC; ++j) e[j] = from_f32<T>(f[j]);
#pragma unroll
    for (int i = 0; i < N; ++i) reinterpret_cast<uint4*>(p)[i] = raw[i];
  } else {
#pragma unroll
    for (int j = 0; j < VEC; ++j) p[j] = from_f32<T>(f[j]);
  }
}

struct Terms {
  float tg, s, p, U, tu;
};

// Shared by forward and backward so both see the same bits.
__device__ __forceinline__ Terms situ_terms(float g, float u, float beta, float lb, bool has_lb) {
  Terms t;
  t.tg = tanhf(__fdiv_rn(g, beta));
  const float a = __fmul_rn(beta, t.tg);
  t.s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
  t.p = __fmul_rn(a, t.s);
  if (has_lb) {
    t.tu = tanhf(__fdiv_rn(u, lb));
    t.U = __fmul_rn(lb, t.tu);
  } else {
    t.tu = 0.0f;
    t.U = u;
  }
  return t;
}

// grid: rows; block: kFwdThreads. Thread t handles column groups t, t + kFwdThreads, ...
template <typename T, int VEC, bool ALIGNED>
__global__ void __launch_bounds__(kFwdThreads)
    situ_fwd_kernel(const T* __restrict__ x, const float* __restrict__ w, T* __restrict__ out,
                    int64_t I, float beta, float lb, bool has_lb) {
  const int64_t r = blockIdx.x;
  const T* xr = x + r * 2 * I;
  T* outr = out + r * I;
  const float wr = w != nullptr ? w[r] : 1.0f;
  for (int64_t v = threadIdx.x; v * VEC < I; v += kFwdThreads) {
    const int64_t c = v * VEC;
    float g[VEC], u[VEC], o[VEC];
    load_vec<T, VEC, ALIGNED>(xr + c, g);
    load_vec<T, VEC, ALIGNED>(xr + I + c, u);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const Terms t = situ_terms(g[j], u[j], beta, lb, has_lb);
      o[j] = __fmul_rn(t.p, t.U);
      if (w != nullptr) o[j] = __fmul_rn(o[j], wr);
    }
    store_vec<T, VEC, ALIGNED>(outr + c, o);
  }
}

// grid: rows; block: kThreads. Writes dx [rows, 2I] and (with w) dw [rows].
template <typename T, int VEC, bool ALIGNED>
__global__ void __launch_bounds__(kThreads)
    situ_bwd_kernel(const T* __restrict__ x, const float* __restrict__ w,
                    const T* __restrict__ dout, T* __restrict__ dx, float* __restrict__ dw,
                    int64_t I, float beta, float lb, bool has_lb) {
  __shared__ float red[kThreads];
  const int64_t r = blockIdx.x;
  const T* xr = x + r * 2 * I;
  const T* dor = dout + r * I;
  T* dxr = dx + r * 2 * I;
  const bool has_w = w != nullptr;
  const float wr = has_w ? w[r] : 1.0f;
  float acc = 0.0f;
  for (int64_t v = threadIdx.x; v * VEC < I; v += kThreads) {
    const int64_t c = v * VEC;
    float g[VEC], u[VEC], d[VEC], dg[VEC], du[VEC];
    load_vec<T, VEC, ALIGNED>(xr + c, g);
    load_vec<T, VEC, ALIGNED>(xr + I + c, u);
    load_vec<T, VEC, ALIGNED>(dor + c, d);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const Terms t = situ_terms(g[j], u[j], beta, lb, has_lb);
      const float omt = __fsub_rn(1.0f, __fmul_rn(t.tg, t.tg));
      const float dpdg = __fadd_rn(__fmul_rn(omt, t.s), __fmul_rn(t.p, __fsub_rn(1.0f, t.s)));
      const float dwt = has_w ? __fmul_rn(d[j], wr) : d[j];
      dg[j] = __fmul_rn(__fmul_rn(dwt, t.U), dpdg);
      du[j] = __fmul_rn(dwt, t.p);
      if (has_lb) du[j] = __fmul_rn(du[j], __fsub_rn(1.0f, __fmul_rn(t.tu, t.tu)));
      if (has_w) acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d[j], t.p), t.U));
    }
    store_vec<T, VEC, ALIGNED>(dxr + c, dg);
    store_vec<T, VEC, ALIGNED>(dxr + I + c, du);
  }
  if (has_w) {
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] = __fadd_rn(red[threadIdx.x], red[threadIdx.x + s]);
      __syncthreads();
    }
    if (threadIdx.x == 0) dw[r] = red[0];
  }
}

}  // namespace rl_situ

namespace {

void check_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), "situ_glu: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), "situ_glu: ", name, " must be contiguous");
}

struct Cfg {
  float beta, lb;
  bool has_lb;
};

Cfg make_cfg(double beta, double linear_beta) {
  TORCH_CHECK(std::isfinite(beta) && beta > 0.0, "situ_glu: beta must be finite and positive");
  Cfg c;
  c.beta = static_cast<float>(beta);
  c.has_lb = !std::isnan(linear_beta) && linear_beta > 0.0;
  TORCH_CHECK(!c.has_lb || std::isfinite(linear_beta), "situ_glu: linear_beta must be finite");
  c.lb = c.has_lb ? static_cast<float>(linear_beta) : 1.0f;
  return c;
}

const float* check_w(const std::optional<torch::Tensor>& w, int64_t rows) {
  if (!w.has_value()) return nullptr;
  check_cuda(*w, "routing weights");
  TORCH_CHECK(w->scalar_type() == torch::kFloat32, "situ_glu: routing weights must be FP32");
  TORCH_CHECK(w->numel() == rows, "situ_glu: routing weights must have one entry per row");
  return w->data_ptr<float>();
}

int64_t check_x(const torch::Tensor& x, int64_t& rows) {
  check_cuda(x, "x");
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) % 2 == 0 && x.size(-1) > 0,
              "situ_glu: x last dim must be positive and even");
  const auto st = x.scalar_type();
  TORCH_CHECK(st == torch::kBFloat16 || st == torch::kFloat16 || st == torch::kFloat32,
              "situ_glu: x must be bf16/fp16/fp32");
  rows = x.numel() / x.size(-1);
  TORCH_CHECK(rows <= INT32_MAX, "situ_glu: too many rows");
  return x.size(-1) / 2;
}

bool aligned16(std::initializer_list<const torch::Tensor*> ts) {
  for (const torch::Tensor* t : ts)
    if (reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 16 != 0) return false;
  return true;
}

// Calls f(T*, VEC, ALIGNED) with the scalar type of x. VEC (the reduction grouping) depends
// on I only; alignment only switches the memory instructions.
template <typename F>
void dispatch(const torch::Tensor& x, int64_t I, bool aligned, F&& f) {
  auto by_type = [&](auto tag) {
    using T = decltype(tag);
    if (I % 8 != 0) {
      f(T{}, std::integral_constant<int, 1>{}, std::false_type{});
    } else if (aligned) {
      f(T{}, std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      f(T{}, std::integral_constant<int, 8>{}, std::false_type{});
    }
  };
  switch (x.scalar_type()) {
    case torch::kBFloat16:
      by_type(__nv_bfloat16{});
      break;
    case torch::kFloat16:
      by_type(__half{});
      break;
    default:
      by_type(float{});
  }
}

}  // namespace

// Forward. ``out`` is preallocated [..., I] in x's dtype. linear_beta NaN or <= 0 means none.
void situ_glu_fwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, double beta,
                       double linear_beta, torch::Tensor out) {
  const at::cuda::CUDAGuard guard(x.device());
  int64_t rows = 0;
  const int64_t I = check_x(x, rows);
  const Cfg cfg = make_cfg(beta, linear_beta);
  const float* wp = check_w(w, rows);
  check_cuda(out, "out");
  TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.numel() == rows * I,
              "situ_glu: out must be [..., I] in x's dtype");
  if (rows == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(x, I, aligned16({&x, &out}), [&](auto tag, auto vec, auto aligned) {
    using T = decltype(tag);
    rl_situ::situ_fwd_kernel<T, decltype(vec)::value, decltype(aligned)::value>
        <<<static_cast<unsigned>(rows), rl_situ::kFwdThreads, 0, stream>>>(
            static_cast<const T*>(x.data_ptr()), wp, static_cast<T*>(out.data_ptr()), I,
            cfg.beta, cfg.lb, cfg.has_lb);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Backward. ``dx`` is preallocated like x (same dtype); ``dw`` is FP32 [rows] and required
// exactly when ``w`` is given.
void situ_glu_bwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, torch::Tensor dout,
                       double beta, double linear_beta, torch::Tensor dx,
                       std::optional<torch::Tensor> dw) {
  const at::cuda::CUDAGuard guard(x.device());
  int64_t rows = 0;
  const int64_t I = check_x(x, rows);
  const Cfg cfg = make_cfg(beta, linear_beta);
  const float* wp = check_w(w, rows);
  check_cuda(dout, "dout");
  check_cuda(dx, "dx");
  TORCH_CHECK(dout.scalar_type() == x.scalar_type() && dout.numel() == rows * I,
              "situ_glu: dout must be [..., I] in x's dtype");
  TORCH_CHECK(dx.scalar_type() == x.scalar_type() && dx.numel() == x.numel(),
              "situ_glu: dx must match x");
  TORCH_CHECK(w.has_value() == dw.has_value(), "situ_glu: dw is required exactly when w is given");
  float* dwp = nullptr;
  if (dw.has_value()) {
    check_cuda(*dw, "dw");
    TORCH_CHECK(dw->scalar_type() == torch::kFloat32 && dw->numel() == rows,
                "situ_glu: dw must be FP32 [rows]");
    dwp = dw->data_ptr<float>();
  }
  if (rows == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(x, I, aligned16({&x, &dout, &dx}), [&](auto tag, auto vec, auto aligned) {
    using T = decltype(tag);
    rl_situ::situ_bwd_kernel<T, decltype(vec)::value, decltype(aligned)::value>
        <<<static_cast<unsigned>(rows), rl_situ::kThreads, 0, stream>>>(
            static_cast<const T*>(x.data_ptr()), wp, static_cast<const T*>(dout.data_ptr()),
            static_cast<T*>(dx.data_ptr()), dwp, I, cfg.beta, cfg.lb, cfg.has_lb);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef RL_KERNEL_SITU_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("situ_glu_fwd", &situ_glu_fwd_cuda, "Strict SiTU-GLU forward (situ-glu-cuda-v1)");
  m.def("situ_glu_bwd", &situ_glu_bwd_cuda, "Strict SiTU-GLU backward (situ-glu-cuda-v1)");
}
#endif
