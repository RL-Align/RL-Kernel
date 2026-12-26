// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Fused strict AttnRes output mix + RMSNorm (RFC #924 item 51 ``ablation_attnres_logp``).
//
//     out    = attn_res_mix(prefix, block, sw)        (attn-res-cuda-v1, rounded to dtype T)
//     normed = rmsnorm(out) * norm_weight             (rl_engine._C.rmsnorm_forward, rounded to T)
//
// in ONE pass: ``out`` is never written to HBM; it is staged in shared memory as FP32 values that
// are exactly the T-rounded mix result (to_f32(from_f32(acc))).
//
// Bit-identity contract (the hard requirement)
// --------------------------------------------
// The result equals attn_res_fwd followed by rmsnorm_forward bit for bit, for every shape, dtype
// and alignment, because
//  * the mix half is a copy of the attn_res.cu forward kernels (same reductions, same softmax,
//    same ascending weighted sum, explicit __f*_rn), only its final store goes to shared memory;
//  * the norm half reproduces rmsnorm_fwd_kernel (csrc/cuda/norm/rmsnorm.cu) exactly: NT =
//    choose_threads(H) threads, thread t owns columns t, t + NT, ... (scalar, NOT the 8-column
//    groups of the mix), accumulates local = fmaf(x, x, local) (that kernel's `+= x * x` is
//    contracted by nvcc), then the shared-memory halving tree for stride = NT/2 .. 1
//    (`s[t] += s[t + stride]`), rstd = rsqrtf(sum / H + eps) and y = (x * rstd) * w. Elementwise
//    outputs do not depend on which thread computes them, so the vectorised store is free.
// The norm weight is passed as FP32; the unfused kernel's load of a BF16/FP16 weight is an exact
// widening, so the products are identical.
// The file must not be built with --use_fast_math (expf / division / rsqrtf must match the
// unfused kernels).
//
// Forward only: the backward of the fused op recomputes the unfused strict mix + norm in the
// autograd wrapper (rl_engine/ops/norm/attn_res_logp_chain.py), so gradients are bitwise equal to
// the unfused path by construction.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#if defined(__USE_FAST_MATH__)
#error "attn_res_norm.cu requires precise FP32 math; do not build with --use_fast_math"
#endif

namespace rl_arn {

constexpr int kThreads = 512;  // part of the mix reduction order (== attn_res.cu)
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlockEntries = 16;
constexpr int kMaxEntries = kMaxBlockEntries + 1;
constexpr int kFastMaxEntries = 9;
constexpr int kFastMaxGroups = 2;
constexpr int kFastRegBudget = 20;
constexpr int kMaxHidden = 32768;  // FP32 staging of `out` in shared memory
constexpr unsigned kFull = 0xffffffffu;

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

__device__ __forceinline__ float warp_allsum(float p) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) p = __fadd_rn(p, __shfl_xor_sync(kFull, p, off));
  return p;
}
__device__ __forceinline__ float tree8(const float* w) {
  return __fadd_rn(__fadd_rn(__fadd_rn(w[0], w[1]), __fadd_rn(w[2], w[3])),
                   __fadd_rn(__fadd_rn(w[4], w[5]), __fadd_rn(w[6], w[7])));
}
static_assert(kWarps == 16, "tree16 assumes 16 warps");
__device__ __forceinline__ float tree16(const float* w) {
  return __fadd_rn(tree8(w), tree8(w + 8));
}

template <typename T>
__device__ __forceinline__ const T* entry_row(const T* prefix, const T* block, int64_t t, int k,
                                              int e, int64_t H) {
  return e < k ? block + (t * k + e) * H : prefix + t * H;
}

// Number of threads of rmsnorm_fwd_kernel's block for hidden size H (choose_threads).
__host__ __device__ __forceinline__ int norm_threads(int64_t H) {
  return H <= 64 ? 64 : (H <= 128 ? 128 : (H <= 256 ? 256 : 512));
}

// The norm half. `sout[0..H)` holds the T-rounded mix result of the token as FP32 and `red`
// is a kThreads-float scratch. Reproduces rmsnorm_fwd_kernel bit for bit (see header).
template <typename T, int VEC, bool ALIGNED>
__device__ __forceinline__ void norm_tail(float* sout, float* red, const float* __restrict__ nw,
                                          T* __restrict__ y, int64_t H, float eps_norm, int tid) {
  const int NT = norm_threads(H);
  float local = 0.0f;
  if (tid < NT) {
    for (int64_t col = tid; col < H; col += NT) {
      const float xv = sout[col];
      local = fmaf(xv, xv, local);
    }
    red[tid] = local;
  }
  __syncthreads();
  for (int stride = NT / 2; stride > 0; stride >>= 1) {
    if (tid < stride) red[tid] = red[tid] + red[tid + stride];
    __syncthreads();
  }
  const float rstd = rsqrtf(__fdiv_rn(red[0], static_cast<float>(H)) + eps_norm);
  const int64_t ngroups = H / VEC;
  for (int64_t v = tid; v < ngroups; v += kThreads) {
    float w[VEC], o[VEC];
    load_vec<float, VEC, ALIGNED>(nw + v * VEC, w);
#pragma unroll
    for (int j = 0; j < VEC; ++j) o[j] = __fmul_rn(__fmul_rn(sout[v * VEC + j], rstd), w[j]);
    store_vec<T, VEC, ALIGNED>(y + v * VEC, o);
  }
  __syncthreads();  // sout / red are reused by the next token of a persistent block
}

// ------------------------------------------------------------------------- generic kernel
// grid: tokens; block: kThreads; dynamic smem: (H + kThreads) floats. Any H, k <= 16.
template <typename T, int VEC, bool ALIGNED>
__global__ void __launch_bounds__(kThreads)
    attn_res_norm_kernel(const T* __restrict__ prefix, const T* __restrict__ block,
                         const float* __restrict__ sw, const float* __restrict__ nw,
                         T* __restrict__ y, int64_t tokens, int k, int64_t H, float eps_mix,
                         float eps_norm) {
  extern __shared__ float dsm[];
  float* sout = dsm;
  float* red = dsm + H;
  __shared__ float s_ss[kMaxEntries][kWarps];
  __shared__ float s_dot[kMaxEntries][kWarps];
  __shared__ float s_p[kMaxEntries];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = k + 1;
  const int64_t ngroups = H / VEC;

  for (int e = 0; e < E; ++e) {
    const T* row = entry_row(prefix, block, t, k, e, H);
    float ss = 0.0f, dt = 0.0f;
    for (int64_t v = tid; v < ngroups; v += kThreads) {
      float x[VEC], w[VEC];
      load_vec<T, VEC, ALIGNED>(row + v * VEC, x);
      load_vec<float, VEC, ALIGNED>(sw + v * VEC, w);
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        ss = __fadd_rn(ss, __fmul_rn(x[j], x[j]));
        dt = __fadd_rn(dt, __fmul_rn(x[j], w[j]));
      }
    }
    ss = warp_allsum(ss);
    dt = warp_allsum(dt);
    if (lane == 0) {
      s_ss[e][warp] = ss;
      s_dot[e][warp] = dt;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float sc[kMaxEntries];
    const float Hf = static_cast<float>(H);
    for (int e = 0; e < E; ++e) {
      const float var = __fdiv_rn(tree16(s_ss[e]), Hf);
      const float rr = __frsqrt_rn(__fadd_rn(var, eps_mix));
      sc[e] = __fmul_rn(rr, tree16(s_dot[e]));
    }
    float mx = sc[0];
    for (int e = 1; e < E; ++e) mx = fmaxf(mx, sc[e]);
    float ex[kMaxEntries];
    float den = 0.0f;
    for (int e = 0; e < E; ++e) {
      ex[e] = expf(__fsub_rn(sc[e], mx));
      den = __fadd_rn(den, ex[e]);
    }
    for (int e = 0; e < E; ++e) s_p[e] = __fdiv_rn(ex[e], den);
  }
  __syncthreads();
  for (int64_t v = tid; v < ngroups; v += kThreads) {
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.0f;
    for (int e = 0; e < E; ++e) {
      float x[VEC];
      load_vec<T, VEC, ALIGNED>(entry_row(prefix, block, t, k, e, H) + v * VEC, x);
      const float p = s_p[e];
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float m = __fmul_rn(p, x[j]);
        acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
      }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) sout[v * VEC + j] = to_f32<T>(from_f32<T>(acc[j]));
  }
  __syncthreads();
  norm_tail<T, VEC, ALIGNED>(sout, red, nw, y + t * H, H, eps_norm, tid);
}

// ------------------------------------------------------------------ register-staged kernel
template <typename T>
__device__ __forceinline__ void unpack8(const uint4* raw, float (&f)[8]) {
  const T* e = reinterpret_cast<const T*>(raw);
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = to_f32<T>(e[j]);
}

template <typename T, int E, int G>
__device__ __forceinline__ void stage_issue(uint4* stage, const T* prefix, const T* block,
                                            int64_t t, int64_t H, int tid) {
  constexpr int N16 = 8 * sizeof(T) / 16;
  constexpr int K = E - 1;
  const int64_t ngroups = H / 8;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const T* row = e < K ? block + (t * K + e) * H : prefix + t * H;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
      if (v < ngroups) {
#pragma unroll
        for (int i = 0; i < N16; ++i) {
          const unsigned sa = static_cast<unsigned>(
              __cvta_generic_to_shared(&stage[((e * G + g) * N16 + i) * kThreads + tid]));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa),
                       "l"(reinterpret_cast<const uint4*>(row + v * 8) + i));
        }
      }
    }
  }
  asm volatile("cp.async.commit_group;");
}

// Persistent block b handles tokens b, b + grid, ...; the next token's rows stream into shared
// memory (cp.async) while the current one is reduced. Dynamic smem: stage, then H + kThreads
// floats (sout, red).
template <typename T, int E, int G>
__global__ void __launch_bounds__(kThreads, 1)
    attn_res_norm_fast(const T* __restrict__ prefix, const T* __restrict__ block,
                       const float* __restrict__ sw, const float* __restrict__ nw,
                       T* __restrict__ y, int64_t tokens, int64_t H, float eps_mix,
                       float eps_norm) {
  constexpr int N16 = 8 * sizeof(T) / 16;
  extern __shared__ uint4 stage[];
  float* sout = reinterpret_cast<float*>(stage + static_cast<size_t>(E) * G * N16 * kThreads);
  float* red = sout + H;
  __shared__ float s_ss[E][kWarps];
  __shared__ float s_dot[E][kWarps];
  __shared__ float s_p[E];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t ngroups = H / 8;
  stage_issue<T, E, G>(stage, prefix, block, blockIdx.x, H, tid);
  for (int64_t t = blockIdx.x; t < tokens; t += gridDim.x) {
    asm volatile("cp.async.wait_group 0;");
    uint4 raw[E][G][N16];
#pragma unroll
    for (int e = 0; e < E; ++e)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < N16; ++i)
          raw[e][g][i] = tid + static_cast<int64_t>(g) * kThreads < ngroups
                             ? stage[((e * G + g) * N16 + i) * kThreads + tid]
                             : make_uint4(0, 0, 0, 0);
    if (t + gridDim.x < tokens) stage_issue<T, E, G>(stage, prefix, block, t + gridDim.x, H, tid);
    float w[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
      if (v < ngroups) {
        load_vec<float, 8, true>(sw + v * 8, w[g]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) w[g][j] = 0.0f;
      }
    }
#pragma unroll
    for (int e = 0; e < E; ++e) {
      float ss = 0.0f, dt = 0.0f;
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (tid + static_cast<int64_t>(g) * kThreads < ngroups) {
          float x[8];
          unpack8<T>(raw[e][g], x);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            ss = __fadd_rn(ss, __fmul_rn(x[j], x[j]));
            dt = __fadd_rn(dt, __fmul_rn(x[j], w[g][j]));
          }
        }
      }
      ss = warp_allsum(ss);
      dt = warp_allsum(dt);
      if (lane == 0) {
        s_ss[e][warp] = ss;
        s_dot[e][warp] = dt;
      }
    }
    __syncthreads();
    if (warp == 0) {
      float sc = 0.0f;
      if (lane < E) {
        const float var = __fdiv_rn(tree16(s_ss[lane]), static_cast<float>(H));
        const float rr = __frsqrt_rn(__fadd_rn(var, eps_mix));
        sc = __fmul_rn(rr, tree16(s_dot[lane]));
      }
      float mx = __shfl_sync(kFull, sc, 0);
#pragma unroll
      for (int e = 1; e < E; ++e) mx = fmaxf(mx, __shfl_sync(kFull, sc, e));
      float den = 0.0f, myex = 0.0f;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const float ex = expf(__fsub_rn(__shfl_sync(kFull, sc, e), mx));
        den = __fadd_rn(den, ex);
        if (lane == e) myex = ex;
      }
      if (lane < E) s_p[lane] = __fdiv_rn(myex, den);
    }
    __syncthreads();
    float pe[E];
#pragma unroll
    for (int e = 0; e < E; ++e) pe[e] = s_p[e];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int64_t v = tid + static_cast<int64_t>(g) * kThreads;
      if (v < ngroups) {
        float acc[8];
#pragma unroll
        for (int e = 0; e < E; ++e) {
          float x[8];
          unpack8<T>(raw[e][g], x);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float m = __fmul_rn(pe[e], x[j]);
            acc[j] = e == 0 ? m : __fadd_rn(acc[j], m);
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sout[v * 8 + j] = to_f32<T>(from_f32<T>(acc[j]));
      }
    }
    __syncthreads();
    norm_tail<T, 8, true>(sout, red, nw, y + t * H, H, eps_norm, tid);
  }
}

}  // namespace rl_arn

namespace {

void check_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), "attn_res_norm: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), "attn_res_norm: ", name, " must be contiguous");
}

struct Shape {
  int64_t tokens, k, H;
};

bool aligned16(std::initializer_list<const torch::Tensor*> ts) {
  for (const torch::Tensor* t : ts)
    if (reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 16 != 0) return false;
  return true;
}

template <int V>
using IC = std::integral_constant<int, V>;

template <typename K>
unsigned persistent_grid(K kern, size_t smem, int64_t tokens) {
  int per_sm = 1;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, rl_arn::kThreads,
                                                               smem));
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  return static_cast<unsigned>(
      std::min<int64_t>(tokens, static_cast<int64_t>(std::max(per_sm, 1)) * sms));
}

template <int E, typename F>
bool dispatch_g(int G, F&& f) {
  if (G == 1) { return f(IC<E>{}, IC<1>{}); }
  if (G == 2) { return f(IC<E>{}, IC<2>{}); }
  return false;
}

template <typename F>
bool dispatch_eg(int E, int G, F&& f) {
  switch (E) {
    case 2: return dispatch_g<2>(G, f);
    case 3: return dispatch_g<3>(G, f);
    case 4: return dispatch_g<4>(G, f);
    case 5: return dispatch_g<5>(G, f);
    case 6: return dispatch_g<6>(G, f);
    case 7: return dispatch_g<7>(G, f);
    case 8: return dispatch_g<8>(G, f);
    case 9: return dispatch_g<9>(G, f);
    default: return false;
  }
}

bool fast_ok(const torch::Tensor& x, const Shape& s, bool aligned, int& G) {
  const auto st = x.scalar_type();
  if (!aligned || s.H % 8 != 0 || (st != torch::kBFloat16 && st != torch::kFloat32)) return false;
  const int64_t ngroups = s.H / 8;
  G = static_cast<int>((ngroups + rl_arn::kThreads - 1) / rl_arn::kThreads);
  const int n16 = st == torch::kFloat32 ? 2 : 1;
  const int E = static_cast<int>(s.k) + 1;
  return G >= 1 && G <= rl_arn::kFastMaxGroups && E <= rl_arn::kFastMaxEntries &&
         E * G * n16 <= rl_arn::kFastRegBudget;
}

}  // namespace

// prefix [T, H], block [T, k, H] (same dtype bf16/fp16/fp32), sw FP32 [H] (norm_weight *
// proj_weight of the mix), nw FP32 [H] (output norm weight), y [T, H] in prefix's dtype.
void attn_res_norm_fwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw,
                            torch::Tensor nw, double eps_mix, double eps_norm, torch::Tensor y) {
  const at::cuda::CUDAGuard guard(prefix.device());
  check_cuda(prefix, "prefix_sum");
  check_cuda(block, "block_residual");
  check_cuda(sw, "score weight");
  check_cuda(nw, "norm weight");
  check_cuda(y, "y");
  const auto st = prefix.scalar_type();
  TORCH_CHECK(st == torch::kBFloat16 || st == torch::kFloat16 || st == torch::kFloat32,
              "attn_res_norm: prefix_sum must be bf16/fp16/fp32");
  TORCH_CHECK(block.scalar_type() == st, "attn_res_norm: block_residual must match prefix_sum");
  TORCH_CHECK(sw.scalar_type() == torch::kFloat32 && nw.scalar_type() == torch::kFloat32,
              "attn_res_norm: score weight and norm weight must be FP32");
  TORCH_CHECK(prefix.dim() == 2 && block.dim() == 3, "attn_res_norm: expected [T,H] and [T,k,H]");
  const Shape s{prefix.size(0), block.size(1), prefix.size(1)};
  TORCH_CHECK(block.size(0) == s.tokens && block.size(2) == s.H,
              "attn_res_norm: block_residual shape mismatch");
  TORCH_CHECK(s.k >= 1 && s.k <= rl_arn::kMaxBlockEntries, "attn_res_norm: k must be in [1, ",
              rl_arn::kMaxBlockEntries, "]");
  TORCH_CHECK(s.H >= 1 && s.H <= rl_arn::kMaxHidden, "attn_res_norm: hidden size must be in [1, ",
              rl_arn::kMaxHidden, "]");
  TORCH_CHECK(sw.numel() == s.H && nw.numel() == s.H,
              "attn_res_norm: weights must have H entries");
  TORCH_CHECK(s.tokens <= INT32_MAX, "attn_res_norm: too many tokens");
  TORCH_CHECK(std::isfinite(eps_mix) && eps_mix >= 0.0 && std::isfinite(eps_norm) && eps_norm >= 0.0,
              "attn_res_norm: eps must be finite and >= 0");
  TORCH_CHECK(y.scalar_type() == st && y.sizes() == prefix.sizes(),
              "attn_res_norm: y must match prefix_sum");
  TORCH_CHECK(prefix.device() == block.device() && prefix.device() == sw.device() &&
                  prefix.device() == nw.device() && prefix.device() == y.device(),
              "attn_res_norm: all tensors must be on one device");
  if (s.tokens == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool al = aligned16({&prefix, &block, &sw, &nw, &y});
  int G = 0;
  bool done = false;
  if (fast_ok(prefix, s, al, G)) {
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      return dispatch_eg(static_cast<int>(s.k) + 1, G, [&](auto e, auto g) {
        constexpr int kE = decltype(e)::value, kG = decltype(g)::value;
        auto kern = rl_arn::attn_res_norm_fast<T, kE, kG>;
        const size_t smem =
            static_cast<size_t>(kE) * kG * (8 * sizeof(T) / 16) * rl_arn::kThreads * sizeof(uint4) +
            (static_cast<size_t>(s.H) + rl_arn::kThreads) * sizeof(float);
        // The opt-in limit includes the kernel's static reduction buffers.
        cudaFuncAttributes attr{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kern));
        if (smem + attr.sharedSizeBytes > at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin)
          return false;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        kern<<<persistent_grid(kern, smem, s.tokens), rl_arn::kThreads, smem, stream>>>(
            static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
            sw.data_ptr<float>(), nw.data_ptr<float>(), static_cast<T*>(y.data_ptr()), s.tokens,
            s.H, static_cast<float>(eps_mix), static_cast<float>(eps_norm));
        return true;
      });
    };
    done = st == torch::kBFloat16 ? launch(__nv_bfloat16{}) : launch(float{});
  }
  if (!done) {
    auto run = [&](auto tag, auto vec, auto aligned) {
      using T = decltype(tag);
      constexpr int V = decltype(vec)::value;
      constexpr bool A = decltype(aligned)::value;
      auto kern = rl_arn::attn_res_norm_kernel<T, V, A>;
      const size_t smem = (static_cast<size_t>(s.H) + rl_arn::kThreads) * sizeof(float);
      cudaFuncAttributes attr{};
      C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kern));
      const auto* props = at::cuda::getCurrentDeviceProperties();
      TORCH_CHECK(smem + attr.sharedSizeBytes <= props->sharedMemPerBlockOptin,
                  "attn_res_norm: hidden size exceeds device shared memory capacity");
      if (smem + attr.sharedSizeBytes > props->sharedMemPerBlock)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
      kern<<<static_cast<unsigned>(s.tokens), rl_arn::kThreads, smem, stream>>>(
          static_cast<const T*>(prefix.data_ptr()), static_cast<const T*>(block.data_ptr()),
          sw.data_ptr<float>(), nw.data_ptr<float>(), static_cast<T*>(y.data_ptr()), s.tokens,
          static_cast<int>(s.k), s.H, static_cast<float>(eps_mix), static_cast<float>(eps_norm));
    };
    auto by_type = [&](auto tag) {
      if (s.H % 8 != 0) {
        run(tag, IC<1>{}, std::false_type{});
      } else if (al) {
        run(tag, IC<8>{}, std::true_type{});
      } else {
        run(tag, IC<8>{}, std::false_type{});
      }
    };
    switch (st) {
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef RL_KERNEL_ATTNRESNORM_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_res_norm_fwd", &attn_res_norm_fwd_cuda, "Fused strict AttnRes mix + RMSNorm forward");
}
#endif
