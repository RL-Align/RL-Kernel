// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict Kimi Delta Attention (KDA) recurrence, numeric profile
// ``kda-recurrent-cuda-v1`` (Kimi-K3.1-Pro, RFC #924 work items 11-13).
//
// One token-serial arithmetic serves prefill, decode, cached-state
// continuation and the training forward, so all of them agree bit for bit.
// The backward recomputes the forward from FP32 checkpoints with the *same*
// device functions and uses no atomics.
//
// Frozen arithmetic (FP32 throughout, every rounding explicit)
// ------------------------------------------------------------
// Each warp owns whole V rows of the V-major state S[V, K]; lane l holds the
// KPL = K / 32 contiguous channels [l*KPL, (l+1)*KPL). A dot product over K is
//     p = x[0] * y[0];  p = fmaf(x[i], y[i], p) for i = 1..KPL-1   (per lane)
//     p = p + shfl_xor(p, o) for o = 16, 8, 4, 2, 1                  (butterfly)
// fp32 addition is commutative, so every lane ends with the same bits. No
// reduction crosses V rows in the forward, hence results are independent of
// how V is tiled into blocks (forward and backward use different tilings).
//
// Per token t, value head hv (q/k head h = hv / (HV / H)):
//     q  = q / sqrt_rn(dot(q, q) + eps);   k = k / sqrt_rn(dot(k, k) + eps)
//     qs = q * scale
//     x  = g + dt_bias;  a = expf(A_log)
//     gk = lb * (1 / (1 + expf(-(a * x))))                  [lower_bound_sigmoid]
//     gk = -(a * (x > 20 ? x : log1pf(expf(x))))            [softplus]
//     decay = expf(gk);  beta = 1 / (1 + expf(-beta_raw))
//     S  = S * decay                         (row-wise, __fmul_rn)
//     u  = dot(S_row, k);  w = beta * (v - u)
//     S  = fmaf(w, k, S)
//     o  = dot(S_row, qs)
// expf/log1pf are the accurate CUDA libm routines (deterministic, no SFU
// approximation); fast math is rejected below.
//
// Backward (one block per (sequence, value head), 16 warps covering all V):
// per-token cross-row sums (dqs, dkn, dgk, dbeta) are summed per lane over the
// warp's rows in ascending row order, then over warps in ascending warp order
// through shared memory. Results: per-token gradients w.r.t. qs, kn, gk,
// sigmoid(beta) and v; the q/k L2 norm, gate and sigmoid chains are applied on
// the host in FP32 PyTorch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

#if defined(__USE_FAST_MATH__)
#error "kda_recurrent.cu requires precise FP32 math (expf/log1pf); do not build with --use_fast_math"
#endif

namespace rl_kda {

constexpr int kWarp = 32;
constexpr int kFwdWarps = 4;
constexpr int kFwdRows = 4;  // rows per warp in the forward
constexpr int kFwdBlockRows = kFwdWarps * kFwdRows;
constexpr int kBwdWarps = 16;
constexpr unsigned kFull = 0xffffffffu;

enum GateMode : int { kLowerBoundSigmoid = 0, kSoftplus = 1 };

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

__device__ __forceinline__ float warp_allsum(float p) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) p = __fadd_rn(p, __shfl_xor_sync(kFull, p, off));
  return p;
}

template <int KPL>
__device__ __forceinline__ float lane_dot(const float (&x)[KPL], const float (&y)[KPL]) {
  float p = __fmul_rn(x[0], y[0]);
#pragma unroll
  for (int i = 1; i < KPL; ++i) p = fmaf(x[i], y[i], p);
  return p;
}

template <int KPL>
__device__ __forceinline__ float dot_k(const float (&x)[KPL], const float (&y)[KPL]) {
  return warp_allsum(lane_dot<KPL>(x, y));
}

__device__ __forceinline__ float sigmoid_f32(float z) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z)));
}

struct Params {
  const void* q;
  const void* k;
  const void* v;
  const void* g;
  const void* beta;
  const float* A_log;
  const float* dt_bias;
  const int32_t* cu;
  int H, HV, K, V;
  int gate_mode;
  float lower_bound, scale, eps;
  bool l2norm;
  int ckpt_interval;
  const int64_t* ckpt_off;
  float* ckpt;
};

// Token-t inputs for lane `lane`, value head hv. Shared by forward and
// backward so the backward recompute reproduces the forward bit for bit.
template <typename in_t, int KPL>
__device__ __forceinline__ void token_inputs(const Params& p, int64_t t, int h, int hv, int lane,
                                             float (&qs)[KPL], float (&kn)[KPL],
                                             float (&decay)[KPL], float& beta) {
  const in_t* q = static_cast<const in_t*>(p.q) + (t * p.H + h) * p.K + lane * KPL;
  const in_t* k = static_cast<const in_t*>(p.k) + (t * p.H + h) * p.K + lane * KPL;
  const in_t* g = static_cast<const in_t*>(p.g) + (t * p.HV + hv) * p.K + lane * KPL;
  const float* bias = p.dt_bias + static_cast<int64_t>(hv) * p.K + lane * KPL;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    qs[i] = to_f32<in_t>(q[i]);
    kn[i] = to_f32<in_t>(k[i]);
  }
  if (p.l2norm) {
    const float nq = __fsqrt_rn(__fadd_rn(dot_k<KPL>(qs, qs), p.eps));
    const float nk = __fsqrt_rn(__fadd_rn(dot_k<KPL>(kn, kn), p.eps));
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      qs[i] = __fdiv_rn(qs[i], nq);
      kn[i] = __fdiv_rn(kn[i], nk);
    }
  }
  const float a = expf(p.A_log[hv]);
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    qs[i] = __fmul_rn(qs[i], p.scale);
    const float x = __fadd_rn(to_f32<in_t>(g[i]), bias[i]);
    float gk;
    if (p.gate_mode == kLowerBoundSigmoid) {
      gk = __fmul_rn(p.lower_bound, sigmoid_f32(__fmul_rn(a, x)));
    } else {
      gk = -__fmul_rn(a, x > 20.0f ? x : log1pf(expf(x)));
    }
    decay[i] = expf(gk);
  }
  beta = sigmoid_f32(to_f32<in_t>(static_cast<const in_t*>(p.beta)[t * p.HV + hv]));
}

// One state row: h <- h * decay; u = h.k; w = beta (v - u); h <- fma(w, k, h).
template <int KPL>
__device__ __forceinline__ void state_row_step(float (&h)[KPL], const float (&kn)[KPL],
                                               const float (&decay)[KPL], float v, float beta,
                                               float& u, float& w) {
#pragma unroll
  for (int i = 0; i < KPL; ++i) h[i] = __fmul_rn(h[i], decay[i]);
  u = dot_k<KPL>(h, kn);
  w = __fmul_rn(beta, __fsub_rn(v, u));
#pragma unroll
  for (int i = 0; i < KPL; ++i) h[i] = fmaf(w, kn[i], h[i]);
}

template <int KPL>
__device__ __forceinline__ void load_row(float (&h)[KPL], const float* src) {
#pragma unroll
  for (int i = 0; i < KPL; ++i) h[i] = src[i];
}

template <int KPL>
__device__ __forceinline__ void store_row(float* dst, const float (&h)[KPL]) {
#pragma unroll
  for (int i = 0; i < KPL; ++i) dst[i] = h[i];
}

// grid: (V / kFwdBlockRows, N * HV); block: kFwdWarps warps.
template <typename in_t, typename out_t, int KPL>
__global__ void __launch_bounds__(kFwdWarps* kWarp)
    kda_fwd_kernel(Params p, out_t* __restrict__ o, const float* __restrict__ h0,
                   const int64_t* __restrict__ h0_idx, float* ht, const int64_t* __restrict__ ht_idx) {
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int n = blockIdx.y / p.HV;
  const int hv = blockIdx.y % p.HV;
  const int h = hv / (p.HV / p.H);
  const int row0 = blockIdx.x * kFwdBlockRows + warp * kFwdRows;
  const int64_t bos = p.cu[n];
  const int64_t eos = p.cu[n + 1];
  const int64_t VK = static_cast<int64_t>(p.V) * p.K;

  float S[kFwdRows][KPL];
#pragma unroll
  for (int r = 0; r < kFwdRows; ++r)
#pragma unroll
    for (int i = 0; i < KPL; ++i) S[r][i] = 0.0f;
  if (h0 != nullptr) {
    const int64_t slot = h0_idx[n];
    if (slot >= 0) {
      const float* base = h0 + (slot * p.HV + hv) * VK + lane * KPL;
#pragma unroll
      for (int r = 0; r < kFwdRows; ++r) load_row<KPL>(S[r], base + static_cast<int64_t>(row0 + r) * p.K);
    }
  }
  const int64_t c_base = p.ckpt != nullptr ? p.ckpt_off[n] : 0;
  for (int64_t t = bos; t < eos; ++t) {
    if (p.ckpt != nullptr && (t - bos) % p.ckpt_interval == 0) {
      const int64_t c = c_base + (t - bos) / p.ckpt_interval;
      float* base = p.ckpt + (c * p.HV + hv) * VK + lane * KPL;
#pragma unroll
      for (int r = 0; r < kFwdRows; ++r) store_row<KPL>(base + static_cast<int64_t>(row0 + r) * p.K, S[r]);
    }
    float qs[KPL], kn[KPL], decay[KPL], beta;
    token_inputs<in_t, KPL>(p, t, h, hv, lane, qs, kn, decay, beta);
    const in_t* vrow = static_cast<const in_t*>(p.v) + (t * p.HV + hv) * p.V + row0;
    out_t* orow = o + (t * p.HV + hv) * p.V + row0;
#pragma unroll
    for (int r = 0; r < kFwdRows; ++r) {
      float u, w;
      state_row_step<KPL>(S[r], kn, decay, to_f32<in_t>(vrow[r]), beta, u, w);
      const float out = dot_k<KPL>(S[r], qs);
      if (lane == 0) orow[r] = from_f32<out_t>(out);
    }
  }
  if (ht != nullptr) {
    const int64_t slot = ht_idx[n];
    if (slot >= 0) {
      float* base = ht + (slot * p.HV + hv) * VK + lane * KPL;
#pragma unroll
      for (int r = 0; r < kFwdRows; ++r) store_row<KPL>(base + static_cast<int64_t>(row0 + r) * p.K, S[r]);
    }
  }
}

// grid: (N * HV); block: kBwdWarps warps, RB rows per warp, RB * kBwdWarps == V.
template <typename in_t, int KPL, int RB>
__global__ void __launch_bounds__(kBwdWarps* kWarp)
    kda_bwd_kernel(Params p, const in_t* __restrict__ dout, const float* __restrict__ dht,
                   float* __restrict__ scratch, float* __restrict__ dqs, float* __restrict__ dkn,
                   float* __restrict__ dgk, float* __restrict__ dbeta, float* __restrict__ dv,
                   float* __restrict__ dh0) {
  constexpr int K = KPL * kWarp;
  static_assert(3 * K < kBwdWarps * kWarp, "one reducer thread per (grad, channel) plus dbeta");
  __shared__ float red[3][kBwdWarps][K];
  __shared__ float red_beta[kBwdWarps];
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int n = blockIdx.x / p.HV;
  const int hv = blockIdx.x % p.HV;
  const int h = hv / (p.HV / p.H);
  const int row0 = warp * RB;
  const int64_t bos = p.cu[n];
  const int64_t eos = p.cu[n + 1];
  const int64_t VK = static_cast<int64_t>(p.V) * p.K;
  float* sbase = scratch + static_cast<int64_t>(blockIdx.x) * p.ckpt_interval * VK + lane * KPL;

  float dS[RB][KPL];
  if (dht != nullptr) {
    const float* base = dht + (static_cast<int64_t>(n) * p.HV + hv) * VK + lane * KPL;
#pragma unroll
    for (int r = 0; r < RB; ++r) load_row<KPL>(dS[r], base + static_cast<int64_t>(row0 + r) * p.K);
  } else {
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
      for (int i = 0; i < KPL; ++i) dS[r][i] = 0.0f;
  }
  const int64_t length = eos - bos;
  const int64_t n_chunks = (length + p.ckpt_interval - 1) / p.ckpt_interval;
  for (int64_t ci = 0; ci < n_chunks; ++ci) {
    const int64_t c = n_chunks - 1 - ci;
    const int64_t t0 = bos + c * p.ckpt_interval;
    const int64_t t1 = min(t0 + p.ckpt_interval, eos);
    // Recompute the chunk forward from its checkpoint; stash S before each token.
    {
      float S[RB][KPL];
      const float* cbase = p.ckpt + ((p.ckpt_off[n] + c) * p.HV + hv) * VK + lane * KPL;
#pragma unroll
      for (int r = 0; r < RB; ++r) load_row<KPL>(S[r], cbase + static_cast<int64_t>(row0 + r) * p.K);
      for (int64_t t = t0; t < t1; ++t) {
        float* sb = sbase + (t - t0) * VK;
#pragma unroll
        for (int r = 0; r < RB; ++r) store_row<KPL>(sb + static_cast<int64_t>(row0 + r) * p.K, S[r]);
        float qs[KPL], kn[KPL], decay[KPL], beta;
        token_inputs<in_t, KPL>(p, t, h, hv, lane, qs, kn, decay, beta);
        const in_t* vrow = static_cast<const in_t*>(p.v) + (t * p.HV + hv) * p.V + row0;
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          float u, w;
          state_row_step<KPL>(S[r], kn, decay, to_f32<in_t>(vrow[r]), beta, u, w);
        }
      }
    }
    for (int64_t t = t1 - 1; t >= t0; --t) {
      float qs[KPL], kn[KPL], decay[KPL], beta;
      token_inputs<in_t, KPL>(p, t, h, hv, lane, qs, kn, decay, beta);
      const in_t* vrow = static_cast<const in_t*>(p.v) + (t * p.HV + hv) * p.V + row0;
      const in_t* dorow = dout + (t * p.HV + hv) * p.V + row0;
      const float* sb = sbase + (t - t0) * VK;
      float acc_q[KPL], acc_k[KPL], acc_g[KPL];
#pragma unroll
      for (int i = 0; i < KPL; ++i) acc_q[i] = acc_k[i] = acc_g[i] = 0.0f;
      float acc_b = 0.0f;
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        float hd[KPL];
        load_row<KPL>(hd, sb + static_cast<int64_t>(row0 + r) * p.K);
        const float v = to_f32<in_t>(vrow[r]);
        float u, w;
        state_row_step<KPL>(hd, kn, decay, v, beta, u, w);  // hd := S_t (new state)
        const float d_o = to_f32<in_t>(dorow[r]);
        // Decayed state: subtracting w k from S_t would not invert the fma
        // exactly, so recompute it from the stash with the forward's rounding.
        float hdec[KPL];
        load_row<KPL>(hdec, sb + static_cast<int64_t>(row0 + r) * p.K);
#pragma unroll
        for (int i = 0; i < KPL; ++i) hdec[i] = __fmul_rn(hdec[i], decay[i]);
#pragma unroll
        for (int i = 0; i < KPL; ++i) {
          dS[r][i] = fmaf(d_o, qs[i], dS[r][i]);   // o = S_t . qs
          acc_q[i] = fmaf(hd[i], d_o, acc_q[i]);
        }
        const float dw = dot_k<KPL>(dS[r], kn);   // S_t = hdec + w k
        const float dvv = __fmul_rn(beta, dw);
        const float du = -dvv;
        if (lane == 0) dv[(t * p.HV + hv) * p.V + row0 + r] = dvv;
        acc_b = fmaf(dw, __fsub_rn(v, u), acc_b);
#pragma unroll
        for (int i = 0; i < KPL; ++i) {
          acc_k[i] = fmaf(dS[r][i], w, acc_k[i]);
          acc_k[i] = fmaf(hdec[i], du, acc_k[i]);
          const float dhd = fmaf(du, kn[i], dS[r][i]);  // u = hdec . k
          acc_g[i] = fmaf(dhd, hdec[i], acc_g[i]);      // hdec = S_prev * exp(gk)
          dS[r][i] = __fmul_rn(dhd, decay[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < KPL; ++i) {
        red[0][warp][lane * KPL + i] = acc_q[i];
        red[1][warp][lane * KPL + i] = acc_k[i];
        red[2][warp][lane * KPL + i] = acc_g[i];
      }
      if (lane == 0) red_beta[warp] = acc_b;
      __syncthreads();
      // Cross-warp sums in ascending warp order (3 * K <= blockDim.x - 1).
      const int64_t out = (t * p.HV + hv) * p.K;
      if (threadIdx.x < 3 * K) {
        const int which = threadIdx.x / K;
        const int kk = threadIdx.x % K;
        float s = red[which][0][kk];
        for (int wi = 1; wi < kBwdWarps; ++wi) s = __fadd_rn(s, red[which][wi][kk]);
        float* dst = which == 0 ? dqs : (which == 1 ? dkn : dgk);
        dst[out + kk] = s;
      } else if (threadIdx.x == blockDim.x - 1) {
        float s = red_beta[0];
        for (int wi = 1; wi < kBwdWarps; ++wi) s = __fadd_rn(s, red_beta[wi]);
        dbeta[t * p.HV + hv] = s;
      }
      __syncthreads();
    }
  }
  if (dh0 != nullptr) {
    float* base = dh0 + (static_cast<int64_t>(n) * p.HV + hv) * VK + lane * KPL;
#pragma unroll
    for (int r = 0; r < RB; ++r) store_row<KPL>(base + static_cast<int64_t>(row0 + r) * p.K, dS[r]);
  }
}

}  // namespace rl_kda

namespace {

using rl_kda::Params;

void check_cuda(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), "kda: ", name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), "kda: ", name, " must be contiguous");
}

Params make_params(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                   const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& A_log,
                   const torch::Tensor& dt_bias, const torch::Tensor& cu, int64_t gate_mode,
                   double lower_bound, double scale, double eps, bool l2norm, int64_t ckpt_interval,
                   const std::optional<torch::Tensor>& ckpt,
                   const std::optional<torch::Tensor>& ckpt_off) {
  for (auto* pair : {&q, &k, &v, &g, &beta, &A_log, &dt_bias, &cu}) check_cuda(*pair, "input");
  TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes(), "kda: q/k must be [T, H, K]");
  TORCH_CHECK(v.dim() == 3 && v.size(0) == q.size(0), "kda: v must be [T, HV, V]");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() &&
                  g.scalar_type() == q.scalar_type() && beta.scalar_type() == q.scalar_type(),
              "kda: q/k/v/g/beta must share one dtype");
  TORCH_CHECK(A_log.scalar_type() == torch::kFloat32 && dt_bias.scalar_type() == torch::kFloat32,
              "kda: A_log/dt_bias must be FP32");
  TORCH_CHECK(cu.scalar_type() == torch::kInt32, "kda: cu_seqlens must be int32 on device");
  Params p{};
  p.q = q.data_ptr();
  p.k = k.data_ptr();
  p.v = v.data_ptr();
  p.g = g.data_ptr();
  p.beta = beta.data_ptr();
  p.A_log = A_log.data_ptr<float>();
  p.dt_bias = dt_bias.data_ptr<float>();
  p.cu = cu.data_ptr<int32_t>();
  p.H = static_cast<int>(q.size(1));
  p.K = static_cast<int>(q.size(2));
  p.HV = static_cast<int>(v.size(1));
  p.V = static_cast<int>(v.size(2));
  TORCH_CHECK(p.HV % p.H == 0, "kda: HV must be a multiple of H");
  TORCH_CHECK(p.K == 64 || p.K == 128, "kda-recurrent-cuda-v1 supports K in {64, 128}");
  TORCH_CHECK(p.V == 64 || p.V == 128, "kda-recurrent-cuda-v1 supports V in {64, 128}");
  TORCH_CHECK(g.dim() == 3 && g.size(1) == p.HV && g.size(2) == p.K, "kda: g must be [T, HV, K]");
  TORCH_CHECK(beta.dim() == 2 && beta.size(1) == p.HV, "kda: beta must be [T, HV]");
  TORCH_CHECK(A_log.numel() == p.HV && dt_bias.numel() == static_cast<int64_t>(p.HV) * p.K,
              "kda: A_log must be [HV] and dt_bias [HV * K]");
  TORCH_CHECK(gate_mode == 0 || gate_mode == 1, "kda: unknown gate mode");
  TORCH_CHECK(ckpt_interval > 0, "kda: ckpt_interval must be positive");
  p.gate_mode = static_cast<int>(gate_mode);
  p.lower_bound = static_cast<float>(lower_bound);
  p.scale = static_cast<float>(scale);
  p.eps = static_cast<float>(eps);
  p.l2norm = l2norm;
  p.ckpt_interval = static_cast<int>(ckpt_interval);
  p.ckpt = nullptr;
  p.ckpt_off = nullptr;
  if (ckpt.has_value()) {
    check_cuda(*ckpt, "ckpt");
    check_cuda(*ckpt_off, "ckpt_offsets");
    TORCH_CHECK(ckpt->scalar_type() == torch::kFloat32, "kda: checkpoints must be FP32");
    TORCH_CHECK(ckpt_off->scalar_type() == torch::kInt64, "kda: ckpt_offsets must be int64");
    p.ckpt = ckpt->data_ptr<float>();
    p.ckpt_off = ckpt_off->data_ptr<int64_t>();
  }
  return p;
}

template <typename in_t, typename out_t>
void launch_fwd(const Params& p, int64_t N, torch::Tensor& o, const float* h0, const int64_t* h0_idx,
                float* ht, const int64_t* ht_idx, cudaStream_t stream) {
  TORCH_CHECK(p.V % rl_kda::kFwdBlockRows == 0, "kda: V must be a multiple of 16");
  const dim3 grid(p.V / rl_kda::kFwdBlockRows, static_cast<unsigned>(N * p.HV));
  const dim3 block(rl_kda::kFwdWarps * rl_kda::kWarp);
  out_t* out = static_cast<out_t*>(o.data_ptr());
  if (p.K == 128) {
    rl_kda::kda_fwd_kernel<in_t, out_t, 4><<<grid, block, 0, stream>>>(p, out, h0, h0_idx, ht, ht_idx);
  } else {
    rl_kda::kda_fwd_kernel<in_t, out_t, 2><<<grid, block, 0, stream>>>(p, out, h0, h0_idx, ht, ht_idx);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename in_t>
void launch_bwd(const Params& p, int64_t N, const torch::Tensor& dout, const float* dht,
                float* scratch, float* dqs, float* dkn, float* dgk, float* dbeta, float* dv,
                float* dh0, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(N * p.HV));
  const dim3 block(rl_kda::kBwdWarps * rl_kda::kWarp);
  const in_t* d = static_cast<const in_t*>(dout.data_ptr());
#define RL_KDA_BWD(KPL, RB)                                                                    \
  rl_kda::kda_bwd_kernel<in_t, KPL, RB>                                                       \
      <<<grid, block, 0, stream>>>(p, d, dht, scratch, dqs, dkn, dgk, dbeta, dv, dh0)
  if (p.K == 128 && p.V == 128) {
    RL_KDA_BWD(4, 8);
  } else if (p.K == 128 && p.V == 64) {
    RL_KDA_BWD(4, 4);
  } else if (p.K == 64 && p.V == 128) {
    RL_KDA_BWD(2, 8);
  } else {
    RL_KDA_BWD(2, 4);
  }
#undef RL_KDA_BWD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Forward. ``o`` is preallocated [T, HV, V] in the input dtype or FP32.
// ``h0``/``ht`` are FP32 state pools [slots, HV, V, K] addressed per sequence by
// int64 ``h0_idx``/``ht_idx`` (a negative index means zeros / no store); they may
// alias for in-place decode. ``ckpt``/``ckpt_offsets`` record the state at
// every ``ckpt_interval``-th token for the backward.
void kda_recurrent_fwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
                            torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
                            torch::Tensor cu_seqlens, torch::Tensor o,
                            std::optional<torch::Tensor> h0, std::optional<torch::Tensor> h0_idx,
                            std::optional<torch::Tensor> ht, std::optional<torch::Tensor> ht_idx,
                            std::optional<torch::Tensor> ckpt,
                            std::optional<torch::Tensor> ckpt_offsets, int64_t gate_mode,
                            double lower_bound, double scale, double eps, bool l2norm,
                            int64_t ckpt_interval) {
  const at::cuda::CUDAGuard guard(q.device());
  Params p = make_params(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, gate_mode, lower_bound,
                         scale, eps, l2norm, ckpt_interval, ckpt, ckpt_offsets);
  check_cuda(o, "o");
  const int64_t N = cu_seqlens.numel() - 1;
  const float* h0p = nullptr;
  const int64_t* h0i = nullptr;
  float* htp = nullptr;
  const int64_t* hti = nullptr;
  auto check_state = [&](const torch::Tensor& s, const torch::Tensor& idx) {
    check_cuda(s, "state");
    check_cuda(idx, "state index");
    TORCH_CHECK(s.scalar_type() == torch::kFloat32, "kda: the recurrent state must be FP32");
    TORCH_CHECK(s.dim() == 4 && s.size(1) == p.HV && s.size(2) == p.V && s.size(3) == p.K,
                "kda: state must be [slots, HV, V, K]");
    TORCH_CHECK(idx.scalar_type() == torch::kInt64 && idx.numel() == N, "kda: state index must be int64 [N]");
  };
  if (h0.has_value()) {
    check_state(*h0, *h0_idx);
    h0p = h0->data_ptr<float>();
    h0i = h0_idx->data_ptr<int64_t>();
  }
  if (ht.has_value()) {
    check_state(*ht, *ht_idx);
    htp = ht->data_ptr<float>();
    hti = ht_idx->data_ptr<int64_t>();
  }
  if (N == 0 || p.HV == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool out_f32 = o.scalar_type() == torch::kFloat32;
  TORCH_CHECK(out_f32 || o.scalar_type() == q.scalar_type(), "kda: o must be FP32 or the input dtype");
  switch (q.scalar_type()) {
    case torch::kBFloat16:
      if (out_f32) launch_fwd<__nv_bfloat16, float>(p, N, o, h0p, h0i, htp, hti, stream);
      else launch_fwd<__nv_bfloat16, __nv_bfloat16>(p, N, o, h0p, h0i, htp, hti, stream);
      break;
    case torch::kFloat16:
      if (out_f32) launch_fwd<__half, float>(p, N, o, h0p, h0i, htp, hti, stream);
      else launch_fwd<__half, __half>(p, N, o, h0p, h0i, htp, hti, stream);
      break;
    case torch::kFloat32:
      launch_fwd<float, float>(p, N, o, h0p, h0i, htp, hti, stream);
      break;
    default:
      TORCH_CHECK(false, "kda: unsupported input dtype");
  }
}

// Backward. Writes per-token gradients w.r.t. qs / kn / gk ([T, HV, K]),
// sigmoid(beta) ([T, HV]) and v ([T, HV, V]), all FP32, and dh0 if given.
// ``scratch`` must hold N * HV * ckpt_interval * V * K FP32 values.
void kda_recurrent_bwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
                            torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
                            torch::Tensor cu_seqlens, torch::Tensor dout, torch::Tensor ckpt,
                            torch::Tensor ckpt_offsets, std::optional<torch::Tensor> dht,
                            torch::Tensor scratch, torch::Tensor dqs, torch::Tensor dkn,
                            torch::Tensor dgk, torch::Tensor dbeta, torch::Tensor dv,
                            std::optional<torch::Tensor> dh0, int64_t gate_mode, double lower_bound,
                            double scale, double eps, bool l2norm, int64_t ckpt_interval) {
  const at::cuda::CUDAGuard guard(q.device());
  Params p = make_params(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, gate_mode, lower_bound,
                         scale, eps, l2norm, ckpt_interval, ckpt, ckpt_offsets);
  const int64_t N = cu_seqlens.numel() - 1;
  check_cuda(dout, "dout");
  TORCH_CHECK(dout.scalar_type() == q.scalar_type() && dout.sizes() == v.sizes(),
              "kda: dout must match v");
  for (auto* t : {&scratch, &dqs, &dkn, &dgk, &dbeta, &dv}) {
    check_cuda(*t, "grad buffer");
    TORCH_CHECK(t->scalar_type() == torch::kFloat32, "kda: grad buffers must be FP32");
  }
  TORCH_CHECK(scratch.numel() >= N * p.HV * ckpt_interval * static_cast<int64_t>(p.V) * p.K,
              "kda: scratch is too small");
  const float* dhtp = nullptr;
  if (dht.has_value()) {
    check_cuda(*dht, "dht");
    TORCH_CHECK(dht->scalar_type() == torch::kFloat32, "kda: dht must be FP32");
    dhtp = dht->data_ptr<float>();
  }
  float* dh0p = nullptr;
  if (dh0.has_value()) {
    check_cuda(*dh0, "dh0");
    dh0p = dh0->data_ptr<float>();
  }
  if (N == 0 || p.HV == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  float* bufs[] = {scratch.data_ptr<float>(), dqs.data_ptr<float>(), dkn.data_ptr<float>(),
                   dgk.data_ptr<float>(), dbeta.data_ptr<float>(), dv.data_ptr<float>()};
  switch (q.scalar_type()) {
    case torch::kBFloat16:
      launch_bwd<__nv_bfloat16>(p, N, dout, dhtp, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], dh0p, stream);
      break;
    case torch::kFloat16:
      launch_bwd<__half>(p, N, dout, dhtp, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], dh0p, stream);
      break;
    case torch::kFloat32:
      launch_bwd<float>(p, N, dout, dhtp, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], dh0p, stream);
      break;
    default:
      TORCH_CHECK(false, "kda: unsupported input dtype");
  }
}

#ifdef RL_KERNEL_KDA_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kda_recurrent_fwd", &kda_recurrent_fwd_cuda, "Strict KDA recurrent forward (kda-recurrent-cuda-v1)");
  m.def("kda_recurrent_bwd", &kda_recurrent_bwd_cuda, "Strict KDA recurrent backward (kda-recurrent-cuda-v1)");
}
#endif
