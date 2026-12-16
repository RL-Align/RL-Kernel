// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro strict DSA sparse attention forward, numeric profile
// ``k31-sparse-attn-tree-fp32-v1`` (RFC #924 work item 17 ``dsa_sparse_attention_fwd``).
//
//   q   [T, H, Dq]     bf16 / fp16 / fp32, last dim contiguous, any T/H strides
//   k   [S, Hkv, Dq]   same dtype, last dim contiguous, any S/Hkv strides
//   v   [S, Hkv, Dv]   same dtype, last dim contiguous (a view of the MLA latent is fine)
//   idx [T, K]         int32 selected key ids in top-k slot order; ids outside [0, S) are
//                      padding slots and are never read
//   o   [T, H, Dv]     fp32 (pre-gate attention output)
//   lse [T, H]         fp32 (m + log(denom), the value the item 18 backward consumes)
//
// Head h reads kv head h / (H / Hkv). One CTA computes one (t, h) row; nothing is shared
// between rows and there are no atomics, so a row's bits depend only on its own query row,
// index row and the selected key/value rows.
//
// Frozen arithmetic (fold-halves tree: x[i] + x[i + m/2] per level, m a power of two)
// -----------------------------------------------------------------------------------
//  1. s[slot] = __fmul_rn(tree_Dpad(__fmul_rn(q[d], k[id, d])), scale)
//     Dpad = max(32, next_pow2(Dq)), elements d >= Dq are +0. Lane l of the slot's warp owns
//     d = l + 32 j; the top levels of the tree (partners in the same lane) are folded in
//     registers, the last five levels are __shfl_xor 16, 8, 4, 2, 1.
//  2. m = max over valid slots (exact); padding slots are -inf.
//  3. p[slot] = valid ? expf(__fsub_rn(s, m)) : +0        (accurate expf, no fast math)
//  4. denom = tree_Kpad(p), num[d] = tree_Kpad(valid ? __fmul_rn(p, v[id, d]) : +0),
//     Kpad = next_pow2(K). The denominator tree is folded in shared memory. Each numerator
//     tree is split as slot = g + G c: a thread streams its C = Kpad / G leaves in
//     bit-reversed c order through a pairwise stack (that order turns the fold-halves tree
//     over c into an adjacent-pair tree), then the G partials are folded in shared memory.
//     Both are exactly the fold-halves tree over the slot axis.
//  5. o[d] = __fdiv_rn(num[d], denom); lse = __fadd_rn(m, logf(denom)).
//     A row with no valid slot writes o = 0 and lse = -inf.
// With BF16 inputs every product is exact, so on the same GPU these bits equal the PyTorch
// golden ``rl_engine/reference/attention/dsa_sparse_attention.py`` evaluated with CUDA
// tensors (elementwise IEEE ops, the same expf / logf).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_dsa_sparse_fwd.cu requires precise FP32 math (expf/logf); do not build with --use_fast_math"
#endif

namespace rl_k31_dsa_fwd {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxSlots = 8192;     // Kpad limit (shared memory: ~12 bytes per slot)
constexpr int kMaxDq = 1024;        // Dpad limit (32 registers per lane)
constexpr int kStackDepth = 16;     // log2(kMaxSlots) + 1 + margin

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }

// NaN-propagating max (torch.amax semantics).
__device__ __forceinline__ float max_nan(float a, float b) {
  if (a != a) return a;
  if (b != b) return b;
  return fmaxf(a, b);
}

__device__ __forceinline__ int bitrev(int x, int bits) {
  return bits == 0 ? 0 : static_cast<int>(__brev(static_cast<unsigned>(x)) >> (32 - bits));
}

struct Params {
  int64_t T, H, Hkv, S, K, Dq, Dv;
  int64_t q_st, q_sh;
  int64_t k_ss, k_sh;
  int64_t v_ss, v_sh;
  int kpad, log_kpad;
  int groups, log_groups;  // numerator slot groups G (power of two, <= kpad)
  float scale;
};

// Shared layout: float p[kpad] | float fold[kpad] | float qs[Dpad] | float part[G * Dv] |
//                int ids[kpad]
template <typename T, int J>
__global__ void __launch_bounds__(kThreads)
k31_dsa_sparse_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k,
                          const T* __restrict__ v, const int32_t* __restrict__ idx,
                          float* __restrict__ o, float* __restrict__ lse, Params P) {
  constexpr int Dpad = 32 * J;
  extern __shared__ float smem[];
  float* p_s = smem;
  float* fold = p_s + P.kpad;
  float* qs = fold + P.kpad;
  float* part = qs + Dpad;
  int* ids = reinterpret_cast<int*>(part + static_cast<int64_t>(P.groups) * P.Dv);
  __shared__ float red[kWarps];

  const int64_t row = blockIdx.x;  // t * H + h
  const int64_t t = row / P.H;
  const int64_t h = row % P.H;
  const int64_t hk = h / (P.H / P.Hkv);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const T* qrow = q + t * P.q_st + h * P.q_sh;
  for (int d = tid; d < Dpad; d += kThreads) qs[d] = d < P.Dq ? to_f32(qrow[d]) : 0.0f;
  const int32_t* irow = idx + t * P.K;
  for (int s = tid; s < P.kpad; s += kThreads) {
    int id = -1;
    if (s < P.K) {
      const int32_t raw = irow[s];
      if (raw >= 0 && static_cast<int64_t>(raw) < P.S) id = raw;
    }
    ids[s] = id;
  }
  __syncthreads();

  // 1. scores, one warp per slot
  const T* kbase = k + hk * P.k_sh;
  for (int s = warp; s < P.kpad; s += kWarps) {
    const int id = ids[s];
    float sc = -INFINITY;
    if (id >= 0) {
      const T* krow = kbase + static_cast<int64_t>(id) * P.k_ss;
      float a[J];
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int d = lane + 32 * j;
        a[j] = d < P.Dq ? __fmul_rn(qs[d], to_f32(krow[d])) : 0.0f;
      }
#pragma unroll
      for (int w = J / 2; w >= 1; w >>= 1) {
#pragma unroll
        for (int j = 0; j < w; ++j) a[j] = __fadd_rn(a[j], a[j + w]);
      }
      float r = a[0];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, off));
      sc = __fmul_rn(r, P.scale);
    }
    if (lane == 0) p_s[s] = sc;
  }
  __syncthreads();

  // 2. max (exact, order free)
  float mx = -INFINITY;
  for (int s = tid; s < P.kpad; s += kThreads) mx = max_nan(mx, p_s[s]);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) mx = max_nan(mx, red[w]);

  float* orow = o + row * P.Dv;
  if (mx == -INFINITY) {  // no valid slot
    for (int d = tid; d < P.Dv; d += kThreads) orow[d] = 0.0f;
    if (tid == 0) lse[row] = -INFINITY;
    return;
  }

  // 3. probabilities
  for (int s = tid; s < P.kpad; s += kThreads) {
    const float e = ids[s] >= 0 ? expf(__fsub_rn(p_s[s], mx)) : 0.0f;
    p_s[s] = e;
    fold[s] = e;
  }
  __syncthreads();

  // 4a. denominator: fold-halves tree in shared memory
  for (int w = P.kpad >> 1; w >= 1; w >>= 1) {
    for (int i = tid; i < w; i += kThreads) fold[i] = __fadd_rn(fold[i], fold[i + w]);
    __syncthreads();
  }
  const float denom = fold[0];

  // 4b. numerators: thread item (g, d) streams slots g + G c in bit-reversed c order
  const T* vbase = v + hk * P.v_sh;
  const int log_c = P.log_kpad - P.log_groups;
  const int c_len = 1 << log_c;
  const int64_t items = static_cast<int64_t>(P.groups) * P.Dv;
  for (int64_t item = tid; item < items; item += kThreads) {
    const int g = static_cast<int>(item / P.Dv);
    const int64_t d = item % P.Dv;
    float stack[kStackDepth];
    int sp = 0;
    for (int jj = 0; jj < c_len; ++jj) {
      const int s = g + (bitrev(jj, log_c) << P.log_groups);
      const int id = ids[s];
      float val = 0.0f;
      if (id >= 0) val = __fmul_rn(p_s[s], to_f32(vbase[static_cast<int64_t>(id) * P.v_ss + d]));
      for (int tz = jj; tz & 1; tz >>= 1) val = __fadd_rn(stack[--sp], val);
      stack[sp++] = val;
    }
    part[item] = stack[0];
  }
  __syncthreads();
  for (int w = P.groups >> 1; w >= 1; w >>= 1) {
    const int64_t n = static_cast<int64_t>(w) * P.Dv;
    for (int64_t i = tid; i < n; i += kThreads) part[i] = __fadd_rn(part[i], part[i + n]);
    __syncthreads();
  }

  // 5. normalise
  for (int d = tid; d < P.Dv; d += kThreads) orow[d] = __fdiv_rn(part[d], denom);
  if (tid == 0) lse[row] = __fadd_rn(mx, logf(denom));
}

int log2_exact(int64_t x) {
  int l = 0;
  while ((int64_t{1} << l) < x) ++l;
  return l;
}

template <typename T, int J>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            const torch::Tensor& idx, torch::Tensor& o, torch::Tensor& lse, const Params& P,
            size_t smem, cudaStream_t stream) {
  auto kern = k31_dsa_sparse_fwd_kernel<T, J>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
  }
  const int64_t rows = P.T * P.H;
  kern<<<static_cast<unsigned>(rows), kThreads, smem, stream>>>(
      reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()), idx.data_ptr<int32_t>(), o.data_ptr<float>(),
      lse.data_ptr<float>(), P);
}

template <typename T>
void dispatch_j(int J, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                const torch::Tensor& idx, torch::Tensor& o, torch::Tensor& lse, const Params& P,
                size_t smem, cudaStream_t stream) {
  switch (J) {
    case 1: launch<T, 1>(q, k, v, idx, o, lse, P, smem, stream); break;
    case 2: launch<T, 2>(q, k, v, idx, o, lse, P, smem, stream); break;
    case 4: launch<T, 4>(q, k, v, idx, o, lse, P, smem, stream); break;
    case 8: launch<T, 8>(q, k, v, idx, o, lse, P, smem, stream); break;
    case 16: launch<T, 16>(q, k, v, idx, o, lse, P, smem, stream); break;
    case 32: launch<T, 32>(q, k, v, idx, o, lse, P, smem, stream); break;
    default: TORCH_CHECK(false, "k31_dsa_sparse_fwd: unsupported head dim");
  }
}

}  // namespace rl_k31_dsa_fwd

std::vector<torch::Tensor> k31_dsa_sparse_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                              torch::Tensor idx, double scale) {
  using namespace rl_k31_dsa_fwd;
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && idx.is_cuda(),
              "k31_dsa_sparse_fwd: all inputs must be CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && idx.dim() == 2,
              "k31_dsa_sparse_fwd: q [T,H,Dq], k [S,Hkv,Dq], v [S,Hkv,Dv], idx [T,K]");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "k31_dsa_sparse_fwd: q, k, v must share a dtype");
  TORCH_CHECK(idx.scalar_type() == torch::kInt32 && idx.is_contiguous(),
              "k31_dsa_sparse_fwd: idx must be contiguous int32");
  TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1,
              "k31_dsa_sparse_fwd: the last dim of q, k, v must be contiguous");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() && idx.device() == q.device(),
              "k31_dsa_sparse_fwd: inputs must be on one device");
  Params P{};
  P.T = q.size(0);
  P.H = q.size(1);
  P.Dq = q.size(2);
  P.S = k.size(0);
  P.Hkv = k.size(1);
  P.Dv = v.size(2);
  P.K = idx.size(1);
  TORCH_CHECK(idx.size(0) == P.T, "k31_dsa_sparse_fwd: idx rows must equal T");
  TORCH_CHECK(k.size(2) == P.Dq && v.size(0) == P.S && v.size(1) == P.Hkv,
              "k31_dsa_sparse_fwd: k/v shapes do not match");
  TORCH_CHECK(P.Hkv >= 1 && P.H % P.Hkv == 0, "k31_dsa_sparse_fwd: H must be a multiple of Hkv");
  TORCH_CHECK(P.Dq >= 1 && P.Dq <= kMaxDq, "k31_dsa_sparse_fwd: Dq must be in [1, 1024]");
  TORCH_CHECK(P.Dv >= 1, "k31_dsa_sparse_fwd: Dv must be positive");
  TORCH_CHECK(P.K >= 1 && P.K <= kMaxSlots, "k31_dsa_sparse_fwd: K must be in [1, 8192]");
  TORCH_CHECK(P.S <= INT32_MAX, "k31_dsa_sparse_fwd: key table too large for int32 ids");
  TORCH_CHECK(std::isfinite(scale), "k31_dsa_sparse_fwd: scale must be finite");
  P.q_st = q.stride(0);
  P.q_sh = q.stride(1);
  P.k_ss = k.stride(0);
  P.k_sh = k.stride(1);
  P.v_ss = v.stride(0);
  P.v_sh = v.stride(1);
  P.log_kpad = log2_exact(P.K);
  P.kpad = 1 << P.log_kpad;
  int log_g = 0;
  while ((int64_t{2} << log_g) * P.Dv <= kThreads && (2 << log_g) <= P.kpad) ++log_g;
  P.log_groups = log_g;
  P.groups = 1 << log_g;
  P.scale = static_cast<float>(scale);
  const int dpad = std::max<int>(32, 1 << log2_exact(P.Dq));
  const int J = dpad / 32;

  auto fopt = q.options().dtype(torch::kFloat32);
  torch::Tensor o = torch::empty({P.T, P.H, P.Dv}, fopt);
  torch::Tensor lse = torch::empty({P.T, P.H}, fopt);
  if (P.T == 0 || P.H == 0) return {o, lse};
  TORCH_CHECK(P.T * P.H <= INT32_MAX, "k31_dsa_sparse_fwd: too many rows");

  const size_t smem = sizeof(float) * (2 * static_cast<size_t>(P.kpad) + dpad +
                                       static_cast<size_t>(P.groups) * P.Dv) +
                      sizeof(int) * static_cast<size_t>(P.kpad);
  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  switch (q.scalar_type()) {
    case torch::kBFloat16:
      dispatch_j<__nv_bfloat16>(J, q, k, v, idx, o, lse, P, smem, stream);
      break;
    case torch::kFloat16:
      dispatch_j<__half>(J, q, k, v, idx, o, lse, P, smem, stream);
      break;
    case torch::kFloat32:
      dispatch_j<float>(J, q, k, v, idx, o, lse, P, smem, stream);
      break;
    default:
      TORCH_CHECK(false, "k31_dsa_sparse_fwd: q/k/v must be bf16, fp16 or fp32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o, lse};
}

#ifdef RL_KERNEL_K31_DSA_FWD_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("k31_dsa_sparse_fwd", &k31_dsa_sparse_fwd,
        "Kimi-K3.1 strict DSA sparse attention forward (k31-sparse-attn-tree-fp32-v1)");
}
#endif
