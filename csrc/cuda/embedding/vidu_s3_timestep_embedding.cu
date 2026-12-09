// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Vidu S3 timestep embedding (RFC #1015 item 25, ``timestep_embedding_table``) -- CUDA backend,
// numeric profile "vidu-s3-temb-cuda-v1".
//
//   tm      = bf16( float(t_bf16) * 1000 )                       (t arrives as bf16)
//   freq[i] = expf( ((-ln 10000 as fp32) * float(i)) / 128 )      i = 0..127
//   phase   = float(tm) * freq[i]
//   feat    = bf16( [cos(phase[0..127]), sin(phase[0..127])] )    256 features
//   pre     = bf16( feat @ W1^T + b1 )                            W1 [H, 256]
//   hid     = bf16( silu_fp32(float(pre)) )                       (same bits as bf16 SiLU: both
//                                                                  evaluate in fp32 and round once)
//   out     = bf16( hid @ W2^T + b2 )                             W2 [H, H]
//
// expf / cosf / sinf / IEEE division are the non-fast-math libdevice routines, i.e. the same
// code torch's CUDA elementwise kernels use, so the features and the SiLU are bit-identical to
// torch CUDA. The two linear layers run on tensor cores (mma.sync m16n8k16, bf16 in / fp32
// accumulate, W as the A operand) with a FIXED reduction structure that does not depend on M:
// the K range is split in 8 contiguous slices (one warp each), every quarter is accumulated
// by a fixed sequence of mma instructions, the eight fp32 partials are summed in warp order, the
// bias is added in fp32 and the result is rounded once to bf16. Which instruction sequence an
// output element sees is a function of (n, K) only, so every output row is bitwise independent
// of how many rows are in the batch and of its position in it (zero-padded tile rows never
// feed other rows). The fp32 accumulation inside one mma is the hardware's fixed order; the
// kernel is therefore bit-stable on a given GPU architecture, not an architecture-portable
// fp32 sequence.
//
// Backward lives in the Python op: dgrad / wgrad use the repo det_gemm path, and this file adds the
// elementwise SiLU backward and a fixed-order column sum for the bias gradients.

#ifdef __USE_FAST_MATH__
#error "vidu_s3_timestep_embedding.cu requires strict libm (do not build with --use_fast_math)"
#endif

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <vector>

namespace {

constexpr int kFeat = 256;        // sinusoidal feature width
constexpr int kHalf = 128;        // cos / sin half
constexpr int kRowChunk = 64;     // rows per block in the forward linear kernels

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float lo_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_f(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ void unpack8(const uint4& v, float (&f)[8]) {
  f[0] = lo_f(v.x); f[1] = hi_f(v.x);
  f[2] = lo_f(v.y); f[3] = hi_f(v.y);
  f[4] = lo_f(v.z); f[5] = hi_f(v.z);
  f[6] = lo_f(v.w); f[7] = hi_f(v.w);
}

// bf16(t * 1000) as a float -- torch evaluates `(bf16_tensor * 1000)` in fp32 and rounds once.
__device__ __forceinline__ float time_scaled(bf16 t) {
  return bf2f(f2bf(bf2f(t) * 1000.0f));
}

// Feature k (0..255) for the scaled time tm; mirrors the torch expression order exactly.
__device__ __forceinline__ bf16 time_feature(float tm, int k) {
  const int i = k & (kHalf - 1);
  const float neg_ln = -9.210340371976184f;  // rounded to fp32 like torch's scalar operand
  const float e = (neg_ln * static_cast<float>(i)) / 128.0f;
  const float freq = expf(e);
  const float phase = tm * freq;
  return f2bf(k < kHalf ? cosf(phase) : sinf(phase));
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// ---------------------------------------------------------------------------------------------
// features [M,256] (global) -- used by the backward pass and exposed for verification.
// ---------------------------------------------------------------------------------------------
__global__ void features_kernel(const bf16* __restrict__ t, bf16* __restrict__ feat, int M) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float tm = time_scaled(t[m]);
  feat[static_cast<int64_t>(m) * kFeat + threadIdx.x] = time_feature(tm, threadIdx.x);
}
// ---------------------------------------------------------------------------------------------
// Tensor-core linear (swap-AB): out[m, n] = bf16(sum_k x[m,k] W[n,k] + bias[n]) [+ SiLU].
// mma.sync.m16n8k16 (bf16 in, fp32 accumulate) with W as the 16-row A operand and x as the
// 8-row B operand. The k index of an operand register pair is permuted identically in A and B,
// so each lane loads 16 contiguous bytes. A block owns 16 output columns and up to 64 rows; its
// 8 warps own a contiguous eighth of K each (fixed split-K); the eight fp32 partials are summed
// in warp order 0..7, then the bias is added in fp32 and the result rounded once. Which
// instruction sequence a row sees depends on (n, K) only, never on M or the row position.
// FEAT: x is generated from t into shared memory (K == 256).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kXsStride = kFeat + 8;  // padded smem row stride (elements) for the feature tile

template <int U, bool FEAT, bool ACT>
__global__ void __launch_bounds__(256) linear_mma_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ t, const bf16* __restrict__ w,
    const bf16* __restrict__ bias, bf16* __restrict__ out, bf16* __restrict__ pre, int M, int N,
    int K) {
  constexpr int kRedBytes = 8 * 8 * 32 * 4 * 4;
  constexpr int kSmem = FEAT ? (kRowChunk * kXsStride * 2 > kRedBytes ? kRowChunk * kXsStride * 2 : kRedBytes)
                             : kRedBytes;
  __shared__ __align__(16) unsigned char smem[kSmem];
  bf16* xs = reinterpret_cast<bf16*>(smem);
  float* red = reinterpret_cast<float*>(smem);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2, tq = lane & 3;
  const int n0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * kRowChunk;
  const int m1 = min(M, m0 + kRowChunk);
  const int nmb = (m1 - m0 + 7) >> 3;

  if (FEAT) {
    for (int idx = threadIdx.x; idx < (m1 - m0) * kFeat; idx += 256) {
      const int r = idx >> 8;
      xs[r * kXsStride + (idx & (kFeat - 1))] =
          time_feature(time_scaled(t[m0 + r]), idx & (kFeat - 1));
    }
    __syncthreads();
  }

  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

  const int kq = K >> 3;
  const bf16* w0 = w + static_cast<int64_t>(n0 + g) * K + warp * kq + 8 * tq;
  const bf16* w1 = w0 + static_cast<int64_t>(8) * K;
  const int nblk = kq >> 5;  // K / 256 k32-blocks per warp
  for (int kb0 = 0; kb0 < nblk; kb0 += U) {
    uint4 wa[U], wb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      wa[u] = __ldg(reinterpret_cast<const uint4*>(w0 + (kb0 + u) * 32));
      wb[u] = __ldg(reinterpret_cast<const uint4*>(w1 + (kb0 + u) * 32));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int koff = warp * kq + (kb0 + u) * 32 + 8 * tq;
#pragma unroll
      for (int mb = 0; mb < 8; ++mb) {
        if (mb < nmb) {
          const int row = m0 + mb * 8 + g;
          uint4 xv = make_uint4(0u, 0u, 0u, 0u);
          if (FEAT) {
            xv = *reinterpret_cast<const uint4*>(xs + (mb * 8 + g) * kXsStride + koff);
          } else if (row < m1) {
            xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K + koff));
          }
          mma16816(acc[mb], wa[u].x, wb[u].x, wa[u].y, wb[u].y, xv.x, xv.y);
          mma16816(acc[mb], wa[u].z, wb[u].z, wa[u].w, wb[u].w, xv.z, xv.w);
        }
      }
    }
  }
  __syncthreads();  // xs is dead; the smem is reused for the split-K partials
#pragma unroll
  for (int mb = 0; mb < 8; ++mb) {
    *reinterpret_cast<float4*>(red + (((warp * 8 + mb) * 32 + lane) << 2)) =
        make_float4(acc[mb][0], acc[mb][1], acc[mb][2], acc[mb][3]);
  }
  __syncthreads();
#pragma unroll
  for (int rep = 0; rep < 1; ++rep) {
    const int mb = warp + rep * 8;
    if (mb < nmb) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = red[((0 * 8 + mb) * 32 + lane) * 4 + j];
#pragma unroll
      for (int s = 1; s < 8; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += red[((s * 8 + mb) * 32 + lane) * 4 + j];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n = n0 + g + ((j >> 1) << 3);
        const int m = m0 + mb * 8 + 2 * tq + (j & 1);
        if (m < m1) {
          const bf16 p = f2bf(v[j] + bf2f(bias[n]));
          const int64_t o = static_cast<int64_t>(m) * N + n;
          if (ACT) {
            if (pre != nullptr) pre[o] = p;
            out[o] = f2bf(silu_f(bf2f(p)));
          } else {
            out[o] = p;
          }
        }
      }
    }
  }
}

// dpre = bf16( dH * silu'(pre) ), torch's silu_backward expression in fp32.
__global__ void silu_bwd_kernel(const bf16* __restrict__ dh, const bf16* __restrict__ pre,
                                bf16* __restrict__ dpre, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = bf2f(pre[i]);
  const float sg = 1.0f / (1.0f + expf(-x));
  dpre[i] = f2bf(bf2f(dh[i]) * sg * (1.0f + x * (1.0f - sg)));
}

// out[n] = bf16(sum_m a[m,n]) with m ascending inside each of 8 row phases, phases summed in order.
__global__ void __launch_bounds__(256) colsum_kernel(const bf16* __restrict__ a,
                                                     bf16* __restrict__ out, int M, int N) {
  __shared__ float red[8][32];
  const int c = threadIdx.x & 31, r = threadIdx.x >> 5;
  const int n = blockIdx.x * 32 + c;
  float s = 0.f;
  for (int m = r; m < M; m += 8) s += bf2f(a[static_cast<int64_t>(m) * N + n]);
  red[r][c] = s;
  __syncthreads();
  if (r == 0) {
    float v = red[0][c];
#pragma unroll
    for (int i = 1; i < 8; ++i) v += red[i][c];
    out[n] = f2bf(v);
  }
}

// hid = bf16(silu(float(pre))) -- the activation between the two cuBLASLt linears.
__global__ void silu_fwd_kernel(const bf16* __restrict__ pre, bf16* __restrict__ hid, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  hid[i] = f2bf(silu_f(bf2f(pre[i])));
}

void check_hidden(int64_t hidden) {
  const int64_t nb = hidden / 256;
  TORCH_CHECK(hidden % 256 == 0 && (nb == 1 || nb == 2 || nb == 4 || nb % 8 == 0),
              "hidden size must be 256, 512, 1024 or a multiple of 2048, got ", hidden);
}

template <bool FEAT, bool ACT>
void launch_skinny(const bf16* x, const bf16* t, const bf16* w, const bf16* b, bf16* out,
                   bf16* pre, int M, int N, int K, cudaStream_t s) {
  dim3 grid(N / 16, (M + kRowChunk - 1) / kRowChunk);
  const int nb = K / 256;
  if (nb == 1) {
    linear_mma_kernel<1, FEAT, ACT><<<grid, 256, 0, s>>>(x, t, w, b, out, pre, M, N, K);
  } else if (nb == 2) {
    linear_mma_kernel<2, FEAT, ACT><<<grid, 256, 0, s>>>(x, t, w, b, out, pre, M, N, K);
  } else if (nb == 4) {
    linear_mma_kernel<4, FEAT, ACT><<<grid, 256, 0, s>>>(x, t, w, b, out, pre, M, N, K);
  } else {
    linear_mma_kernel<8, FEAT, ACT><<<grid, 256, 0, s>>>(x, t, w, b, out, pre, M, N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_weights(const torch::Tensor& w1, const torch::Tensor& b1, const torch::Tensor& w2,
                   const torch::Tensor& b2) {
  for (const auto* p : {&w1, &b1, &w2, &b2}) {
    TORCH_CHECK(p->is_cuda() && p->is_contiguous() && p->scalar_type() == torch::kBFloat16,
                "timestep-embedding weights must be contiguous CUDA bf16 tensors");
  }
  const int64_t H = w1.size(0);
  TORCH_CHECK(w1.dim() == 2 && w1.size(1) == kFeat, "w1 must be [H, 256]");
  TORCH_CHECK(w2.dim() == 2 && w2.size(0) == H && w2.size(1) == H, "w2 must be [H, H]");
  TORCH_CHECK(b1.dim() == 1 && b1.size(0) == H && b2.dim() == 1 && b2.size(0) == H,
              "biases must be [H]");
  check_hidden(H);
}

void check_t(const torch::Tensor& t, const torch::Tensor& like) {
  TORCH_CHECK(t.is_cuda() && t.device() == like.device(), "t must be on the weights' device");
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16 && t.dim() == 1 && t.is_contiguous(),
              "t must be a contiguous 1-D bf16 tensor (the released path rounds t to bf16)");
}

}  // namespace

torch::Tensor vidu_s3_temb_features_cuda(torch::Tensor t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 1 && t.is_contiguous(),
              "t must be a contiguous 1-D CUDA bf16 tensor");
  const c10::cuda::CUDAGuard guard(t.device());
  const int64_t M = t.size(0);
  auto feat = torch::empty({M, kFeat}, t.options());
  if (M > 0) {
    features_kernel<<<static_cast<unsigned>(M), kFeat, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16*>(t.data_ptr()), reinterpret_cast<bf16*>(feat.data_ptr()),
        static_cast<int>(M));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return feat;
}

// "fused" profile (small-M latency): returns {out, hid, pre}; hid / pre are empty tensors unless
// save_activations.
std::vector<torch::Tensor> vidu_s3_temb_forward_cuda(torch::Tensor t, torch::Tensor w1,
                                                     torch::Tensor b1, torch::Tensor w2,
                                                     torch::Tensor b2, bool save_activations) {
  check_weights(w1, b1, w2, b2);
  check_t(t, w1);
  const c10::cuda::CUDAGuard guard(w1.device());
  const int64_t H = w1.size(0);
  const int64_t M = t.size(0);
  TORCH_CHECK(M < (1LL << 30), "too many timesteps");
  auto out = torch::empty({M, H}, w1.options());
  auto hid = torch::empty({M, H}, w1.options());
  torch::Tensor pre =
      save_activations ? torch::empty({M, H}, w1.options()) : torch::empty({0}, w1.options());
  if (M == 0) return {out, torch::empty({0}, w1.options()), pre};
  check_hidden(H);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int Mi = static_cast<int>(M), Hi = static_cast<int>(H);
  bf16* hp = reinterpret_cast<bf16*>(hid.data_ptr());
  launch_skinny<true, true>(nullptr, reinterpret_cast<const bf16*>(t.data_ptr()),
                            reinterpret_cast<const bf16*>(w1.data_ptr()),
                            reinterpret_cast<const bf16*>(b1.data_ptr()), hp,
                            save_activations ? reinterpret_cast<bf16*>(pre.data_ptr()) : nullptr, Mi,
                            Hi, kFeat, stream);
  launch_skinny<false, false>(hp, nullptr, reinterpret_cast<const bf16*>(w2.data_ptr()),
                              reinterpret_cast<const bf16*>(b2.data_ptr()),
                              reinterpret_cast<bf16*>(out.data_ptr()), nullptr, Mi, Hi, Hi, stream);
  if (!save_activations) return {out, torch::empty({0}, w1.options()), pre};
  return {out, hid, pre};
}

// "det" profile activation: hid = bf16(silu(float(pre))).
torch::Tensor vidu_s3_temb_silu_cuda(torch::Tensor pre) {
  TORCH_CHECK(pre.is_cuda() && pre.is_contiguous() && pre.scalar_type() == torch::kBFloat16,
              "pre must be contiguous CUDA bf16");
  const c10::cuda::CUDAGuard guard(pre.device());
  auto hid = torch::empty_like(pre);
  const int64_t n = pre.numel();
  if (n > 0) {
    silu_fwd_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16*>(pre.data_ptr()), reinterpret_cast<bf16*>(hid.data_ptr()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return hid;
}

// dpre = bf16(dh * silu'(pre))
torch::Tensor vidu_s3_temb_silu_bwd_cuda(torch::Tensor dh, torch::Tensor pre) {
  for (const auto* p : {&dh, &pre}) {
    TORCH_CHECK(p->is_cuda() && p->is_contiguous() && p->scalar_type() == torch::kBFloat16,
                "dh / pre must be contiguous CUDA bf16");
  }
  TORCH_CHECK(dh.sizes() == pre.sizes(), "dh / pre shape mismatch");
  const c10::cuda::CUDAGuard guard(dh.device());
  auto dpre = torch::empty_like(dh);
  const int64_t n = dh.numel();
  if (n > 0) {
    silu_bwd_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16*>(dh.data_ptr()), reinterpret_cast<const bf16*>(pre.data_ptr()),
        reinterpret_cast<bf16*>(dpre.data_ptr()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return dpre;
}

// db[n] = bf16(sum_m a[m,n]) in a fixed order (8 row phases, ascending rows inside, phases in order)
torch::Tensor vidu_s3_temb_colsum_cuda(torch::Tensor a) {
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.scalar_type() == torch::kBFloat16 &&
              a.dim() == 2 && a.size(1) % 32 == 0, "a must be contiguous CUDA bf16 [M, N], N % 32 == 0");
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t N = a.size(1);
  auto out = torch::zeros({N}, a.options());
  if (a.size(0) > 0) {
    colsum_kernel<<<static_cast<unsigned>(N / 32), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16*>(a.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
        static_cast<int>(a.size(0)), static_cast<int>(N));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

#ifdef RL_KERNEL_VIDU_TEMB_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("vidu_s3_temb_features", &vidu_s3_temb_features_cuda);
  m.def("vidu_s3_temb_forward", &vidu_s3_temb_forward_cuda, py::arg("t"), py::arg("w1"),
        py::arg("b1"), py::arg("w2"), py::arg("b2"), py::arg("save_activations") = false);
  m.def("vidu_s3_temb_silu", &vidu_s3_temb_silu_cuda);
  m.def("vidu_s3_temb_silu_bwd", &vidu_s3_temb_silu_bwd_cuda);
  m.def("vidu_s3_temb_colsum", &vidu_s3_temb_colsum_cuda);
}
#endif
