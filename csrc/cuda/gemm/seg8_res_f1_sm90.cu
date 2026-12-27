// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// res_f1 (fusion target d): the F1 consumer of the seg8_fp32_sm90.v1 o_proj / down projections.
//
//   hidden     = TP1: the BF16 output y of seg8_linear;
//                TP-r: bf16_rn(tree(rank roots)), the canonical pairwise tree over the FP32 rank
//                subtree roots ((r0+r1)+(r2+r3))+... in FP32 round-to-nearest, narrowed once.
//   res_out    = narrow(residual + narrow(hidden * rstd_post * (1 + post_w)))
//   pre_normed = narrow(res_out * rstd_pre * (1 + pre_w))
//
// Bytes are those of the unfused strict composition seg8 GEMM -> [canonical FP32 fold, BF16
// once] -> fused_add_norm_fwd_kernel (csrc/cuda/norm/fused_add_norm.cu, frozen semantics in
// rl_engine/reference/norm/fused_add_norm.py). That kernel fixes the arithmetic this one copies:
//   * 512 lanes per row (choose_threads for H > 256); lane L owns columns L + 512 j and sums
//     their squares in ascending j with mul.rn / add.rn (no FFMA contraction);
//   * the lane partials fold in the stride-halving tree 256, 128, ..., 1 (v[L] = v[L] + v[L+s]);
//   * rstd = rsqrt.approx.ftz(div.rn(total, H) + eps);
//   * the post-norm product is narrowed before the residual add, the sum is narrowed before the
//     pre-norm reads it (the stored res_out value).
// Here the tree's cross-warp levels (256, 128, 64, 32) are evaluated warp-redundantly from 512
// partials in shared memory in the same operand order, and the in-warp levels (16 .. 1) by
// shfl_down, which are exactly the same additions: 2 CTA barriers per row instead of 22.
//
// Schedule (variant f1persist_bulk; never changes bytes): a persistent grid of
// min(M, occupancy x SMs) CTAs of 512 threads; CTA b takes rows M-1-b, M-1-b-G, ... (descending,
// so the first rows read are the last ones the GEMM stored and are most likely still in L2).
// Thread 0 streams each row (the P FP32 root planes or the BF16 y row, plus the residual row)
// into an S-stage shared-memory ring with cp.async.bulk completing on a per-stage mbarrier, and
// refills a stage for row i+S once the CTA barrier after row i's last shared-memory read has
// passed. The (1 + w) gains are formed once per CTA and held in registers.
//
// SM90 and SM100 (cp.async.bulk + mbarrier tx counts). Other builds compile host stubs that fail
// closed.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

// The same kernel runs on SM100 (KERNEL_ALIGN_SM100=1 builds bind it as seg8_res_f1_persist_sm100).
#if defined(RL_KERNEL_ENABLE_SM90) || defined(RL_KERNEL_ENABLE_SM100)
#define SEG8_RES_F1_KERNEL 1
#endif

#if defined(SEG8_RES_F1_KERNEL)
#include "seg8_gemm_sm90.cuh"
#if defined(RL_KERNEL_ENABLE_SM100)
#include "../stream_launch_sm100.cuh"
#endif

namespace {

using seg8::bf16;

constexpr int kThreads = 512;    // = choose_threads(H) of the F1 kernel for every H > 256
constexpr int kWarps = kThreads / 32;
constexpr int kCols = 13;        // columns per lane (Muse hidden 6656 = 13 x 512)
constexpr int kMaxPlanes = 8;    // TP8 rank roots
constexpr int kMaxStages = 4;
constexpr int kFixedSmem = 2 * kThreads * 4 + kMaxStages * 8;  // two partial buffers + barriers

struct Planes {
  const void *p[kMaxPlanes];  // P == 0: p[0] = BF16 hidden [M, H]; else FP32 rank roots [M, H]
};

// --- arithmetic: copied from csrc/cuda/norm/fused_add_norm.cu (see the reasons there) ---------
__device__ __forceinline__ float rsqrt_approx_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float div_rn(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float narrow_bf16(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<bf16>(bf16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

// --- async copy -----------------------------------------------------------------------------
// Global -> shared bulk copy (no tensor map): `bytes` (a multiple of 16) from a 16-B aligned
// global address into this CTA's shared memory, completing `bytes` on the mbarrier at `bar`.
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void *src, uint32_t bytes,
                                         uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(reinterpret_cast<uint64_t>(src)), "r"(bytes), "r"(bar)
      : "memory");
}

// Orders this CTA's earlier generic-proxy shared-memory accesses (the previous row's reads of a
// stage) before a later async-proxy write into it.
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// --- the F1 row statistic tree ----------------------------------------------------------------
// `red` holds the 512 lane partials v[L]. Every warp evaluates, for its lane l, the cross-warp
// levels of the stride-halving tree over v[l + 32 w] (w = 0..15: strides 256, 128, 64, 32 are
// w + 8, w + 4, w + 2, w + 1, lower operand first), then the in-warp levels 16 .. 1 with
// shfl_down (lane l < s adds lane l + s). Lane 0 then holds the tree root; it is broadcast.
__device__ __forceinline__ float row_tree_total(const float *red, int lane) {
  float a[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) a[w] = red[lane + 32 * w];
  static_assert(kWarps == 16, "the cross-warp levels below are written for 512 lanes");
#pragma unroll
  for (int w = 0; w < 8; ++w) a[w] = add_rn(a[w], a[w + 8]);  // stride 256
#pragma unroll
  for (int w = 0; w < 4; ++w) a[w] = add_rn(a[w], a[w + 4]);  // stride 128
#pragma unroll
  for (int w = 0; w < 2; ++w) a[w] = add_rn(a[w], a[w + 2]);  // stride 64
  float v = add_rn(a[0], a[1]);                                  // stride 32
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffu, v, off));
  return __shfl_sync(0xffffffffu, v, 0);
}

// hidden value of column `col` from a stage: P == 0 reads the BF16 y row; otherwise the P FP32
// root planes fold with the canonical pairwise tree and the root narrows to BF16 once.
template <int P>
__device__ __forceinline__ float stage_hidden(const uint8_t *stage, int col, int H) {
  if constexpr (P == 0) {
    return __bfloat162float(reinterpret_cast<const bf16 *>(stage)[col]);
  } else {
    const float *pl = reinterpret_cast<const float *>(stage) + col;
    auto r = [&](int p) { return pl[p * H]; };
    float root;
    if constexpr (P == 1) {
      root = r(0);
    } else if constexpr (P == 2) {
      root = add_rn(r(0), r(1));
    } else if constexpr (P == 4) {
      root = add_rn(add_rn(r(0), r(1)), add_rn(r(2), r(3)));
    } else {
      static_assert(P == 8, "rank root count must be 1, 2, 4 or 8");
      root = add_rn(add_rn(add_rn(r(0), r(1)), add_rn(r(2), r(3))),
                    add_rn(add_rn(r(4), r(5)), add_rn(r(6), r(7))));
    }
    return narrow_bf16(root);
  }
}

template <int P, typename WeightT>
__global__ void __launch_bounds__(kThreads, P == 0 ? 2 : 1)
    seg8_res_f1_persist_kernel(const __grid_constant__ Planes src, const bf16 *__restrict__ residual,
                               const WeightT *__restrict__ post_w,
                               const WeightT *__restrict__ pre_w, bf16 *__restrict__ res_out,
                               bf16 *__restrict__ pre_out, int M, int H, int stages,
                               float post_eps, float pre_eps) {
  constexpr int kPlanes = P == 0 ? 1 : P;
  constexpr int kSrcElem = P == 0 ? 2 : 4;
  const uint32_t plane_bytes = static_cast<uint32_t>(H) * kSrcElem;
  const uint32_t res_bytes = static_cast<uint32_t>(H) * 2;
  const uint32_t stage_bytes = kPlanes * plane_bytes + res_bytes;

  extern __shared__ __align__(128) uint8_t smem[];
  float *red1 = reinterpret_cast<float *>(smem + stages * stage_bytes);
  float *red2 = red1 + kThreads;
  const uint32_t smem_base = seg8::smem_u32(smem);
  const uint32_t bar_base = seg8::smem_u32(red2 + kThreads);

  const int t = threadIdx.x;
  const int lane = t % 32;
  const int b = blockIdx.x;
  const int G = gridDim.x;
  const int n_rows = (M - 1 - b) / G + 1;  // the host launches at most M CTAs
  const float hf = static_cast<float>(H);

  // Row i of this CTA -> stage s = i % stages (thread 0 only).
  auto issue = [&](int i, int s) {
    const int64_t row = static_cast<int64_t>(M) - 1 - b - static_cast<int64_t>(i) * G;
    const uint32_t dst = smem_base + s * stage_bytes;
    const uint32_t bar = bar_base + 8u * s;
    seg8::mbar_arrive_expect_tx(bar, stage_bytes);
#pragma unroll
    for (int p = 0; p < kPlanes; ++p)
      bulk_g2s(dst + p * plane_bytes,
               static_cast<const uint8_t *>(src.p[p]) + row * plane_bytes, plane_bytes, bar);
    bulk_g2s(dst + kPlanes * plane_bytes, residual + row * H, res_bytes, bar);
  };

#if defined(RL_KERNEL_ENABLE_SM100)
  rlk_sm100::launch_dependents();
  rlk_sm100::wait_previous();
#endif
  if (t == 0) {
    for (int s = 0; s < stages; ++s) seg8::mbar_init(bar_base + 8u * s, 1);
    seg8::fence_barrier_init();
    const int first = min(stages, n_rows);
    for (int i = 0; i < first; ++i) issue(i, i);
  }

  // Gains, once per CTA (bit-identical to the per-row (1 + w) of the F1 kernel).
  float gpost[kCols], gpre[kCols];
#pragma unroll
  for (int j = 0; j < kCols; ++j) {
    const int col = t + kThreads * j;
    const bool ok = j < kCols - 1 || col < H;
    gpost[j] = ok ? add_rn(1.0f, to_f32<WeightT>(post_w[col])) : 0.0f;
    gpre[j] = ok ? add_rn(1.0f, to_f32<WeightT>(pre_w[col])) : 0.0f;
  }
  __syncthreads();  // barrier init visible before any wait

  int s = 0;              // stage of row i = i % stages
  uint32_t parity = 0u;   // phase parity of that stage's barrier = (i / stages) & 1
  for (int i = 0; i < n_rows; ++i) {
    const int64_t row = static_cast<int64_t>(M) - 1 - b - static_cast<int64_t>(i) * G;
    const uint8_t *stage = smem + s * stage_bytes;
    const bf16 *sres = reinterpret_cast<const bf16 *>(stage + kPlanes * plane_bytes);
    seg8::mbar_wait(bar_base + 8u * s, parity);

    // Post-norm statistic over hidden.
    float v[kCols];
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      const int col = t + kThreads * j;
      if (j < kCols - 1 || col < H) {
        v[j] = stage_hidden<P>(stage, col, H);
        acc = add_rn(acc, mul_rn(v[j], v[j]));
      } else {
        v[j] = 0.0f;
      }
    }
    red1[t] = acc;
    __syncthreads();
    const float rp = rsqrt_approx_ftz(div_rn(row_tree_total(red1, lane), hf) + post_eps);

    // res = narrow(residual + narrow(hidden * rp * (1 + post_w))); kept in v[] for the pre-norm.
    bf16 *ro = res_out + row * H;
    acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      const int col = t + kThreads * j;
      if (j < kCols - 1 || col < H) {
        const float post = narrow_bf16(mul_rn(mul_rn(v[j], rp), gpost[j]));
        const bf16 r = __float2bfloat16(add_rn(__bfloat162float(sres[col]), post));
        ro[col] = r;
        v[j] = __bfloat162float(r);
        acc = add_rn(acc, mul_rn(v[j], v[j]));
      }
    }
    red2[t] = acc;
    __syncthreads();  // every read of this stage is done: refill it with row i + stages
    if (t == 0 && i + stages < n_rows) {
      fence_proxy_async_smem();
      issue(i + stages, s);
    }
    const float rq = rsqrt_approx_ftz(div_rn(row_tree_total(red2, lane), hf) + pre_eps);

    bf16 *po = pre_out + row * H;
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      const int col = t + kThreads * j;
      if (j < kCols - 1 || col < H) po[col] = __float2bfloat16(mul_rn(mul_rn(v[j], rq), gpre[j]));
    }
    if (++s == stages) {
      s = 0;
      parity ^= 1u;
    }
  }
}

struct LaunchCache {
  int smem = -1;
  int per_sm = 0;
  int sms = 0;
};

template <int P, typename WeightT>
void launch_persist(const Planes &src, const torch::Tensor &residual, const torch::Tensor &post_w,
                    const torch::Tensor &pre_w, torch::Tensor &res_out, torch::Tensor &pre_out,
                    int M, int H, float post_eps, float pre_eps, cudaStream_t stream) {
  constexpr int kPlanes = P == 0 ? 1 : P;
  const int stage_bytes = kPlanes * H * (P == 0 ? 2 : 4) + 2 * H;
  auto kernel = seg8_res_f1_persist_kernel<P, WeightT>;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int optin = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  // Ring depth: 3 stages for the BF16 y row (2 CTAs / SM), 2 for FP32 root planes (1 CTA / SM);
  // fewer only when the planes do not fit (TP4 / TP8 roots).
  const int want = P == 0 ? 3 : 2;
  const int stages = std::min(want, (optin - kFixedSmem) / stage_bytes);
  TORCH_CHECK(stages >= 1, "seg8_res_f1: a row of ", kPlanes, " planes (", stage_bytes,
              " B) does not fit in shared memory");
  const int smem = stages * stage_bytes + kFixedSmem;
  static LaunchCache cache[64];  // per template instance and device (schedule only)
  LaunchCache local;
  LaunchCache &c = dev < 64 ? cache[dev] : local;
  if (c.smem != smem) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int per_sm = 0, sms = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, smem));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    TORCH_CHECK(per_sm >= 1 && sms >= 1, "seg8_res_f1: kernel does not fit on the device");
    c.per_sm = per_sm;
    c.sms = sms;
    c.smem = smem;
  }
  const int grid = static_cast<int>(std::min<int64_t>(M, static_cast<int64_t>(c.per_sm) * c.sms));
#if defined(RL_KERNEL_ENABLE_SM100)
  // Few rows (decode): no more stages than rows of a CTA, so that the next GEMM fits next to it.
  const int used = std::min(stages, (M + grid - 1) / grid);
  rlk_sm100::stream_launch(
      kernel, dim3(grid), kThreads, used * stage_bytes + kFixedSmem, src,
      reinterpret_cast<const bf16 *>(residual.data_ptr()),
      reinterpret_cast<const WeightT *>(post_w.data_ptr()),
      reinterpret_cast<const WeightT *>(pre_w.data_ptr()),
      reinterpret_cast<bf16 *>(res_out.data_ptr()), reinterpret_cast<bf16 *>(pre_out.data_ptr()),
      M, H, used, post_eps, pre_eps);
  return;
#endif
  kernel<<<grid, kThreads, smem, stream>>>(
      src, reinterpret_cast<const bf16 *>(residual.data_ptr()),
      reinterpret_cast<const WeightT *>(post_w.data_ptr()),
      reinterpret_cast<const WeightT *>(pre_w.data_ptr()),
      reinterpret_cast<bf16 *>(res_out.data_ptr()), reinterpret_cast<bf16 *>(pre_out.data_ptr()),
      M, H, stages, post_eps, pre_eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename WeightT>
void launch_planes(int planes, const Planes &src, const torch::Tensor &residual,
                   const torch::Tensor &post_w, const torch::Tensor &pre_w,
                   torch::Tensor &res_out, torch::Tensor &pre_out, int M, int H, float post_eps,
                   float pre_eps, cudaStream_t stream) {
#define RES_F1_LAUNCH(PL)                                                                       \
  launch_persist<PL, WeightT>(src, residual, post_w, pre_w, res_out, pre_out, M, H, post_eps,   \
                              pre_eps, stream)
  switch (planes) {
    case 0: RES_F1_LAUNCH(0); break;
    case 1: RES_F1_LAUNCH(1); break;
    case 2: RES_F1_LAUNCH(2); break;
    case 4: RES_F1_LAUNCH(4); break;
    case 8: RES_F1_LAUNCH(8); break;
    default: TORCH_CHECK(false, "seg8_res_f1: rank root count must be 1, 2, 4 or 8");
  }
#undef RES_F1_LAUNCH
}

bool aligned16(const torch::Tensor &t) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0;
}

}  // namespace
#endif  // SEG8_RES_F1_KERNEL

bool seg8_res_f1_sm90_compiled() {
#if defined(RL_KERNEL_ENABLE_SM90)
  return true;
#else
  return false;
#endif
}

// F1 consumer of seg8: `src` is either [hidden] (BF16 [M, H], TP1 GEMM output) or the FP32 rank
// roots [M, H] in rank order (1, 2, 4 or 8 of them; folded with the canonical tree, BF16 once).
// Returns {residual_out, pre_normed} (BF16 [M, H]).
std::vector<torch::Tensor> seg8_res_f1_persist_sm90(std::vector<torch::Tensor> src,
                                                    torch::Tensor residual, torch::Tensor post_w,
                                                    torch::Tensor pre_w, double post_eps,
                                                    double pre_eps) {
#if defined(SEG8_RES_F1_KERNEL)
  TORCH_CHECK(!src.empty() && src.size() <= kMaxPlanes, "seg8_res_f1: 1 to 8 source tensors");
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 &&
                  residual.dim() == 2 && residual.is_contiguous(),
              "seg8_res_f1: residual must be a contiguous BF16 CUDA tensor [M, H]");
  const int64_t M64 = residual.size(0), H64 = residual.size(1);
  TORCH_CHECK(M64 < (int64_t(1) << 31), "seg8_res_f1: too many rows");
  // 512 lanes x 13 columns (the F1 lane map for Muse's hidden 6656); rows of whole 16-B chunks.
  TORCH_CHECK(H64 > (kCols - 1) * kThreads && H64 <= kCols * kThreads && H64 % 8 == 0,
              "seg8_res_f1: hidden width must be a multiple of 8 in (", (kCols - 1) * kThreads,
              ", ", kCols * kThreads, "], got ", H64);
  const bool hidden_in = src.size() == 1 && src[0].scalar_type() == at::kBFloat16;
  const int planes = hidden_in ? 0 : static_cast<int>(src.size());
  TORCH_CHECK(hidden_in || planes == 1 || planes == 2 || planes == 4 || planes == 8,
              "seg8_res_f1: rank root count must be 1, 2, 4 or 8, got ", planes);
  for (const auto &t : src) {
    TORCH_CHECK(t.is_cuda() && t.device() == residual.device(),
                "seg8_res_f1: sources must be CUDA tensors on the residual's device");
    TORCH_CHECK(t.scalar_type() == (hidden_in ? at::kBFloat16 : at::kFloat),
                "seg8_res_f1: sources must be one BF16 hidden or FP32 rank roots");
    TORCH_CHECK(t.dim() == 2 && t.size(0) == M64 && t.size(1) == H64 && t.is_contiguous(),
                "seg8_res_f1: sources must be contiguous [M, H] like the residual");
    TORCH_CHECK(aligned16(t), "seg8_res_f1: source base address must be 16-byte aligned");
  }
  TORCH_CHECK(aligned16(residual), "seg8_res_f1: residual base address must be 16-byte aligned");
  for (const auto *w : {&post_w, &pre_w}) {
    TORCH_CHECK(w->is_cuda() && w->device() == residual.device() && w->dim() == 1 &&
                    w->size(0) == H64 && w->is_contiguous(),
                "seg8_res_f1: norm weights must be contiguous [H] on the residual's device");
  }
  TORCH_CHECK(post_w.scalar_type() == pre_w.scalar_type(),
              "seg8_res_f1: post and pre weights must share a dtype");
  const c10::cuda::CUDAGuard guard(residual.device());
  int major = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, residual.get_device()));
#if defined(RL_KERNEL_ENABLE_SM100)
  TORCH_CHECK(major == 10, "seg8_res_f1 of this build is scoped to SM100; device is sm_", major, "x");
#else
  TORCH_CHECK(major == 9, "seg8_res_f1 is scoped to SM90 (H100); device is sm_", major, "x");
#endif

  auto res_out = torch::empty({M64, H64}, residual.options());
  auto pre_out = torch::empty({M64, H64}, residual.options());
  if (M64 == 0) return {res_out, pre_out};
  Planes p{};
  for (size_t i = 0; i < src.size(); ++i) p.p[i] = src[i].data_ptr();
  const int M = static_cast<int>(M64), H = static_cast<int>(H64);
  const float pe = static_cast<float>(post_eps), qe = static_cast<float>(pre_eps);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (post_w.scalar_type()) {
    case at::kBFloat16:
      launch_planes<bf16>(planes, p, residual, post_w, pre_w, res_out, pre_out, M, H, pe, qe, stream);
      break;
    case at::kHalf:
      launch_planes<__half>(planes, p, residual, post_w, pre_w, res_out, pre_out, M, H, pe, qe,
                            stream);
      break;
    case at::kFloat:
      launch_planes<float>(planes, p, residual, post_w, pre_w, res_out, pre_out, M, H, pe, qe,
                           stream);
      break;
    default: TORCH_CHECK(false, "seg8_res_f1: norm weights must be bf16, fp16 or fp32");
  }
  return {res_out, pre_out};
#else
  TORCH_CHECK(false, "seg8_res_f1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
