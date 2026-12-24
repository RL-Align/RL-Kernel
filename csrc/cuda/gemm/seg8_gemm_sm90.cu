// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Contract seg8_fp32_sm90.v1 (docs/contracts/seg8-fp32-sm90.md): C = A @ W^T for A [M, K] and
// W [N, K] (BF16, K-major). K splits into `segments` equal segments aligned to the canonical
// TP8 shards (TP1: 8; a TP-r rank: 8 / r). Each segment is one FP32 WGMMA k-loop
// (wgmma.m64n128k16, ascending k, the first k-step starts the accumulator with scale-d = 0);
// segment partials fold with the fixed FP32 canonical tree; the root rounds to BF16 once (or
// is returned in FP32 for the deterministic TP collective).
//
// One tile configuration for all M (128 x 128 x 64, two consumer warpgroups), no split-K
// beyond the fixed segments, no M-dependent algorithm. The schedule (how many segments one
// CTA folds before handing partials to the tree-combine kernel) changes only where FP32
// partials live, never the arithmetic: every schedule evaluates the same tree.
//
// SM90 only. Non-SM90 builds compile host stubs that fail closed.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_gemm_sm90.cuh"

namespace {

using seg8::bf16;

// ---------------------------------------------------------------------------------------------
// Epilogue hook. A consumer warpgroup hands its FP32 64 x 128 subtree root (64 registers per
// thread, wgmma D-fragment layout) to the epilogue. Register r of thread (warp w, lane l)
// holds row 16 w + l / 4 + 8 ((r / 2) % 2) and column 8 (r / 4) + 2 (l % 4) + (r % 2) of the
// sub-tile. Fused epilogues (activation, norm, RoPE) replace StoreEpilogue.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct StoreEpilogue {
  void *out;   // [Z, M, N] row-major; Z = subtree count of the launch
  int64_t z_stride;

  __device__ __forceinline__ void operator()(const float (&v)[64], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    const int r0 = row_base + lane / 4;
    const int c0 = col_base + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = c0 + 8 * j;
      if (col >= N) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + 8 * h;
        if (row >= M) continue;
        const int64_t off = static_cast<int64_t>(z) * z_stride + static_cast<int64_t>(row) * N + col;
        const float x = v[4 * j + 2 * h], y = v[4 * j + 2 * h + 1];
        if constexpr (OUT_F32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(out) + off) = make_float2(x, y);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<bf16 *>(out) + off) =
              __floats2bfloat162_rn(x, y);
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------------------------
// Production kernel: grid.x = output tiles (grouped rasterization), grid.y = subtrees of CNT
// segments. Warpgroup 0 issues TMA; warpgroups 1 and 2 run the WGMMA k-loop on rows [0, 64)
// and [64, 128) of the tile.
// ---------------------------------------------------------------------------------------------
template <int CNT, class Epi>
__global__ void __launch_bounds__(seg8::kThreads, 1)
    seg8_gemm_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                          const __grid_constant__ CUtensorMap tm_b, Epi epi, int M, int N,
                          int seg_len, int m_tiles, int n_tiles) {
  using namespace seg8;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sa0 = base;
  const uint32_t sb0 = base + kStages * kTileBytesA;
  float *spill = reinterpret_cast<float *>(smem + kStages * kStageBytes);
  const uint32_t bar0 = base + kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0);
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };

  // Grouped tile order (Triton style): kGroupM M-tiles share each N-tile sweep.
  const int tile = blockIdx.x;
  const int per_group = kGroupM * n_tiles;
  const int first_m = (tile / per_group) * kGroupM;
  const int group_m = min(m_tiles - first_m, kGroupM);
  const int tm = first_m + (tile % per_group) % group_m;
  const int tn = (tile % per_group) / group_m;
  const int m0 = tm * kBM, n0 = tn * kBN;
  const int z = blockIdx.y;
  const int seg0 = z * CNT;
  const int tiles_per_seg = seg_len / kBK;  // host checks seg_len % kBK == 0

  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 8);  // one arrive per consumer warp
    }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (threadIdx.x == 0) {
      prefetch_tmap(&tm_a);
      prefetch_tmap(&tm_b);
      const int total = CNT * tiles_per_seg;
      for (int it = 0; it < total; ++it) {
        const int s = it % kStages;
        const uint32_t ph = (it / kStages) & 1;
        mbar_wait(empty_bar(s), ph ^ 1);
        const int seg = seg0 + it / tiles_per_seg;
        const int k = seg * seg_len + (it % tiles_per_seg) * kBK;
        mbar_arrive_expect_tx(full_bar(s), kStageBytes);
        tma_load_2d(sa0 + s * kTileBytesA, &tm_a, k, m0, full_bar(s));
        tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, n0, full_bar(s));
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int ct = threadIdx.x - 128;    // consumer thread 0..255
  float acc[64], s0[64], s1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; s0[i] = 0.f; s1[i] = 0.f; }

  // One WGMMA group stays in flight: after committing k-tile t, wait until tile t - 1 has
  // retired and release its stage. Each segment drains completely before it is folded.
  int it = 0;
#pragma unroll
  for (int seg = 0; seg < CNT; ++seg) {
    int prev = -1;
    for (int t = 0; t < tiles_per_seg; ++t, ++it) {
      const int s = it % kStages;
      const uint32_t ph = (it / kStages) & 1;
      mbar_wait(full_bar(s), ph);
      const uint64_t da = desc_sw128(sa0 + s * kTileBytesA + cw * 64 * 128);
      const uint64_t db = desc_sw128(sb0 + s * kTileBytesB);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < kBK / kInstrK; ++kk) {
        wgmma_m64n128k16(acc, da + 2 * kk, db + 2 * kk, (t | kk) != 0);
      }
      wgmma_commit();
      wgmma_wait<1>();
      if (prev >= 0 && lane == 0) mbar_arrive(empty_bar(prev));
      prev = s;
    }
    wgmma_wait<0>();
    fence_regs(acc);
    if (lane == 0) mbar_arrive(empty_bar(prev));
    tree_fold<CNT>(seg, acc, s0, s1, spill + ct);
    fence_regs(acc);
  }

  epi(s0, z, m0 + cw * 64 + (warp % 4) * 16, n0, lane, M, N);
}

// ---------------------------------------------------------------------------------------------
// Tree combine of Z subtree roots (FP32 [Z, elems]) in the canonical order.
// ---------------------------------------------------------------------------------------------
template <int Z, bool OUT_F32>
__global__ void seg8_tree_combine_kernel(const float *__restrict__ part, void *__restrict__ out,
                                         int64_t elems) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= elems) return;
  float4 p[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) p[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + i);
  auto add4 = [](float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                       __fadd_rn(a.w, b.w));
  };
  float4 r;
  if constexpr (Z == 2) {
    r = add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    r = add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    r = add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
  if constexpr (OUT_F32) {
    *reinterpret_cast<float4 *>(static_cast<float *>(out) + i) = r;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(r.x, r.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(r.z, r.w);
    uint2 packed;
    packed.x = *reinterpret_cast<uint32_t *>(&lo);
    packed.y = *reinterpret_cast<uint32_t *>(&hi);
    *reinterpret_cast<uint2 *>(static_cast<bf16 *>(out) + i) = packed;
  }
}

// ---------------------------------------------------------------------------------------------
// Probe kernel (simulated reference): the same wgmma.m64n128k16 sequence per segment, one
// warpgroup per 64 x 128 tile, operands copied from global memory into an unswizzled
// core-matrix layout with ordinary stores (no TMA, no pipelining, one k-step at a time).
// Writes the FP32 segment partials [segments, M, N]; the tree is evaluated in PyTorch.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 1)
    seg8_probe_sm90_kernel(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                           float *__restrict__ out, int M, int N, int K, int seg_len) {
  using namespace seg8;
  __shared__ __align__(1024) uint16_t sA[64 * 16];
  __shared__ __align__(1024) uint16_t sB[128 * 16];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 64, seg = blockIdx.z;
  const uint16_t *a16 = reinterpret_cast<const uint16_t *>(A);
  const uint16_t *b16 = reinterpret_cast<const uint16_t *>(B);
  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;
  const int steps = seg_len / kInstrK;
  for (int step = 0; step < steps; ++step) {
    const int k0 = seg * seg_len + step * kInstrK;
    __syncthreads();
    // Core matrix (row group g, k half h) holds 8 rows x 8 k at ((g * 2 + h) * 64) elements.
    for (int i = tid; i < 64 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = m0 + r;
      sA[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < M ? a16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    for (int i = tid; i < 128 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = n0 + r;
      sB[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < N ? b16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint64_t da = desc_noswizzle(smem_u32(sA), 128, 256);
    const uint64_t db = desc_noswizzle(smem_u32(sB), 128, 256);
    fence_regs(d);
    wgmma_fence();
    wgmma_m64n128k16(d, da, db, step != 0);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(d);
  }
  const int w = tid / 32, l = tid % 32;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = m0 + 16 * w + l / 4 + 8 * h, col = n0 + 8 * j + 2 * (l % 4);
      if (row >= M || col >= N) continue;
      float *dst = out + (static_cast<int64_t>(seg) * M + row) * N + col;
      dst[0] = d[4 * j + 2 * h];
      dst[1] = d[4 * j + 2 * h + 1];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------------------------
CUtensorMap make_tmap_sw128(const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * sizeof(bf16)};
  cuuint32_t box[2] = {static_cast<cuuint32_t>(seg8::kBK), box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled failed (", int(r), ")");
  return m;
}

template <int CNT, bool OUT_F32>
void launch_main(const CUtensorMap &ta, const CUtensorMap &tb, void *out, int64_t z_stride,
                 int M, int N, int seg_len, int z_count, cudaStream_t stream) {
  using namespace seg8;
  const int m_tiles = (M + kBM - 1) / kBM, n_tiles = (N + kBN - 1) / kBN;
  const int smem = kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0) + 16 * kStages + 1024;
  auto kernel = seg8_gemm_sm90_kernel<CNT, StoreEpilogue<OUT_F32>>;
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  StoreEpilogue<OUT_F32> epi{out, z_stride};
  dim3 grid(m_tiles * n_tiles, z_count);
  kernel<<<grid, kThreads, smem, stream>>>(ta, tb, epi, M, N, seg_len, m_tiles, n_tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool OUT_F32>
void launch_main_cnt(int cnt, const CUtensorMap &ta, const CUtensorMap &tb, void *out,
                     int64_t z_stride, int M, int N, int seg_len, int z_count,
                     cudaStream_t stream) {
  switch (cnt) {
    case 1: launch_main<1, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, stream); break;
    case 2: launch_main<2, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, stream); break;
    case 4: launch_main<4, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, stream); break;
    case 8: launch_main<8, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, stream); break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
}

template <bool OUT_F32>
void launch_combine(int z, const float *part, void *out, int64_t elems, cudaStream_t stream) {
  const int threads = 256;
  const int64_t blocks = (elems / 4 + threads - 1) / threads;
  switch (z) {
    case 2:
      seg8_tree_combine_kernel<2, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 4:
      seg8_tree_combine_kernel<4, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 8:
      seg8_tree_combine_kernel<8, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: subtree count must be 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_operands(const torch::Tensor &a, const torch::Tensor &w, int64_t segments) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda(), "seg8_gemm_sm90: inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == w.device(), "seg8_gemm_sm90: inputs must share one device");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "seg8_gemm_sm90: BF16 inputs only");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2, "seg8_gemm_sm90: a [M, K] and w [N, K]");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous(), "seg8_gemm_sm90: contiguous inputs only");
  TORCH_CHECK(a.size(1) == w.size(1), "seg8_gemm_sm90: K mismatch");
  TORCH_CHECK(segments == 1 || segments == 2 || segments == 4 || segments == 8,
              "seg8_gemm_sm90: segments must be 1, 2, 4 or 8");
  const int64_t K = a.size(1), N = w.size(0);
  TORCH_CHECK(K > 0 && K % segments == 0 && (K / segments) % seg8::kBK == 0,
              "seg8_gemm_sm90: K = ", K, " must split into ", segments,
              " segments that are multiples of 64 (contract v1)");
  TORCH_CHECK(N > 0 && N % 8 == 0, "seg8_gemm_sm90: N must be a positive multiple of 8");
  TORCH_CHECK(a.size(0) < (int64_t(1) << 31) && N < (int64_t(1) << 31), "seg8_gemm_sm90: size");
  int dev = a.get_device();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  TORCH_CHECK(major == 9, "seg8_fp32_sm90.v1 is scoped to SM90 (H100); device is sm_", major, "x");
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

bool seg8_gemm_sm90_compiled() {
#if defined(RL_KERNEL_ENABLE_SM90)
  return true;
#else
  return false;
#endif
}

// out = tree(segment partials) of a @ w^T. `segments` = number of K segments this call holds
// (8 at TP1, 8 / tp on a TP rank); `per_cta` = segments folded inside one CTA (schedule only).
torch::Tensor seg8_gemm_sm90(torch::Tensor a, torch::Tensor w, int64_t segments, int64_t per_cta,
                             bool out_fp32) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90: per_cta must divide segments");
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  const int seg_len = K / static_cast<int>(segments);
  const int z = static_cast<int>(segments / per_cta);
  auto out = torch::empty({M, N}, a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (M == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const CUtensorMap ta = make_tmap_sw128(a.data_ptr(), M, K, seg8::kBM);
  const CUtensorMap tb = make_tmap_sw128(w.data_ptr(), N, K, seg8::kBN);
  const int64_t elems = static_cast<int64_t>(M) * N;
  if (z == 1) {
    if (out_fp32)
      launch_main_cnt<true>(per_cta, ta, tb, out.data_ptr(), 0, M, N, seg_len, 1, stream);
    else
      launch_main_cnt<false>(per_cta, ta, tb, out.data_ptr(), 0, M, N, seg_len, 1, stream);
    return out;
  }
  auto part = torch::empty({z, M, N}, a.options().dtype(at::kFloat));
  launch_main_cnt<true>(per_cta, ta, tb, part.data_ptr(), elems, M, N, seg_len, z, stream);
  if (out_fp32)
    launch_combine<true>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
  else
    launch_combine<false>(z, part.data_ptr<float>(), out.data_ptr(), elems, stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// FP32 segment partials [segments, M, N] from the probe kernel (simulated reference).
torch::Tensor seg8_gemm_probe_sm90(torch::Tensor a, torch::Tensor w, int64_t segments) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  const int seg_len = K / static_cast<int>(segments);
  auto out = torch::empty({segments, M, N}, a.options().dtype(at::kFloat));
  if (M == 0) return out;
  dim3 grid((N + 127) / 128, (M + 63) / 64, static_cast<unsigned>(segments));
  seg8_probe_sm90_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16 *>(a.data_ptr<at::BFloat16>()),
      reinterpret_cast<const bf16 *>(w.data_ptr<at::BFloat16>()), out.data_ptr<float>(), M, N, K,
      seg_len);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
