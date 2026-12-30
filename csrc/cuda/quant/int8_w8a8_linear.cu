// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Group-wise symmetric W8A8 linear of Vidu S3 (Mini backbones and refiners), RFC #1015 row 22.
//
// Contract (rl_engine/reference/vidu_s3/int8_linear.py is the PyTorch statement of it), with
// group g covering K columns [g*G, (g+1)*G), G = 64 or 128:
//
//   quantize   amax = max |x|                          NaN propagates
//              a_s  = max(amax, 1e-6f) * (1/127)f      one FP32 product, not a division by 127
//              q    = clamp(rint(x / a_s), -127, 127)  FP32 division, half to even, NaN -> -127
//   project    dot  = sum_{k in g} q[m,k] * w[n,k]     INT32, exact
//              acc  = fma(float(dot), a_s[m,g] * w_s[n,g], acc)      g ascending, acc = +0
//              y    = round(acc) to the output dtype   once
//
// Only the fold over g is inexact and its order is fixed, so the bytes of y[m,n] depend on row m
// and column n alone: not on the tile size, the row count, the row order or the padding.
//
// The projection walks K in 128-byte stages. TMA brings a (rows x 128) slab of q and of w to
// shared memory (128-byte swizzle, so a ldmatrix octet hits eight different banks) while the scales
// of the next eight groups wait in registers. Each warp owns a fixed (rows x 32) piece of the output
// tile and keeps it in FP32 registers. int -> float is done by seeding the INT32 accumulator with
// the bits of 1.5 * 2^23: |dot| <= 128 * 128 * 128 = 2^21, so reinterpreting the sum and
// subtracting 1.5 * 2^23 is exact and gives +0 for a zero dot.
//
// On B200 the FP32 fold (three instructions per output element and group) and the memory traffic
// share the time; legacy mma.sync runs below the tcgen05 rate there. Needs compute capability 9.0
// (TMA). No split-K, no atomics.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

constexpr int kStageBytes = 128;  // K bytes per pipeline stage: one G128 group or two G64 groups
constexpr int kWarps = 4;         // warps per block, side by side along the output columns
constexpr int kWarpN = 32;        // output columns per warp
constexpr int kTileN = kWarps * kWarpN;
constexpr int kThreads = kWarps * 32;
constexpr int kMagicBits = 0x4B400000;  // 1.5 * 2^23
constexpr float kMagic = 12582912.0f;

// Explicit conversions: PyTorch's extension flags disable the implicit ones.
__device__ __forceinline__ float widen(float v) { return v; }
__device__ __forceinline__ float widen(__half v) { return __half2float(v); }
__device__ __forceinline__ float widen(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T>
__device__ __forceinline__ T narrow_to(float v);
template <>
__device__ __forceinline__ float narrow_to<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __half narrow_to<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 narrow_to<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// ------------------------------------------------------------------------------- quantization

constexpr int kQuantThreads = 256;
constexpr int kQuantVec = 8;  // activations per thread

template <typename T, int G>
__global__ void __launch_bounds__(kQuantThreads)
    int8_quantize_kernel(const T* __restrict__ x, int8_t* __restrict__ q,
                         float* __restrict__ scales, int64_t total_groups) {
  constexpr int kLanes = G / kQuantVec;
  constexpr int kGroupsPerBlock = kQuantThreads / kLanes;
  const int64_t group =
      static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  // Whole lane sets leave together; the lanes of a live group always see each other.
  if (group >= total_groups) return;
  const int64_t offset = group * G + lane * kQuantVec;

  alignas(16) T in[kQuantVec];
  constexpr int kWords = sizeof(T) * kQuantVec / 16;
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
    reinterpret_cast<uint4*>(in)[i] = reinterpret_cast<const uint4*>(x + offset)[i];
  }
  float v[kQuantVec];
  // |x| as integers: ordered like the floats, and any NaN is above +inf, so it propagates.
  int amax = 0;
#pragma unroll
  for (int i = 0; i < kQuantVec; ++i) {
    v[i] = widen(in[i]);
    amax = max(amax, __float_as_int(v[i]) & 0x7fffffff);
  }
  // Only this group's lanes: the last warp may hold groups that have already left.
  const unsigned lanes = ((1u << kLanes) - 1u) << ((threadIdx.x & 31) & ~(kLanes - 1));
#pragma unroll
  for (int d = kLanes / 2; d > 0; d /= 2) {
    amax = max(amax, __shfl_xor_sync(lanes, amax, d, kLanes));
  }
  const float peak = amax > 0x7f800000 ? __int_as_float(0x7fffffff)
                                       : fmaxf(__int_as_float(amax), 1.0e-6f);
  const float scale = __fmul_rn(peak, static_cast<float>(1.0 / 127.0));

  alignas(8) int8_t out[kQuantVec];
#pragma unroll
  for (int i = 0; i < kQuantVec; ++i) {
    // fmaxf drops a NaN, so NaN (x or scale NaN, inf / inf) quantizes to -127.
    const float r = rintf(__fdiv_rn(v[i], scale));
    out[i] = static_cast<int8_t>(static_cast<int>(fminf(fmaxf(r, -127.0f), 127.0f)));
  }
  *reinterpret_cast<uint2*>(q + offset) = *reinterpret_cast<const uint2*>(out);
  if (lane == 0) scales[group] = scale;
}

// --------------------------------------------------------------------------------- projection

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900

__device__ __forceinline__ void barrier_init(uint32_t addr) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(addr));
}
__device__ __forceinline__ void barrier_expect(uint32_t addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(addr),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void barrier_wait(uint32_t addr, int parity) {
  asm volatile(
      "{\n"
      ".reg .pred P;\n"
      "INT8_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1, 10000000;\n"
      "@!P bra.uni INT8_WAIT;\n"
      "}" ::"r"(addr),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* map, int x, int y,
                                         uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(map), "r"(x), "r"(y), "r"(barrier)
      : "memory");
}
__device__ __forceinline__ void load_matrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                       uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Shared-memory address of 16-byte chunk `chunk` of row `row` under the 128-byte TMA swizzle.
__device__ __forceinline__ uint32_t swizzled(uint32_t base, int row, int chunk) {
  return base + row * kStageBytes + ((chunk ^ (row & 7)) << 4);
}

constexpr int kStages = 3;       // slabs in flight
constexpr int kScaleGroups = 8;  // groups of scales published at a time: 32 bytes per row or column

// TM output rows per block (a multiple of 16), kTileN output columns.
template <int TM>
constexpr int kStageSmem = (TM + kTileN) * kStageBytes;
template <int TM>
constexpr int kSmem = kStages * kStageSmem<TM> + (TM + kTileN) * kScaleGroups * 4 + kStages * 8;

template <typename TOut, int G, int TM>
__global__ void __launch_bounds__(kThreads, 2)
    int8_matmul_kernel(const __grid_constant__ CUtensorMap q_map,
                       const __grid_constant__ CUtensorMap w_map,
                       const float* __restrict__ act_scales,
                       const float* __restrict__ weight_scales, TOut* __restrict__ out, int64_t m,
                       int64_t n, int groups) {
  constexpr int kGroupsPerStage = kStageBytes / G;
  constexpr int kSteps = G / 32;  // mma k-steps per group
  constexpr int kTilesM = TM / 16;
  constexpr int kTilesN = kWarpN / 8;
  constexpr int kLines = TM + kTileN;  // rows, then columns

  // Shared memory: kStages slabs (q rows, then w rows), the published scales, the barriers.
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t slabs = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  float* row_scales = reinterpret_cast<float*>(smem + kStages * kStageSmem<TM>);
  float* col_scales = row_scales + TM * kScaleGroups;
  const uint32_t bars = slabs + kStages * kStageSmem<TM> + kLines * kScaleGroups * 4;

  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TM;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kTileN;
  const int lane = threadIdx.x & 31;
  const int warp_n = (threadIdx.x >> 5) * kWarpN;
  const int stages = (groups + kGroupsPerStage - 1) / kGroupsPerStage;
  // Then every quad of scales is 16-byte aligned; a view may start on any float.
  const bool whole_quads = groups % 4 == 0 && ((reinterpret_cast<uintptr_t>(act_scales) |
                                                reinterpret_cast<uintptr_t>(weight_scales)) &
                                               15) == 0;

  auto fetch = [&](int stage) {
    const int buf = stage % kStages;
    const uint32_t slab = slabs + buf * kStageSmem<TM>;
    barrier_expect(bars + buf * 8, kStageSmem<TM>);
    tma_load(slab, &q_map, stage * kStageBytes, static_cast<int>(row0), bars + buf * 8);
    tma_load(slab + TM * kStageBytes, &w_map, stage * kStageBytes, static_cast<int>(col0),
             bars + buf * 8);
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) barrier_init(bars + s * 8);
    // The TMA unit completes these barriers: make their state visible to it first.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int s = 0; s < min(kStages, stages); ++s) fetch(s);
  }

  // Scales move ahead of use: `ahead` holds this thread's share of the next kScaleGroups groups
  // (half a line per thread) until the groups before them are finished.
  constexpr int kShare = (2 * kLines + kThreads - 1) / kThreads;
  float4 ahead[kShare];
  auto read_scales = [&](int g0) {
#pragma unroll
    for (int i = 0; i < kShare; ++i) {
      const int half = threadIdx.x + i * kThreads;
      const int line = half >> 1;
      const int g = g0 + (half & 1) * 4;
      if (half >= 2 * kLines || g >= groups) continue;
      const bool is_row = line < TM;
      // Lines past the end repeat the last one; their results are never stored.
      const int64_t at = is_row ? min(row0 + line, m - 1) : min(col0 + line - TM, n - 1);
      const float* src = (is_row ? act_scales : weight_scales) + at * groups + g;
      if (whole_quads) {
        ahead[i] = *reinterpret_cast<const float4*>(src);
      } else {
        ahead[i].x = src[0];
        ahead[i].y = g + 1 < groups ? src[1] : 0.0f;
        ahead[i].z = g + 2 < groups ? src[2] : 0.0f;
        ahead[i].w = g + 3 < groups ? src[3] : 0.0f;
      }
    }
  };
  auto publish_scales = [&]() {
#pragma unroll
    for (int i = 0; i < kShare; ++i) {
      const int half = threadIdx.x + i * kThreads;
      if (half < 2 * kLines) reinterpret_cast<float4*>(row_scales)[half] = ahead[i];
    }
  };
  read_scales(0);

  // mma result registers of thread `lane`: rows (lane/4, lane/4 + 8), columns 2*(lane%4) + (0, 1).
  const int res_row = lane >> 2;
  const int res_col = (lane & 3) << 1;
  // ldmatrix rows: q octets go down 16 rows then across 16 bytes, w octets across then down.
  const int a_row = lane & 15;
  const int a_chunk = lane >> 4;
  const int b_row = (lane & 7) + ((lane >> 4) << 3);
  const int b_chunk = (lane >> 3) & 1;

  float acc[kTilesM][kTilesN][4];
#pragma unroll
  for (int i = 0; i < kTilesM; ++i)
#pragma unroll
    for (int j = 0; j < kTilesN; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

  for (int stage = 0; stage < stages; ++stage) {
    const int buf = stage % kStages;
    const uint32_t act = slabs + buf * kStageSmem<TM>;
    const uint32_t wgt = act + TM * kStageBytes;
    const int slot = (stage * kGroupsPerStage) % kScaleGroups;
    if (slot == 0) {
      publish_scales();
      __syncthreads();
      read_scales(stage * kGroupsPerStage + kScaleGroups);
    }
    // This stage's scales for the rows and columns of this thread's result registers.
    float as[kTilesM][2][kGroupsPerStage], ws[kTilesN][2][kGroupsPerStage];
    auto load_scales = [&](float(&to)[kGroupsPerStage], const float* line) {
      if constexpr (kGroupsPerStage == 2) {
        const float2 v = *reinterpret_cast<const float2*>(line + slot);
        to[0] = v.x;
        to[1] = v.y;
      } else {
        to[0] = line[slot];
      }
    };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
        load_scales(as[i][h], row_scales + (i * 16 + res_row + h * 8) * kScaleGroups);
#pragma unroll
      for (int j = 0; j < kTilesN; ++j)
        load_scales(ws[j][h], col_scales + (warp_n + j * 8 + res_col + h) * kScaleGroups);
    }

    barrier_wait(bars + buf * 8, (stage / kStages) & 1);
#pragma unroll
    for (int sub = 0; sub < kGroupsPerStage; ++sub) {
      if (stage * kGroupsPerStage + sub >= groups) break;
      const int chunk0 = sub * (G / 16);
      uint32_t b[kSteps][kTilesN / 2][4];
#pragma unroll
      for (int k = 0; k < kSteps; ++k)
#pragma unroll
        for (int j = 0; j < kTilesN / 2; ++j)
          load_matrix_x4(b[k][j],
                         swizzled(wgt, warp_n + j * 16 + b_row, chunk0 + 2 * k + b_chunk));
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
        // K steps outermost: the four column tiles hide each other's mma latency.
        int d[kTilesN][4];
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) d[j][r] = kMagicBits;
#pragma unroll
        for (int k = 0; k < kSteps; ++k) {
          uint32_t a[4];
          load_matrix_x4(a, swizzled(act, i * 16 + a_row, chunk0 + 2 * k + a_chunk));
#pragma unroll
          for (int j = 0; j < kTilesN; ++j)
            mma_s8(d[j], a, b[k][j / 2][2 * (j & 1)], b[k][j / 2][2 * (j & 1) + 1]);
        }
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float dot = __fadd_rn(__int_as_float(d[j][r]), -kMagic);
            const float scale = __fmul_rn(as[i][r >> 1][sub], ws[j][r & 1][sub]);
            acc[i][j][r] = __fmaf_rn(dot, scale, acc[i][j][r]);
          }
      }
    }
    // Every warp is done with this slab before thread 0 lets TMA overwrite it.
    __syncthreads();
    if (threadIdx.x == 0 && stage + kStages < stages) fetch(stage + kStages);
  }

#pragma unroll
  for (int i = 0; i < kTilesM; ++i)
#pragma unroll
    for (int j = 0; j < kTilesN; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int64_t row = row0 + i * 16 + res_row + (r >> 1) * 8;
        const int64_t col = col0 + warp_n + j * 8 + res_col + (r & 1);
        if (row < m && col < n) out[row * n + col] = narrow_to<TOut>(acc[i][j][r]);
      }
}

#else

template <int TM>
constexpr int kSmem = 0;
// Never launched: the host refuses devices below compute capability 9.0.
template <typename TOut, int G, int TM>
__global__ void int8_matmul_kernel(const __grid_constant__ CUtensorMap,
                                   const __grid_constant__ CUtensorMap, const float*, const float*,
                                   TOut*, int64_t, int64_t, int) {}

#endif

constexpr int kLargeTile = 64;
constexpr int kSmallTile = 32;
constexpr int64_t kSmallTileMaxRows = 384;  // measured on B200; above it both tiles are close

// ---------------------------------------------------------------------------------- host side

void check_cuda(const torch::Tensor& t, const char* name, c10::ScalarType dtype) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "int8_w8a8: ", name,
              " must be a contiguous CUDA tensor");
  TORCH_CHECK(t.scalar_type() == dtype, "int8_w8a8: ", name, " must be ", dtype, ", got ",
              t.scalar_type());
}

int64_t group_count(int64_t k, int64_t group_size) {
  TORCH_CHECK(group_size == 64 || group_size == 128,
              "int8_w8a8: group size must be 64 or 128, got ", group_size);
  TORCH_CHECK(k > 0 && k % group_size == 0, "int8_w8a8: width ", k,
              " is not a positive multiple of the group size ", group_size);
  return k / group_size;
}

CUtensorMap byte_rows_map(const torch::Tensor& t, int box_rows) {
  const auto ptr = reinterpret_cast<uintptr_t>(t.data_ptr());
  TORCH_CHECK(ptr % 16 == 0, "int8_w8a8: INT8 rows must start on a 16-byte boundary");
  CUtensorMap map{};
  const cuuint64_t size[2] = {static_cast<cuuint64_t>(t.size(1)),
                              static_cast<cuuint64_t>(t.size(0))};
  const cuuint64_t stride[1] = {static_cast<cuuint64_t>(t.size(1))};
  const cuuint32_t box[2] = {kStageBytes, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t element_stride[2] = {1, 1};
  const CUresult rc = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, t.data_ptr(), size, stride, box, element_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "int8_w8a8: cuTensorMapEncodeTiled failed (", rc, ")");
  return map;
}

template <typename TOut, int G, int TM>
void launch_matmul(const torch::Tensor& q, const torch::Tensor& scales, const torch::Tensor& weight,
                   const torch::Tensor& weight_scale, torch::Tensor& out) {
  auto* kernel = &int8_matmul_kernel<TOut, G, TM>;
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem<TM>));
  const int64_t m = q.size(0), n = weight.size(0);
  TORCH_CHECK((m + TM - 1) / TM <= 65535, "int8_w8a8: ", m, " rows need more than 65535 tiles of ",
              TM, " rows; project them in parts");
  const dim3 grid(static_cast<unsigned>((n + kTileN - 1) / kTileN),
                  static_cast<unsigned>((m + TM - 1) / TM));
  const CUtensorMap q_map = byte_rows_map(q, TM);
  const CUtensorMap w_map = byte_rows_map(weight, kTileN);
  kernel<<<grid, kThreads, kSmem<TM>, at::cuda::getCurrentCUDAStream()>>>(
      q_map, w_map, scales.data_ptr<float>(), weight_scale.data_ptr<float>(),
      reinterpret_cast<TOut*>(out.data_ptr()), m, n, static_cast<int>(scales.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename TOut, int G, typename... Args>
void pick_tile(int64_t rows, Args&&... args) {
  if (rows == kLargeTile) {
    launch_matmul<TOut, G, kLargeTile>(args...);
  } else {
    launch_matmul<TOut, G, kSmallTile>(args...);
  }
}

template <typename TOut, typename... Args>
void pick_group(int64_t group_size, int64_t rows, Args&&... args) {
  if (group_size == 64) {
    pick_tile<TOut, 64>(rows, args...);
  } else {
    pick_tile<TOut, 128>(rows, args...);
  }
}

template <typename T, int G>
void launch_quantize(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& scales) {
  const int64_t total = scales.numel();
  const int64_t per_block = kQuantThreads / (G / kQuantVec);
  int8_quantize_kernel<T, G>
      <<<static_cast<unsigned>((total + per_block - 1) / per_block), kQuantThreads, 0,
         at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const T*>(x.data_ptr()),
                                             q.data_ptr<int8_t>(), scales.data_ptr<float>(), total);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> int8_w8a8_quantize(torch::Tensor x, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
              "int8_w8a8: activations must be contiguous CUDA rows [M, K]");
  const int64_t groups = group_count(x.size(1), group_size);
  c10::cuda::CUDAGuard guard(x.device());
  if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 != 0) x = x.clone();
  auto q = torch::empty(x.sizes(), x.options().dtype(torch::kInt8));
  auto scales = torch::empty({x.size(0), groups}, x.options().dtype(torch::kFloat32));
  if (x.size(0) == 0) return {q, scales};
  auto run = [&](auto tag) {
    using T = decltype(tag);
    group_size == 64 ? launch_quantize<T, 64>(x, q, scales) : launch_quantize<T, 128>(x, q, scales);
  };
  switch (x.scalar_type()) {
    case torch::kBFloat16: run(__nv_bfloat16{}); break;
    case torch::kHalf: run(__half{}); break;
    case torch::kFloat32: run(float{}); break;
    default: TORCH_CHECK(false, "int8_w8a8: activations must be FP16, BF16 or FP32");
  }
  return {q, scales};
}

void int8_w8a8_matmul(torch::Tensor q, torch::Tensor scales, torch::Tensor weight,
                      torch::Tensor weight_scale, torch::Tensor out, int64_t tile_rows) {
  check_cuda(q, "activation rows", torch::kInt8);
  check_cuda(scales, "activation scales", torch::kFloat32);
  check_cuda(weight, "weight", torch::kInt8);
  check_cuda(weight_scale, "weight scales", torch::kFloat32);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "int8_w8a8: out must be contiguous CUDA");
  for (const auto* t : {&scales, &weight, &weight_scale, &out}) {
    TORCH_CHECK(t->device() == q.device(), "int8_w8a8: all tensors must share one device");
  }
  TORCH_CHECK(q.dim() == 2 && weight.dim() == 2 && scales.dim() == 2 && weight_scale.dim() == 2,
              "int8_w8a8: rows, weights and scales must be two-dimensional");
  const int64_t m = q.size(0), k = q.size(1), n = weight.size(0), groups = weight_scale.size(1);
  TORCH_CHECK(n > 0 && groups > 0 && k % groups == 0, "int8_w8a8: bad weight or scale shape");
  const int64_t group_size = k / groups;
  group_count(k, group_size);
  TORCH_CHECK(weight.size(1) == k && weight_scale.size(0) == n,
              "int8_w8a8: weight must be [N, K] and its scales [N, K / G]");
  TORCH_CHECK(scales.size(0) == m && scales.size(1) == groups,
              "int8_w8a8: activation scales must be [M, K / G]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == n,
              "int8_w8a8: out must be [M, N]");
  TORCH_CHECK(std::max(m, n) <= INT32_MAX - 256, "int8_w8a8: too many rows for TMA coordinates");
  TORCH_CHECK(tile_rows == 0 || tile_rows == kSmallTile || tile_rows == kLargeTile,
              "int8_w8a8: tile_rows must be 0 (automatic), 32 or 64");
  c10::cuda::CUDAGuard guard(q.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major >= 9, "int8_w8a8: needs compute capability 9.0 or later (TMA), got ",
              prop->major, ".", prop->minor);
  if (m == 0) return;
  if (tile_rows == 0) tile_rows = m <= kSmallTileMaxRows ? kSmallTile : kLargeTile;
  switch (out.scalar_type()) {
    case torch::kBFloat16:
      pick_group<__nv_bfloat16>(group_size, tile_rows, q, scales, weight, weight_scale, out);
      break;
    case torch::kHalf:
      pick_group<__half>(group_size, tile_rows, q, scales, weight, weight_scale, out);
      break;
    case torch::kFloat32:
      pick_group<float>(group_size, tile_rows, q, scales, weight, weight_scale, out);
      break;
    default: TORCH_CHECK(false, "int8_w8a8: out must be FP16, BF16 or FP32");
  }
}
