// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MiniMax-H3 parallel projections (RFC #420): the FP32 elementwise passes around the GEMMs, each
// as one kernel with the roundings of the eager expression it replaces.
//
//   h3_fp32_unit_sum(parts, groups):
//     out = tree over the groups j of (((p[j][0] + p[j][1]) + ...) + p[j][W - 1])
//     the canonical-unit sum of h3-parallel-v2: within a unit the pieces are added in order,
//     the units by the balanced tree ((u0 + u1) + (u2 + u3)) + ...  (`tree_add`).
//
//   h3_fp32_unit_sum_blocks(parts, groups, out, blocks, block_rows, first_row, stride_rows, rows):
//     the same sum for the rows of `blocks` row blocks, written one after the other into `out`:
//     block b holds rows stride_rows * b + first_row + [0, block_rows) of the sum, and a row at
//     or past `rows` is zero (the pad rows of a sequence-parallel reduce-scatter). It fills a
//     collective's staging payload with one chunk of every rank's share, so the sum is never
//     materialized whole.
//
//   h3_fp32_scaled_add_cast(base, low, scale, dtype):
//     out = cast(base + scale * low)
//     the LoRA epilogue `(base + scale * low).to(dtype)`.
//
// Every addition and the product are single FP32 operations rounded to nearest (__fadd_rn /
// __fmul_rn are never contracted into an FMA), in the order of the eager code, and the cast is
// the one of `Tensor.to`, so the results are bitwise the eager ones. Elementwise: an output
// depends only on its own inputs.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxGroups = 8;
constexpr int kMaxWidth = 4;
constexpr int kThreads = 256;
constexpr int64_t kPerThread = 4;  // elements per thread, one 16-byte load per input

struct Parts {
  const float* p[kMaxGroups * kMaxWidth];
};

// Where output element e reads its inputs: e itself (the plain sum), or, for the blocks of
// h3_fp32_unit_sum_blocks, element `(b * stride + first) + within` with b = e / block and
// within = e % block, all in elements; `limit`: the inputs' element count (zero past it).
struct RowBlocks {
  int64_t block;
  int64_t stride;
  int64_t first;
  int64_t limit;
};

template <bool Blocks>
__device__ __forceinline__ int64_t source_of(int64_t e, const RowBlocks& map) {
  if constexpr (!Blocks) {
    return e;
  } else {
    const int64_t b = e / map.block;
    return b * map.stride + map.first + (e - b * map.block);
  }
}

// G groups of W pieces each; `vec`: every pointer is 16-byte aligned (and, with Blocks, the row
// length a multiple of 4, so the 4 elements of a load share one row and one source).
template <int G, int W, bool Blocks>
__global__ void unit_sum_kernel(Parts parts, float* out, int64_t n, bool vec, RowBlocks map) {
  const int64_t first =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * kPerThread;
  if (first >= n) return;
  if (vec && first + kPerThread <= n) {
    const int64_t src = source_of<Blocks>(first, map);
    if (Blocks && src >= map.limit) {
      *reinterpret_cast<float4*>(out + first) = make_float4(0.f, 0.f, 0.f, 0.f);
      return;
    }
    float4 acc[G];
    for (int j = 0; j < G; ++j) {
      float4 s = *reinterpret_cast<const float4*>(parts.p[j * W] + src);
      for (int k = 1; k < W; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(parts.p[j * W + k] + src);
        s.x = __fadd_rn(s.x, v.x);
        s.y = __fadd_rn(s.y, v.y);
        s.z = __fadd_rn(s.z, v.z);
        s.w = __fadd_rn(s.w, v.w);
      }
      acc[j] = s;
    }
    for (int m = G; m > 1; m >>= 1) {
      for (int i = 0; i < m / 2; ++i) {
        acc[i].x = __fadd_rn(acc[2 * i].x, acc[2 * i + 1].x);
        acc[i].y = __fadd_rn(acc[2 * i].y, acc[2 * i + 1].y);
        acc[i].z = __fadd_rn(acc[2 * i].z, acc[2 * i + 1].z);
        acc[i].w = __fadd_rn(acc[2 * i].w, acc[2 * i + 1].w);
      }
    }
    *reinterpret_cast<float4*>(out + first) = acc[0];
    return;
  }
  const int64_t last = first + kPerThread < n ? first + kPerThread : n;
  for (int64_t e = first; e < last; ++e) {
    const int64_t src = source_of<Blocks>(e, map);
    if (Blocks && src >= map.limit) {
      out[e] = 0.f;
      continue;
    }
    float acc[G];
    for (int j = 0; j < G; ++j) {
      float s = parts.p[j * W][src];
      for (int k = 1; k < W; ++k) s = __fadd_rn(s, parts.p[j * W + k][src]);
      acc[j] = s;
    }
    for (int m = G; m > 1; m >>= 1) {
      for (int i = 0; i < m / 2; ++i) acc[i] = __fadd_rn(acc[2 * i], acc[2 * i + 1]);
    }
    out[e] = acc[0];
  }
}

// `Tensor.to`'s casts from FP32 on CUDA: c10::BFloat16 and c10::Half construct with these.
template <typename T>
__device__ __forceinline__ T cast_from_f32(float v);
template <>
__device__ __forceinline__ float cast_from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half cast_from_f32<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 cast_from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <typename T>
__global__ void scaled_add_cast_kernel(const float* base, const float* low, T* out, int64_t n,
                                       float scale, bool vec) {
  const int64_t first =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * kPerThread;
  if (first >= n) return;
  float b[kPerThread];
  float l[kPerThread];
  int count = static_cast<int>(first + kPerThread <= n ? kPerThread : n - first);
  if (vec && count == kPerThread) {
    const float4 bv = *reinterpret_cast<const float4*>(base + first);
    const float4 lv = *reinterpret_cast<const float4*>(low + first);
    b[0] = bv.x; b[1] = bv.y; b[2] = bv.z; b[3] = bv.w;
    l[0] = lv.x; l[1] = lv.y; l[2] = lv.z; l[3] = lv.w;
  } else {
    for (int i = 0; i < count; ++i) {
      b[i] = base[first + i];
      l[i] = low[first + i];
    }
  }
  for (int i = 0; i < count; ++i) {
    out[first + i] = cast_from_f32<T>(__fadd_rn(b[i], __fmul_rn(scale, l[i])));
  }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

unsigned blocks_for(int64_t n) {
  const int64_t threads = (n + kPerThread - 1) / kPerThread;
  return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
}

template <int G, int W>
void launch_unit_sum(const Parts& parts, float* out, int64_t n, bool vec, const RowBlocks* map) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (map == nullptr) {
    unit_sum_kernel<G, W, false><<<blocks_for(n), kThreads, 0, stream>>>(
        parts, out, n, vec, RowBlocks{});
  } else {
    unit_sum_kernel<G, W, true><<<blocks_for(n), kThreads, 0, stream>>>(
        parts, out, n, vec, *map);
  }
}

template <int G>
void launch_unit_sum_width(int width, const Parts& parts, float* out, int64_t n, bool vec,
                           const RowBlocks* map) {
  switch (width) {
    case 1: launch_unit_sum<G, 1>(parts, out, n, vec, map); break;
    case 2: launch_unit_sum<G, 2>(parts, out, n, vec, map); break;
    case 3: launch_unit_sum<G, 3>(parts, out, n, vec, map); break;
    case 4: launch_unit_sum<G, 4>(parts, out, n, vec, map); break;
    default: TORCH_CHECK(false, "h3_fp32_unit_sum: unsupported unit width ", width);
  }
}

// The checked part pointers of h3_fp32_unit_sum(_blocks); `vec`: all 16-byte aligned.
Parts unit_pointers(const std::vector<torch::Tensor>& parts, int64_t groups, bool* vec) {
  TORCH_CHECK(groups == 1 || groups == 2 || groups == 4 || groups == 8,
              "h3_fp32_unit_sum: groups must be 1, 2, 4 or 8, got ", groups);
  const int64_t count = static_cast<int64_t>(parts.size());
  TORCH_CHECK(count > 0 && count % groups == 0 && count / groups <= kMaxWidth,
              "h3_fp32_unit_sum: ", count, " parts do not make ", groups, " units of 1..",
              kMaxWidth, " pieces");
  const torch::Tensor& first = parts[0];
  TORCH_CHECK(first.is_cuda(), "h3_fp32_unit_sum: parts must be CUDA tensors");
  Parts pointers{};
  *vec = true;
  for (int64_t i = 0; i < count; ++i) {
    const torch::Tensor& t = parts[i];
    TORCH_CHECK(t.is_cuda() && t.device() == first.device() && t.scalar_type() == at::kFloat &&
                    t.is_contiguous() && t.sizes() == first.sizes(),
                "h3_fp32_unit_sum: part ", i,
                " must be a contiguous FP32 tensor of the first part's shape and device");
    pointers.p[i] = t.data_ptr<float>();
    *vec = *vec && aligned16(pointers.p[i]);
  }
  return pointers;
}

void launch_groups(int64_t groups, int width, const Parts& parts, float* out, int64_t n,
                   bool vec, const RowBlocks* map) {
  switch (groups) {
    case 1: launch_unit_sum_width<1>(width, parts, out, n, vec, map); break;
    case 2: launch_unit_sum_width<2>(width, parts, out, n, vec, map); break;
    case 4: launch_unit_sum_width<4>(width, parts, out, n, vec, map); break;
    default: launch_unit_sum_width<8>(width, parts, out, n, vec, map); break;
  }
}

}  // namespace

// parts: groups * W contiguous FP32 CUDA tensors of one shape, group-major (unit 0's pieces
// first). groups in {1, 2, 4, 8}, W in 1..4.
torch::Tensor h3_fp32_unit_sum(std::vector<torch::Tensor> parts, int64_t groups) {
  bool vec = true;
  const Parts pointers = unit_pointers(parts, groups, &vec);
  const torch::Tensor& first = parts[0];
  const c10::cuda::CUDAGuard guard(first.device());
  auto out = torch::empty_like(first);
  const int64_t n = first.numel();
  if (n == 0) return out;
  vec = vec && aligned16(out.data_ptr<float>());
  const int width = static_cast<int>(static_cast<int64_t>(parts.size()) / groups);
  launch_groups(groups, width, pointers, out.data_ptr<float>(), n, vec, nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// parts: as h3_fp32_unit_sum, 2-D (rows, columns); out: a contiguous FP32 tensor of
// blocks * block_rows * columns elements on their device. Block b of out is rows
// stride_rows * b + first_row + [0, block_rows) of the sum, zero from row `rows` on.
void h3_fp32_unit_sum_blocks(std::vector<torch::Tensor> parts, int64_t groups,
                             torch::Tensor out, int64_t blocks, int64_t block_rows,
                             int64_t first_row, int64_t stride_rows, int64_t rows) {
  bool vec = true;
  const Parts pointers = unit_pointers(parts, groups, &vec);
  const torch::Tensor& first = parts[0];
  TORCH_CHECK(first.dim() == 2 && first.size(0) == rows,
              "h3_fp32_unit_sum_blocks: parts must be 2-D with `rows` rows");
  TORCH_CHECK(out.is_cuda() && out.device() == first.device() && out.scalar_type() == at::kFloat &&
                  out.is_contiguous(),
              "h3_fp32_unit_sum_blocks: out must be a contiguous FP32 tensor on the parts' device");
  TORCH_CHECK(blocks >= 1 && block_rows >= 0 && first_row >= 0 && stride_rows >= 0,
              "h3_fp32_unit_sum_blocks: negative block geometry");
  const int64_t columns = first.size(1);
  const int64_t n = blocks * block_rows * columns;
  TORCH_CHECK(out.numel() == n, "h3_fp32_unit_sum_blocks: out holds ", out.numel(),
              " elements, the blocks ", n);
  if (n == 0) return;
  const c10::cuda::CUDAGuard guard(first.device());
  vec = vec && aligned16(out.data_ptr<float>()) && columns % kPerThread == 0;
  const RowBlocks map{block_rows * columns, stride_rows * columns, first_row * columns,
                      rows * columns};
  const int width = static_cast<int>(static_cast<int64_t>(parts.size()) / groups);
  launch_groups(groups, width, pointers, out.data_ptr<float>(), n, vec, &map);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// base, low: contiguous FP32 CUDA tensors of one shape; out = cast(base + scale * low).
torch::Tensor h3_fp32_scaled_add_cast(torch::Tensor base, torch::Tensor low, double scale,
                                      c10::ScalarType dtype) {
  TORCH_CHECK(base.is_cuda() && low.is_cuda() && base.device() == low.device(),
              "h3_fp32_scaled_add_cast: base and low must be on one CUDA device");
  TORCH_CHECK(base.scalar_type() == at::kFloat && low.scalar_type() == at::kFloat &&
                  base.is_contiguous() && low.is_contiguous() && base.sizes() == low.sizes(),
              "h3_fp32_scaled_add_cast: base and low must be contiguous FP32 tensors of one shape");
  const c10::cuda::CUDAGuard guard(base.device());
  auto out = torch::empty(base.sizes(), base.options().dtype(dtype));
  const int64_t n = base.numel();
  if (n == 0) return out;
  const bool vec = aligned16(base.data_ptr<float>()) && aligned16(low.data_ptr<float>());
  const float s = static_cast<float>(scale);
  const auto stream = at::cuda::getCurrentCUDAStream();
  switch (dtype) {
    case at::kFloat:
      scaled_add_cast_kernel<float><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(), out.data_ptr<float>(), n, s, vec);
      break;
    case at::kHalf:
      scaled_add_cast_kernel<__half><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(),
          reinterpret_cast<__half*>(out.data_ptr()), n, s, vec);
      break;
    case at::kBFloat16:
      scaled_add_cast_kernel<__nv_bfloat16><<<blocks_for(n), kThreads, 0, stream>>>(
          base.data_ptr<float>(), low.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n, s, vec);
      break;
    default:
      TORCH_CHECK(false, "h3_fp32_scaled_add_cast: unsupported dtype ", dtype);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
