// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <math_constants.h>
#include <type_traits>

#include "qsa_indexer_score.cuh"

namespace {

struct SingleRequest {
  int blocks;
  __device__ int sequence(int) const { return 0; }
  __device__ int count(int) const { return blocks; }
  __device__ int64_t offset(int, int b) const { return int64_t(b) * 128; }
};

struct Packed {
  const int* query_cu;
  const int* key_cu;
  int nseq;

  __device__ int sequence(int row) const {
    int lo = 0, hi = nseq - 1;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (row < query_cu[mid + 1]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }
  __device__ int count(int s) const { return key_cu[s + 1] - key_cu[s]; }
  __device__ int64_t offset(int s, int b) const { return (int64_t(key_cu[s]) + b) * 128; }
};

struct Paged {
  const int* table;
  const int* counts;
  const int* seq;
  int64_t slots, page_size, page_stride, block_stride;

  __device__ int sequence(int row) const { return seq[row]; }
  __device__ int count(int s) const { return counts[s]; }
  __device__ int64_t offset(int s, int b) const {
    const int page = table[s * slots + b / page_size];
    return page * page_stride + (b % page_size) * block_stride;
  }
};

struct StridedPaged : Paged {
  int64_t elem_stride;
  bool negate;
};

// A view can start at an odd offset, and padding can change alignment from block to block.
template <typename T, typename Layout>
__device__ __forceinline__ float4 load_key(const T* keys, const Layout& layout,
                                           int seq, int b, int lane) {
  const T* ptr = keys + layout.offset(seq, b) + lane * 4;
  if (uintptr_t(ptr) % (4 * sizeof(T)) == 0) return qsa::load_four(ptr);
  return make_float4(qsa::decode(ptr[0]), qsa::decode(ptr[1]),
                     qsa::decode(ptr[2]), qsa::decode(ptr[3]));
}

template <typename T>
__device__ __forceinline__ float4 load_key(const T* keys, const StridedPaged& layout,
                                           int seq, int b, int lane) {
  const T* block = keys + layout.offset(seq, b);
  const int d = lane * 4;
  const int64_t stride = layout.elem_stride;
  const float4 v = make_float4(
      qsa::decode(block[d * stride]), qsa::decode(block[(d + 1) * stride]),
      qsa::decode(block[(d + 2) * stride]), qsa::decode(block[(d + 3) * stride]));
  return layout.negate ? make_float4(-v.x, -v.y, -v.z, -v.w) : v;
}

constexpr int kWarps = 4, kColumns = 16;

template <typename T, typename Layout>
__global__ void score_tiled(const T* q, const T* keys, Layout layout, const int* visible,
                            int64_t rows, int64_t width, float* logits) {
  __shared__ float4 tile[kColumns][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t first = (int64_t(blockIdx.z) * gridDim.y + blockIdx.y) * kWarps;
  if (first >= rows) return;
  const int row = first + warp;
  const int shared_seq = layout.sequence(first);
  const int seq = row < rows ? layout.sequence(row) : shared_seq;
  const int count = layout.count(shared_seq);
  float4 query[4];
  if (row < rows) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
      query[h] = qsa::load_four(q + (int64_t(row) * 4 + h) * 128 + lane * 4);
  }
  const int64_t base = int64_t(blockIdx.x) * kColumns;
  const int tile_width = min(int64_t(kColumns), width - base);
  for (int i = warp; i < kColumns && base + i < count; i += kWarps)
    tile[i][lane] = load_key(keys, layout, shared_seq, base + i, lane);
  __syncthreads();
  if (row < rows) {
    for (int i = 0; i < tile_width; ++i) {
      float s = -CUDART_INF_F;
      if (base + i < visible[row]) {
        // Request boundaries and interleaved paged rows may split a CTA.
        float4 key = seq == shared_seq ? tile[i][lane] :
            load_key(keys, layout, seq, base + i, lane);
        s = qsa::score(query, key);
      }
      if (lane == 0) logits[row * width + base + i] = s;
    }
  }
}

// Small decode batches need parallelism across blocks of keys.
template <typename T, typename Layout>
__global__ void score_decode(const T* q, const T* keys, Layout layout, const int* visible,
                             int64_t width, float* logits) {
  const int row = blockIdx.y, lane = threadIdx.x % 32;
  const int64_t b = int64_t(blockIdx.x) * kWarps + threadIdx.x / 32;
  if (b >= width) return;
  float s = -CUDART_INF_F;
  if (b < visible[row]) {
    float4 query[4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
      query[h] = qsa::load_four(q + (int64_t(row) * 4 + h) * 128 + lane * 4);
    float4 key = load_key(keys, layout, layout.sequence(row), b, lane);
    s = qsa::score(query, key);
  }
  if (lane == 0) logits[row * width + b] = s;
}

void prepare_operand(at::Tensor& t, const at::Tensor& q, at::ScalarType dtype) {
  TORCH_CHECK(t.device() == q.device() && t.scalar_type() == dtype,
              "QSA requires operands of the expected dtype on the same CUDA device");
  if (!t.is_neg() && t.is_contiguous()) return;
  if (t.is_neg() && dtype == at::kFloat8_e4m3fn) {
    // CUDA negation is unavailable for E4M3FN. Its high bit encodes the sign.
    t = t._neg_view().view(at::kByte).bitwise_xor(0x80).view(dtype);
  }
  // contiguous() can return the original lazy negative view.
  t = t.contiguous().resolve_neg();
}

template <typename Layout>
at::Tensor launch(at::Tensor q, at::Tensor k, Layout layout, at::Tensor vis, int64_t width) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128 &&
              (q.scalar_type() == at::kBFloat16 ||
              q.scalar_type() == at::kFloat8_e4m3fn), "invalid QSA query");
  prepare_operand(q, q, q.scalar_type());
  prepare_operand(vis, q, at::kInt);
  TORCH_CHECK(vis.dim() == 1 && vis.size(0) == q.size(0) && width >= 0, "invalid QSA output shape");
  const c10::cuda::CUDAGuard guard(q.device());
  auto out = at::empty({q.size(0), width}, q.options().dtype(at::kFloat));
  if (!out.numel()) return out;
  // Query heads use aligned vector loads.
  if (uintptr_t(q.data_ptr()) % (4 * q.element_size())) q = q.clone();
  auto stream = at::cuda::getCurrentCUDAStream();
  auto run = [&](auto* query) {
    using T = std::remove_pointer_t<decltype(query)>;
    auto* key = static_cast<T*>(k.data_ptr());
    if (q.size(0) <= kWarps) {
      dim3 grid((width + kWarps - 1) / kWarps, q.size(0));
      score_decode<<<grid, 32 * kWarps, 0, stream>>>(
          query, key, layout, vis.data_ptr<int>(), width, out.data_ptr<float>());
    } else {
      const int64_t row_tiles = (q.size(0) + kWarps - 1) / kWarps;
      const int64_t grid_y = std::min<int64_t>(row_tiles, 65535);
      dim3 grid((width + kColumns - 1) / kColumns, grid_y, (row_tiles + grid_y - 1) / grid_y);
      score_tiled<<<grid, 32 * kWarps, 0, stream>>>(
          query, key, layout, vis.data_ptr<int>(), q.size(0), width, out.data_ptr<float>());
    }
  };
  if (q.scalar_type() == at::kBFloat16) run(static_cast<__nv_bfloat16*>(q.data_ptr()));
  else run(static_cast<uint8_t*>(q.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Logical sequence = buffered prefix followed by the new chunk. Read directly
// from those two arrays so a chunk boundary never changes the addition order.
__global__ void compress_groups(const __nv_bfloat16* raw, const int* cu, const int64_t* positions,
                                const __nv_bfloat16* old, const int* lengths, const int64_t* old_pos,
                                const int* block_cu, int nseq, int axes, int64_t blocks,
                                __nv_bfloat16* pooled, int64_t* first, __nv_bfloat16* tail,
                                int64_t* tail_pos) {
  const int64_t id = blockIdx.x;
  const int d = threadIdx.x;
  const bool complete = id < blocks;
  int seq;
  if (complete) {
    int lo = 0, hi = nseq - 1;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (id < block_cu[mid + 1]) hi = mid;
      else lo = mid + 1;
    }
    seq = lo;
  } else {
    seq = id - blocks;
  }
  const int pending = lengths[seq];
  const int64_t begin = cu[seq];
  const int64_t local = 4 * (complete ? id - block_cu[seq] : block_cu[seq + 1] - block_cu[seq]);
  const int64_t remaining = pending + int64_t(cu[seq + 1]) - begin - local;
  auto key = [&](int j) {
    const int64_t t = local + j;
    return t < pending ? old[(int64_t(seq) * 3 + t) * 128 + d]
                       : raw[(begin + t - pending) * 128 + d];
  };
  if (complete) {
    float v = __fadd_rn(qsa::decode(key(0)), qsa::decode(key(1)));
    v = __fadd_rn(__fadd_rn(v, qsa::decode(key(2))), qsa::decode(key(3)));
    pooled[id * 128 + d] = __float2bfloat16_rn(__fmul_rn(v, 0.25f));
  } else {
#pragma unroll
    for (int j = 0; j < 3; ++j)
      tail[(int64_t(seq) * 3 + j) * 128 + d] = j < remaining ? key(j) : __float2bfloat16_rn(0.f);
  }
  if (d < axes) {
    int64_t pos = 0;
    if (remaining > 0)
      pos = local < pending ? old_pos[int64_t(seq) * axes + d]
                            : positions[(begin + local - pending) * axes + d];
    if (complete) first[id * axes + d] = pos;
    else tail_pos[int64_t(seq) * axes + d] = pos;
  }
}

__global__ void decode_bytes(const uint8_t* bits, float* out, int64_t n) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = qsa::decode(bits[i]);
}
}  // namespace

at::Tensor qsa_score_packed(at::Tensor q, at::Tensor k, at::Tensor qcu, at::Tensor kcu,
                            at::Tensor vis, int64_t width) {
  prepare_operand(k, q, q.scalar_type());
  prepare_operand(qcu, q, at::kInt);
  prepare_operand(kcu, q, at::kInt);
  TORCH_CHECK(qcu.dim() == 1 && qcu.numel() > 0 && qcu.sizes() == kcu.sizes() &&
              (k.dim() == 2 || (k.dim() == 3 && k.size(1) == 1)) && k.size(-1) == 128,
              "invalid QSA packed metadata");
  TORCH_CHECK_VALUE(qcu.numel() > 1 || (q.size(0) == 0 && k.size(0) == 0),
                    "nonempty packed inputs require at least one request");
  if (qcu.numel() == 2) return launch(q, k, SingleRequest{int(k.size(0))}, vis, width);
  Packed layout{qcu.data_ptr<int>(), kcu.data_ptr<int>(), int(qcu.numel() - 1)};
  return launch(q, k, layout, vis, width);
}

at::Tensor qsa_score_paged(at::Tensor q, at::Tensor k_cache, at::Tensor pages, at::Tensor counts,
                           at::Tensor seq, at::Tensor vis, int64_t width) {
  prepare_operand(pages, q, at::kInt);
  prepare_operand(counts, q, at::kInt);
  prepare_operand(seq, q, at::kInt);
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(1) > 0 && k_cache.size(2) == 1 && k_cache.size(3) == 128 &&
              pages.dim() == 2 && counts.dim() == 1 && counts.size(0) == pages.size(0) &&
              seq.dim() == 1 && seq.size(0) == q.size(0), "invalid QSA paged metadata");
  TORCH_CHECK_VALUE(pages.size(0) > 0 || q.size(0) == 0,
                    "nonempty paged queries require at least one request");
  TORCH_CHECK(k_cache.device() == q.device() && k_cache.scalar_type() == q.scalar_type(),
              "k_cache must match the query device and dtype");
  const int64_t elem_stride = k_cache.stride(3);
  TORCH_CHECK_VALUE(k_cache.stride(0) >= 0 && k_cache.stride(1) >= 0 && elem_stride >= 0,
                    "k_cache requires nonnegative page, block, and element strides");
  Paged layout{pages.data_ptr<int>(), counts.data_ptr<int>(), seq.data_ptr<int>(),
               pages.size(1), k_cache.size(1), k_cache.stride(0), k_cache.stride(1)};
  const bool negate = k_cache.is_neg();
  if (!negate && elem_stride == 1) return launch(q, k_cache, layout, vis, width);
  return launch(q, k_cache, StridedPaged{layout, elem_stride, negate}, vis, width);
}

std::vector<at::Tensor> qsa_compress_mean4(at::Tensor raw, at::Tensor cu, at::Tensor pos,
                                           at::Tensor old, at::Tensor lens, at::Tensor old_pos,
                                           at::Tensor bcu, int64_t blocks) {
  TORCH_CHECK(raw.is_cuda() && raw.dim() == 3 && raw.size(1) == 1 && raw.size(2) == 128,
              "expected raw CUDA keys [T, 1, 128]");
  prepare_operand(raw, raw, at::kBFloat16);
  prepare_operand(old, raw, at::kBFloat16);
  prepare_operand(cu, raw, at::kInt);
  prepare_operand(bcu, raw, at::kInt);
  prepare_operand(lens, raw, at::kInt);
  prepare_operand(pos, raw, at::kLong);
  prepare_operand(old_pos, raw, at::kLong);
  const int64_t n = lens.numel();
  TORCH_CHECK(lens.dim() == 1 && cu.dim() == 1 && cu.numel() == n + 1 && cu.sizes() == bcu.sizes()
              && old.sizes() == at::IntArrayRef({n, 3, 1, 128}) && blocks >= 0 &&
              (pos.dim() == 1 || (pos.dim() == 2 && pos.size(1) == 3)) &&
              pos.size(0) == raw.size(0) && old_pos.dim() == pos.dim() && old_pos.size(0) == n &&
              (pos.dim() == 1 || old_pos.size(1) == 3), "invalid QSA compression state");
  const c10::cuda::CUDAGuard guard(raw.device());
  auto pooled = at::empty({blocks, 1, 128}, raw.options());
  auto shape = pos.sizes().vec();
  shape[0] = blocks;
  auto first = at::empty(shape, pos.options());
  auto tail = at::empty_like(old);
  auto tail_pos = at::empty_like(old_pos);
  if (blocks + n) {
    compress_groups<<<blocks + n, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const __nv_bfloat16*>(raw.data_ptr()), cu.data_ptr<int>(), pos.data_ptr<int64_t>(),
        static_cast<const __nv_bfloat16*>(old.data_ptr()), lens.data_ptr<int>(), old_pos.data_ptr<int64_t>(),
        bcu.data_ptr<int>(), n, pos.dim() == 1 ? 1 : 3, blocks,
        static_cast<__nv_bfloat16*>(pooled.data_ptr()), first.data_ptr<int64_t>(),
        static_cast<__nv_bfloat16*>(tail.data_ptr()), tail_pos.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {pooled, first, tail, tail_pos};
}

// Probe the same decoder before ReLU, which hides sign bits and signed zero.
at::Tensor qsa_decode_bytes(at::Tensor bits) {
  TORCH_CHECK(bits.is_cuda() && bits.is_contiguous() && bits.scalar_type() == at::kByte,
              "expected contiguous CUDA bytes");
  const c10::cuda::CUDAGuard guard(bits.device());
  auto out = at::empty(bits.sizes(), bits.options().dtype(at::kFloat));
  if (bits.numel()) {
    decode_bytes<<<(bits.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>(), out.data_ptr<float>(), bits.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
