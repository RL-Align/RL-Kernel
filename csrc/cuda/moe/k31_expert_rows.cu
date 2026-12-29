// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 routed experts on one rank: which of the T * k (token, slot) pairs it computes, and
// moving only those rows. A rank of an EP32 engine owns about 1/32 of the pairs, but a CUDA graph
// fixes every shape at T * k, so the number of its rows ("live") stays on the device and every
// kernel here ends at it. Integer work and copies only.
//
//   k31_expert_plan   the pairs whose expert is in [0, E), stably sorted by expert:
//                       perm[row] = pair, inv[pair] = row or -1, offsets[e] = first row of expert e
//                       (offsets[E] = live), index[e] = e or -1 if no pair chose e,
//                       has[row] = mask[token of the row]. Rows from live on: perm 0, has false.
//   k31_gather_rows   out[row] = src[perm[row] / k]           for row < live, the rest unwritten;
//                     without live every row. NaN for a row src does not have.
//   k31_scatter_rows  out[pair] = the row's parts side by side, +0 for a pair without a row; the
//                     second part counts only where has[row]. positive: -0 becomes +0, so that the
//                     result can be added over ranks as integers.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace {

constexpr int kPlanThreads = 1024;
constexpr int kChunk = 512;  // pairs a block of the rank kernel places
constexpr int kMaxExperts = 1024;
constexpr int kThreads = 256;
constexpr int kWords = 4;                                   // 16-byte words per thread and block
constexpr int64_t kWordCols = 8;                            // BF16 values of a word
constexpr int64_t kCols = kThreads * kWords * kWordCols;    // columns of one row a block covers

__global__ void __launch_bounds__(kPlanThreads)
k31_expert_offsets_kernel(const int64_t* __restrict__ ids, int64_t pairs, int experts,
                          int32_t* __restrict__ offsets, int64_t* __restrict__ index,
                          int64_t* __restrict__ perm, bool* __restrict__ has) {
  extern __shared__ int32_t hist[];
  for (int e = threadIdx.x; e < experts; e += kPlanThreads) hist[e] = 0;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < pairs; i += kPlanThreads) {
    perm[i] = 0;
    has[i] = false;
    const int64_t id = ids[i];
    if (id >= 0 && id < experts) atomicAdd(&hist[id], 1);
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  int32_t run = 0;
  for (int e = 0; e < experts; ++e) {
    const int32_t n = hist[e];
    offsets[e] = run;
    index[e] = n > 0 ? e : -1;
    run += n;
  }
  offsets[experts] = run;
}

// row of pair i = offsets[e] + (pairs before i that chose e), counted per block: the pairs of the
// earlier chunks into a histogram, those of its own chunk one by one.
__global__ void __launch_bounds__(kChunk)
k31_expert_rank_kernel(const int64_t* __restrict__ ids, const bool* __restrict__ mask, int64_t k,
                       int64_t pairs, int experts, const int32_t* __restrict__ offsets,
                       int64_t* __restrict__ perm, int32_t* __restrict__ inv,
                       bool* __restrict__ has) {
  extern __shared__ int32_t shared[];  // [kChunk] experts of this chunk, then the histogram
  int32_t* hist = shared + kChunk;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kChunk;
  const int64_t i = first + threadIdx.x;
  const int64_t id = i < pairs ? ids[i] : -1;
  const int32_t mine = id >= 0 && id < experts ? static_cast<int32_t>(id) : -1;
  shared[threadIdx.x] = mine;
  for (int e = threadIdx.x; e < experts; e += kChunk) hist[e] = 0;
  __syncthreads();
  for (int64_t j = threadIdx.x; j < first; j += kChunk) {
    const int64_t other = ids[j];
    if (other >= 0 && other < experts) atomicAdd(&hist[other], 1);
  }
  __syncthreads();
  if (i >= pairs) return;
  if (mine < 0) {
    inv[i] = -1;
    return;
  }
  int32_t row = offsets[mine] + hist[mine];
  for (int j = 0; j < static_cast<int>(threadIdx.x); ++j) row += shared[j] == mine;
  perm[row] = i;
  inv[i] = row;
  has[row] = mask == nullptr || mask[i / k];
}

__global__ void __launch_bounds__(kThreads)
k31_gather_rows_kernel(const uint4* __restrict__ src, int64_t rows, int64_t words,
                       const int64_t* perm, int64_t k, const int32_t* live,
                       uint4* __restrict__ out, int64_t segs) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) / segs;
  if (live != nullptr && row >= *live) return;
  const int64_t at = perm[row];
  const bool in = at >= 0 && at / k < rows;
  const uint4* from = src + (in ? at / k * words : 0);
  const uint4 nan = make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u);
  uint4* to = out + row * words;
  const int64_t first = (static_cast<int64_t>(blockIdx.x) - row * segs) * kThreads * kWords;
  for (int j = 0; j < kWords; ++j) {
    const int64_t c = first + static_cast<int64_t>(j) * kThreads + threadIdx.x;
    if (c >= words) return;
    to[c] = in ? from[c] : nan;
  }
}

struct Part {
  const uint16_t* p;
  int64_t stride, cols;
};

__global__ void __launch_bounds__(kThreads)
k31_scatter_rows_kernel(Part a, Part b, const bool* has, const int32_t* inv,
                        uint4* __restrict__ out, int64_t cols, int64_t segs, bool positive) {
  const int64_t pair = static_cast<int64_t>(blockIdx.x) / segs;
  const int64_t words = cols / kWordCols;
  const int64_t first = (static_cast<int64_t>(blockIdx.x) - pair * segs) * kThreads * kWords;
  const int64_t row = inv[pair];
  const bool second = row >= 0 && b.p != nullptr && has[row];
  uint4* to = out + pair * words;
  for (int j = 0; j < kWords; ++j) {
    const int64_t w = first + static_cast<int64_t>(j) * kThreads + threadIdx.x;
    if (w >= words) return;
    union {
      uint4 word;
      uint16_t v[kWordCols];
    } u;
    u.word = make_uint4(0, 0, 0, 0);
    if (row >= 0) {
#pragma unroll
      for (int q = 0; q < static_cast<int>(kWordCols); ++q) {
        const int64_t c = w * kWordCols + q;
        uint16_t v = 0;
        if (c < a.cols) {
          v = a.p[row * a.stride + c];
        } else if (second) {
          v = b.p[row * b.stride + (c - a.cols)];
        }
        u.v[q] = positive && v == 0x8000u ? 0 : v;
      }
    }
    to[w] = u.word;
  }
}

unsigned int grid(const char* name, int64_t rows, int64_t segs) {
  TORCH_CHECK(rows * segs <= INT32_MAX, name, ": launch grid is too large");
  return static_cast<unsigned int>(rows * segs);
}

void check(const char* name, const char* what, const torch::Tensor& t, const torch::Tensor& like,
           torch::ScalarType type, int64_t dim, int64_t rows) {
  TORCH_CHECK(t.is_cuda() && t.device() == like.device() && t.scalar_type() == type &&
                  t.dim() == dim && t.is_contiguous() && (rows < 0 || t.size(0) == rows),
              name, ": ", what, " must be a contiguous ", type, " tensor with ", dim,
              " dimension(s)", rows < 0 ? "" : " and one entry per row", " on the same device");
}

bool aligned(const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

}  // namespace

// (perm int64 [T k], inv int32 [T k], offsets int32 [E + 1], index int64 [E], has bool [T k])
std::vector<torch::Tensor> k31_expert_plan_cuda(torch::Tensor ids, int64_t experts,
                                                std::optional<torch::Tensor> mask) {
  constexpr const char* kName = "k31_expert_plan";
  check(kName, "ids", ids, ids, torch::kInt64, 2, -1);
  TORCH_CHECK(experts > 0 && experts <= kMaxExperts, kName, ": 1 to ", kMaxExperts, " experts");
  if (mask.has_value()) check(kName, "mask", *mask, ids, torch::kBool, 1, ids.size(0));
  const int64_t k = ids.size(1), pairs = ids.numel();
  TORCH_CHECK(pairs <= INT32_MAX, kName, ": too many pairs");
  const auto opt = ids.options();
  auto perm = torch::empty({pairs}, opt), inv = torch::empty({pairs}, opt.dtype(torch::kInt32));
  auto offsets = torch::empty({experts + 1}, opt.dtype(torch::kInt32));
  auto index = torch::empty({experts}, opt), has = torch::empty({pairs}, opt.dtype(torch::kBool));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int e = static_cast<int>(experts);
  k31_expert_offsets_kernel<<<1, kPlanThreads, e * sizeof(int32_t), stream>>>(
      ids.data_ptr<int64_t>(), pairs, e, offsets.data_ptr<int32_t>(), index.data_ptr<int64_t>(),
      perm.data_ptr<int64_t>(), has.data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (pairs > 0) {
    k31_expert_rank_kernel<<<grid(kName, (pairs + kChunk - 1) / kChunk, 1), kChunk,
                             (kChunk + e) * sizeof(int32_t), stream>>>(
        ids.data_ptr<int64_t>(), mask.has_value() ? mask->data_ptr<bool>() : nullptr, k, pairs, e,
        offsets.data_ptr<int32_t>(), perm.data_ptr<int64_t>(), inv.data_ptr<int32_t>(),
        has.data_ptr<bool>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {perm, inv, offsets, index, has};
}

torch::Tensor k31_gather_rows_cuda(torch::Tensor src, torch::Tensor perm, int64_t k,
                                   std::optional<torch::Tensor> live) {
  constexpr const char* kName = "k31_gather_rows";
  check(kName, "src", src, src, torch::kBFloat16, 2, -1);
  check(kName, "perm", perm, src, torch::kInt64, 1, -1);
  if (live.has_value()) check(kName, "live", *live, src, torch::kInt32, 1, 1);
  const int64_t cols = src.size(1);
  TORCH_CHECK(k > 0 && cols > 0 && cols % kWordCols == 0 && aligned(src), kName,
              ": columns must be a multiple of ", kWordCols, ", src 16-byte aligned");
  auto out = torch::empty({perm.size(0), cols}, src.options());
  if (out.numel() == 0) return out;
  const int64_t segs = (cols + kCols - 1) / kCols;
  k31_gather_rows_kernel<<<grid(kName, perm.size(0), segs), kThreads, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(src.data_ptr<at::BFloat16>()), src.size(0), cols / kWordCols,
      perm.data_ptr<int64_t>(), k, live.has_value() ? live->data_ptr<int32_t>() : nullptr,
      reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), segs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor k31_scatter_rows_cuda(std::vector<torch::Tensor> parts, torch::Tensor inv,
                                    torch::Tensor has, bool positive) {
  constexpr const char* kName = "k31_scatter_rows";
  TORCH_CHECK(parts.size() == 1 || parts.size() == 2, kName, ": 1 or 2 parts, got ", parts.size());
  Part in[2] = {{nullptr, 0, 0}, {nullptr, 0, 0}};
  int64_t cols = 0;
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto& p = parts[i];
    TORCH_CHECK(p.is_cuda() && p.device() == parts[0].device() &&
                    p.scalar_type() == torch::kBFloat16 && p.dim() == 2 &&
                    p.size(0) == inv.size(0) && (p.size(1) <= 1 || p.stride(1) == 1),
                kName, ": parts must be BF16 matrices with one row per pair, on one device");
    in[i] = {reinterpret_cast<const uint16_t*>(p.data_ptr<at::BFloat16>()), p.stride(0), p.size(1)};
    cols += p.size(1);
  }
  check(kName, "inv", inv, parts[0], torch::kInt32, 1, -1);
  check(kName, "has", has, parts[0], torch::kBool, 1, inv.size(0));
  TORCH_CHECK(cols % kWordCols == 0, kName, ": columns must be a multiple of ", kWordCols);
  auto out = torch::empty({inv.size(0), cols}, parts[0].options());
  if (out.numel() == 0) return out;
  const int64_t segs = (cols + kCols - 1) / kCols;
  k31_scatter_rows_kernel<<<grid(kName, inv.size(0), segs), kThreads, 0,
                            at::cuda::getCurrentCUDAStream()>>>(
      in[0], in[1], has.data_ptr<bool>(), inv.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), cols, segs, positive);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
