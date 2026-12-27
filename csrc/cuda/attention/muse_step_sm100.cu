// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Once-per-step kernels of the strict Muse Glimmer rollout, SM100 builds. Each replaces a chain of
// small PyTorch kernels in one launch and returns the same bytes:
//
//   muse_decode_tables_sm100   the block tables, lengths and device error flags of a captured decode
//                              step (integers only; sglang/paged_kv.py StrictDecodeGraph).
//   muse_boundary_norms_sm100  the norms outside the F1 kernel: embedding norm + the first input norm,
//                              or the last post-norm + residual add + final norm. Arithmetic of
//                              rl_engine/ops/norm/fused_add_norm.py in the reduction order of
//                              PyTorch's CUDA sum (ATen/native/cuda/Reduce.cuh: 32 lanes, strides
//                              16 .. 1; the chunk sums in vectors of four with four accumulators).
//                              The caller compares it with the installed PyTorch before it is used.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

#include "../stream_launch_sm100.cuh"

namespace {

// ---------------------------------------------------------------------------------- decode tables
constexpr int kPage = 16;
constexpr int kTableThreads = 256;

// Flag bits of paged_kv.py.
constexpr int kSlotRange = 1, kSlotDuplicate = 2, kPageFull = 4, kPageSliding = 8,
              kSlotMismatch = 16, kRowRange = 64;

struct DecodeStep {
  const int64_t *position, *end, *origin, *slot, *req;  // [rows]
  const int *req_to_token;                              // [req_rows, req_cols]
  int64_t req_rows, req_cols, req_ld, capacity;
  int *full, *sliding;                 // [rows, pages]
  int *seq_len, *sliding_len, *sliding_origin;  // [rows]
  int *flag;                           // [1]
  int rows, full_pages, sliding_pages, max_len;
  bool check_slots;
};

// One CTA per row.
__global__ void __launch_bounds__(kTableThreads) decode_tables_kernel(const DecodeStep s) {
  rlk_sm100::launch_dependents();
  rlk_sm100::wait_previous();
  const int r = blockIdx.x, tid = threadIdx.x;
  const int64_t end = s.end[r], origin = s.origin[r], slot = s.slot[r], req = s.req[r];
  const bool row_ok = req >= 0 && req < s.req_rows && end >= 1 && end <= s.req_cols && origin >= 0;
  int bad = row_ok ? 0 : kRowRange;
  if (tid == 0) {
    if (slot >= s.capacity || slot < -1) bad |= kSlotRange;
    s.seq_len[r] = static_cast<int>(end);
    s.sliding_len[r] = static_cast<int>(
        min(max(end - origin, int64_t(-1)), static_cast<int64_t>(s.max_len) + 1));
    s.sliding_origin[r] = static_cast<int>(origin);
    const int64_t pos = s.position[r];
    if (s.check_slots && row_ok && slot >= 0) {
      if (pos < 0 || pos >= s.req_cols) bad |= kRowRange;
      else if (s.req_to_token[req * s.req_ld + pos] != slot) bad |= kSlotMismatch;
    }
  }
  for (int j = r + 1 + tid; j < s.rows; j += kTableThreads)
    if (slot >= 0 && s.slot[j] == slot) bad |= kSlotDuplicate;
  // Entry c is the page of key origin + 16 c; past the row's length, the page of its last key.
  auto entry = [&](int64_t from, int c, int bit) {
    if (!row_ok) return 0;
    const int64_t pos = from + static_cast<int64_t>(c) * kPage;
    const bool valid = pos < end;
    const int page = s.req_to_token[req * s.req_ld + (valid ? pos : (end - 1) / kPage * kPage)] >> 4;
    if (valid && (page < 0 || page >= s.capacity / kPage)) bad |= bit;
    return page;
  };
  for (int c = tid; c < s.full_pages; c += kTableThreads)
    s.full[static_cast<int64_t>(r) * s.full_pages + c] = entry(0, c, kPageFull);
  for (int c = tid; c < s.sliding_pages; c += kTableThreads)
    s.sliding[static_cast<int64_t>(r) * s.sliding_pages + c] = entry(origin, c, kPageSliding);
  if (bad) atomicOr(s.flag, bad);
}

// ---------------------------------------------------------------------------------- boundary norms
constexpr int kNormThreads = 512, kNormWarps = kNormThreads / 32;
constexpr int kMaxChunks = 256;
constexpr int kMaxPerWarp = kMaxChunks / kNormWarps;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct Norms {
  const __nv_bfloat16 *x;         // hidden [M, H], or the embedding table [V, H]
  const void *ids;                // null, or [M] rows of the table
  const __nv_bfloat16 *residual;  // null (embedding norm), or [M, H]
  const __nv_bfloat16 *w1, *w2;   // [H]: post-norm weight (or null), the second norm's weight
  __nv_bfloat16 *res_out, *out;   // [M, H]; res_out may be null
  float *stats;                   // null, or [M, 2]: the two means of squares
  int64_t vocab;
  int M, H, chunks;
  float inv_h, eps1, eps2;
  bool ids64, plain_gain2;  // second gain w instead of 1 + w
};

// Tree of 32 lanes at strides 16, 8, .., 1; the root is in lane 0.
__device__ __forceinline__ float warp_sum(float a) {
#pragma unroll
  for (int off = 16; off > 0; off /= 2) a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, off));
  return a;
}

// Mean of squares of the row whose columns thread t holds in v[] (chunk = warp + kNormWarps * j).
__device__ __forceinline__ float row_meansq(const Norms &p, const float *v, float *part) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < kMaxPerWarp; ++j) {
    const int c = warp + kNormWarps * j;
    if (c >= p.chunks) break;
    const float a = warp_sum(__fmul_rn(v[j], v[j]));
    if (lane == 0) part[c] = a;
  }
  __syncthreads();
  // Every warp evaluates the whole tree of the chunk sums: no further barrier. Lane l adds the
  // groups of four l and l + 32 elementwise, then the four sums in order.
  float a[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * lane + i;
    a[i] = part[c];
    if (c + 128 < p.chunks) a[i] = __fadd_rn(a[i], part[c + 128]);
  }
  const float sum = warp_sum(__fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]));
  return __fmul_rn(__shfl_sync(0xffffffffu, sum, 0), p.inv_h);
}

// The BF16 value at p, or +0 where `on` is false. Without a branch, so that the loads of a loop are
// all in flight at once.
__device__ __forceinline__ unsigned short load_if(const __nv_bfloat16 *p, bool on) {
  unsigned short v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\nmov.b16 %0, 0;\n@q ld.global.b16 %0, [%1];\n}\n"
      : "=&h"(v) : "l"(p), "r"(static_cast<int>(on)));
  return v;
}
__device__ __forceinline__ float widen(unsigned short v) {
  return __bfloat162float(__ushort_as_bfloat16(v));
}

// One CTA per run of rows.
__global__ void __launch_bounds__(kNormThreads) boundary_norms_kernel(const Norms p) {
  rlk_sm100::launch_dependents();
  rlk_sm100::wait_previous();
  __shared__ float part1[kMaxChunks], part2[kMaxChunks];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto column = [&](int j) { return (warp + kNormWarps * j) * 32 + lane; };
  auto exists = [&](int j) { return warp + kNormWarps * j < p.chunks; };
  float g1[kMaxPerWarp], g2[kMaxPerWarp], v[kMaxPerWarp];
  unsigned short b1[kMaxPerWarp], b2[kMaxPerWarp];
#pragma unroll
  for (int j = 0; j < kMaxPerWarp; ++j) {
    b1[j] = load_if(p.w1 + column(j), exists(j) && p.w1 != nullptr);
    b2[j] = load_if(p.w2 + column(j), exists(j));
  }
#pragma unroll
  for (int j = 0; j < kMaxPerWarp; ++j) {
    g1[j] = __fadd_rn(1.0f, widen(b1[j]));
    g2[j] = widen(b2[j]);
    if (!p.plain_gain2) g2[j] = __fadd_rn(1.0f, g2[j]);
  }
  for (int row = blockIdx.x; row < p.M; row += gridDim.x) {
    int64_t src = row;
    bool known = true;
    if (p.ids != nullptr) {
      src = p.ids64 ? static_cast<const int64_t *>(p.ids)[row]
                    : static_cast<int64_t>(static_cast<const int *>(p.ids)[row]);
      known = src >= 0 && src < p.vocab;
    }
    const __nv_bfloat16 *x = p.x + (known ? src : 0) * p.H;
    const int64_t at = static_cast<int64_t>(row) * p.H;
#pragma unroll
    for (int j = 0; j < kMaxPerWarp; ++j) {
      b1[j] = load_if(x + column(j), exists(j) && known);
      b2[j] = load_if(p.residual + at + column(j), exists(j) && p.residual != nullptr);
    }
#pragma unroll
    for (int j = 0; j < kMaxPerWarp; ++j) v[j] = known ? widen(b1[j]) : __uint_as_float(0x7fc00000u);
    const float ms1 = row_meansq(p, v, part1), r1 = rsqrtf(__fadd_rn(ms1, p.eps1));
#pragma unroll
    for (int j = 0; j < kMaxPerWarp; ++j) {
      const int c = warp + kNormWarps * j, col = c * 32 + lane;
      if (c >= p.chunks) break;
      float y = __fmul_rn(v[j], r1);
      if (p.w1 != nullptr) y = __fmul_rn(y, g1[j]);
      y = bf(y);
      if (p.residual != nullptr) y = bf(__fadd_rn(widen(b2[j]), y));
      if (p.res_out != nullptr) p.res_out[at + col] = __float2bfloat16_rn(y);
      v[j] = y;
    }
    const float ms2 = row_meansq(p, v, part2), r2 = rsqrtf(__fadd_rn(ms2, p.eps2));
    if (p.stats != nullptr && threadIdx.x == 0) {
      p.stats[2 * static_cast<int64_t>(row)] = ms1;
      p.stats[2 * static_cast<int64_t>(row) + 1] = ms2;
    }
#pragma unroll
    for (int j = 0; j < kMaxPerWarp; ++j) {
      const int c = warp + kNormWarps * j;
      if (c >= p.chunks) break;
      p.out[at + c * 32 + lane] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[j], r2), g2[j]));
    }
    __syncthreads();  // both partial buffers are free again
  }
}

void check_bf16(const torch::Tensor &t, int64_t dim, const torch::Device &device, const char *name) {
  TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == at::kBFloat16 &&
                  t.dim() == dim && t.is_contiguous(),
              name, " must be a contiguous ", dim, "-D BF16 tensor on one CUDA device");
}

}  // namespace

// meta int64 [3, max_rows] (positions, lengths, sliding origins), slots / req int64 [rows],
// req_to_token int32 [requests, tokens], flag int32 [1] (error bits are OR-ed into it). Returns
// {seq_lens, sliding_lens, sliding_origins} int32 [rows] and the full / sliding block tables int32
// [rows, pages] (page counts may be 0).
std::vector<torch::Tensor> muse_decode_tables_sm100(torch::Tensor meta, torch::Tensor slots,
                                                    torch::Tensor req, torch::Tensor req_to_token,
                                                    torch::Tensor flag, int64_t capacity,
                                                    int64_t full_pages, int64_t sliding_pages,
                                                    int64_t max_len, bool check_slots) {
  const int64_t rows = slots.numel();
  for (const auto *t : {&meta, &slots, &req})
    TORCH_CHECK(t->is_cuda() && t->device() == flag.device() && t->scalar_type() == at::kLong &&
                    t->stride(-1) == 1,
                "decode tables: meta, slots and req must be int64 tensors on the flag's device");
  TORCH_CHECK(meta.dim() == 2 && meta.size(0) == 3 && meta.size(1) >= rows && slots.dim() == 1 &&
                  req.dim() == 1 && req.numel() == rows && rows >= 1 && rows <= 65535,
              "decode tables: need meta [3, >= rows], slots [rows] and req [rows]");
  TORCH_CHECK(req_to_token.device() == flag.device() && req_to_token.scalar_type() == at::kInt &&
                  req_to_token.dim() == 2 && req_to_token.stride(1) == 1,
              "decode tables: req_to_token must be int32 [requests, tokens]");
  TORCH_CHECK(flag.is_cuda() && flag.scalar_type() == at::kInt && flag.numel() == 1,
              "decode tables: flag must be one int32 on CUDA");
  TORCH_CHECK(capacity >= 0 && capacity % kPage == 0 && capacity / kPage <= INT_MAX &&
                  full_pages >= 0 && sliding_pages >= 0 && full_pages < (1 << 24) &&
                  sliding_pages < (1 << 24) && max_len > 0 && max_len < INT_MAX,
              "decode tables: capacity or page counts out of range");
  const c10::cuda::CUDAGuard guard(flag.device());
  const auto i32 = flag.options();
  const auto lens = torch::empty({3, rows}, i32);
  const auto full = torch::empty({rows, full_pages}, i32),
             sliding = torch::empty({rows, sliding_pages}, i32);
  const int64_t *m = meta.data_ptr<int64_t>();
  int *l = lens.data_ptr<int>();
  DecodeStep s{m, m + meta.stride(0), m + 2 * meta.stride(0), slots.data_ptr<int64_t>(),
               req.data_ptr<int64_t>(), req_to_token.data_ptr<int>(), req_to_token.size(0),
               req_to_token.size(1), req_to_token.stride(0), capacity, full.data_ptr<int>(),
               sliding.data_ptr<int>(), l, l + rows, l + 2 * rows, flag.data_ptr<int>(),
               static_cast<int>(rows), static_cast<int>(full_pages),
               static_cast<int>(sliding_pages), static_cast<int>(max_len), check_slots};
  rlk_sm100::stream_launch(decode_tables_kernel, dim3(static_cast<unsigned>(rows)), kTableThreads, 0,
                           s);
  return {lens[0], lens[1], lens[2], full, sliding};
}

// Two norms in one kernel, BF16 in and out (`+` and `*` in FP32, narrowed where PyTorch narrows):
//   ids given:  x = table[ids]; res = bf(x r1);                          out = bf(res r2 (1 + w2))
//   otherwise:  res = bf(residual + bf(x r1 (1 + w1)));                  out = bf(res r2 w2)
// with r = rsqrt(mean(row^2) + eps). Returns {res, out}, or {out} for the second form; with_stats
// appends the FP32 means [M, 2], where another summation order shows (the BF16 results hide most).
std::vector<torch::Tensor> muse_boundary_norms_sm100(torch::Tensor x,
                                                     torch::optional<torch::Tensor> ids,
                                                     torch::optional<torch::Tensor> residual,
                                                     torch::optional<torch::Tensor> w1,
                                                     torch::Tensor w2, double eps1, double eps2,
                                                     bool with_stats) {
  TORCH_CHECK(x.is_cuda(), "boundary norms: CUDA tensors only");
  const auto device = x.device();
  check_bf16(x, 2, device, "x");
  check_bf16(w2, 1, device, "w2");
  const int64_t H = x.size(1), chunks = H / 32;
  // PyTorch reduces other chunk counts in another order.
  TORCH_CHECK(H % 128 == 0 && chunks >= 128 && chunks < kMaxChunks && w2.numel() == H,
              "boundary norms: width must be a multiple of 128 in [4096, 8192), got ", H);
  TORCH_CHECK(ids.has_value() != residual.has_value() && residual.has_value() == w1.has_value(),
              "boundary norms: pass either ids, or residual and w1");
  Norms p{};
  int64_t M = x.size(0);
  if (ids.has_value()) {
    TORCH_CHECK(ids->device() == device && ids->dim() == 1 && ids->is_contiguous() &&
                    (ids->scalar_type() == at::kLong || ids->scalar_type() == at::kInt),
                "boundary norms: ids must be contiguous int32 / int64 [M] on the device of x");
    p.vocab = x.size(0);
    TORCH_CHECK(p.vocab > 0, "boundary norms: empty embedding table");
    p.ids = ids->data_ptr();
    p.ids64 = ids->scalar_type() == at::kLong;
    M = ids->numel();
  } else {
    check_bf16(*residual, 2, device, "residual");
    check_bf16(*w1, 1, device, "w1");
    TORCH_CHECK(residual->sizes() == x.sizes() && w1->numel() == H,
                "boundary norms: residual and w1 must match x");
    p.residual = static_cast<const __nv_bfloat16 *>(residual->data_ptr());
    p.w1 = static_cast<const __nv_bfloat16 *>(w1->data_ptr());
    p.plain_gain2 = true;
  }
  TORCH_CHECK(M <= INT_MAX - (1 << 20), "boundary norms: too many rows");
  const c10::cuda::CUDAGuard guard(device);
  const auto out = torch::empty({M, H}, x.options());
  torch::Tensor res, stats;
  if (ids.has_value()) res = torch::empty({M, H}, x.options());
  if (with_stats) stats = torch::empty({M, 2}, x.options().dtype(at::kFloat));
  if (M > 0) {
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device()));
    p.x = static_cast<const __nv_bfloat16 *>(x.data_ptr());
    p.w2 = static_cast<const __nv_bfloat16 *>(w2.data_ptr());
    p.res_out = res.defined() ? static_cast<__nv_bfloat16 *>(res.data_ptr()) : nullptr;
    p.out = static_cast<__nv_bfloat16 *>(out.data_ptr());
    p.stats = with_stats ? stats.data_ptr<float>() : nullptr;
    p.M = static_cast<int>(M);
    p.H = static_cast<int>(H);
    p.chunks = static_cast<int>(chunks);
    p.inv_h = 1.0f / static_cast<float>(H);
    p.eps1 = static_cast<float>(eps1);
    p.eps2 = static_cast<float>(eps2);
    const auto grid = static_cast<unsigned>(std::min<int64_t>(M, 4 * int64_t(sms)));
    if (p.ids == nullptr) {
      rlk_sm100::stream_launch(boundary_norms_kernel, dim3(grid), kNormThreads, 0, p);
    } else {
      // The first kernel of a step starts after everything before it (such as a weight update): the
      // kernels that follow may read weights early (seg8s::constant_weights).
      boundary_norms_kernel<<<grid, kNormThreads, 0, at::cuda::getCurrentCUDAStream()>>>(p);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  std::vector<torch::Tensor> result;
  if (res.defined()) result.push_back(res);
  result.push_back(out);
  if (with_stats) result.push_back(stats);
  return result;
}
