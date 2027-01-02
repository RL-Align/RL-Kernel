// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Strict causal attention core for D = 256, GQA 6:1, paged KV (Qwen3.8-27B, RFC #954 row 14).
//
// Every output row is a function of (q row, K[0..pos], V[0..pos]) only, so prefill,
// chunked prefill, decode and the training forward run the same arithmetic:
//
//   * s_k = (sum_{d ascending} q_d k_kd) * 2^-4, one FP32 accumulator.
//   * Keys are visited by ascending logical position in fixed blocks of 64. Per block:
//     m' = max(m, max_k s_k); alpha = exp(m - m'); Z *= alpha; O *= alpha; then for
//     ascending k: e_k = exp(s_k - m'), Z += e_k, O_d = fma(e_k, v_kd, O_d).
//   * out_d = O_d / Z, rounded once to the input dtype.
//
// Backward recomputes P_qk = exp(s_qk - m_q) / Z_q from the saved (m, Z):
//
//   * dP_qk = sum_{d ascending} dO_qd v_kd;  delta_q = sum_{k ascending} P_qk dP_qk
//   * dQ_qd = 2^-4 (sum_k (P_qk dP_qk) k_kd - delta_q sum_k P_qk k_kd), k ascending
//   * dK_kd = 2^-4 sum_q sum_h dS_qhk q_qhd, dS = P (dP - delta); queries then heads ascending
//   * dV_kd = sum_q sum_h P_qhk dO_qhd, same order
//
// Every output element has one writer CTA. No split-KV, no atomics. Operations that
// must not be contracted into an FMA use the *_rn intrinsics.
//
// KV layout: key l of request r and KV head g lives at
//   pages[page_table[r][l / S], g, l % S]
// so the physical page order, the page size and the other requests never enter the sums.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cstdint>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kHeadDim = 256;
constexpr int kGroup = 6;       // query heads per KV head
constexpr int kKeyBlock = 64;   // part of the arithmetic contract
constexpr int kDqTile = 32;     // scheduling only
constexpr int kDkvTile = 16;    // scheduling only
constexpr int kRowStride = 258;  // smem row stride in BF16; 129 words, so lanes hit distinct banks
constexpr float kScale = 0.0625f;  // 1 / sqrt(256), exact

struct PagedKV {
  const bf16* base;
  int64_t page_stride;
  int64_t head_stride;
  int64_t token_stride;
  int page_size;
  const int32_t* page_table;  // [R, max_pages]
  int max_pages;

  __device__ __forceinline__ int64_t offset(int request, int key, int kv_head) const {
    const int64_t page = page_table[static_cast<int64_t>(request) * max_pages + key / page_size];
    return page * page_stride + kv_head * head_stride + (key % page_size) * token_stride;
  }
};

// Copy n_rows rows of kHeadDim BF16 values into shared memory. row_ptr(row) must be 16-byte aligned.
template <typename RowPtr>
__device__ __forceinline__ void load_rows(bf16* dst, int n_rows, int threads, RowPtr row_ptr) {
  constexpr int kVectors = kHeadDim / 8;
  for (int index = threadIdx.x; index < n_rows * kVectors; index += threads) {
    const int row = index / kVectors;
    const int vec = index % kVectors;
    const uint4 value = reinterpret_cast<const uint4*>(row_ptr(row))[vec];
    uint32_t* words = reinterpret_cast<uint32_t*>(dst + row * kRowStride) + vec * 4;
    words[0] = value.x;
    words[1] = value.y;
    words[2] = value.z;
    words[3] = value.w;
  }
}

__device__ __forceinline__ float widen(bf16 value) { return __bfloat162float(value); }

// sum_{d ascending} a_d b_d. BF16 products are exact in FP32, so this has one rounding per add.
__device__ __forceinline__ float ordered_dot(const bf16* a, const bf16* b) {
  float acc = 0.0f;
#pragma unroll 8
  for (int d = 0; d < kHeadDim; ++d) {
    acc = fmaf(widen(a[d]), widen(b[d]), acc);
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Forward: one CTA per (query token, KV head).
// Thread (head, lane): score of key `lane`, and output elements d = 4 lane .. 4 lane + 3.
// ---------------------------------------------------------------------------
constexpr int kForwardThreads = kGroup * kKeyBlock;

__global__ void d256_forward_kernel(
    const bf16* __restrict__ q,            // [T, Hq, D]
    PagedKV k,
    PagedKV v,
    const int32_t* __restrict__ token_req,  // [T]
    const int32_t* __restrict__ token_pos,  // [T]
    bf16* __restrict__ out_bf16,            // [T, Hq, D] or nullptr
    float* __restrict__ out_fp32,           // [T, Hq, D] or nullptr
    float* __restrict__ state,              // [T, Hq, 2] = (m, Z)
    int num_heads) {
  __shared__ bf16 q_s[kGroup * kRowStride];
  __shared__ bf16 kv_s[kKeyBlock * kRowStride];  // K for the scores, then V for the output
  __shared__ float s_s[kGroup][kKeyBlock];       // scores, then exp(s - m)
  __shared__ float m_s[kGroup];
  __shared__ float alpha_s[kGroup];
  __shared__ float z_s[kGroup];

  const int token = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int head = tid / kKeyBlock;
  const int lane = tid % kKeyBlock;
  const int request = token_req[token];
  const int n_keys = token_pos[token] + 1;
  const int64_t row = static_cast<int64_t>(token) * num_heads + kv_head * kGroup;

  load_rows(q_s, kGroup, kForwardThreads, [&](int h) { return q + (row + h) * kHeadDim; });
  if (lane == 0) m_s[head] = -INFINITY;

  float z = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  __syncthreads();

  for (int lo = 0; lo < n_keys; lo += kKeyBlock) {
    const int n = min(kKeyBlock, n_keys - lo);
    load_rows(kv_s, n, kForwardThreads,
              [&](int key) { return k.base + k.offset(request, lo + key, kv_head); });
    __syncthreads();

    if (lane < n) {
      s_s[head][lane] =
          __fmul_rn(ordered_dot(q_s + head * kRowStride, kv_s + lane * kRowStride), kScale);
    }
    __syncthreads();

    if (lane == 0) {
      float block_max = s_s[head][0];
      for (int key = 1; key < n; ++key) block_max = fmaxf(block_max, s_s[head][key]);
      const float m_new = fmaxf(m_s[head], block_max);
      alpha_s[head] = expf(__fsub_rn(m_s[head], m_new));
      m_s[head] = m_new;
    }
    __syncthreads();

    if (lane < n) s_s[head][lane] = expf(__fsub_rn(s_s[head][lane], m_s[head]));
    load_rows(kv_s, n, kForwardThreads,
              [&](int key) { return v.base + v.offset(request, lo + key, kv_head); });
    __syncthreads();

    const float alpha = alpha_s[head];
    if (lane == 0) {
      z = __fmul_rn(z, alpha);
      for (int key = 0; key < n; ++key) z = __fadd_rn(z, s_s[head][key]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = __fmul_rn(acc[j], alpha);
    for (int key = 0; key < n; ++key) {
      const float e = s_s[head][key];
      const bf16* value = kv_s + key * kRowStride + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] = fmaf(e, widen(value[j]), acc[j]);
    }
    __syncthreads();
  }

  if (lane == 0) {
    z_s[head] = z;
    state[(row + head) * 2] = m_s[head];
    state[(row + head) * 2 + 1] = z;
  }
  __syncthreads();

  const int64_t out_offset = (row + head) * kHeadDim + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float value = __fdiv_rn(acc[j], z_s[head]);
    if (out_fp32 != nullptr) {
      out_fp32[out_offset + j] = value;
    } else {
      out_bf16[out_offset + j] = __float2bfloat16(value);
    }
  }
}

// ---------------------------------------------------------------------------
// dQ and delta: one CTA per (query token, KV head).
// Thread (head, lane): output elements d = 4 lane .. 4 lane + 3; the first half of the
// threads also computes P and the second half dP for the (head, key) pairs of one tile.
// ---------------------------------------------------------------------------
constexpr int kDqThreads = kGroup * 64;
static_assert(kDqThreads == 2 * kGroup * kDqTile, "dQ kernel thread layout");

__global__ void d256_dq_kernel(
    const bf16* __restrict__ grad,  // [T, Hq, D]
    const bf16* __restrict__ q,     // [T, Hq, D]
    PagedKV k,
    PagedKV v,
    const int32_t* __restrict__ token_req,
    const int32_t* __restrict__ token_pos,
    const float* __restrict__ state,  // [T, Hq, 2]
    bf16* __restrict__ dq,            // [T, Hq, D]
    float* __restrict__ delta,        // [T, Hq]
    int num_heads) {
  __shared__ bf16 q_s[kGroup * kRowStride];
  __shared__ bf16 g_s[kGroup * kRowStride];
  __shared__ bf16 k_s[kDqTile * kRowStride];
  __shared__ bf16 v_s[kDqTile * kRowStride];
  __shared__ float p_s[kGroup][kDqTile];
  __shared__ float dp_s[kGroup][kDqTile];
  __shared__ float delta_s[kGroup];

  const int token = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int head = tid / 64;
  const int lane = tid % 64;
  const int request = token_req[token];
  const int n_keys = token_pos[token] + 1;
  const int64_t row = static_cast<int64_t>(token) * num_heads + kv_head * kGroup;

  load_rows(q_s, kGroup, kDqThreads, [&](int h) { return q + (row + h) * kHeadDim; });
  load_rows(g_s, kGroup, kDqThreads, [&](int h) { return grad + (row + h) * kHeadDim; });

  float delta_acc = 0.0f;
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  __syncthreads();

  for (int lo = 0; lo < n_keys; lo += kDqTile) {
    const int n = min(kDqTile, n_keys - lo);
    load_rows(k_s, n, kDqThreads,
              [&](int key) { return k.base + k.offset(request, lo + key, kv_head); });
    load_rows(v_s, n, kDqThreads,
              [&](int key) { return v.base + v.offset(request, lo + key, kv_head); });
    __syncthreads();

    {
      const int task = tid % (kGroup * kDqTile);
      const int h = task / kDqTile;
      const int key = task % kDqTile;
      if (key < n) {
        if (tid < kGroup * kDqTile) {
          const float m = state[(row + h) * 2];
          const float z = state[(row + h) * 2 + 1];
          const float s = __fmul_rn(ordered_dot(q_s + h * kRowStride, k_s + key * kRowStride), kScale);
          p_s[h][key] = __fdiv_rn(expf(__fsub_rn(s, m)), z);
        } else {
          dp_s[h][key] = ordered_dot(g_s + h * kRowStride, v_s + key * kRowStride);
        }
      }
    }
    __syncthreads();

    if (lane == 0) {
      for (int key = 0; key < n; ++key) delta_acc = fmaf(p_s[head][key], dp_s[head][key], delta_acc);
    }
    for (int key = 0; key < n; ++key) {
      const float p = p_s[head][key];
      const float pdp = __fmul_rn(p, dp_s[head][key]);
      const bf16* key_row = k_s + key * kRowStride + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float kk = widen(key_row[j]);
        a[j] = fmaf(pdp, kk, a[j]);
        b[j] = fmaf(p, kk, b[j]);
      }
    }
    __syncthreads();
  }

  if (lane == 0) {
    delta_s[head] = delta_acc;
    delta[row + head] = delta_acc;
  }
  __syncthreads();

  const int64_t out_offset = (row + head) * kHeadDim + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dq[out_offset + j] = __float2bfloat16(__fmul_rn(kScale, fmaf(-delta_s[head], b[j], a[j])));
  }
}

// ---------------------------------------------------------------------------
// dK and dV: one CTA per (request, tile of keys, KV head). Visits the request's queries
// that attend the tile in ascending position order, and the 6 heads in ascending order.
// Thread d owns element d of every key in the tile.
// ---------------------------------------------------------------------------
constexpr int kDkvThreads = kHeadDim;
static_assert(2 * kGroup * kDkvTile <= kDkvThreads, "dK/dV kernel thread layout");

__global__ void d256_dkv_kernel(
    const bf16* __restrict__ grad,  // [T, Hq, D]
    const bf16* __restrict__ q,     // [T, Hq, D]
    PagedKV k,
    PagedKV v,
    const int32_t* __restrict__ jobs,         // [J, 2] = (request, first key of the tile)
    const int32_t* __restrict__ query_start,  // [R + 1]
    const int32_t* __restrict__ seq_lens,     // [R]
    const float* __restrict__ state,
    const float* __restrict__ delta,
    bf16* __restrict__ dk,  // contiguous [P, Hkv, S, D]
    bf16* __restrict__ dv,
    int num_heads,
    int num_kv_heads) {
  __shared__ bf16 q_s[kGroup * kRowStride];
  __shared__ bf16 g_s[kGroup * kRowStride];
  __shared__ bf16 k_s[kDkvTile * kRowStride];
  __shared__ bf16 v_s[kDkvTile * kRowStride];
  __shared__ float p_s[kGroup][kDkvTile];
  __shared__ float dp_s[kGroup][kDkvTile];
  __shared__ float ds_s[kGroup][kDkvTile];

  const int request = jobs[blockIdx.x * 2];
  const int lo = jobs[blockIdx.x * 2 + 1];
  const int kv_head = blockIdx.y;
  const int d = threadIdx.x;
  const int length = seq_lens[request];
  const int n_tile = min(kDkvTile, length - lo);
  const int q_begin = query_start[request];
  const int q_end = query_start[request + 1];
  const int first_pos = length - (q_end - q_begin);

  load_rows(k_s, n_tile, kDkvThreads,
            [&](int key) { return k.base + k.offset(request, lo + key, kv_head); });
  load_rows(v_s, n_tile, kDkvThreads,
            [&](int key) { return v.base + v.offset(request, lo + key, kv_head); });

  float dk_acc[kDkvTile];
  float dv_acc[kDkvTile];
#pragma unroll
  for (int key = 0; key < kDkvTile; ++key) {
    dk_acc[key] = 0.0f;
    dv_acc[key] = 0.0f;
  }

  for (int token = q_begin + max(0, lo - first_pos); token < q_end; ++token) {
    const int pos = first_pos + (token - q_begin);
    const int n = min(n_tile, pos - lo + 1);
    const int64_t row = static_cast<int64_t>(token) * num_heads + kv_head * kGroup;
    __syncthreads();
    load_rows(q_s, kGroup, kDkvThreads, [&](int h) { return q + (row + h) * kHeadDim; });
    load_rows(g_s, kGroup, kDkvThreads, [&](int h) { return grad + (row + h) * kHeadDim; });
    __syncthreads();

    if (d < 2 * kGroup * kDkvTile) {
      const int task = d % (kGroup * kDkvTile);
      const int h = task / kDkvTile;
      const int key = task % kDkvTile;
      if (d < kGroup * kDkvTile) {
        float p = 0.0f;
        if (key < n) {
          const float s = __fmul_rn(ordered_dot(q_s + h * kRowStride, k_s + key * kRowStride), kScale);
          p = __fdiv_rn(expf(__fsub_rn(s, state[(row + h) * 2])), state[(row + h) * 2 + 1]);
        }
        p_s[h][key] = p;
      } else {
        dp_s[h][key] =
            key < n ? ordered_dot(g_s + h * kRowStride, v_s + key * kRowStride) : 0.0f;
      }
    }
    __syncthreads();

    if (d < kGroup * kDkvTile) {
      const int h = d / kDkvTile;
      const int key = d % kDkvTile;
      ds_s[h][key] = __fmul_rn(p_s[h][key], __fsub_rn(dp_s[h][key], delta[row + h]));
    }
    __syncthreads();

    // Keys past this query's position carry P = 0, so their accumulators do not change.
    for (int h = 0; h < kGroup; ++h) {
      const float q_value = widen(q_s[h * kRowStride + d]);
      const float g_value = widen(g_s[h * kRowStride + d]);
#pragma unroll
      for (int key = 0; key < kDkvTile; ++key) {
        dk_acc[key] = fmaf(ds_s[h][key], q_value, dk_acc[key]);
        dv_acc[key] = fmaf(p_s[h][key], g_value, dv_acc[key]);
      }
    }
  }

  const int64_t page_stride = static_cast<int64_t>(num_kv_heads) * k.page_size * kHeadDim;
  const int64_t head_stride = static_cast<int64_t>(k.page_size) * kHeadDim;
  for (int key = 0; key < n_tile; ++key) {
    const int position = lo + key;
    const int64_t page =
        k.page_table[static_cast<int64_t>(request) * k.max_pages + position / k.page_size];
    const int64_t offset = page * page_stride + kv_head * head_stride +
                           static_cast<int64_t>(position % k.page_size) * kHeadDim + d;
    dk[offset] = __float2bfloat16(__fmul_rn(kScale, dk_acc[key]));
    dv[offset] = __float2bfloat16(dv_acc[key]);
  }
}

PagedKV make_paged_kv(const torch::Tensor& pages, const torch::Tensor& page_table) {
  return PagedKV{
      reinterpret_cast<const bf16*>(pages.data_ptr<at::BFloat16>()),
      pages.stride(0),
      pages.stride(1),
      pages.stride(2),
      static_cast<int>(pages.size(2)),
      page_table.data_ptr<int32_t>(),
      static_cast<int>(page_table.size(1))};
}

void check_int32_on(const torch::Tensor& t, const torch::Tensor& like, const char* name) {
  TORCH_CHECK(t.device() == like.device() && t.scalar_type() == at::kInt && t.is_contiguous(),
              "deterministic_attention_d256: ", name, " must be a contiguous int32 tensor on q's device");
}

void check_d256_inputs(
    const torch::Tensor& q,
    const torch::Tensor& k_pages,
    const torch::Tensor& v_pages,
    const torch::Tensor& page_table) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == kHeadDim &&
                  q.scalar_type() == at::kBFloat16 && q.is_contiguous(),
              "deterministic_attention_d256: q must be contiguous CUDA BF16 [tokens, Hq, 256]");
  for (const auto* pages : {&k_pages, &v_pages}) {
    TORCH_CHECK(pages->device() == q.device() && pages->dim() == 4 &&
                    pages->scalar_type() == at::kBFloat16 && pages->size(3) == kHeadDim &&
                    pages->stride(3) == 1,
                "deterministic_attention_d256: k/v pages must be BF16 [pages, Hkv, page_size, 256] "
                "on q's device with a contiguous head dim");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(pages->data_ptr<at::BFloat16>()) % 16 == 0 &&
                    pages->stride(0) % 8 == 0 && pages->stride(1) % 8 == 0 &&
                    pages->stride(2) % 8 == 0,
                "deterministic_attention_d256: k/v head rows must be 16-byte aligned");
  }
  TORCH_CHECK(k_pages.sizes() == v_pages.sizes(),
              "deterministic_attention_d256: k and v pages must have the same shape");
  TORCH_CHECK(q.size(1) == kGroup * k_pages.size(1),
              "deterministic_attention_d256: Hq must be 6 * Hkv, got Hq=", q.size(1),
              " Hkv=", k_pages.size(1));
  TORCH_CHECK(page_table.dim() == 2, "deterministic_attention_d256: page_table must be 2-D");
  check_int32_on(page_table, q, "page_table");
}

}  // namespace

// Returns {out [T, Hq, 256] (BF16, or FP32 if output_fp32), state [T, Hq, 2] FP32 = (m, Z)}.
std::vector<torch::Tensor> deterministic_attention_d256_forward(
    torch::Tensor q,
    torch::Tensor k_pages,
    torch::Tensor v_pages,
    torch::Tensor page_table,
    torch::Tensor token_req,
    torch::Tensor token_pos,
    bool output_fp32) {
  check_d256_inputs(q, k_pages, v_pages, page_table);
  check_int32_on(token_req, q, "token_req");
  check_int32_on(token_pos, q, "token_pos");
  const int64_t tokens = q.size(0);
  TORCH_CHECK(token_req.numel() == tokens && token_pos.numel() == tokens,
              "deterministic_attention_d256: one request and position per query token");

  const at::cuda::OptionalCUDAGuard guard(at::device_of(q));
  auto out = torch::empty(q.sizes(), q.options().dtype(output_fp32 ? at::kFloat : at::kBFloat16));
  auto state = torch::empty({tokens, q.size(1), 2}, q.options().dtype(at::kFloat));
  if (tokens == 0) return {out, state};

  auto stream = at::cuda::getCurrentCUDAStream();
  d256_forward_kernel<<<dim3(tokens, k_pages.size(1)), kForwardThreads, 0, stream>>>(
      reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>()),
      make_paged_kv(k_pages, page_table),
      make_paged_kv(v_pages, page_table),
      token_req.data_ptr<int32_t>(),
      token_pos.data_ptr<int32_t>(),
      output_fp32 ? nullptr : reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
      output_fp32 ? out.data_ptr<float>() : nullptr,
      state.data_ptr<float>(),
      static_cast<int>(q.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, state};
}

// Returns {dq [T, Hq, 256], dk [P, Hkv, S, 256], dv [P, Hkv, S, 256]} in BF16.
// The queries of request r are tokens query_start[r] : query_start[r + 1] and hold the
// trailing positions of its seq_lens[r] keys.
std::vector<torch::Tensor> deterministic_attention_d256_backward(
    torch::Tensor grad_output,
    torch::Tensor q,
    torch::Tensor k_pages,
    torch::Tensor v_pages,
    torch::Tensor page_table,
    torch::Tensor token_req,
    torch::Tensor token_pos,
    torch::Tensor query_start,
    torch::Tensor seq_lens,
    torch::Tensor jobs,
    torch::Tensor state) {
  check_d256_inputs(q, k_pages, v_pages, page_table);
  check_int32_on(token_req, q, "token_req");
  check_int32_on(token_pos, q, "token_pos");
  check_int32_on(query_start, q, "query_start");
  check_int32_on(seq_lens, q, "seq_lens");
  check_int32_on(jobs, q, "jobs");
  const int64_t tokens = q.size(0);
  TORCH_CHECK(grad_output.device() == q.device() && grad_output.sizes() == q.sizes() &&
                  grad_output.scalar_type() == at::kBFloat16 && grad_output.is_contiguous(),
              "deterministic_attention_d256: grad_output must be contiguous BF16 with q's shape");
  TORCH_CHECK(state.device() == q.device() && state.scalar_type() == at::kFloat &&
                  state.is_contiguous() && state.dim() == 3 && state.size(0) == tokens &&
                  state.size(1) == q.size(1) && state.size(2) == 2,
              "deterministic_attention_d256: state must be FP32 [tokens, Hq, 2]");
  TORCH_CHECK(token_req.numel() == tokens && token_pos.numel() == tokens,
              "deterministic_attention_d256: one request and position per query token");
  TORCH_CHECK(query_start.numel() == seq_lens.numel() + 1,
              "deterministic_attention_d256: query_start must have one entry more than seq_lens");
  TORCH_CHECK(jobs.dim() == 2 && jobs.size(1) == 2,
              "deterministic_attention_d256: jobs must be [J, 2]");

  const at::cuda::OptionalCUDAGuard guard(at::device_of(q));
  auto dq = torch::empty_like(q);
  auto dk = torch::zeros(k_pages.sizes(), k_pages.options());
  auto dv = torch::zeros(v_pages.sizes(), v_pages.options());
  if (tokens == 0) return {dq, dk, dv};

  auto delta = torch::empty({tokens, q.size(1)}, q.options().dtype(at::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto k = make_paged_kv(k_pages, page_table);
  const auto v = make_paged_kv(v_pages, page_table);
  const auto* grad_ptr = reinterpret_cast<const bf16*>(grad_output.data_ptr<at::BFloat16>());
  const auto* q_ptr = reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>());

  d256_dq_kernel<<<dim3(tokens, k_pages.size(1)), kDqThreads, 0, stream>>>(
      grad_ptr, q_ptr, k, v, token_req.data_ptr<int32_t>(), token_pos.data_ptr<int32_t>(),
      state.data_ptr<float>(), reinterpret_cast<bf16*>(dq.data_ptr<at::BFloat16>()),
      delta.data_ptr<float>(), static_cast<int>(q.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  d256_dkv_kernel<<<dim3(jobs.size(0), k_pages.size(1)), kDkvThreads, 0, stream>>>(
      grad_ptr, q_ptr, k, v, jobs.data_ptr<int32_t>(), query_start.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(), state.data_ptr<float>(), delta.data_ptr<float>(),
      reinterpret_cast<bf16*>(dk.data_ptr<at::BFloat16>()),
      reinterpret_cast<bf16*>(dv.data_ptr<at::BFloat16>()),
      static_cast<int>(q.size(1)), static_cast<int>(k_pages.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {dq, dk, dv};
}
