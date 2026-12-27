// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 strict sparse attention forward, numeric profile ``k31-sparse-attn-tree-fp32-v1``:
// the bits of ``sparse_attention_reference`` in
// rl_engine/integrations/common/kimi_k31_strict_math.py, one CTA per (token, head) row.
//
//   q   [T, H, Dq]  bf16        k [S, H, Dq]  bf16        v [S, H, Dv]  bf16
//   k_extra [S, De] bf16, optional: the last De of the Dq key dims, one row for all heads
//                   (then k is [S, H, Dq - De]); the caller need not concatenate the two
//   idx [T, W]      int32 key rows in top-k slot order; a negative id is an empty slot
//   o   [T, H, Dv]  fp32
//
//   s[j]   = tree_Dq(q[d] * k[idx[j], d]) * scale
//   p[j]   = expf(s[j] - max s)
//   o[d]   = tree_L(p[j] * v[idx[j], d]) / tree_L(p[j])
//
// Every tree is ``tree_sum``: zero padded to a power of two, x[i] + x[i + m / 2] per level.
// L = next_pow2(last used slot + 1), so a row skips the slots it does not have; more padding only
// adds +0. BF16 products are exact in FP32. A row depends on nothing but its own query row, ids
// and the key / value rows they name. The slot order is part of the profile: the v2 profile of
// k31_dsa_sparse_fwd (ids sorted first) has other bits.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <optional>

#if defined(__USE_FAST_MATH__)
#error "k31_sparse_attn_tree.cu needs precise FP32 math (expf); do not build with --use_fast_math"
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTileLog = 3;
constexpr int kTile = 1 << kTileLog;  // value rows a thread loads and folds at once
constexpr int kMaxSlots = 8192;
constexpr int kStack = 14;  // levels above a tile, log2(kMaxSlots) + 1

struct Params {
  int64_t H, S, Dq, Dv;
  int64_t q_t, q_h, k_s, k_h, v_s, v_h;  // strides in elements
  int W;                                 // slots per row of idx
  int cap;                               // next_pow2(W)
  int log_classes;                       // slot classes that share one CTA in the value tree
  float scale;
  int64_t Dk;   // key dims in k, the rest in k_extra (Split only)
  int64_t e_s;  // stride of k_extra
};

// torch.amax: NaN wins
__device__ __forceinline__ float max_nan(float a, float b) {
  if (a != a) return a;
  if (b != b) return b;
  return fmaxf(a, b);
}

__device__ __forceinline__ int bit_reverse(int x, int bits) {
  return bits == 0 ? 0 : static_cast<int>(__brev(static_cast<unsigned int>(x)) >> (32 - bits));
}

// x[i] + x[i + w], w = W, W / 2, ..., 1, in registers
template <int W, int N>
__device__ __forceinline__ void fold_halves(float (&a)[N]) {
  if constexpr (W >= 1) {
#pragma unroll
    for (int j = 0; j < W; ++j) a[j] = __fadd_rn(a[j], a[j + W]);
    fold_halves<W / 2>(a);
  }
}

// Shared layout: float p[cap] | int ids[cap] | float qs[32 J] | float part[classes * Dv]
// Split: the last key dims come from `extra`. A template parameter, because choosing the source in
// the innermost loop costs the trainer's rows, which have no `extra`, 45 %.
template <int J, bool Split>
__global__ void __launch_bounds__(kThreads)
k31_sparse_attn_tree_kernel(const __nv_bfloat16* __restrict__ q,
                            const __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ v, const int32_t* __restrict__ idx,
                            float* __restrict__ o, Params P,
                            const __nv_bfloat16* __restrict__ extra) {
  extern __shared__ float smem[];
  float* p = smem;
  int* ids = reinterpret_cast<int*>(p + P.cap);
  float* qs = p + 2 * P.cap;
  float* part = qs + 32 * J;
  __shared__ float red[kWarps];
  __shared__ int used;

  const int64_t row = blockIdx.x;
  const int64_t t = row / P.H, h = row % P.H;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // the row's ids and query, and how many slots it uses
  if (tid == 0) used = 0;
  __syncthreads();
  int mine = 0;
  for (int s = tid; s < P.cap; s += kThreads) {
    const int id = s < P.W ? idx[t * P.W + s] : -1;
    ids[s] = id;
    if (id >= 0) mine = s + 1;
  }
  if (mine) atomicMax(&used, mine);
  const __nv_bfloat16* qrow = q + t * P.q_t + h * P.q_h;
  if (tid < 32 * J) qs[tid] = tid < P.Dq ? __bfloat162float(qrow[tid]) : 0.0f;
  __syncthreads();
  int log_l = 0;
  while ((1 << log_l) < used) ++log_l;
  const int L = 1 << log_l;

  // scores, one warp per slot: the top levels of the tree in registers, the last five across lanes
  const __nv_bfloat16* kbase = k + h * P.k_h;
  float mx = -INFINITY;
  for (int s = warp; s < L; s += kWarps) {
    const int id = ids[s];
    float r = -INFINITY;
    if (id >= P.S) {
      r = NAN;  // not a key row: nothing is read and the output row is NaN
    } else if (id >= 0) {
      const __nv_bfloat16* krow = kbase + id * P.k_s;
      const __nv_bfloat16* erow = krow;
      if constexpr (Split) erow = extra + id * P.e_s - P.Dk;
      float a[J];
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int d = lane + 32 * j;
        const __nv_bfloat16* src = krow;
        if constexpr (Split) src = d < P.Dk ? krow : erow;
        a[j] = d < P.Dq ? __fmul_rn(qs[d], __bfloat162float(src[d])) : 0.0f;
      }
      fold_halves<J / 2>(a);
      r = a[0];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, off));
      }
      r = __fmul_rn(r, P.scale);
    }
    if (lane == 0) p[s] = r;
    mx = max_nan(mx, r);
  }
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) mx = max_nan(mx, red[w]);
  for (int s = tid; s < L; s += kThreads) p[s] = expf(__fsub_rn(p[s], mx));
  __syncthreads();

  // Value tree. Down to `classes` elements it adds only slots of one residue class r = s % classes,
  // whose tree over c = s / classes is an adjacent-pair tree in bit-reversed order of c. A thread
  // takes one (class, dim): tiles of eight leaves in registers, then a pairwise stack.
  const __nv_bfloat16* vbase = v + h * P.v_h;
  const int log_g = min(P.log_classes, log_l), log_c = log_l - log_g;
  const int64_t items = P.Dv << log_g;
  const auto leaf = [&](int r, int64_t d, int i) {
    const int s = r + (bit_reverse(i, log_c) << log_g);
    const int id = ids[s];
    return id >= 0 && id < P.S ? __fmul_rn(p[s], __bfloat162float(vbase[id * P.v_s + d])) : 0.0f;
  };
  for (int64_t item = tid; item < items; item += kThreads) {
    const int r = static_cast<int>(item / P.Dv);
    const int64_t d = item % P.Dv;
    if (log_c < kTileLog) {
      float a[kTile / 2];
      const int n = 1 << log_c;
      for (int i = 0; i < n; ++i) a[i] = leaf(r, d, i);
      for (int m = n; m > 1; m >>= 1) {
        for (int i = 0; i < m / 2; ++i) a[i] = __fadd_rn(a[2 * i], a[2 * i + 1]);
      }
      part[item] = a[0];
      continue;
    }
    float stack[kStack];
    int sp = 0;
    const int tiles = 1 << (log_c - kTileLog);
    for (int c = 0; c < tiles; ++c) {
      float a[kTile];
#pragma unroll
      for (int i = 0; i < kTile; ++i) a[i] = leaf(r, d, c * kTile + i);
#pragma unroll
      for (int m = kTile; m > 1; m >>= 1) {
#pragma unroll
        for (int i = 0; i < m / 2; ++i) a[i] = __fadd_rn(a[2 * i], a[2 * i + 1]);
      }
      float val = a[0];
      for (int b = c; b & 1; b >>= 1) val = __fadd_rn(stack[--sp], val);
      stack[sp++] = val;
    }
    part[item] = stack[0];
  }
  __syncthreads();

  // the remaining levels of the value tree, and the whole tree of p in place
  for (int m = 1 << log_g; m > 1; m >>= 1) {
    const int64_t half = (m / 2) * P.Dv;
    for (int64_t i = tid; i < half; i += kThreads) part[i] = __fadd_rn(part[i], part[i + half]);
    __syncthreads();
  }
  for (int m = L / 2; m >= 1; m >>= 1) {
    for (int i = tid; i < m; i += kThreads) p[i] = __fadd_rn(p[i], p[i + m]);
    __syncthreads();
  }
  float* orow = o + row * P.Dv;
  for (int64_t d = tid; d < P.Dv; d += kThreads) orow[d] = __fdiv_rn(part[d], p[0]);
}

void check_operand(const torch::Tensor& x, const torch::Tensor& q, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.device() == q.device() && x.scalar_type() == torch::kBFloat16 &&
                  x.dim() == 3,
              "k31_sparse_attn_tree_fwd: ", name, " must be a 3-D BF16 tensor on the device of q");
  TORCH_CHECK(x.size(2) <= 1 || x.stride(2) == 1, "k31_sparse_attn_tree_fwd: the last dim of ",
              name, " must be contiguous");
}

template <bool Split>
auto pick_kernel(int cols) {
  return cols == 1   ? k31_sparse_attn_tree_kernel<1, Split>
         : cols == 2 ? k31_sparse_attn_tree_kernel<2, Split>
         : cols == 4 ? k31_sparse_attn_tree_kernel<4, Split>
                     : k31_sparse_attn_tree_kernel<8, Split>;
}

}  // namespace

torch::Tensor k31_sparse_attn_tree_fwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                            torch::Tensor idx, double scale,
                                            std::optional<torch::Tensor> k_extra) {
  check_operand(q, q, "q");
  check_operand(k, q, "k");
  check_operand(v, q, "v");
  const int64_t rows = q.size(0), heads = q.size(1), keys = k.size(0), slots = idx.size(-1);
  const int64_t tail = k_extra ? k_extra->size(-1) : 0;
  TORCH_CHECK(k.size(1) == heads && v.size(1) == heads && k.size(2) + tail == q.size(2) &&
                  v.size(0) == keys,
              "k31_sparse_attn_tree_fwd: q, k and v shapes do not match");
  if (k_extra) {
    check_operand(k_extra->unsqueeze(1), q, "k_extra");
    TORCH_CHECK(k_extra->size(0) == keys, "k31_sparse_attn_tree_fwd: k_extra needs a row per key");
  }
  TORCH_CHECK(idx.device() == q.device() && idx.scalar_type() == torch::kInt32 && idx.dim() == 2 &&
                  idx.size(0) == rows,
              "k31_sparse_attn_tree_fwd: idx must be int32 [T, W] on the device of q");
  TORCH_CHECK(slots >= 1 && slots <= kMaxSlots, "k31_sparse_attn_tree_fwd: 1 to ", kMaxSlots,
              " slots, got ", slots);
  TORCH_CHECK(q.size(2) >= 1 && q.size(2) <= kThreads && v.size(2) >= 1 && v.size(2) <= 1024,
              "k31_sparse_attn_tree_fwd: head dims up to 256 (q, k) and 1024 (v)");
  auto out = torch::empty({rows, heads, v.size(2)}, q.options().dtype(torch::kFloat32));
  if (out.numel() == 0) return out;
  TORCH_CHECK(rows * heads <= INT32_MAX, "k31_sparse_attn_tree_fwd: launch grid is too large");
  idx = idx.contiguous();

  Params P;
  P.H = heads, P.S = keys, P.Dq = q.size(2), P.Dv = v.size(2);
  P.q_t = q.stride(0), P.q_h = q.stride(1);
  P.k_s = k.stride(0), P.k_h = k.stride(1);
  P.v_s = v.stride(0), P.v_h = v.stride(1);
  P.Dk = k.size(2), P.e_s = k_extra ? k_extra->stride(0) : 0;
  P.W = static_cast<int>(slots);
  P.cap = 1;
  while (P.cap < P.W) P.cap *= 2;
  P.log_classes = 0;
  while ((P.Dv << (P.log_classes + 1)) <= kThreads) ++P.log_classes;
  P.scale = static_cast<float>(scale);
  int cols = 1;
  while (32 * cols < P.Dq) cols *= 2;
  const size_t smem = sizeof(float) * (2 * P.cap + 32 * cols + (P.Dv << P.log_classes));
  const auto kernel = k_extra ? pick_kernel<true>(cols) : pick_kernel<false>(cols);
  kernel<<<static_cast<unsigned int>(rows * heads), kThreads, smem,
           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), idx.data_ptr<int32_t>(),
      out.data_ptr<float>(), P,
      k_extra ? reinterpret_cast<const __nv_bfloat16*>(k_extra->data_ptr<at::BFloat16>()) : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
