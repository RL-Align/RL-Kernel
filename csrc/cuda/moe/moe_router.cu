// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MoE router forward and backward (RFC #642 task 29), contract moe.router.v1.
//
// One warp handles one token, and every token runs the same instruction
// sequence, so a token's result does not depend on batch size or position.
//
// Forward, per token:
//   1. Selection: top_k rounds of a warp argmax. "Larger" means a larger
//      logit, or an equal logit with a lower expert ID. -0.0 == +0.0 in float
//      comparison, so signed zeros tie. This order has no equal pairs, so the
//      result does not depend on the shuffle order.
//   2. e_i = expf(logit_i - max), p = e / sum(e), w = p_sel / sum(p_sel).
//      Both sums are the contract's adjacent-pair tree (expert-ID order, then
//      slot order). Adds, multiplies and divides use __f*_rn intrinsics so the
//      compiler cannot contract them into FMAs.
//
// Backward, per token: g_logit[e_s] = w_s * (g_s - dot(w, g)), dot summed by the
// same tree in slot order; all other entries are zero.
//
// --use_fast_math swaps expf for an approximation, and -ftz flushes subnormals.
// Both break the contract. nvcc defines no macro for either, so on first use the
// launchers run a one-thread probe compiled with this file's flags and refuse to
// run if it shows either effect.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cfloat>
#include <climits>
#include <mutex>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kMaxExperts = 1024;  // 32 per lane, tracked in one 32-bit mask
constexpr int kMaxTopK = 32;       // one slot per lane

// in[0] is subnormal and in[1] is 1: their product is 0 only if subnormals are
// flushed. Under --use_fast_math expf compiles to __expf, so the two agree on
// every test point; the accurate expf differs from __expf on at least one.
__global__ void math_mode_probe_kernel(const float* in, int n, int* out) {
  out[0] = (in[0] * in[1]) == 0.0f;
  int same = 1;
  for (int i = 2; i < n; ++i) {
    same &= expf(in[i]) == __expf(in[i]);
  }
  out[1] = same;
}

void check_strict_math(const torch::Device& device) {
  static std::once_flag once;
  static bool strict = false;
  std::call_once(once, [&device] {
    const auto options = torch::TensorOptions().device(device);
    auto in = torch::tensor({1e-40f, 1.0f, 0.3f, -1.7f, 5.5f, -10.25f, 20.1f, 0.0123f},
                            options.dtype(torch::kFloat32));
    auto out = torch::zeros({2}, options.dtype(torch::kInt32));
    math_mode_probe_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        in.data_ptr<float>(), static_cast<int>(in.numel()), out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto host = out.cpu();
    strict = host[0].item<int>() == 0 && host[1].item<int>() == 0;
  });
  TORCH_CHECK(strict,
              "moe_router: this extension was built with --use_fast_math or -ftz, which "
              "breaks the moe.router.v1 contract; rebuild without KERNEL_ALIGN_USE_FAST_MATH");
}

__device__ __forceinline__ bool ranks_before(float v, int i, float bv, int bi) {
  return v > bv || (v == bv && i < bi);
}

// In-place adjacent-pair sum of buf[0, n) in shared memory; every lane returns
// the total. Each level reads all pairs into registers before any lane writes.
__device__ float warp_adjacent_tree(float* buf, int n, int lane) {
  constexpr int kMaxPairsPerLane = kMaxExperts / (2 * kWarpSize);
  while (n > 1) {
    const int half = n / 2;
    float sums[kMaxPairsPerLane];
    int count = 0;
    for (int p = lane; p < half; p += kWarpSize) {
      sums[count++] = __fadd_rn(buf[2 * p], buf[2 * p + 1]);
    }
    const float carry = buf[n - 1];
    __syncwarp();
    count = 0;
    for (int p = lane; p < half; p += kWarpSize) {
      buf[p] = sums[count++];
    }
    if ((n & 1) && lane == 0) {
      buf[half] = carry;
    }
    __syncwarp();
    n = half + (n & 1);
  }
  return buf[0];
}

// Adjacent-pair sum of at most kMaxTopK values held one per lane (lanes >= n
// ignored). Lane 0 sums serially in the tree order and broadcasts the total.
__device__ float lane_adjacent_tree(float value, int n, int lane) {
  float nodes[kMaxTopK];
  for (int s = 0; s < kMaxTopK; ++s) {
    const float v = __shfl_sync(0xffffffff, value, s);
    if (lane == 0) {
      nodes[s] = v;
    }
  }
  float total = 0.0f;
  if (lane == 0) {
    while (n > 1) {
      const int half = n / 2;
      for (int p = 0; p < half; ++p) {
        nodes[p] = __fadd_rn(nodes[2 * p], nodes[2 * p + 1]);
      }
      if (n & 1) {
        nodes[half] = nodes[n - 1];
      }
      n = half + (n & 1);
    }
    total = nodes[0];
  }
  return __shfl_sync(0xffffffff, total, 0);
}

__global__ void moe_router_forward_kernel(
    const float* __restrict__ logits,
    // nullptr: select. Otherwise distinct IDs in [0, num_experts), which
    // MoERouterCudaOp.route checks before launch (a device check would need a sync).
    const int64_t* __restrict__ replay_ids,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    const int64_t num_tokens,
    const int num_experts,
    const int top_k) {
  extern __shared__ float smem[];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (token >= num_tokens) {
    return;  // whole warp exits together
  }
  float* s_logits = smem + warp * 2 * num_experts;
  float* s_tree = s_logits + num_experts;
  const float* row = logits + token * num_experts;

  float lane_max = -FLT_MAX;
  for (int i = lane; i < num_experts; i += kWarpSize) {
    const float v = row[i];
    s_logits[i] = v;
    lane_max = fmaxf(lane_max, v);
  }
  __syncwarp();

  // 1. Selection (or replay). Lane s ends up holding the expert of slot s.
  int my_id = -1;
  if (replay_ids != nullptr) {
    if (lane < top_k) {
      my_id = static_cast<int>(replay_ids[token * top_k + lane]);
    }
  } else {
    unsigned taken = 0u;  // bit j: expert lane + 32 * j already selected
    for (int s = 0; s < top_k; ++s) {
      float bv = -INFINITY;
      int bi = INT_MAX;
      for (int j = 0, i = lane; i < num_experts; ++j, i += kWarpSize) {
        if (!((taken >> j) & 1u) && ranks_before(s_logits[i], i, bv, bi)) {
          bv = s_logits[i];
          bi = i;
        }
      }
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, offset);
        const int oi = __shfl_xor_sync(0xffffffff, bi, offset);
        if (ranks_before(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (bi % kWarpSize == lane) {
        taken |= 1u << (bi / kWarpSize);
      }
      if (lane == s) {
        my_id = bi;
      }
    }
  }

  // 2. Weights. The max is exact whatever the reduction order.
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    lane_max = fmaxf(lane_max, __shfl_xor_sync(0xffffffff, lane_max, offset));
  }
  for (int i = lane; i < num_experts; i += kWarpSize) {
    s_tree[i] = expf(__fsub_rn(s_logits[i], lane_max));
  }
  __syncwarp();
  const float my_exp = lane < top_k ? s_tree[my_id] : 0.0f;
  __syncwarp();
  const float total = warp_adjacent_tree(s_tree, num_experts, lane);
  const float my_prob = lane < top_k ? __fdiv_rn(my_exp, total) : 0.0f;
  const float selected_total = lane_adjacent_tree(my_prob, top_k, lane);
  if (lane < top_k) {
    out_ids[token * top_k + lane] = my_id;
    out_weights[token * top_k + lane] = __fdiv_rn(my_prob, selected_total);
  }
}

__global__ void moe_router_backward_kernel(
    const float* __restrict__ grad_weights,
    const float* __restrict__ weights,
    const int64_t* __restrict__ ids,
    float* __restrict__ grad_logits,  // pre-zeroed [num_tokens, num_experts]
    const int64_t num_tokens,
    const int num_experts,
    const int top_k) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (token >= num_tokens) {
    return;
  }
  const int64_t base = token * top_k;
  const float w = lane < top_k ? weights[base + lane] : 0.0f;
  const float g = lane < top_k ? grad_weights[base + lane] : 0.0f;
  const float dot = lane_adjacent_tree(__fmul_rn(w, g), top_k, lane);
  if (lane < top_k) {
    grad_logits[token * num_experts + ids[base + lane]] = __fmul_rn(w, __fsub_rn(g, dot));
  }
}

void check_router_inputs(const torch::Tensor& logits, int64_t top_k) {
  TORCH_CHECK(logits.is_cuda(), "moe_router: logits must be a CUDA tensor");
  {
    const c10::cuda::CUDAGuard guard(logits.device());
    check_strict_math(logits.device());
  }
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "moe_router: logits must be float32");
  TORCH_CHECK(logits.dim() == 2, "moe_router: logits must be [num_tokens, num_experts]");
  const int64_t num_experts = logits.size(1);
  TORCH_CHECK(num_experts >= 1 && num_experts <= kMaxExperts,
              "moe_router: num_experts must be in [1, ", kMaxExperts, "], got ", num_experts);
  TORCH_CHECK(top_k >= 1 && top_k <= num_experts && top_k <= kMaxTopK,
              "moe_router: top_k must be in [1, min(num_experts, ", kMaxTopK, ")], got ",
              top_k);
}

int64_t num_blocks(int64_t num_tokens) {
  return (num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock;
}

}  // namespace

std::vector<torch::Tensor> moe_router_forward_cuda(
    torch::Tensor logits,
    int64_t top_k,
    c10::optional<torch::Tensor> replay_ids) {
  check_router_inputs(logits, top_k);
  const c10::cuda::CUDAGuard guard(logits.device());
  auto logits_c = logits.contiguous();
  const int64_t num_tokens = logits_c.size(0);
  const int num_experts = static_cast<int>(logits_c.size(1));
  const int64_t* replay_ptr = nullptr;
  torch::Tensor replay_c;
  if (replay_ids.has_value()) {
    replay_c = replay_ids->contiguous();
    TORCH_CHECK(replay_c.is_cuda() && replay_c.device() == logits.device(),
                "moe_router: expert_ids must be on the logits device");
    TORCH_CHECK(replay_c.scalar_type() == torch::kInt64, "moe_router: expert_ids must be int64");
    TORCH_CHECK(replay_c.dim() == 2 && replay_c.size(0) == num_tokens &&
                    replay_c.size(1) == top_k,
                "moe_router: expert_ids must be [num_tokens, top_k]");
    replay_ptr = replay_c.data_ptr<int64_t>();
  }
  auto ids = torch::empty({num_tokens, top_k}, logits.options().dtype(torch::kInt64));
  auto weights = torch::empty({num_tokens, top_k}, logits.options());
  if (num_tokens > 0) {
    const size_t smem = sizeof(float) * 2 * num_experts * kWarpsPerBlock;
    moe_router_forward_kernel<<<num_blocks(num_tokens), kWarpsPerBlock * kWarpSize, smem,
                                at::cuda::getCurrentCUDAStream()>>>(
        logits_c.data_ptr<float>(), replay_ptr, ids.data_ptr<int64_t>(),
        weights.data_ptr<float>(), num_tokens, num_experts, static_cast<int>(top_k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {ids, weights};
}

torch::Tensor moe_router_backward_cuda(
    torch::Tensor grad_weights,
    torch::Tensor weights,
    torch::Tensor ids,
    int64_t num_experts) {
  TORCH_CHECK(grad_weights.is_cuda() && weights.is_cuda() && ids.is_cuda(),
              "moe_router: backward inputs must be CUDA tensors");
  {
    const c10::cuda::CUDAGuard guard(weights.device());
    check_strict_math(weights.device());
  }
  TORCH_CHECK(grad_weights.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32 && ids.scalar_type() == torch::kInt64,
              "moe_router: backward expects float32 gradients and weights, int64 ids");
  TORCH_CHECK(weights.dim() == 2 && grad_weights.sizes() == weights.sizes() &&
                  ids.sizes() == weights.sizes(),
              "moe_router: grad_weights, weights and ids must share [num_tokens, top_k]");
  const int64_t top_k = weights.size(1);
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && top_k <= num_experts,
              "moe_router: invalid top_k ", top_k);
  const c10::cuda::CUDAGuard guard(weights.device());
  const int64_t num_tokens = weights.size(0);
  auto grad_logits = torch::zeros({num_tokens, num_experts}, weights.options());
  if (num_tokens > 0) {
    auto grad_c = grad_weights.contiguous();
    auto weights_c = weights.contiguous();
    auto ids_c = ids.contiguous();
    moe_router_backward_kernel<<<num_blocks(num_tokens), kWarpsPerBlock * kWarpSize, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
        grad_c.data_ptr<float>(), weights_c.data_ptr<float>(), ids_c.data_ptr<int64_t>(),
        grad_logits.data_ptr<float>(), num_tokens, static_cast<int>(num_experts),
        static_cast<int>(top_k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return grad_logits;
}
