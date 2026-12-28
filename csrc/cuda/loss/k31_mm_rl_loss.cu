// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 multimodal RL: fused loss-mask + selected-logp gather + clipped policy-gradient loss
// and its backward, with a contract-fixed summation order (RFC #924 item 60, profile
// k31-mmrl-grpo-loss-v2).
//
// Inputs live on the CANONICAL row axis of the packed batch (one row per input token of every
// sequence, prompt + soft tokens + generated tokens):
//   logp[T]     trainer-recomputed selected-token logp (FP32; rows that were not computed: 0)
//   old_logp[T] rollout-time selected-token logp
//   labels[T]   int32 next-token labels; ``< 0`` (ignore_index -100) = prompt / soft token / pad.
//               A row is trained iff labels >= 0: this is the fused loss mask.
//   cu[S+1]     canonical row boundaries of each sequence
//   adv[S]      per-sequence advantage (group normalised outside)
// Outputs:
//   loss[1]     sum_s sum_{active t in s} -min(r*A, clip(r)*A) / n_active
//   dlogp[T]    d loss / d logp (0 on masked rows)
//   stats[4]    n_active, n_clipped (active rows whose clip branch is the minimum),
//               mean ratio folded in the same order, reserved
//
// Summation order (fixed by the ROW INDEX WITHIN THE SEQUENCE only):
//   * a sequence is cut into chunks of kChunk = 1024 rows (row r -> chunk r / 1024, slot r % 1024);
//   * inside a chunk, slot = j * 256 + t (t = thread, j in 0..3): thread t folds its four rows
//     sequentially in ascending j (inactive rows contribute an exact +0.0), then the 256 thread
//     partials are combined by a fixed tree (stride 128, 64, ..., 1: a[t] += a[t + stride]);
//   * the chunk partials of a sequence are folded the same way: thread t folds chunks t, t + 256,
//     ... ascending, then the same 256-leaf tree;
//   * sequences are folded in ascending index (single thread), and the scalar is divided by the
//     global active count once.
// Every add is an explicit IEEE FP32 add (__fadd_rn). The bytes of a sequence's partial depend only
// on that sequence's rows: never on the batch composition, grid size or occupancy. The torch golden
// (k31_mm_rl_loss.py) performs the identical sequence of operations.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerThread = 4;
constexpr int kChunk = kThreads * kRowsPerThread;  // 1024 rows

// Sequence and chunk of a block: cstart is the exclusive prefix of per-sequence chunk counts.
__device__ __forceinline__ void locate(const int32_t* __restrict__ cstart, int num_seq, int b,
                                       int& s, int& c) {
  int lo = 0, hi = num_seq;  // largest s with cstart[s] <= b
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (cstart[mid] <= b) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  s = lo;
  c = b - cstart[s];
}

__device__ __forceinline__ int block_sum_int(int v, int* sm) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  int r = 0;
  if (threadIdx.x == 0) {
    for (int i = 0; i < kThreads / 32; ++i) r += sm[i];
  }
  __syncthreads();
  return r;
}

// K1: global active-row count (integer: exact in any order).
__global__ void k31_mmrl_count_kernel(const int32_t* __restrict__ labels,
                                      const int32_t* __restrict__ cu,
                                      const int32_t* __restrict__ cstart, int num_seq,
                                      int32_t* __restrict__ total) {
  __shared__ int sm[kThreads / 32];
  int s, c;
  locate(cstart, num_seq, blockIdx.x, s, c);
  const int hi = cu[s + 1];
  const int base = cu[s] + c * kChunk;
  int n = 0;
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) {
    const int row = base + j * kThreads + threadIdx.x;
    n += (row < hi && labels[row] >= 0) ? 1 : 0;
  }
  n = block_sum_int(n, sm);
  if (threadIdx.x == 0 && n) atomicAdd(total, n);
}

// K2: per-row terms, gradients, and the fixed-shape chunk fold.
__global__ void k31_mmrl_loss_kernel(const float* __restrict__ logp,
                                     const float* __restrict__ old_logp,
                                     const int32_t* __restrict__ labels,
                                     const int32_t* __restrict__ cu, const float* __restrict__ adv,
                                     const int32_t* __restrict__ cstart,
                                     const int32_t* __restrict__ total, int num_seq, float lo_b,
                                     float hi_b, float* __restrict__ dlogp,
                                     float* __restrict__ chunk_part,
                                     float* __restrict__ chunk_ratio,
                                     int32_t* __restrict__ clip_total) {
  __shared__ float sm_t[kThreads];
  __shared__ float sm_r[kThreads];
  __shared__ int sm_i[kThreads / 32];
  int s, c;
  locate(cstart, num_seq, blockIdx.x, s, c);
  const float n = static_cast<float>(*total);
  const float A = adv[s];
  const int hi = cu[s + 1];
  const int base = cu[s] + c * kChunk;
  float acc = 0.f, racc = 0.f;
  int clipped = 0;
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) {
    const int row = base + j * kThreads + threadIdx.x;
    float term = 0.f, ratio = 0.f;
    if (row < hi) {
      float g = 0.f;
      if (labels[row] >= 0) {
        ratio = expf(logp[row] - old_logp[row]);
        const float u = __fmul_rn(ratio, A);
        const float cr = fminf(fmaxf(ratio, lo_b), hi_b);
        const float cc = __fmul_rn(cr, A);
        term = -fminf(u, cc);
        // d/dlogp of -min(u, c): through u when u <= c (ties are un-clipped), else through the
        // clipped branch whose derivative is 0 outside [lo, hi].
        g = (u <= cc) ? -__fmul_rn(A, ratio) : 0.f;
        clipped += (u <= cc) ? 0 : 1;
        g = __fdiv_rn(g, n);
      }
      dlogp[row] = g;
    }
    acc = __fadd_rn(acc, term);
    racc = __fadd_rn(racc, ratio);
  }
  sm_t[threadIdx.x] = acc;
  sm_r[threadIdx.x] = racc;
  __syncthreads();
  for (int st = kThreads / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) {
      sm_t[threadIdx.x] = __fadd_rn(sm_t[threadIdx.x], sm_t[threadIdx.x + st]);
      sm_r[threadIdx.x] = __fadd_rn(sm_r[threadIdx.x], sm_r[threadIdx.x + st]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    chunk_part[blockIdx.x] = sm_t[0];
    chunk_ratio[blockIdx.x] = sm_r[0];
  }
  const int cl = block_sum_int(clipped, sm_i);
  if (threadIdx.x == 0 && cl) atomicAdd(clip_total, cl);
}

// K3: per-sequence fold of the chunk partials (fixed thread assignment + the same tree).
__global__ void k31_mmrl_seq_kernel(const float* __restrict__ chunk_part,
                                    const float* __restrict__ chunk_ratio,
                                    const int32_t* __restrict__ cstart, float* __restrict__ part,
                                    float* __restrict__ part_ratio) {
  __shared__ float sm_t[kThreads];
  __shared__ float sm_r[kThreads];
  const int s = blockIdx.x;
  const int c0 = cstart[s], nch = cstart[s + 1] - cstart[s];
  float acc = 0.f, racc = 0.f;
  for (int j = threadIdx.x; j < nch; j += kThreads) {
    acc = __fadd_rn(acc, chunk_part[c0 + j]);
    racc = __fadd_rn(racc, chunk_ratio[c0 + j]);
  }
  sm_t[threadIdx.x] = acc;
  sm_r[threadIdx.x] = racc;
  __syncthreads();
  for (int st = kThreads / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) {
      sm_t[threadIdx.x] = __fadd_rn(sm_t[threadIdx.x], sm_t[threadIdx.x + st]);
      sm_r[threadIdx.x] = __fadd_rn(sm_r[threadIdx.x], sm_r[threadIdx.x + st]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part[s] = sm_t[0];
    part_ratio[s] = sm_r[0];
  }
}

// K4: ordered fold over sequences. The partials are staged through shared memory by the whole
// block (parallel loads); one thread then adds them in ascending sequence order (the contract).
constexpr int kTile = 1024;
__global__ void k31_mmrl_fold_kernel(const float* __restrict__ part,
                                     const float* __restrict__ part_ratio,
                                     const int32_t* __restrict__ total,
                                     const int32_t* __restrict__ clip_total, int num_seq,
                                     float* __restrict__ loss, float* __restrict__ stats) {
  __shared__ float sm_t[kTile];
  __shared__ float sm_r[kTile];
  float acc = 0.f, racc = 0.f;
  for (int t0 = 0; t0 < num_seq; t0 += kTile) {
    const int cnt = min(kTile, num_seq - t0);
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
      sm_t[i] = part[t0 + i];
      sm_r[i] = part_ratio[t0 + i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int i = 0; i < cnt; ++i) {
        acc = __fadd_rn(acc, sm_t[i]);
        racc = __fadd_rn(racc, sm_r[i]);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float nf = static_cast<float>(*total);
    loss[0] = __fdiv_rn(acc, nf);
    stats[0] = nf;
    stats[1] = static_cast<float>(*clip_total);
    stats[2] = __fdiv_rn(racc, nf);
    stats[3] = 0.f;
  }
}

}  // namespace

std::vector<torch::Tensor> k31_mm_rl_grpo_loss_cuda(torch::Tensor logp, torch::Tensor old_logp,
                                                    torch::Tensor labels, torch::Tensor cu,
                                                    torch::Tensor adv, double clip_lo,
                                                    double clip_hi) {
  TORCH_CHECK(logp.is_cuda() && old_logp.is_cuda() && labels.is_cuda() && cu.is_cuda() &&
                  adv.is_cuda(),
              "k31_mm_rl_grpo_loss: all tensors must be CUDA");
  TORCH_CHECK(logp.scalar_type() == torch::kFloat32 && old_logp.scalar_type() == torch::kFloat32 &&
                  adv.scalar_type() == torch::kFloat32,
              "logp, old_logp and adv must be FP32");
  TORCH_CHECK(labels.scalar_type() == torch::kInt32 && cu.scalar_type() == torch::kInt32,
              "labels and cu must be int32");
  TORCH_CHECK(logp.dim() == 1 && old_logp.dim() == 1 && labels.dim() == 1 && cu.dim() == 1 &&
                  adv.dim() == 1,
              "all tensors must be 1-D");
  TORCH_CHECK(logp.size(0) == old_logp.size(0) && logp.size(0) == labels.size(0),
              "logp/old_logp/labels length mismatch");
  TORCH_CHECK(cu.size(0) == adv.size(0) + 1, "cu must have S + 1 entries");
  TORCH_CHECK(logp.is_contiguous() && old_logp.is_contiguous() && labels.is_contiguous() &&
                  cu.is_contiguous() && adv.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(old_logp.device() == logp.device() && labels.device() == logp.device() &&
                  cu.device() == logp.device() && adv.device() == logp.device(),
              "all loss tensors must be on one device");
  const c10::cuda::CUDAGuard guard(logp.device());
  const int S = static_cast<int>(adv.size(0));
  auto fopt = logp.options();
  auto iopt = labels.options();
  auto dlogp = torch::empty_like(logp);
  auto loss = torch::empty({1}, fopt);
  auto stats = torch::empty({4}, fopt);
  auto cu_h = cu.cpu();
  const int32_t* cuh = cu_h.data_ptr<int32_t>();
  TORCH_CHECK(cuh[0] == 0 && cuh[S] == logp.numel(), "cu must cover exactly all tokens");
  if (S == 0) {
    dlogp.zero_();
    loss.zero_();
    stats.zero_();
    return {loss, dlogp, stats};
  }
  std::vector<int32_t> cs(S + 1, 0);
  for (int s = 0; s < S; ++s) {
    const int64_t len = static_cast<int64_t>(cuh[s + 1]) - cuh[s];
    TORCH_CHECK(len >= 0 && cuh[s + 1] <= logp.numel(), "cu must be non-decreasing");
    cs[s + 1] = cs[s] + (len + kChunk - 1) / kChunk;
  }
  const int nc = cs[S];
  auto cstart = torch::from_blob(cs.data(), {S + 1}, torch::kInt32).clone().to(logp.device());
  auto total = torch::zeros({1}, iopt);
  auto clip_total = torch::zeros({1}, iopt);
  auto part = torch::empty({S}, fopt);
  auto part_ratio = torch::empty({S}, fopt);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (nc > 0) {
    auto chunk_part = torch::empty({nc}, fopt);
    auto chunk_ratio = torch::empty({nc}, fopt);
    k31_mmrl_count_kernel<<<nc, kThreads, 0, stream>>>(
        labels.data_ptr<int32_t>(), cu.data_ptr<int32_t>(), cstart.data_ptr<int32_t>(), S,
        total.data_ptr<int32_t>());
    k31_mmrl_loss_kernel<<<nc, kThreads, 0, stream>>>(
        logp.data_ptr<float>(), old_logp.data_ptr<float>(), labels.data_ptr<int32_t>(),
        cu.data_ptr<int32_t>(), adv.data_ptr<float>(), cstart.data_ptr<int32_t>(),
        total.data_ptr<int32_t>(), S, static_cast<float>(clip_lo), static_cast<float>(clip_hi),
        dlogp.data_ptr<float>(), chunk_part.data_ptr<float>(), chunk_ratio.data_ptr<float>(),
        clip_total.data_ptr<int32_t>());
    k31_mmrl_seq_kernel<<<S, kThreads, 0, stream>>>(
        chunk_part.data_ptr<float>(), chunk_ratio.data_ptr<float>(), cstart.data_ptr<int32_t>(),
        part.data_ptr<float>(), part_ratio.data_ptr<float>());
  } else {
    dlogp.zero_();
    part.zero_();
    part_ratio.zero_();
  }
  k31_mmrl_fold_kernel<<<1, kThreads, 0, stream>>>(part.data_ptr<float>(), part_ratio.data_ptr<float>(),
                                            total.data_ptr<int32_t>(),
                                            clip_total.data_ptr<int32_t>(), S,
                                            loss.data_ptr<float>(), stats.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {loss, dlogp, stats};
}
