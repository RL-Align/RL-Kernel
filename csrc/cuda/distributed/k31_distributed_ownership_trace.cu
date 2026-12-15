// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 Distributed Ownership & Communication-Order Provenance CUDA Kernels
// (RFC #924 item 36).
//
// Provides high-bandwidth deterministic GPU provenance kernels:
//   1. k31_rank_slice_provenance_hash: 2-stage order-sensitive SplitMix64
//      streaming uint4 checksum + IEEE non-finite (NaN/Inf) guard for TP/PP/EP/CP/SP
//      tensor shards.
//   2. k31_ep_token_ownership_map: Maps routed expert IDs [T, K] (896 experts,
//      top-16) to EP owner ranks, computes per-EP dispatch counts, catches
//      out-of-range expert IDs fail-closed, and produces deterministic per-EP
//      routing provenance digests.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxEpWorld = 64;
constexpr int kHashBlocksMax = 512;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t combine_hash(uint64_t h, uint64_t v) {
    return splitmix64(h ^ splitmix64(v));
}

// Fast bitwise IEEE non-finite checks (all exponent bits = 1 -> NaN or Inf)
__device__ __forceinline__ uint32_t count_nonfinite_bf16_u32(uint32_t packed2) {
    uint32_t lo = packed2 & 0x7F80u;
    uint32_t hi = (packed2 >> 16) & 0x7F80u;
    return static_cast<uint32_t>(lo == 0x7F80u) + static_cast<uint32_t>(hi == 0x7F80u);
}

__device__ __forceinline__ uint32_t count_nonfinite_fp16_u32(uint32_t packed2) {
    uint32_t lo = packed2 & 0x7C00u;
    uint32_t hi = (packed2 >> 16) & 0x7C00u;
    return static_cast<uint32_t>(lo == 0x7C00u) + static_cast<uint32_t>(hi == 0x7C00u);
}

__device__ __forceinline__ uint32_t count_nonfinite_fp32_u32(uint32_t word) {
    return static_cast<uint32_t>((word & 0x7F800000u) == 0x7F800000u);
}

// SWAR fast-path non-finite check: 0 false negatives, exact slow-path count only if any NaN/Inf
template <int DTYPE_TAG>
__device__ __forceinline__ uint32_t check_nonfinite_u4(const uint4& v) {
    if constexpr (DTYPE_TAG == 0) {
        return 0u;
    } else if constexpr (DTYPE_TAG == 1) {
        const uint32_t m =
            (((v.x & 0x7F807F80u) + 0x00800080u) | ((v.y & 0x7F807F80u) + 0x00800080u) |
             ((v.z & 0x7F807F80u) + 0x00800080u) | ((v.w & 0x7F807F80u) + 0x00800080u)) &
            0x80008000u;
        if (m == 0u) {
            return 0u;
        }
        return count_nonfinite_bf16_u32(v.x) + count_nonfinite_bf16_u32(v.y) +
               count_nonfinite_bf16_u32(v.z) + count_nonfinite_bf16_u32(v.w);
    } else if constexpr (DTYPE_TAG == 2) {
        const uint32_t m =
            (((v.x & 0x7C007C00u) + 0x04000400u) | ((v.y & 0x7C007C00u) + 0x04000400u) |
             ((v.z & 0x7C007C00u) + 0x04000400u) | ((v.w & 0x7C007C00u) + 0x04000400u)) &
            0x80008000u;
        if (m == 0u) {
            return 0u;
        }
        return count_nonfinite_fp16_u32(v.x) + count_nonfinite_fp16_u32(v.y) +
               count_nonfinite_fp16_u32(v.z) + count_nonfinite_fp16_u32(v.w);
    } else {
        const uint32_t m =
            (((v.x & 0x7F800000u) + 0x00800000u) | ((v.y & 0x7F800000u) + 0x00800000u) |
             ((v.z & 0x7F800000u) + 0x00800000u) | ((v.w & 0x7F800000u) + 0x00800000u)) &
            0x80000000u;
        if (m == 0u) {
            return 0u;
        }
        return count_nonfinite_fp32_u32(v.x) + count_nonfinite_fp32_u32(v.y) +
               count_nonfinite_fp32_u32(v.z) + count_nonfinite_fp32_u32(v.w);
    }
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

// Fast order-sensitive, 1-bit-flip-sensitive 128-bit streaming mixer:
// Uses pure XOR + rotate + add (zero 64-bit IMUL in the inner loop -> saturates HBM3!),
// followed by full SplitMix64 finalizer at the end of each thread's stream.
template <int DTYPE_TAG>
__device__ __forceinline__ void mix_u4_lane(
    const uint4& v,
    uint64_t& acc_lo,
    uint64_t& acc_hi,
    uint64_t& nf_cnt) {
    const uint64_t w0 = (static_cast<uint64_t>(v.y) << 32) | static_cast<uint64_t>(v.x);
    const uint64_t w1 = (static_cast<uint64_t>(v.w) << 32) | static_cast<uint64_t>(v.z);
    acc_lo = rotl64(acc_lo ^ w0, 17) + w1 + 0x9E3779B97F4A7C15ULL;
    acc_hi = rotl64(acc_hi + w1, 29) ^ w0;
    if constexpr (DTYPE_TAG != 0) {
        nf_cnt += static_cast<uint64_t>(check_nonfinite_u4<DTYPE_TAG>(v));
    }
}

// Stage 1: Grid-strided 4x-unrolled uint4 streaming hash per block
template <int DTYPE_TAG>
__global__ void k31_slice_hash_stage1_kernel(
    const uint4* __restrict__ data_u4,
    const uint8_t* __restrict__ data_u8,
    int64_t n_vec,
    int64_t total_bytes,
    uint64_t salt,
    uint64_t* __restrict__ block_hashes,
    uint64_t* __restrict__ block_nf) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int64_t global_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;

    uint64_t a0 = splitmix64(salt ^ (static_cast<uint64_t>(bid) * 0xBF58476D1CE4E5B9ULL) ^ tid);
    uint64_t a1 = splitmix64(~salt ^ (static_cast<uint64_t>(tid) * 0x94D049BB133111EBULL) ^ bid);
    uint64_t b0 = splitmix64(a0 ^ 0x517CC1B727220A95ULL);
    uint64_t b1 = splitmix64(a1 ^ 0x2545F4914F6CDD1DULL);
    uint64_t nf_cnt = 0ULL;

    // 4x unrolled 128-bit streaming loop with dual independent accumulators for max ILP
    for (; idx + 3 * global_stride < n_vec; idx += 4 * global_stride) {
        const uint4 v0 = __ldg(data_u4 + idx);
        const uint4 v1 = __ldg(data_u4 + idx + global_stride);
        const uint4 v2 = __ldg(data_u4 + idx + 2 * global_stride);
        const uint4 v3 = __ldg(data_u4 + idx + 3 * global_stride);
        mix_u4_lane<DTYPE_TAG>(v0, a0, a1, nf_cnt);
        mix_u4_lane<DTYPE_TAG>(v1, b0, b1, nf_cnt);
        mix_u4_lane<DTYPE_TAG>(v2, a0, a1, nf_cnt);
        mix_u4_lane<DTYPE_TAG>(v3, b0, b1, nf_cnt);
    }

    for (; idx < n_vec; idx += global_stride) {
        const uint4 v = __ldg(data_u4 + idx);
        mix_u4_lane<DTYPE_TAG>(v, a0, a1, nf_cnt);
    }

    uint64_t acc_lo = combine_hash(a0, b0);
    uint64_t acc_hi = combine_hash(a1, b1);

    // Handle tail bytes (< 16 bytes) deterministically on block 0 thread 0
    if (bid == 0 && tid == 0) {
        const int64_t tail_start = n_vec * 16;
        if (tail_start < total_bytes) {
            uint64_t tail_lo = 0ULL;
            uint64_t tail_hi = 0ULL;
            for (int64_t b = tail_start; b < total_bytes; ++b) {
                const int shift = static_cast<int>((b - tail_start) & 7) * 8;
                const uint64_t byte_val = static_cast<uint64_t>(data_u8[b]) << shift;
                if (b - tail_start < 8) {
                    tail_lo |= byte_val;
                } else {
                    tail_hi |= byte_val;
                }
            }
            acc_lo = combine_hash(acc_lo, tail_lo ^ static_cast<uint64_t>(total_bytes));
            acc_hi = combine_hash(acc_hi, tail_hi);
            // Check tail elements for non-finite values
            if constexpr (DTYPE_TAG == 1) {
                for (int64_t b = tail_start; b + 1 < total_bytes; b += 2) {
                    uint16_t raw = static_cast<uint16_t>(data_u8[b]) |
                                   (static_cast<uint16_t>(data_u8[b + 1]) << 8);
                    if ((raw & 0x7F80u) == 0x7F80u) {
                        nf_cnt += 1ULL;
                    }
                }
            } else if constexpr (DTYPE_TAG == 2) {
                for (int64_t b = tail_start; b + 1 < total_bytes; b += 2) {
                    uint16_t raw = static_cast<uint16_t>(data_u8[b]) |
                                   (static_cast<uint16_t>(data_u8[b + 1]) << 8);
                    if ((raw & 0x7C00u) == 0x7C00u) {
                        nf_cnt += 1ULL;
                    }
                }
            } else if constexpr (DTYPE_TAG == 3) {
                for (int64_t b = tail_start; b + 3 < total_bytes; b += 4) {
                    uint32_t raw = static_cast<uint32_t>(data_u8[b]) |
                                   (static_cast<uint32_t>(data_u8[b + 1]) << 8) |
                                   (static_cast<uint32_t>(data_u8[b + 2]) << 16) |
                                   (static_cast<uint32_t>(data_u8[b + 3]) << 24);
                    if ((raw & 0x7F800000u) == 0x7F800000u) {
                        nf_cnt += 1ULL;
                    }
                }
            }
        }
    }

    __shared__ uint64_t s_hash[256];
    __shared__ uint64_t s_nf[256];
    s_hash[tid] = combine_hash(acc_lo, acc_hi);
    s_nf[tid] = nf_cnt;
    __syncthreads();

    // Deterministic fixed binary-tree reduction inside block
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_hash[tid] = combine_hash(s_hash[tid], s_hash[tid + offset]);
            s_nf[tid] += s_nf[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_hashes[bid] = s_hash[0];
        block_nf[bid] = s_nf[0];
    }
}

// Stage 2: Parallel deterministic order-sensitive binary-tree reduction over <= 512 blocks
__global__ void k31_slice_hash_stage2_kernel(
    const uint64_t* __restrict__ block_hashes,
    const uint64_t* __restrict__ block_nf,
    int64_t num_blocks,
    int64_t total_bytes,
    uint64_t salt,
    int64_t* __restrict__ out_digest,
    int64_t* __restrict__ out_nf) {
    __shared__ uint64_t s_h[256];
    __shared__ uint64_t s_nf[256];

    const int tid = threadIdx.x;
    uint64_t h = splitmix64(salt ^ static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL);
    uint64_t nf = 0ULL;

    if (tid < num_blocks) {
        h = combine_hash(h, block_hashes[tid]);
        nf += block_nf[tid];
    }
    if (tid + 256 < num_blocks) {
        h = combine_hash(h, block_hashes[tid + 256]);
        nf += block_nf[tid + 256];
    }
    s_h[tid] = h;
    s_nf[tid] = nf;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_h[tid] = combine_hash(s_h[tid], s_h[tid + offset]);
            s_nf[tid] += s_nf[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_digest[0] = static_cast<int64_t>(
            combine_hash(s_h[0], salt ^ static_cast<uint64_t>(total_bytes)));
        out_nf[0] = static_cast<int64_t>(s_nf[0]);
    }
}

// ---------------------------------------------------------------------------
// 2. k31_ep_token_ownership_map
// ---------------------------------------------------------------------------

__global__ void k31_ep_token_ownership_map_kernel(
    const int32_t* __restrict__ topk_ids,
    int64_t num_tokens,
    int64_t top_k,
    int64_t num_experts,
    int64_t ep_world,
    int32_t* __restrict__ out_owner_ranks,
    int32_t* __restrict__ out_local_expert_ids,
    int64_t* __restrict__ out_rank_counts,
    unsigned long long* __restrict__ out_rank_digests,
    unsigned long long* __restrict__ out_invalid_cnt) {
    __shared__ uint32_t s_counts[kMaxEpWorld];
    __shared__ uint64_t s_digests[kMaxEpWorld];

    for (int r = threadIdx.x; r < ep_world; r += blockDim.x) {
        s_counts[r] = 0u;
        s_digests[r] = 0ULL;
    }
    __syncthreads();

    const int64_t total = num_tokens * top_k;
    const int32_t experts_per_rank = static_cast<int32_t>(num_experts / ep_world);
    const int32_t num_exp_i32 = static_cast<int32_t>(num_experts);
    uint32_t local_invalid = 0u;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t eid = __ldg(topk_ids + idx);
        if (eid < 0 || eid >= num_exp_i32) {
            out_owner_ranks[idx] = -1;
            out_local_expert_ids[idx] = -1;
            local_invalid += 1u;
        } else {
            const int32_t owner = eid / experts_per_rank;
            const int32_t local_e = eid - owner * experts_per_rank;
            out_owner_ranks[idx] = owner;
            out_local_expert_ids[idx] = local_e;
            atomicAdd(&s_counts[owner], 1u);
            const uint64_t h = splitmix64(
                (static_cast<uint64_t>(idx) << 16) ^ static_cast<uint64_t>(eid));
            atomicXor(reinterpret_cast<unsigned long long*>(&s_digests[owner]),
                      static_cast<unsigned long long>(h));
        }
    }
    __syncthreads();

    for (int r = threadIdx.x; r < ep_world; r += blockDim.x) {
        if (s_counts[r] > 0u) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(out_rank_counts + r),
                static_cast<unsigned long long>(s_counts[r]));
            atomicXor(
                out_rank_digests + r,
                static_cast<unsigned long long>(s_digests[r]));
        }
    }

    if (local_invalid > 0u) {
        atomicAdd(out_invalid_cnt, static_cast<unsigned long long>(local_invalid));
    }
}

}  // namespace

std::vector<torch::Tensor> k31_rank_slice_provenance_hash(
    torch::Tensor tensor,
    int64_t salt) {
    TORCH_CHECK(tensor.is_cuda(), "tensor must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), "tensor must be contiguous");

    const c10::cuda::CUDAGuard guard(tensor.device());
    TORCH_CHECK(!tensor.is_floating_point() || tensor.scalar_type() == torch::kFloat32 ||
                tensor.scalar_type() == torch::kFloat16 || tensor.scalar_type() == torch::kBFloat16,
                "Unsupported floating dtype for non-finite audit");
    auto dev = tensor.device();
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto out_digest = torch::empty({1}, opts_i64);
    auto out_nf = torch::zeros({1}, opts_i64);

    const int64_t total_bytes = tensor.numel() * tensor.element_size();
    const uint64_t u_salt = static_cast<uint64_t>(salt);
    if (total_bytes == 0) {
        // Host deterministic empty hash
        uint64_t x = u_salt + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        out_digest.fill_(static_cast<int64_t>(x));
        return {out_digest, out_nf};
    }

    const bool ptr_aligned = (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0);
    // A contiguous storage-offset view can still be misaligned. Repack before uint4 loads.
    if (!ptr_aligned) tensor = tensor.clone();
    const int64_t n_vec = total_bytes / 16;

    // Fixed deterministic grid size (depends ONLY on total_bytes, never GPU launch timing)
    constexpr int kThreads = 256;
    int64_t num_blocks = 1;
    if (n_vec > 0) {
        num_blocks = (n_vec + kThreads * 4 - 1) / (kThreads * 4);
        if (num_blocks > kHashBlocksMax) {
            num_blocks = kHashBlocksMax;
        }
        if (num_blocks < 1) {
            num_blocks = 1;
        }
    }

    // Single compact allocation for both stage1 scratch and stage2 outputs
    auto block_buf = torch::empty({2, num_blocks}, opts_i64);
    auto out_pair = torch::empty({2}, opts_i64);

    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    const uint4* u4_ptr = reinterpret_cast<const uint4*>(tensor.data_ptr());
    const uint8_t* u8_ptr = reinterpret_cast<const uint8_t*>(tensor.data_ptr());
    uint64_t* bh_ptr = reinterpret_cast<uint64_t*>(block_buf.data_ptr<int64_t>());
    uint64_t* bnf_ptr = bh_ptr + num_blocks;

    if (tensor.scalar_type() == torch::kBFloat16) {
        k31_slice_hash_stage1_kernel<1><<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
            u4_ptr, u8_ptr, n_vec, total_bytes, u_salt, bh_ptr, bnf_ptr);
    } else if (tensor.scalar_type() == torch::kFloat16) {
        k31_slice_hash_stage1_kernel<2><<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
            u4_ptr, u8_ptr, n_vec, total_bytes, u_salt, bh_ptr, bnf_ptr);
    } else if (tensor.scalar_type() == torch::kFloat32) {
        k31_slice_hash_stage1_kernel<3><<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
            u4_ptr, u8_ptr, n_vec, total_bytes, u_salt, bh_ptr, bnf_ptr);
    } else {
        k31_slice_hash_stage1_kernel<0><<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
            u4_ptr, u8_ptr, n_vec, total_bytes, u_salt, bh_ptr, bnf_ptr);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int64_t* out_ptr = out_pair.data_ptr<int64_t>();
    k31_slice_hash_stage2_kernel<<<1, 256, 0, stream>>>(
        bh_ptr, bnf_ptr, num_blocks, total_bytes, u_salt,
        out_ptr, out_ptr + 1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_pair.slice(0, 0, 1), out_pair.slice(0, 1, 2)};
}

std::vector<torch::Tensor> k31_ep_token_ownership_map(
    torch::Tensor topk_ids,
    int64_t num_experts,
    int64_t ep_world) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous(), "topk_ids must be contiguous CUDA");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D [T, K]");
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(ep_world >= 1 && ep_world <= kMaxEpWorld, "ep_world must be in [1, 64]");
    TORCH_CHECK(num_experts > 0 && (num_experts % ep_world == 0),
                "num_experts must be divisible by ep_world");

    const int64_t num_tokens = topk_ids.size(0);
    const int64_t top_k = topk_ids.size(1);
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    auto dev = topk_ids.device();

    auto out_owners = torch::empty_like(topk_ids);
    auto out_local = torch::empty_like(topk_ids);
    auto out_counts = torch::zeros({ep_world}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto out_digests = torch::zeros({ep_world}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto out_invalid = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(dev));

    const int64_t total = num_tokens * top_k;
    if (total == 0) {
        return {out_owners, out_local, out_counts, out_digests, out_invalid};
    }

    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    constexpr int kThreads = 256;
    int64_t blocks = (total + kThreads * 4 - 1) / (kThreads * 4);
    if (blocks > 512) {
        blocks = 512;
    }
    if (blocks < 1) {
        blocks = 1;
    }

    k31_ep_token_ownership_map_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        num_tokens,
        top_k,
        num_experts,
        ep_world,
        out_owners.data_ptr<int32_t>(),
        out_local.data_ptr<int32_t>(),
        out_counts.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(out_digests.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(out_invalid.data_ptr<int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_owners, out_local, out_counts, out_digests, out_invalid};
}
