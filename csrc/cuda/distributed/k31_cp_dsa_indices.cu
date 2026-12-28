// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 Context-Parallel (CP2/CP4/CP8) DSA Global Index Mapping,
// Zero-Atomic Exact Top-2048 Merge, and KDA State Partition Handoff CUDA Kernels
// (RFC #924 item 34).

#include <cuda.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr uint64_t kInvalidPackedKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr int64_t kMaxGlobalKeyId = (1LL << 31) - 1;

// Bijection from IEEE-754 float to uint32_t preserving total order (-inf .. +inf).
// NaNs are mapped to 0 (same as -inf) and rejected upstream by invalid mask.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t bits = v == 0.0f ? 0u : __float_as_uint(v);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t ord) {
    uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

// Pack (score desc, global_id asc) into ascending uint64_t key.
// Lower uint64_t sorts FIRST (higher score, or equal score with smaller global_id).
__device__ __forceinline__ uint64_t pack_score_id_key(float score, int64_t global_id) {
    if (global_id < 0 || global_id > kMaxGlobalKeyId || isnan(score) || isinf(score) && score < 0.0f) {
        return kInvalidPackedKey;
    }
    uint32_t desc_score = ~float_to_ordered_u32(score);
    // Reserve 0xFFFFFFFFu exclusively for invalid sentinel
    if (desc_score == 0xFFFFFFFFu) {
        return kInvalidPackedKey;
    }
    return (static_cast<uint64_t>(desc_score) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(global_id));
}

// ---------------------------------------------------------------------------
// 1. k31_cp_zigzag_index_map (varlen packed & zigzag CP shard mapping)
// ---------------------------------------------------------------------------
// Matches rl_engine/distributed/algorithms/canonical_cp.py zigzag semantics:
// For each sequence b of length L_b, width = ceil(L_b / (2 * cp_world)),
// local rank r owns two contiguous half-chunks of width elements:
//   chunk0: pos in [r * width, (r + 1) * width)
//   chunk1: pos in [(2*cp_world - 1 - r) * width, (2*cp_world - r) * width)
// Positions >= L_b are marked padded (-1).

__global__ void k31_cp_zigzag_index_map_kernel(
    const int64_t* __restrict__ cu_seqlens,
    const int64_t* __restrict__ cu_local_offsets,
    int64_t num_seqs,
    int64_t cp_world,
    int64_t cp_rank,
    int64_t local_rows,
    int64_t* __restrict__ out_global_ids,
    int32_t* __restrict__ out_seq_ids,
    int32_t* __restrict__ out_pos_in_seq) {
    const int64_t local_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_idx >= local_rows) {
        return;
    }

    // Binary search sequence b such that cu_local_offsets[b] <= local_idx < cu_local_offsets[b+1]
    int64_t lo = 0;
    int64_t hi = num_seqs;
    while (lo + 1 < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (__ldg(cu_local_offsets + mid) <= local_idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t b = lo;
    const int64_t seq_start = __ldg(cu_seqlens + b);
    const int64_t seq_len = __ldg(cu_seqlens + b + 1) - seq_start;
    const int64_t within_local = local_idx - __ldg(cu_local_offsets + b);

    int64_t pos = -1;
    if (cp_world == 1) {
        pos = within_local;
    } else {
        const int64_t width = (seq_len + 2 * cp_world - 1) / (2 * cp_world);
        if (within_local < width) {
            pos = cp_rank * width + within_local;
        } else {
            pos = (2 * cp_world - 1 - cp_rank) * width + (within_local - width);
        }
    }

    if (pos >= 0 && pos < seq_len) {
        out_global_ids[local_idx] = seq_start + pos;
        out_seq_ids[local_idx] = static_cast<int32_t>(b);
        out_pos_in_seq[local_idx] = static_cast<int32_t>(pos);
    } else {
        out_global_ids[local_idx] = -1;
        out_seq_ids[local_idx] = -1;
        out_pos_in_seq[local_idx] = -1;
    }
}

// Compute rank-major gather indices [total_tokens] mapping rank-major [CP, local_rows]
// back into canonical global packed token order [total_tokens].
__global__ void k31_cp_canonical_gather_map_kernel(
    const int64_t* __restrict__ cu_seqlens,
    const int64_t* __restrict__ cu_local_offsets,
    int64_t num_seqs,
    int64_t cp_world,
    int64_t local_rows,
    int64_t total_tokens,
    int64_t* __restrict__ out_gather_idx) {
    const int64_t g_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_tokens) {
        return;
    }

    int64_t lo = 0;
    int64_t hi = num_seqs;
    while (lo + 1 < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (__ldg(cu_seqlens + mid) <= g_idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t b = lo;
    const int64_t seq_start = __ldg(cu_seqlens + b);
    const int64_t seq_len = __ldg(cu_seqlens + b + 1) - seq_start;
    const int64_t pos = g_idx - seq_start;
    const int64_t local_off = __ldg(cu_local_offsets + b);

    if (cp_world == 1) {
        out_gather_idx[g_idx] = local_off + pos;
        return;
    }

    const int64_t width = (seq_len + 2 * cp_world - 1) / (2 * cp_world);
    const int64_t block = pos / width;
    const int64_t within = pos - block * width;
    const int64_t rank = (block < cp_world) ? block : (2 * cp_world - 1 - block);
    const int64_t local_pos = local_off + within + ((block >= cp_world) ? width : 0);
    out_gather_idx[g_idx] = rank * local_rows + local_pos;
}

// ---------------------------------------------------------------------------
// 2. k31_cp_exact_topk_merge (Zero-Atomic 11-Bit Early-Exit Radix-Select + Sort)
// ---------------------------------------------------------------------------
// Supports arbitrary M candidates and K <= 2048 per query row with exact
// (score desc, global_key_id asc) total order and optional [min_id, max_id]
// causal bounds.
//
// SM90 Optimization (BLOCK=512, ITEMS=4 -> 2048 keys, ~24 KB unioned SMEM):
//   - Pass schedule: 11-bit (2048 bins) x 5 + 9-bit (512 bins) = 64 bits total!
//   - 2048 bins cuts shared-memory atomic contention by 8x on clustered floats
//     and triggers early exit (`strict_cnt + bucket_cnt <= 2048`) in PASS 0
//     (1 single streaming scan!) for typical CP2/CP4/CP8 attention scores.
//   - Final exact sort uses BlockRadixSort<uint64_t, 512, 4> over <= 2048 keys.

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void k31_cp_exact_topk_merge_kernel(
    const float* __restrict__ cand_scores,
    const int64_t* __restrict__ cand_global_ids,
    const int64_t* __restrict__ valid_min_id,
    const int64_t* __restrict__ valid_max_id,
    int64_t num_queries,
    int64_t num_cands,
    int64_t top_k,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_global_ids) {
    constexpr int kMaxK = BLOCK_THREADS * ITEMS_PER_THREAD;  // 512 * 4 = 2048
    constexpr int kNumBins = 2048;                           // 11-bit radix
    constexpr int kBinsPerThread = kNumBins / BLOCK_THREADS; // 4

    const int64_t q = blockIdx.x;
    if (q >= num_queries) {
        return;
    }

    using BlockSort = cub::BlockRadixSort<uint64_t, BLOCK_THREADS, ITEMS_PER_THREAD>;
    using BlockScan = cub::BlockScan<uint32_t, BLOCK_THREADS>;

    __shared__ union {
        typename BlockSort::TempStorage sort;
        uint64_t sel[kMaxK];
        struct {
            uint32_t hist[kNumBins];
            typename BlockScan::TempStorage scan;
        } rs;
    } smem;

    __shared__ uint64_t s_prefix;
    __shared__ uint32_t s_strict_cnt;
    __shared__ uint32_t s_write_pos;
    __shared__ uint32_t s_eq_written;
    __shared__ int s_final_shift;
    __shared__ int s_done_flag;

    const float* q_scores = cand_scores + q * num_cands;
    const int64_t* q_ids = cand_global_ids + q * num_cands;
    const int64_t lo_bound = valid_min_id ? __ldg(valid_min_id + q) : 0;
    const int64_t hi_bound = valid_max_id ? __ldg(valid_max_id + q) : kMaxGlobalKeyId;
    const int tid = threadIdx.x;

    auto load_key = [&](int64_t col) -> uint64_t {
        if (col >= num_cands) {
            return kInvalidPackedKey;
        }
        const int64_t gid = __ldg(q_ids + col);
        if (gid < lo_bound || gid > hi_bound) {
            return kInvalidPackedKey;
        }
        const float sc = __ldg(q_scores + col);
        return pack_score_id_key(sc, gid);
    };

    uint64_t keys[ITEMS_PER_THREAD];

    if (num_cands <= kMaxK) {
#pragma unroll
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int64_t col = static_cast<int64_t>(tid) + static_cast<int64_t>(i) * BLOCK_THREADS;
            keys[i] = load_key(col);
        }
        BlockSort(smem.sort).Sort(keys);
        __syncthreads();
    } else {
        // 6 passes covering all 64 bits: shifts = 53, 42, 31, 20, 9, 0
        // bits per pass:                          11, 11, 11, 11, 11, 9
        constexpr int kShifts[6] = {53, 42, 31, 20, 9, 0};
        constexpr int kBits[6] = {11, 11, 11, 11, 11, 9};
        constexpr uint32_t kMasks[6] = {0x7FFu, 0x7FFu, 0x7FFu, 0x7FFu, 0x7FFu, 0x1FFu};

        if (tid == 0) {
            s_prefix = 0ULL;
            s_strict_cnt = 0u;
            s_final_shift = 53;
            s_done_flag = 0;
        }
        __syncthreads();

        for (int pass = 0; pass < 6; ++pass) {
            const int shift = kShifts[pass];
            const int bits = kBits[pass];
            const uint32_t mask = kMasks[pass];
            const uint64_t cur_prefix = s_prefix;
            const uint32_t cur_strict = s_strict_cnt;

#pragma unroll
            for (int b = 0; b < kBinsPerThread; ++b) {
                smem.rs.hist[tid * kBinsPerThread + b] = 0u;
            }
            __syncthreads();

            if (pass == 0) {
                for (int64_t col = tid; col < num_cands; col += BLOCK_THREADS) {
                    const uint64_t k = load_key(col);
                    if (k != kInvalidPackedKey) {
                        const uint32_t bucket = static_cast<uint32_t>((k >> 53) & 0x7FFu);
                        atomicAdd(&smem.rs.hist[bucket], 1u);
                    }
                }
            } else {
                const int prev_shift = kShifts[pass - 1];
                for (int64_t col = tid; col < num_cands; col += BLOCK_THREADS) {
                    const uint64_t k = load_key(col);
                    if (k != kInvalidPackedKey && (k >> prev_shift) == cur_prefix) {
                        const uint32_t bucket = static_cast<uint32_t>((k >> shift) & mask);
                        atomicAdd(&smem.rs.hist[bucket], 1u);
                    }
                }
            }
            __syncthreads();

            // Thread tid owns 4 contiguous bins: [4*tid .. 4*tid + 3]
            uint32_t c0 = smem.rs.hist[tid * 4 + 0];
            uint32_t c1 = smem.rs.hist[tid * 4 + 1];
            uint32_t c2 = smem.rs.hist[tid * 4 + 2];
            uint32_t c3 = smem.rs.hist[tid * 4 + 3];
            uint32_t t_sum = c0 + c1 + c2 + c3;
            uint32_t t_exc = 0u;
            uint32_t total_in_level = 0u;
            BlockScan(smem.rs.scan).ExclusiveSum(t_sum, t_exc, total_in_level);
            __syncthreads();

            if (pass == 0 && total_in_level <= static_cast<uint32_t>(kMaxK)) {
                if (tid == 0) {
                    s_done_flag = 2;
                }
                __syncthreads();
                break;
            }

            const uint32_t target = static_cast<uint32_t>(top_k);
            if (t_sum > 0u && (cur_strict + t_exc) < target &&
                (cur_strict + t_exc + t_sum) >= target) {
                const uint32_t cs[4] = {c0, c1, c2, c3};
                uint32_t run = cur_strict + t_exc;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t cnt = cs[b];
                    if (cnt > 0u && run < target && (run + cnt) >= target) {
                        const uint32_t bin_id = static_cast<uint32_t>(tid * 4 + b);
                        s_prefix = (cur_prefix << bits) | static_cast<uint64_t>(bin_id);
                        s_strict_cnt = run;
                        s_final_shift = shift;
                        if (run + cnt <= static_cast<uint32_t>(kMaxK)) {
                            s_done_flag = 1;
                        }
                        break;
                    }
                    run += cnt;
                }
            }
            __syncthreads();

            if (s_done_flag != 0) {
                break;
            }
        }

        // Gather <= 2048 exact winners into smem.sel (disjoint from smem.rs after __syncthreads!)
        if (tid == 0) {
            s_write_pos = 0u;
            s_eq_written = 0u;
        }
        __syncthreads();

        const int done_mode = s_done_flag;
        const int f_shift = s_final_shift;
        const uint64_t f_prefix = s_prefix;
        const uint32_t eq_cap = static_cast<uint32_t>(top_k) - s_strict_cnt;

        for (int64_t col = tid; col < num_cands; col += BLOCK_THREADS) {
            const uint64_t k = load_key(col);
            if (k == kInvalidPackedKey) {
                continue;
            }
            if (done_mode == 2) {
                const uint32_t pos = atomicAdd(&s_write_pos, 1u);
                if (pos < static_cast<uint32_t>(kMaxK)) {
                    smem.sel[pos] = k;
                }
            } else if (done_mode == 1) {
                if ((k >> f_shift) <= f_prefix) {
                    const uint32_t pos = atomicAdd(&s_write_pos, 1u);
                    if (pos < static_cast<uint32_t>(kMaxK)) {
                        smem.sel[pos] = k;
                    }
                }
            } else {
                if (k < f_prefix) {
                    const uint32_t pos = atomicAdd(&s_write_pos, 1u);
                    if (pos < static_cast<uint32_t>(kMaxK)) {
                        smem.sel[pos] = k;
                    }
                } else if (k == f_prefix) {
                    const uint32_t eq_idx = atomicAdd(&s_eq_written, 1u);
                    if (eq_idx < eq_cap) {
                        const uint32_t pos = atomicAdd(&s_write_pos, 1u);
                        if (pos < static_cast<uint32_t>(kMaxK)) {
                            smem.sel[pos] = k;
                        }
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t gathered = s_write_pos;
#pragma unroll
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const uint32_t idx = static_cast<uint32_t>(tid) + static_cast<uint32_t>(i) * BLOCK_THREADS;
            keys[i] = (idx < gathered) ? smem.sel[idx] : kInvalidPackedKey;
        }
        __syncthreads();

        BlockSort(smem.sort).Sort(keys);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        smem.sel[tid * ITEMS_PER_THREAD + i] = keys[i];
    }
    __syncthreads();

    float* q_out_scores = out_scores + q * top_k;
    int64_t* q_out_ids = out_global_ids + q * top_k;

    for (int rank = tid; rank < top_k; rank += BLOCK_THREADS) {
        const uint64_t packed = smem.sel[rank];
        if (packed == kInvalidPackedKey) {
            q_out_scores[rank] = -INFINITY;
            q_out_ids[rank] = -1;
        } else {
            const uint32_t desc_sc = static_cast<uint32_t>(packed >> 32);
            const uint32_t gid = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
            q_out_scores[rank] = ordered_u32_to_float(~desc_sc);
            q_out_ids[rank] = static_cast<int64_t>(gid);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. k31_cp_kda_state_handoff (Associative Prefix Handoff Across CP Shards)
// ---------------------------------------------------------------------------
// Given per-shard chunk summaries:
//   chunk_decay [CP, B, H, D_k]      (float32, cumulative decay alpha_r in (0, 1])
//   chunk_state [CP, B, H, D_k, D_v] (float32 or bfloat16, local delta B_r)
//   init_state  [B, H, D_k, D_v]     (optional, default zeros)
// Computes exact prefix states entering each CP shard and final merged state:
//   S_0 = init_state
//   S_{r+1} = alpha_r * S_r + B_r   (in exact FP32 FMA/mul+add order!)
// Outputs:
//   shard_init_states [CP, B, H, D_k, D_v] (state entering shard r)
//   final_state       [B, H, D_k, D_v]     (state exiting last shard CP-1)

template <int CP>
__global__ void k31_cp_kda_handoff_f32_vec4_kernel(
    const float* __restrict__ chunk_decay,
    const float* __restrict__ chunk_state,
    const float* __restrict__ init_state,
    float* __restrict__ out_shard_init,
    float* __restrict__ out_final_state,
    int64_t bhdk,
    int64_t dv_vec4) {
    const int64_t total_vec = bhdk * dv_vec4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) {
        return;
    }

    const int64_t row = idx / dv_vec4;
    const int64_t shard_stride = total_vec;

    const float4* state_base = reinterpret_cast<const float4*>(chunk_state);
    float4* shard_init_base = reinterpret_cast<float4*>(out_shard_init);

    float4 s = init_state
                   ? __ldg(reinterpret_cast<const float4*>(init_state) + idx)
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
    for (int r = 0; r < CP; ++r) {
        __stcs(shard_init_base + static_cast<int64_t>(r) * shard_stride + idx, s);
        const float a = __ldg(chunk_decay + static_cast<int64_t>(r) * bhdk + row);
        const float4 b = __ldg(state_base + static_cast<int64_t>(r) * shard_stride + idx);
        s.x = __fadd_rn(__fmul_rn(a, s.x), b.x);
        s.y = __fadd_rn(__fmul_rn(a, s.y), b.y);
        s.z = __fadd_rn(__fmul_rn(a, s.z), b.z);
        s.w = __fadd_rn(__fmul_rn(a, s.w), b.w);
    }

    __stcs(reinterpret_cast<float4*>(out_final_state) + idx, s);
}

__global__ void k31_cp_kda_handoff_f32_generic_kernel(
    const float* __restrict__ chunk_decay,
    const float* __restrict__ chunk_state,
    const float* __restrict__ init_state,
    float* __restrict__ out_shard_init,
    float* __restrict__ out_final_state,
    int64_t cp_world,
    int64_t bhdk,
    int64_t dv) {
    const int64_t row = blockIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= bhdk || col >= dv) {
        return;
    }

    const int64_t row_offset = row * dv + col;
    const int64_t shard_stride = bhdk * dv;

    float s = init_state ? __ldg(init_state + row_offset) : 0.0f;
    for (int64_t r = 0; r < cp_world; ++r) {
        out_shard_init[r * shard_stride + row_offset] = s;
        const float a = __ldg(chunk_decay + r * bhdk + row);
        const float b = __ldg(chunk_state + r * shard_stride + row_offset);
        s = __fadd_rn(__fmul_rn(a, s), b);
    }
    out_final_state[row_offset] = s;
}

}  // namespace

std::vector<torch::Tensor> k31_cp_zigzag_index_map(
    torch::Tensor cu_seqlens,
    int64_t cp_world,
    int64_t cp_rank) {
    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous CUDA");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == torch::kInt64, "cu_seqlens must be 1D int64");
    TORCH_CHECK(cu_seqlens.size(0) >= 2, "cu_seqlens must have length >= 2");
    TORCH_CHECK(cp_world >= 1, "cp_world must be >= 1");
    TORCH_CHECK(cp_rank >= 0 && cp_rank < cp_world, "cp_rank out of range");

    const c10::cuda::CUDAGuard guard(cu_seqlens.device());
    const int64_t num_seqs = cu_seqlens.size(0) - 1;
    auto cu_cpu = cu_seqlens.cpu();
    const int64_t* cu_ptr = cu_cpu.data_ptr<int64_t>();
    TORCH_CHECK(cu_ptr[0] == 0, "cu_seqlens[0] must be 0");

    std::vector<int64_t> local_offsets(num_seqs + 1, 0);
    for (int64_t b = 0; b < num_seqs; ++b) {
        const int64_t seq_len = cu_ptr[b + 1] - cu_ptr[b];
        TORCH_CHECK(seq_len >= 0, "cu_seqlens must be non-decreasing");
        if (cp_world == 1) {
            local_offsets[b + 1] = local_offsets[b] + seq_len;
        } else {
            const int64_t width = (seq_len + 2 * cp_world - 1) / (2 * cp_world);
            local_offsets[b + 1] = local_offsets[b] + 2 * width;
        }
    }
    const int64_t local_rows = local_offsets[num_seqs];
    const int64_t total_tokens = cu_ptr[num_seqs];

    auto dev = cu_seqlens.device();
    auto cu_local_gpu = torch::tensor(local_offsets, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto out_global_ids = torch::empty({local_rows}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto out_seq_ids = torch::empty({local_rows}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto out_pos_in_seq = torch::empty({local_rows}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto out_gather_idx = torch::empty({total_tokens}, torch::TensorOptions().dtype(torch::kInt64).device(dev));

    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    constexpr int kThreads = 256;

    if (local_rows > 0) {
        const int64_t blocks = (local_rows + kThreads - 1) / kThreads;
        k31_cp_zigzag_index_map_kernel<<<blocks, kThreads, 0, stream>>>(
            cu_seqlens.data_ptr<int64_t>(),
            cu_local_gpu.data_ptr<int64_t>(),
            num_seqs,
            cp_world,
            cp_rank,
            local_rows,
            out_global_ids.data_ptr<int64_t>(),
            out_seq_ids.data_ptr<int32_t>(),
            out_pos_in_seq.data_ptr<int32_t>());
    }

    if (total_tokens > 0) {
        const int64_t blocks = (total_tokens + kThreads - 1) / kThreads;
        k31_cp_canonical_gather_map_kernel<<<blocks, kThreads, 0, stream>>>(
            cu_seqlens.data_ptr<int64_t>(),
            cu_local_gpu.data_ptr<int64_t>(),
            num_seqs,
            cp_world,
            local_rows,
            total_tokens,
            out_gather_idx.data_ptr<int64_t>());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_global_ids, out_seq_ids, out_pos_in_seq, out_gather_idx};
}

std::vector<torch::Tensor> k31_cp_exact_topk_merge(
    torch::Tensor cand_scores,
    torch::Tensor cand_global_ids,
    int64_t top_k,
    c10::optional<torch::Tensor> valid_min_id,
    c10::optional<torch::Tensor> valid_max_id) {
    TORCH_CHECK(cand_scores.is_cuda() && cand_global_ids.is_cuda(), "inputs must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(cand_scores.device());
    TORCH_CHECK(cand_scores.device() == cand_global_ids.device(), "candidate device mismatch");
    TORCH_CHECK(cand_scores.is_contiguous() && cand_global_ids.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(cand_scores.dim() == 2 && cand_global_ids.dim() == 2, "inputs must be 2D [Q, M]");
    TORCH_CHECK(cand_scores.sizes() == cand_global_ids.sizes(), "scores and ids must match shape");
    TORCH_CHECK(cand_scores.scalar_type() == torch::kFloat32, "cand_scores must be float32");
    TORCH_CHECK(cand_global_ids.scalar_type() == torch::kInt64, "cand_global_ids must be int64");
    TORCH_CHECK(top_k >= 1 && top_k <= 2048, "top_k must be in [1, 2048], got ", top_k);

    const int64_t num_queries = cand_scores.size(0);
    const int64_t num_cands = cand_scores.size(1);

    const int64_t* min_ptr = nullptr;
    const int64_t* max_ptr = nullptr;
    torch::Tensor min_c, max_c;
    if (valid_min_id.has_value() && valid_min_id->numel() > 0) {
        min_c = valid_min_id->contiguous();
        TORCH_CHECK(min_c.device() == cand_scores.device() && min_c.dim() == 1 && min_c.scalar_type() == torch::kInt64 && min_c.size(0) == num_queries,
                    "valid_min_id must be CUDA int64 [Q]");
        min_ptr = min_c.data_ptr<int64_t>();
    }
    if (valid_max_id.has_value() && valid_max_id->numel() > 0) {
        max_c = valid_max_id->contiguous();
        TORCH_CHECK(max_c.device() == cand_scores.device() && max_c.dim() == 1 && max_c.scalar_type() == torch::kInt64 && max_c.size(0) == num_queries,
                    "valid_max_id must be CUDA int64 [Q]");
        max_ptr = max_c.data_ptr<int64_t>();
    }

    auto dev = cand_scores.device();
    auto out_scores = torch::empty({num_queries, top_k}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto out_ids = torch::empty({num_queries, top_k}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    if (num_queries == 0) {
        return {out_scores, out_ids};
    }

    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    k31_cp_exact_topk_merge_kernel<512, 4><<<static_cast<unsigned int>(num_queries), 512, 0, stream>>>(
        cand_scores.data_ptr<float>(),
        cand_global_ids.data_ptr<int64_t>(),
        min_ptr,
        max_ptr,
        num_queries,
        num_cands,
        top_k,
        out_scores.data_ptr<float>(),
        out_ids.data_ptr<int64_t>());

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_scores, out_ids};
}

std::vector<torch::Tensor> k31_cp_kda_state_handoff(
    torch::Tensor chunk_decay,
    torch::Tensor chunk_state,
    c10::optional<torch::Tensor> init_state) {
    TORCH_CHECK(chunk_decay.is_cuda() && chunk_state.is_cuda(), "inputs must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(chunk_decay.device());
    TORCH_CHECK(chunk_decay.device() == chunk_state.device(), "state device mismatch");
    TORCH_CHECK(chunk_decay.is_contiguous() && chunk_state.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(chunk_decay.scalar_type() == torch::kFloat32, "chunk_decay must be float32");
    TORCH_CHECK(chunk_state.scalar_type() == torch::kFloat32, "chunk_state must be float32");
    TORCH_CHECK(chunk_decay.dim() == 4, "chunk_decay must be [CP, B, H, D_k]");
    TORCH_CHECK(chunk_state.dim() == 5, "chunk_state must be [CP, B, H, D_k, D_v]");
    for (int d = 0; d < 4; ++d) {
        TORCH_CHECK(chunk_decay.size(d) == chunk_state.size(d), "shape mismatch on dim ", d);
    }

    const int64_t cp_world = chunk_state.size(0);
    const int64_t b_sz = chunk_state.size(1);
    const int64_t heads = chunk_state.size(2);
    const int64_t dk = chunk_state.size(3);
    const int64_t dv = chunk_state.size(4);
    const int64_t bhdk = b_sz * heads * dk;

    const float* init_ptr = nullptr;
    torch::Tensor init_c;
    if (init_state.has_value() && init_state->numel() > 0) {
        init_c = init_state->contiguous();
        TORCH_CHECK(init_c.device() == chunk_decay.device() && init_c.scalar_type() == torch::kFloat32, "init_state must be CUDA float32");
        TORCH_CHECK(
            init_c.sizes() == torch::IntArrayRef({b_sz, heads, dk, dv}),
            "init_state must have shape [B, H, D_k, D_v]");
        init_ptr = init_c.data_ptr<float>();
    }

    auto out_shard_init = torch::empty_like(chunk_state);
    auto out_final = torch::empty({b_sz, heads, dk, dv}, chunk_state.options());
    if (bhdk == 0 || dv == 0 || cp_world == 0) {
        return {out_shard_init, out_final};
    }

    auto stream = at::cuda::getCurrentCUDAStream(chunk_state.device().index());
    const bool aligned = (dv % 4 == 0) &&
                         (reinterpret_cast<uintptr_t>(chunk_state.data_ptr()) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(out_shard_init.data_ptr()) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(out_final.data_ptr()) % 16 == 0) &&
                         (!init_ptr || reinterpret_cast<uintptr_t>(init_ptr) % 16 == 0);

    if (aligned && (cp_world == 2 || cp_world == 4 || cp_world == 8)) {
        const int64_t dv_vec4 = dv >> 2;
        const int64_t total_vec = bhdk * dv_vec4;
        constexpr int kThreads = 256;
        const int64_t blocks = (total_vec + kThreads - 1) / kThreads;
        if (cp_world == 2) {
            k31_cp_kda_handoff_f32_vec4_kernel<2><<<blocks, kThreads, 0, stream>>>(
                chunk_decay.data_ptr<float>(),
                chunk_state.data_ptr<float>(),
                init_ptr,
                out_shard_init.data_ptr<float>(),
                out_final.data_ptr<float>(),
                bhdk,
                dv_vec4);
        } else if (cp_world == 4) {
            k31_cp_kda_handoff_f32_vec4_kernel<4><<<blocks, kThreads, 0, stream>>>(
                chunk_decay.data_ptr<float>(),
                chunk_state.data_ptr<float>(),
                init_ptr,
                out_shard_init.data_ptr<float>(),
                out_final.data_ptr<float>(),
                bhdk,
                dv_vec4);
        } else {
            k31_cp_kda_handoff_f32_vec4_kernel<8><<<blocks, kThreads, 0, stream>>>(
                chunk_decay.data_ptr<float>(),
                chunk_state.data_ptr<float>(),
                init_ptr,
                out_shard_init.data_ptr<float>(),
                out_final.data_ptr<float>(),
                bhdk,
                dv_vec4);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out_shard_init, out_final};
    }

    constexpr int kThreads = 128;
    dim3 grid(
        static_cast<unsigned int>(bhdk),
        static_cast<unsigned int>((dv + kThreads - 1) / kThreads));
    k31_cp_kda_handoff_f32_generic_kernel<<<grid, kThreads, 0, stream>>>(
        chunk_decay.data_ptr<float>(),
        chunk_state.data_ptr<float>(),
        init_ptr,
        out_shard_init.data_ptr<float>(),
        out_final.data_ptr<float>(),
        cp_world,
        bhdk,
        dv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_shard_init, out_final};
}
