// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kMaxDeterministicWorldSize = 8;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;
constexpr int kStagingFrames = 3;
constexpr int kFusedStagingSlots = 2;
constexpr int64_t kSequenceHeaderBytes = 4 * sizeof(uint64_t);
// Small tensor collectives are launch-bound. Keep the existing DMA path for
// larger transfers, where replacing cudaMemcpyAsync with a one-block copy
// would reduce bandwidth and hurt overlap.
constexpr int64_t kSingleBlockFastPathMaxBytes = 256 * 1024;
// A one-block all-gather copies the whole gathered output from peer memory, so
// its cost grows with the output while the multi-block path stays near its
// launch floor. On B200 (2 and 8 ranks) the two cross at about a 64 KiB output.
constexpr int64_t kAllGatherSingleBlockMaxBytes = 64 * 1024;
// The trace's hot grid=64 collectives are dominated by asymmetric remote
// reads. Reduce medium payloads once on logical rank 0 and distribute the
// canonical result, while leaving true large transfers on the established
// parallel path.
constexpr int64_t kOwnerReduceMaxBytes = 4 * 1024 * 1024;
// Large fused all-reduces default to the two-shot schedule on TP >= 4, where
// it halves the remote reads of the one-shot schedule (2 (W - 1) / W instead
// of W - 1 payloads per rank). Below this size its extra handshake (about
// 20 us) costs more than the saved bandwidth: on 4 x B200 the schedules tie at
// 8 MiB and two-shot wins from 16 MiB (1.63x at 128 MiB). TP 2 reads the same
// bytes either way.
constexpr int64_t kTwoShotDefaultMinBytes = 8 * 1024 * 1024;
constexpr int kTwoShotDefaultMinWorldSize = 4;
// Byte offset of the per-rank "reduced" sequence in the frame-0 header
// (stage, done and fused-next sequences occupy the first three words).
constexpr int64_t kReducedSequenceOffsetBytes = 3 * sizeof(uint64_t);

struct PeerPointers {
  const void* values[kMaxDeterministicWorldSize];
  const uint64_t* stage_sequences[kMaxDeterministicWorldSize];
  const uint64_t* done_sequences[kMaxDeterministicWorldSize];
};

struct FusedPeerPointers {
  PeerPointers slots[kFusedStagingSlots];
};

#if defined(__HIP_PLATFORM_AMD__)
using nv_bfloat16 = __hip_bfloat16;
using nv_bfloat162 = __hip_bfloat162;
constexpr auto kPointerRangeStartAttribute =
    HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR;
constexpr auto kPointerRangeSizeAttribute = HIP_POINTER_ATTRIBUTE_RANGE_SIZE;
#else
constexpr auto kPointerRangeStartAttribute =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;
constexpr auto kPointerRangeSizeAttribute = CU_POINTER_ATTRIBUTE_RANGE_SIZE;
#endif

bool is_supported_world_size(int64_t world_size) {
  return world_size == 1 || world_size == 2 || world_size == 4 || world_size == 8;
}

__device__ __forceinline__ uint64_t load_acquire_system(
    const uint64_t* address) {
#if defined(__HIP_PLATFORM_AMD__)
  return __hip_atomic_load(
      address, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
  uint64_t value;
  asm volatile(
      "ld.acquire.sys.global.u64 %0, [%1];"
      : "=l"(value)
      : "l"(address)
      : "memory");
  return value;
#endif
}

__device__ __forceinline__ void store_release_system(
    uint64_t* address,
    uint64_t value) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_atomic_store(
      address, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
  asm volatile(
      "st.release.sys.global.u64 [%0], %1;"
      :
      : "l"(address), "l"(value)
      : "memory");
#endif
}

__device__ __forceinline__ void device_relax() {
#if defined(__HIP_PLATFORM_AMD__)
  __builtin_amdgcn_s_sleep(1);
#else
  __nanosleep(64);
#endif
}

__global__ void wait_for_previous_done_kernel(
    PeerPointers peers,
    int world_size,
    const uint64_t* local_stage_sequence) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const uint64_t sequence = load_acquire_system(local_stage_sequence);
  for (int peer = 0; peer < world_size; ++peer) {
    while (load_acquire_system(peers.done_sequences[peer]) < sequence) {
      device_relax();
    }
  }
}

__global__ void publish_next_stage_sequence_kernel(uint64_t* stage_sequence) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const uint64_t current = load_acquire_system(stage_sequence);
  store_release_system(stage_sequence, current + 1);
}

__global__ void wait_for_staged_peers_kernel(
    PeerPointers peers,
    int world_size,
    const uint64_t* local_stage_sequence) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const uint64_t sequence = load_acquire_system(local_stage_sequence);
  for (int peer = 0; peer < world_size; ++peer) {
    while (load_acquire_system(peers.stage_sequences[peer]) < sequence) {
      device_relax();
    }
  }
}

__global__ void publish_done_sequence_kernel(
    uint64_t* done_sequence,
    const uint64_t* stage_sequence) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  store_release_system(done_sequence, load_acquire_system(stage_sequence));
}

__global__ void wait_for_owner_done_kernel(
    PeerPointers peers,
    const uint64_t* local_stage_sequence) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const uint64_t sequence = load_acquire_system(local_stage_sequence);
  while (load_acquire_system(peers.done_sequences[0]) < sequence) {
    device_relax();
  }
}

__device__ __forceinline__ void wait_for_stage_sequence(
    const PeerPointers& peers,
    int world_size,
    const uint64_t* local_stage_sequence) {
  const uint64_t sequence = load_acquire_system(local_stage_sequence);
  for (int peer = 0; peer < world_size; ++peer) {
    while (load_acquire_system(peers.stage_sequences[peer]) < sequence) {
      device_relax();
    }
  }
}

// The launch-bound path keeps the protocol and the payload operation in one
// block. It is used only for small messages, where the copy cost is negligible
// compared with two extra control-kernel launches.
__global__ void stage_payload_fast_kernel(
    PeerPointers peers,
    int world_size,
    uint64_t* local_stage_sequence,
    const uint8_t* input,
    uint8_t* payload,
    int64_t input_bytes) {
  if (threadIdx.x == 0) {
    const uint64_t sequence = load_acquire_system(local_stage_sequence);
    for (int peer = 0; peer < world_size; ++peer) {
      while (load_acquire_system(peers.done_sequences[peer]) < sequence) {
        device_relax();
      }
    }
  }
  __syncthreads();

  if (((reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(payload) |
        static_cast<uintptr_t>(input_bytes)) & 15u) == 0u) {
    const auto* source = reinterpret_cast<const uint4*>(input);
    auto* destination = reinterpret_cast<uint4*>(payload);
    const int64_t vector_count = input_bytes / sizeof(uint4);
    for (int64_t index = threadIdx.x; index < vector_count; index += blockDim.x) {
      destination[index] = source[index];
    }
  } else {
    for (int64_t index = threadIdx.x; index < input_bytes; index += blockDim.x) {
      payload[index] = input[index];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_stage_sequence,
        load_acquire_system(local_stage_sequence) + 1);
  }
}

template <typename T, int WorldSize>
__device__ __forceinline__ T fixed_tree_reduce(
    const PeerPointers& peers,
    int64_t index);

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
template <int WorldSize>
__device__ __forceinline__ nv_bfloat162 fixed_tree_reduce_bf16x2(
    const PeerPointers& peers,
    int64_t pair_index);
#endif

template <typename T, int WorldSize>
__global__ void deterministic_all_reduce_fast_kernel(
    PeerPointers peers,
    const uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t element_count) {
  if (threadIdx.x == 0) {
    wait_for_stage_sequence(peers, WorldSize, local_stage_sequence);
  }
  __syncthreads();

  if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    const int64_t pair_count = (reinterpret_cast<uintptr_t>(output) & 3u) == 0u
        ? element_count / 2 : 0;
    auto* pair_output = reinterpret_cast<nv_bfloat162*>(output);
    for (int64_t pair_index = threadIdx.x;
         pair_index < pair_count;
         pair_index += blockDim.x) {
      pair_output[pair_index] =
          fixed_tree_reduce_bf16x2<WorldSize>(peers, pair_index);
    }
    for (int64_t i = pair_count * 2 + threadIdx.x; i < element_count; i += blockDim.x) {
      output[i] = fixed_tree_reduce<nv_bfloat16, WorldSize>(peers, i);
    }
#endif
  } else {
    for (int64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
      output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_done_sequence,
        load_acquire_system(local_stage_sequence));
  }
}

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
__device__ __forceinline__ uint4 add_bf16x8(uint4 a, uint4 b) {
  uint4 result;
  const auto* ap = reinterpret_cast<const nv_bfloat162*>(&a);
  const auto* bp = reinterpret_cast<const nv_bfloat162*>(&b);
  auto* rp = reinterpret_cast<nv_bfloat162*>(&result);
#pragma unroll
  for (int i = 0; i < 4; ++i) rp[i] = __hadd2(ap[i], bp[i]);
  return result;
}

template <int WorldSize>
__device__ __forceinline__ uint4 fixed_tree_reduce_bf16x8(
    const PeerPointers& peers, int64_t index) {
  const uint4 v0 = static_cast<const uint4*>(peers.values[0])[index];
  if constexpr (WorldSize == 1) {
    return v0;
  } else {
    const uint4 v1 = static_cast<const uint4*>(peers.values[1])[index];
    const uint4 s01 = add_bf16x8(v0, v1);
    if constexpr (WorldSize == 2) {
      return s01;
    } else {
      const uint4 v2 = static_cast<const uint4*>(peers.values[2])[index];
      const uint4 v3 = static_cast<const uint4*>(peers.values[3])[index];
      const uint4 s03 = add_bf16x8(s01, add_bf16x8(v2, v3));
      if constexpr (WorldSize == 4) {
        return s03;
      } else {
        const uint4 v4 = static_cast<const uint4*>(peers.values[4])[index];
        const uint4 v5 = static_cast<const uint4*>(peers.values[5])[index];
        const uint4 v6 = static_cast<const uint4*>(peers.values[6])[index];
        const uint4 v7 = static_cast<const uint4*>(peers.values[7])[index];
        return add_bf16x8(s03, add_bf16x8(add_bf16x8(v4, v5), add_bf16x8(v6, v7)));
      }
    }
  }
}
#endif

// Preserve the graph-safe single-slot protocol while removing the launch
// boundary between staging and reduction. The sequence and fixed-tree order
// are identical to stage_payload_fast_kernel followed by
// deterministic_all_reduce_fast_kernel.
template <typename T, int WorldSize>
__global__ void deterministic_all_reduce_graph_safe_fused_fast_kernel(
    PeerPointers peers,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    const uint8_t* input,
    uint8_t* payload,
    T* output,
    int64_t element_count,
    int64_t input_bytes) {
  __shared__ uint64_t operation_sequence;
  if (threadIdx.x == 0) {
    operation_sequence = load_acquire_system(local_stage_sequence) + 1;
  }
  __syncthreads();
  // Poll independent peers concurrently. The block barrier still requires
  // every peer to retire its previous use before any payload is overwritten.
  if (threadIdx.x < WorldSize) {
    while (load_acquire_system(peers.done_sequences[threadIdx.x]) < operation_sequence - 1) {
      device_relax();
    }
  }
  __syncthreads();

  if (((reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(payload) |
        static_cast<uintptr_t>(input_bytes)) & 15u) == 0u) {
    const auto* source = reinterpret_cast<const uint4*>(input);
    auto* destination = reinterpret_cast<uint4*>(payload);
    const int64_t vector_count = input_bytes / sizeof(uint4);
    for (int64_t index = threadIdx.x; index < vector_count; index += blockDim.x) {
      destination[index] = source[index];
    }
  } else {
    for (int64_t index = threadIdx.x; index < input_bytes; index += blockDim.x) {
      payload[index] = input[index];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(local_stage_sequence, operation_sequence);
  }
  __syncthreads();
  if (threadIdx.x < WorldSize) {
    while (load_acquire_system(peers.stage_sequences[threadIdx.x]) < operation_sequence) {
      device_relax();
    }
  }
  __syncthreads();

  if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    // Wide remote loads expose independent elements; every element still
    // follows the same BF16 binary tree. Preserve the scalar-aligned tail.
    const bool aligned_output = (reinterpret_cast<uintptr_t>(output) & 15u) == 0u;
    const int64_t vector_count = aligned_output ? element_count / 8 : 0;
    auto* vector_output = reinterpret_cast<uint4*>(output);
    for (int64_t i = threadIdx.x; i < vector_count; i += blockDim.x) {
      vector_output[i] = fixed_tree_reduce_bf16x8<WorldSize>(peers, i);
    }
    const int64_t pair_count = (reinterpret_cast<uintptr_t>(output) & 3u) == 0u
        ? element_count / 2 : 0;
    auto* pair_output = reinterpret_cast<nv_bfloat162*>(output);
    for (int64_t pair_index = vector_count * 4 + threadIdx.x;
         pair_index < pair_count;
         pair_index += blockDim.x) {
      pair_output[pair_index] =
          fixed_tree_reduce_bf16x2<WorldSize>(peers, pair_index);
    }
    for (int64_t i = pair_count * 2 + threadIdx.x; i < element_count; i += blockDim.x) {
      output[i] = fixed_tree_reduce<nv_bfloat16, WorldSize>(peers, i);
    }
#endif
  } else {
    for (int64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
      output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_done_sequence,
        load_acquire_system(local_stage_sequence));
  }
}

// The caller has already written the GEMM result into this rank's IPC
// payload. Publish those bytes and run the same fixed tree without copying
// them through an intermediate tensor.
template <typename T, int WorldSize>
__global__ void deterministic_all_reduce_staged_fast_kernel(
    PeerPointers peers,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t element_count) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_stage_sequence,
        load_acquire_system(local_stage_sequence) + 1);
    wait_for_stage_sequence(peers, WorldSize, local_stage_sequence);
  }
  __syncthreads();

  if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    const int64_t pair_count = (reinterpret_cast<uintptr_t>(output) & 3u) == 0u
        ? element_count / 2 : 0;
    auto* pair_output = reinterpret_cast<nv_bfloat162*>(output);
    for (int64_t pair_index = threadIdx.x;
         pair_index < pair_count;
         pair_index += blockDim.x) {
      pair_output[pair_index] =
          fixed_tree_reduce_bf16x2<WorldSize>(peers, pair_index);
    }
    for (int64_t i = pair_count * 2 + threadIdx.x; i < element_count; i += blockDim.x) {
      output[i] = fixed_tree_reduce<nv_bfloat16, WorldSize>(peers, i);
    }
#endif
  } else {
    for (int64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
      output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_done_sequence,
        load_acquire_system(local_stage_sequence));
  }
}

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
template <int WorldSize>
__device__ __forceinline__ nv_bfloat162 fixed_tree_reduce_bf16x2(
    const PeerPointers& peers,
    int64_t pair_index) {
  const auto* rank0 = static_cast<const nv_bfloat162*>(peers.values[0]);
  if constexpr (WorldSize == 1) {
    return rank0[pair_index];
  } else {
    const auto* rank1 = static_cast<const nv_bfloat162*>(peers.values[1]);
    const nv_bfloat162 sum01 = __hadd2(rank0[pair_index], rank1[pair_index]);
    if constexpr (WorldSize == 2) {
      return sum01;
    } else {
      const auto* rank2 = static_cast<const nv_bfloat162*>(peers.values[2]);
      const auto* rank3 = static_cast<const nv_bfloat162*>(peers.values[3]);
      const nv_bfloat162 sum23 = __hadd2(rank2[pair_index], rank3[pair_index]);
      const nv_bfloat162 sum03 = __hadd2(sum01, sum23);
      if constexpr (WorldSize == 4) {
        return sum03;
      } else {
        const auto* rank4 = static_cast<const nv_bfloat162*>(peers.values[4]);
        const auto* rank5 = static_cast<const nv_bfloat162*>(peers.values[5]);
        const auto* rank6 = static_cast<const nv_bfloat162*>(peers.values[6]);
        const auto* rank7 = static_cast<const nv_bfloat162*>(peers.values[7]);
        const nv_bfloat162 sum45 = __hadd2(rank4[pair_index], rank5[pair_index]);
        const nv_bfloat162 sum67 = __hadd2(rank6[pair_index], rank7[pair_index]);
        const nv_bfloat162 sum47 = __hadd2(sum45, sum67);
        return __hadd2(sum03, sum47);
      }
    }
  }
}
#endif

// Fuse the small-message stage and fixed-tree reduction into one launch. Two
// IPC payload slots let a faster rank publish operation N+1 while a peer is
// still retiring N; a slot is only reused after every peer has completed its
// prior use. The canonical reduction order itself is unchanged.
template <typename T, int WorldSize>
__global__ void deterministic_all_reduce_fused_fast_kernel(
    FusedPeerPointers peer_slots,
    uint64_t* local_next_sequence,
    int rank,
    const uint8_t* input,
    T* output,
    int64_t element_count,
    int64_t input_bytes) {
  __shared__ uint64_t sequence;
  __shared__ int slot;
  if (threadIdx.x == 0) {
    sequence = load_acquire_system(local_next_sequence) + 1;
    slot = static_cast<int>(sequence & 1u);
    if (sequence > kFusedStagingSlots) {
      const uint64_t reuse_after = sequence - kFusedStagingSlots;
      const PeerPointers& reuse_peers = peer_slots.slots[slot];
      for (int peer = 0; peer < WorldSize; ++peer) {
        while (load_acquire_system(reuse_peers.done_sequences[peer]) <
               reuse_after) {
          device_relax();
        }
      }
    }
  }
  __syncthreads();

  const PeerPointers peers = peer_slots.slots[slot];
  auto* payload = const_cast<uint8_t*>(
      static_cast<const uint8_t*>(peers.values[rank]));

  if (((reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(payload) |
        static_cast<uintptr_t>(input_bytes)) & 15u) == 0u) {
    const auto* source = reinterpret_cast<const uint4*>(input);
    auto* destination = reinterpret_cast<uint4*>(payload);
    const int64_t vector_count = input_bytes / sizeof(uint4);
    for (int64_t index = threadIdx.x; index < vector_count; index += blockDim.x) {
      destination[index] = source[index];
    }
  } else {
    for (int64_t index = threadIdx.x; index < input_bytes; index += blockDim.x) {
      payload[index] = input[index];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        const_cast<uint64_t*>(peers.stage_sequences[rank]), sequence);
    for (int peer = 0; peer < WorldSize; ++peer) {
      while (load_acquire_system(peers.stage_sequences[peer]) < sequence) {
        device_relax();
      }
    }
  }
  __syncthreads();

  if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    const int64_t pair_count = (reinterpret_cast<uintptr_t>(output) & 3u) == 0u
        ? element_count / 2 : 0;
    auto* pair_output = reinterpret_cast<nv_bfloat162*>(output);
    for (int64_t pair_index = threadIdx.x; pair_index < pair_count;
         pair_index += blockDim.x) {
      pair_output[pair_index] =
          fixed_tree_reduce_bf16x2<WorldSize>(peers, pair_index);
    }
    for (int64_t i = pair_count * 2 + threadIdx.x; i < element_count; i += blockDim.x) {
      output[i] = fixed_tree_reduce<nv_bfloat16, WorldSize>(peers, i);
    }
#endif
  } else {
    for (int64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
      output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        const_cast<uint64_t*>(peers.done_sequences[rank]), sequence);
    store_release_system(local_next_sequence, sequence);
  }
}

template <typename T, int WorldSize>
__global__ void deterministic_reduce_scatter_fast_kernel(
    PeerPointers peers,
    const uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t output_element_count,
    int rank) {
  if (threadIdx.x == 0) {
    wait_for_stage_sequence(peers, WorldSize, local_stage_sequence);
  }
  __syncthreads();

  const int64_t input_offset = static_cast<int64_t>(rank) * output_element_count;
  for (int64_t index = threadIdx.x; index < output_element_count; index += blockDim.x) {
    output[index] = fixed_tree_reduce<T, WorldSize>(peers, input_offset + index);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_done_sequence,
        load_acquire_system(local_stage_sequence));
  }
}

// True when the output pointer, the per-rank byte count and every peer payload pointer
// are all multiples of 16 bytes. Shared by the host grid sizing in all_gather() and the
// device copy in copy_rank_ordered(), so both agree on the flat uint4 path over all peers.
__host__ __device__ __forceinline__ bool can_vectorize_all_gather_copy(
    const PeerPointers& peers,
    int world_size,
    const void* output,
    int64_t input_bytes) {
  uintptr_t alignment =
      reinterpret_cast<uintptr_t>(output) | static_cast<uintptr_t>(input_bytes);
  for (int peer = 0; peer < world_size; ++peer) {
    alignment |= reinterpret_cast<uintptr_t>(peers.values[peer]);
  }
  return (alignment & 15u) == 0u;
}

// The all-gather payload copy: output[peer * input_bytes + i] = peer's byte i,
// in rank order. When the output, the size and every peer payload are 16-byte
// aligned, one flat index over all peers' 16-byte vectors keeps every thread
// busy across peers; otherwise each peer is copied in turn, with aligned spans
// as vectors and a byte-wise tail. Pure data movement, so the result is
// byte-identical to a byte-by-byte copy.
__device__ __forceinline__ void copy_rank_ordered(
    const PeerPointers& peers,
    int world_size,
    uint8_t* output,
    int64_t input_bytes,
    int64_t thread_index,
    int64_t stride) {
  if (can_vectorize_all_gather_copy(peers, world_size, output, input_bytes)) {
    const int64_t peer_vectors = input_bytes / static_cast<int64_t>(sizeof(uint4));
    auto* destination = reinterpret_cast<uint4*>(output);
    for (int64_t index = thread_index; index < peer_vectors * world_size; index += stride) {
      const int64_t peer = index / peer_vectors;
      const auto* source = static_cast<const uint4*>(peers.values[peer]);
      destination[index] = source[index - peer * peer_vectors];
    }
    return;
  }
  for (int peer = 0; peer < world_size; ++peer) {
    const auto* source = static_cast<const uint8_t*>(peers.values[peer]);
    uint8_t* destination = output + static_cast<int64_t>(peer) * input_bytes;
    int64_t vector_bytes = 0;
    if (((reinterpret_cast<uintptr_t>(source) |
          reinterpret_cast<uintptr_t>(destination)) & 15u) == 0u) {
      const int64_t vector_count = input_bytes / static_cast<int64_t>(sizeof(uint4));
      const auto* source_vectors = reinterpret_cast<const uint4*>(source);
      auto* destination_vectors = reinterpret_cast<uint4*>(destination);
      for (int64_t index = thread_index; index < vector_count; index += stride) {
        destination_vectors[index] = source_vectors[index];
      }
      vector_bytes = vector_count * static_cast<int64_t>(sizeof(uint4));
    }
    for (int64_t index = vector_bytes + thread_index; index < input_bytes; index += stride) {
      destination[index] = source[index];
    }
  }
}

// One-block all-gather for fast-staged inputs: thread 0 waits until every peer's stage
// sequence reaches this rank's, the block copies all payloads into output in rank order,
// then thread 0 publishes this rank's done sequence.
__global__ void deterministic_all_gather_fast_kernel(
    PeerPointers peers,
    int world_size,
    const uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    uint8_t* output,
    int64_t input_bytes) {
  if (threadIdx.x == 0) {
    wait_for_stage_sequence(peers, world_size, local_stage_sequence);
  }
  __syncthreads();

  copy_rank_ordered(peers, world_size, output, input_bytes, threadIdx.x, blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(
        local_done_sequence,
        load_acquire_system(local_stage_sequence));
  }
}

template <typename T>
__device__ __forceinline__ T ordered_add(T lower, T upper);

template <>
__device__ __forceinline__ float ordered_add(float lower, float upper) {
#if defined(__HIP_PLATFORM_AMD__)
  return __fadd_rn(lower, upper);
#else
  float result;
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(lower), "f"(upper));
  return result;
#endif
}

template <>
__device__ __forceinline__ half ordered_add(half lower, half upper) {
  return __hadd(lower, upper);
}

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
template <>
__device__ __forceinline__ nv_bfloat16 ordered_add(
    nv_bfloat16 lower,
    nv_bfloat16 upper) {
  return __hadd(lower, upper);
}
#endif

template <typename T, int WorldSize>
__device__ __forceinline__ T fixed_tree_reduce(
    const PeerPointers& peers,
    int64_t index) {
  static_assert(
      WorldSize == 1 || WorldSize == 2 || WorldSize == 4 || WorldSize == 8,
      "deterministic collectives only support TP sizes 1, 2, 4, and 8");
  const auto* rank0 = static_cast<const T*>(peers.values[0]);
  if constexpr (WorldSize == 1) {
    return rank0[index];
  } else {
    const auto* rank1 = static_cast<const T*>(peers.values[1]);
    const T sum01 = ordered_add(rank0[index], rank1[index]);
    if constexpr (WorldSize == 2) {
      return sum01;
    } else {
      const auto* rank2 = static_cast<const T*>(peers.values[2]);
      const auto* rank3 = static_cast<const T*>(peers.values[3]);
      const T sum23 = ordered_add(rank2[index], rank3[index]);
      const T sum03 = ordered_add(sum01, sum23);
      if constexpr (WorldSize == 4) {
        return sum03;
      } else {
        const auto* rank4 = static_cast<const T*>(peers.values[4]);
        const auto* rank5 = static_cast<const T*>(peers.values[5]);
        const auto* rank6 = static_cast<const T*>(peers.values[6]);
        const auto* rank7 = static_cast<const T*>(peers.values[7]);
        const T sum45 = ordered_add(rank4[index], rank5[index]);
        const T sum67 = ordered_add(rank6[index], rank7[index]);
        const T sum47 = ordered_add(sum45, sum67);
        return ordered_add(sum03, sum47);
      }
    }
  }
}

template <typename T, int WorldSize>
__global__ void deterministic_all_reduce_kernel(
    PeerPointers peers,
    T* output,
    int64_t element_count) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    // Vectorize independent elements; retain BF16 rounding at every tree node.
    if ((reinterpret_cast<uintptr_t>(output) & 15) == 0) {
      const int64_t vectors = element_count / 8;
      for (int64_t index = thread_index; index < vectors; index += stride) {
        reinterpret_cast<uint4*>(output)[index] =
            fixed_tree_reduce_bf16x8<WorldSize>(peers, index);
      }
      for (int64_t index = vectors * 8 + thread_index;
           index < element_count; index += stride) {
        output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
      }
      return;
    }
  }
#endif
  for (int64_t index = thread_index; index < element_count; index += stride) {
    output[index] = fixed_tree_reduce<T, WorldSize>(peers, index);
  }
}

template <typename T>
void launch_all_reduce(
    const PeerPointers& peers,
    T* output,
    int64_t element_count,
    int blocks,
    int64_t world_size,
    cudaStream_t stream) {
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    if ((reinterpret_cast<uintptr_t>(output) & 15) == 0) {
      const int64_t work = (element_count + 7) / 8;
      blocks = static_cast<int>(std::min<int64_t>(kMaxBlocks, (work + kThreads - 1) / kThreads));
    }
  }
  switch (world_size) {
    case 1:
      deterministic_all_reduce_kernel<T, 1><<<blocks, kThreads, 0, stream>>>(
          peers, output, element_count);
      break;
    case 2:
      deterministic_all_reduce_kernel<T, 2><<<blocks, kThreads, 0, stream>>>(
          peers, output, element_count);
      break;
    case 4:
      deterministic_all_reduce_kernel<T, 4><<<blocks, kThreads, 0, stream>>>(
          peers, output, element_count);
      break;
    case 8:
      deterministic_all_reduce_kernel<T, 8><<<blocks, kThreads, 0, stream>>>(
          peers, output, element_count);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

template <typename T>
void launch_all_reduce_fast(
    const PeerPointers& peers,
    const uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t element_count,
    int64_t world_size,
    cudaStream_t stream) {
  switch (world_size) {
    case 1:
      deterministic_all_reduce_fast_kernel<T, 1><<<1, kThreads, 0, stream>>>(
          peers,
          local_stage_sequence,
          local_done_sequence,
          output,
          element_count);
      break;
    case 2:
      deterministic_all_reduce_fast_kernel<T, 2><<<1, kThreads, 0, stream>>>(
          peers,
          local_stage_sequence,
          local_done_sequence,
          output,
          element_count);
      break;
    case 4:
      deterministic_all_reduce_fast_kernel<T, 4><<<1, kThreads, 0, stream>>>(
          peers,
          local_stage_sequence,
          local_done_sequence,
          output,
          element_count);
      break;
    case 8:
      deterministic_all_reduce_fast_kernel<T, 8><<<1, kThreads, 0, stream>>>(
          peers,
          local_stage_sequence,
          local_done_sequence,
          output,
          element_count);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

template <typename T>
void launch_all_reduce_graph_safe_fused_fast(
    const PeerPointers& peers,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    const uint8_t* input,
    uint8_t* payload,
    T* output,
    int64_t element_count,
    int64_t input_bytes,
    int64_t world_size,
    cudaStream_t stream) {
  const int threads = std::is_same_v<T, nv_bfloat16> && input_bytes >= 8192 ? 1024 : kThreads;
  switch (world_size) {
    case 1:
      deterministic_all_reduce_graph_safe_fused_fast_kernel<T, 1>
          <<<1, threads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              input, payload, output, element_count, input_bytes);
      break;
    case 2:
      deterministic_all_reduce_graph_safe_fused_fast_kernel<T, 2>
          <<<1, threads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              input, payload, output, element_count, input_bytes);
      break;
    case 4:
      deterministic_all_reduce_graph_safe_fused_fast_kernel<T, 4>
          <<<1, threads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              input, payload, output, element_count, input_bytes);
      break;
    case 8:
      deterministic_all_reduce_graph_safe_fused_fast_kernel<T, 8>
          <<<1, threads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              input, payload, output, element_count, input_bytes);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

template <typename T>
void launch_all_reduce_staged_fast(
    const PeerPointers& peers,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t element_count,
    int64_t world_size,
    cudaStream_t stream) {
  switch (world_size) {
    case 1:
      deterministic_all_reduce_staged_fast_kernel<T, 1>
          <<<1, kThreads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              output, element_count);
      break;
    case 2:
      deterministic_all_reduce_staged_fast_kernel<T, 2>
          <<<1, kThreads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              output, element_count);
      break;
    case 4:
      deterministic_all_reduce_staged_fast_kernel<T, 4>
          <<<1, kThreads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              output, element_count);
      break;
    case 8:
      deterministic_all_reduce_staged_fast_kernel<T, 8>
          <<<1, kThreads, 0, stream>>>(
              peers, local_stage_sequence, local_done_sequence,
              output, element_count);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

template <typename T>
void launch_all_reduce_fused_fast(
    const FusedPeerPointers& peer_slots,
    uint64_t* local_next_sequence,
    int rank,
    const uint8_t* input,
    T* output,
    int64_t element_count,
    int64_t input_bytes,
    int64_t world_size,
    cudaStream_t stream) {
  switch (world_size) {
    case 1:
      deterministic_all_reduce_fused_fast_kernel<T, 1>
          <<<1, kThreads, 0, stream>>>(
              peer_slots, local_next_sequence, rank, input,
              output, element_count, input_bytes);
      break;
    case 2:
      deterministic_all_reduce_fused_fast_kernel<T, 2>
          <<<1, kThreads, 0, stream>>>(
              peer_slots, local_next_sequence, rank, input,
              output, element_count, input_bytes);
      break;
    case 4:
      deterministic_all_reduce_fused_fast_kernel<T, 4>
          <<<1, kThreads, 0, stream>>>(
              peer_slots, local_next_sequence, rank, input,
              output, element_count, input_bytes);
      break;
    case 8:
      deterministic_all_reduce_fused_fast_kernel<T, 8>
          <<<1, kThreads, 0, stream>>>(
              peer_slots, local_next_sequence, rank, input,
              output, element_count, input_bytes);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

// One-block stage + gather: wait for every peer's done sequence, copy input into this
// rank's IPC payload and advance its stage sequence, wait for every peer to stage, copy
// all payloads into output in rank order, then publish this rank's done sequence.
__global__ void deterministic_all_gather_fused_fast_kernel(
    PeerPointers peers,
    int world_size,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    const uint8_t* input,
    uint8_t* payload,
    uint8_t* output,
    int64_t input_bytes) {
  uint64_t sequence = 0;
  if (threadIdx.x == 0) {
    sequence = load_acquire_system(local_stage_sequence);
    for (int peer = 0; peer < world_size; ++peer) {
      while (load_acquire_system(peers.done_sequences[peer]) < sequence) {
        device_relax();
      }
    }
  }
  __syncthreads();

  if (((reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(payload) |
        static_cast<uintptr_t>(input_bytes)) & 15u) == 0u) {
    const auto* source = reinterpret_cast<const uint4*>(input);
    auto* destination = reinterpret_cast<uint4*>(payload);
    const int64_t vector_count = input_bytes / sizeof(uint4);
    for (int64_t index = threadIdx.x; index < vector_count; index += blockDim.x) {
      destination[index] = source[index];
    }
  } else {
    for (int64_t index = threadIdx.x; index < input_bytes; index += blockDim.x) {
      payload[index] = input[index];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(local_stage_sequence, sequence + 1);
    sequence += 1;
    for (int peer = 0; peer < world_size; ++peer) {
      while (load_acquire_system(peers.stage_sequences[peer]) < sequence) {
        device_relax();
      }
    }
  }
  __syncthreads();

  copy_rank_ordered(peers, world_size, output, input_bytes, threadIdx.x, blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    store_release_system(local_done_sequence, sequence);
  }
}

// Launch deterministic_all_gather_fused_fast_kernel as one block of kThreads on stream.
void launch_all_gather_fused_fast(
    const PeerPointers& peers,
    uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    const uint8_t* input,
    uint8_t* payload,
    uint8_t* output,
    int64_t input_bytes,
    int64_t world_size,
    cudaStream_t stream) {
  deterministic_all_gather_fused_fast_kernel<<<1, kThreads, 0, stream>>>(
      peers,
      static_cast<int>(world_size),
      local_stage_sequence,
      local_done_sequence,
      input,
      payload,
      output,
      input_bytes);
}

template <typename T, int WorldSize>
__global__ void deterministic_reduce_scatter_kernel(
    PeerPointers peers,
    T* output,
    int64_t output_element_count,
    int rank) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t input_offset = static_cast<int64_t>(rank) * output_element_count;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    if ((reinterpret_cast<uintptr_t>(output) & 15) == 0 && input_offset % 8 == 0) {
      const int64_t vectors = output_element_count / 8;
      for (int64_t index = thread_index; index < vectors; index += stride) {
        reinterpret_cast<uint4*>(output)[index] =
            fixed_tree_reduce_bf16x8<WorldSize>(peers, input_offset / 8 + index);
      }
      for (int64_t index = vectors * 8 + thread_index;
           index < output_element_count; index += stride) {
        output[index] = fixed_tree_reduce<T, WorldSize>(peers, input_offset + index);
      }
      return;
    }
  }
#endif
  for (int64_t index = thread_index; index < output_element_count; index += stride) {
    output[index] = fixed_tree_reduce<T, WorldSize>(peers, input_offset + index);
  }
}

template <typename T>
void launch_reduce_scatter(
    const PeerPointers& peers,
    T* output,
    int64_t output_element_count,
    int rank,
    int blocks,
    int64_t world_size,
    cudaStream_t stream) {
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    if ((reinterpret_cast<uintptr_t>(output) & 15) == 0 && (static_cast<int64_t>(rank) * output_element_count) % 8 == 0) {
      const int64_t work = (output_element_count + 7) / 8;
      blocks = static_cast<int>(std::min<int64_t>(kMaxBlocks, (work + kThreads - 1) / kThreads));
    }
  }
  switch (world_size) {
    case 1:
      deterministic_reduce_scatter_kernel<T, 1><<<blocks, kThreads, 0, stream>>>(
          peers, output, output_element_count, rank);
      break;
    case 2:
      deterministic_reduce_scatter_kernel<T, 2><<<blocks, kThreads, 0, stream>>>(
          peers, output, output_element_count, rank);
      break;
    case 4:
      deterministic_reduce_scatter_kernel<T, 4><<<blocks, kThreads, 0, stream>>>(
          peers, output, output_element_count, rank);
      break;
    case 8:
      deterministic_reduce_scatter_kernel<T, 8><<<blocks, kThreads, 0, stream>>>(
          peers, output, output_element_count, rank);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

template <typename T>
void launch_reduce_scatter_fast(
    const PeerPointers& peers,
    const uint64_t* local_stage_sequence,
    uint64_t* local_done_sequence,
    T* output,
    int64_t output_element_count,
    int rank,
    int64_t world_size,
    cudaStream_t stream) {
  switch (world_size) {
    case 1:
      deterministic_reduce_scatter_fast_kernel<T, 1>
          <<<1, kThreads, 0, stream>>>(
              peers,
              local_stage_sequence,
              local_done_sequence,
              output,
              output_element_count,
              rank);
      break;
    case 2:
      deterministic_reduce_scatter_fast_kernel<T, 2>
          <<<1, kThreads, 0, stream>>>(
              peers,
              local_stage_sequence,
              local_done_sequence,
              output,
              output_element_count,
              rank);
      break;
    case 4:
      deterministic_reduce_scatter_fast_kernel<T, 4>
          <<<1, kThreads, 0, stream>>>(
              peers,
              local_stage_sequence,
              local_done_sequence,
              output,
              output_element_count,
              rank);
      break;
    case 8:
      deterministic_reduce_scatter_fast_kernel<T, 8>
          <<<1, kThreads, 0, stream>>>(
              peers,
              local_stage_sequence,
              local_done_sequence,
              output,
              output_element_count,
              rank);
      break;
    default:
      TORCH_CHECK(false, "unsupported deterministic collective world size ", world_size);
  }
}

// Two-shot gather: element range [peer * slice, (peer + 1) * slice) of the
// result lives, already reduced, at the same offset of that peer's payload.
// Pure data movement, so the gathered bytes equal the owner's reduced bytes.
__global__ void two_shot_gather_kernel(
    PeerPointers peers,
    uint8_t* output,
    int64_t slice_bytes,
    int64_t total_bytes,
    int world_size) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const bool vectorized =
      ((reinterpret_cast<uintptr_t>(output) | static_cast<uintptr_t>(slice_bytes)) & 15u) == 0u;
  for (int peer = 0; peer < world_size; ++peer) {
    const int64_t begin = static_cast<int64_t>(peer) * slice_bytes;
    if (begin >= total_bytes) break;
    const int64_t end = std::min<int64_t>(total_bytes, begin + slice_bytes);
    const auto* source = static_cast<const uint8_t*>(peers.values[peer]);
    int64_t scalar_begin = begin;
    if (vectorized) {
      const int64_t vectors = (end - begin) / 16;
      const auto* source_vectors = reinterpret_cast<const uint4*>(source + begin);
      auto* output_vectors = reinterpret_cast<uint4*>(output + begin);
      for (int64_t index = thread_index; index < vectors; index += stride) {
        output_vectors[index] = source_vectors[index];
      }
      scalar_begin = begin + vectors * 16;
    }
    for (int64_t index = scalar_begin + thread_index; index < end; index += stride) {
      output[index] = source[index];
    }
  }
}

// Multi-block rank-ordered all-gather copy over a grid-stride loop. Does no
// synchronization: the caller waits for every peer's stage before the launch and
// publishes the done sequence after it.
__global__ void deterministic_all_gather_kernel(
    PeerPointers peers,
    uint8_t* output,
    int64_t input_bytes,
    int64_t world_size) {
  copy_rank_ordered(
      peers,
      static_cast<int>(world_size),
      output,
      input_bytes,
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x,
      static_cast<int64_t>(gridDim.x) * blockDim.x);
}

class DeterministicCollectiveState {
 public:
  DeterministicCollectiveState(
      torch::Tensor& staging,
      const std::vector<std::vector<int64_t>>& handles,
      const std::vector<int64_t>& offsets,
      int64_t rank)
      : rank_(rank),
        world_size_(handles.size()),
        device_index_(staging.get_device()),
        frame_bytes_(
            staging.numel() * staging.element_size() / kStagingFrames),
        capacity_bytes_(
            frame_bytes_ - kSequenceHeaderBytes) {
    TORCH_CHECK(staging.is_cuda(), "collective staging buffer must be CUDA");
    TORCH_CHECK(staging.is_contiguous(), "collective staging buffer must be contiguous");
    TORCH_CHECK(
        staging.scalar_type() == torch::kUInt8,
        "collective staging buffer must have dtype torch.uint8");
    TORCH_CHECK(
        staging.numel() * staging.element_size() % kStagingFrames == 0,
        "collective staging allocation must contain exactly ",
        kStagingFrames,
        " equal frames");
    TORCH_CHECK(
        capacity_bytes_ > 0,
        "collective staging must reserve sequence metadata and positive payload capacity");
    TORCH_CHECK(
        is_supported_world_size(world_size_),
        "deterministic collectives require world size 1, 2, 4, or 8; got ",
        world_size_);
    TORCH_CHECK(
        offsets.size() == handles.size(),
        "deterministic collectives require one IPC offset per handle");
    TORCH_CHECK(
        rank_ >= 0 && rank_ < world_size_,
        "deterministic collective rank must be in [0, ",
        world_size_,
        ")");

    for (int peer = 0; peer < kMaxDeterministicWorldSize; ++peer) {
      peers_.values[peer] = nullptr;
      peers_.stage_sequences[peer] = nullptr;
      peers_.done_sequences[peer] = nullptr;
      reduced_peers_.values[peer] = nullptr;
      reduced_peers_.stage_sequences[peer] = nullptr;
      reduced_peers_.done_sequences[peer] = nullptr;
      for (int slot = 0; slot < kFusedStagingSlots; ++slot) {
        fused_peer_slots_.slots[slot].values[peer] = nullptr;
        fused_peer_slots_.slots[slot].stage_sequences[peer] = nullptr;
        fused_peer_slots_.slots[slot].done_sequences[peer] = nullptr;
      }
    }
    imported_bases_.fill(nullptr);
    try {
      for (int peer = 0; peer < world_size_; ++peer) {
        TORCH_CHECK(
            handles[peer].size() == sizeof(cudaIpcMemHandle_t),
            "invalid CUDA IPC handle size for rank ",
            peer);
        TORCH_CHECK(offsets[peer] >= 0, "negative CUDA IPC offset for rank ", peer);

        void* allocation = nullptr;
        if (peer == rank_) {
          allocation = staging.data_ptr();
        } else {
          cudaIpcMemHandle_t handle{};
          auto* raw_handle = reinterpret_cast<uint8_t*>(&handle);
          for (size_t byte = 0; byte < sizeof(handle); ++byte) {
            TORCH_CHECK(
                handles[peer][byte] >= 0 && handles[peer][byte] <= 255,
                "invalid CUDA IPC handle byte for rank ",
                peer);
            raw_handle[byte] = static_cast<uint8_t>(handles[peer][byte]);
          }

          void* base = nullptr;
          AT_CUDA_CHECK(cudaIpcOpenMemHandle(
              &base,
              handle,
              cudaIpcMemLazyEnablePeerAccess));
          imported_bases_[peer] = base;
          allocation = static_cast<char*>(base) + offsets[peer];
        }
        auto* bytes = static_cast<uint8_t*>(allocation);
        peers_.stage_sequences[peer] =
            reinterpret_cast<const uint64_t*>(bytes);
        peers_.done_sequences[peer] =
            reinterpret_cast<const uint64_t*>(bytes + sizeof(uint64_t));
        peers_.values[peer] = bytes + kSequenceHeaderBytes;
        // The two-shot waits reuse the stage-wait kernel with the "reduced"
        // header word in place of the stage sequence.
        reduced_peers_.values[peer] = peers_.values[peer];
        reduced_peers_.stage_sequences[peer] = reinterpret_cast<const uint64_t*>(
            bytes + kReducedSequenceOffsetBytes);
        reduced_peers_.done_sequences[peer] = peers_.done_sequences[peer];
        for (int slot = 0; slot < kFusedStagingSlots; ++slot) {
          auto* frame = bytes + (slot + 1) * frame_bytes_;
          fused_peer_slots_.slots[slot].stage_sequences[peer] =
              reinterpret_cast<const uint64_t*>(frame);
          fused_peer_slots_.slots[slot].done_sequences[peer] =
              reinterpret_cast<const uint64_t*>(frame + sizeof(uint64_t));
          fused_peer_slots_.slots[slot].values[peer] =
              frame + kSequenceHeaderBytes;
        }
      }
      auto* local_bytes = static_cast<uint8_t*>(staging.data_ptr());
      local_stage_sequence_ = reinterpret_cast<uint64_t*>(local_bytes);
      local_done_sequence_ =
          reinterpret_cast<uint64_t*>(local_bytes + sizeof(uint64_t));
      local_fused_sequence_ =
          reinterpret_cast<uint64_t*>(local_bytes + 2 * sizeof(uint64_t));
      local_reduced_sequence_ =
          reinterpret_cast<uint64_t*>(local_bytes + kReducedSequenceOffsetBytes);
      two_shot_min_bytes_ = world_size_ >= kTwoShotDefaultMinWorldSize
          ? kTwoShotDefaultMinBytes
          : -1;

    } catch (...) {
      close_imports();
      throw;
    }
  }

  ~DeterministicCollectiveState() {
    int previous_device = -1;
    if (cudaGetDevice(&previous_device) == cudaSuccess && previous_device != device_index_) {
      if (cudaSetDevice(device_index_) != cudaSuccess) {
        return;
      }
    }
    close_imports();
    if (previous_device >= 0 && previous_device != device_index_) {
      cudaSetDevice(previous_device);
    }
  }

  void prepare_staged(torch::Tensor& input, cudaStream_t stream) {
    check_tensor(input, "direct staging input");
    const int64_t input_bytes = input.numel() * input.element_size();
    TORCH_CHECK(
        input_bytes <= kSingleBlockFastPathMaxBytes,
        "direct staging supports at most ",
        kSingleBlockFastPathMaxBytes,
        " bytes, got ",
        input_bytes);
    TORCH_CHECK(
        input.data_ptr() == peers_.values[rank_],
        "direct staging tensor must start at this rank's IPC payload");
    wait_for_previous_done_kernel<<<1, 1, 0, stream>>>(
        peers_, world_size_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
  }

  void all_reduce_staged(
      torch::Tensor& input,
      torch::Tensor& output,
      cudaStream_t stream) {
    check_tensor(input, "direct staging input");
    check_tensor(output, "output");
    const int64_t input_bytes = input.numel() * input.element_size();
    TORCH_CHECK(
        input_bytes <= kSingleBlockFastPathMaxBytes,
        "direct staged all-reduce supports at most ",
        kSingleBlockFastPathMaxBytes,
        " bytes, got ",
        input_bytes);
    TORCH_CHECK(
        input.data_ptr() == peers_.values[rank_],
        "direct staging tensor must start at this rank's IPC payload");
    TORCH_CHECK(
        output.scalar_type() == input.scalar_type(),
        "direct staged all-reduce output dtype must match the input dtype");
    TORCH_CHECK(
        output.numel() == input.numel(),
        "direct staged all-reduce output size must match the input size");
    TORCH_CHECK(
        output.data_ptr() != input.data_ptr(),
        "direct staged all-reduce output must not alias the IPC payload");

    switch (input.scalar_type()) {
      case at::ScalarType::Float:
        launch_all_reduce_staged_fast<float>(
            peers_, local_stage_sequence_, local_done_sequence_,
            static_cast<float*>(output.data_ptr()), output.numel(),
            world_size_, stream);
        break;
      case at::ScalarType::Half:
        launch_all_reduce_staged_fast<half>(
            peers_, local_stage_sequence_, local_done_sequence_,
            static_cast<half*>(output.data_ptr()), output.numel(),
            world_size_, stream);
        break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
      case at::ScalarType::BFloat16:
        launch_all_reduce_staged_fast<nv_bfloat16>(
            peers_, local_stage_sequence_, local_done_sequence_,
            static_cast<nv_bfloat16*>(output.data_ptr()), output.numel(),
            world_size_, stream);
        break;
#endif
      default:
        TORCH_CHECK(
            false,
            "deterministic all-reduce supports float32, float16, and bfloat16; got ",
            input.scalar_type());
    }
    AT_CUDA_CHECK(cudaGetLastError());
  }

  void stage(torch::Tensor& input, cudaStream_t stream) {
    check_tensor(input, "input");
    const int64_t input_bytes = input.numel() * input.element_size();
    TORCH_CHECK(
        input_bytes <= capacity_bytes_,
        "input requires ",
        input_bytes,
        " bytes but staging capacity is ",
        capacity_bytes_);
    staged_fast_path_ = input_bytes <= kSingleBlockFastPathMaxBytes;
    staged_owner_path_ = input_bytes <= kOwnerReduceMaxBytes;
    if (staged_fast_path_) {
      stage_payload_fast_kernel<<<1, kThreads, 0, stream>>>(
          peers_,
          world_size_,
          local_stage_sequence_,
          static_cast<const uint8_t*>(input.data_ptr()),
          const_cast<uint8_t*>(static_cast<const uint8_t*>(peers_.values[rank_])),
          input_bytes);
      AT_CUDA_CHECK(cudaGetLastError());
    } else {
      wait_for_previous_done_kernel<<<1, 1, 0, stream>>>(
          peers_, world_size_, local_stage_sequence_);
      AT_CUDA_CHECK(cudaGetLastError());
      if (input_bytes > 0) {
        AT_CUDA_CHECK(cudaMemcpyAsync(
            const_cast<void*>(peers_.values[rank_]),
            input.data_ptr(),
            input_bytes,
            cudaMemcpyDeviceToDevice,
            stream));
      }
      publish_next_stage_sequence_kernel<<<1, 1, 0, stream>>>(
          local_stage_sequence_);
      AT_CUDA_CHECK(cudaGetLastError());
    }
    staged_bytes_ = input_bytes;
    staged_scalar_type_ = input.scalar_type();
    has_staged_input_ = true;
  }

  void all_reduce(
      torch::Tensor& output,
      cudaStream_t stream,
      bool allow_owner_path = true) {
    check_tensor(output, "output");
    TORCH_CHECK(has_staged_input_, "stage() must be called before all_reduce()");
    TORCH_CHECK(
        output.scalar_type() == staged_scalar_type_,
        "all-reduce output dtype must match the staged input dtype");
    TORCH_CHECK(
        output.numel() * output.element_size() == staged_bytes_,
        "all-reduce output size must match the staged input size");

    const int64_t element_count = output.numel();
    // Graph-replayed calls must avoid the owner-push branch because it writes
    // to remote IPC frames. Callers that use the fused ABI pass false here;
    // direct staged collectives retain the eager owner optimization.
    if (allow_owner_path && staged_owner_path_) {
      if (rank_ == 0) {
        // Logical rank 0 is the topology-favorable reader in both traced TP
        // engines. It evaluates the original fixed tree exactly once, then
        // pushes the canonical bytes into each follower's local IPC frame.
        auto* owner_output = const_cast<uint8_t*>(
            static_cast<const uint8_t*>(peers_.values[0]));
        wait_for_staged_peers(stream);
        if (element_count > 0) {
          const int blocks = static_cast<int>(std::min<int64_t>(
              kMaxBlocks, (element_count + kThreads - 1) / kThreads));
          switch (output.scalar_type()) {
            case at::ScalarType::Float:
              launch_all_reduce<float>(
                  peers_, reinterpret_cast<float*>(owner_output),
                  element_count, blocks, world_size_, stream);
              break;
            case at::ScalarType::Half:
              launch_all_reduce<half>(
                  peers_, reinterpret_cast<half*>(owner_output),
                  element_count, blocks, world_size_, stream);
              break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
            case at::ScalarType::BFloat16:
              launch_all_reduce<nv_bfloat16>(
                  peers_, reinterpret_cast<nv_bfloat16*>(owner_output),
                  element_count, blocks, world_size_, stream);
              break;
#endif
            default:
              TORCH_CHECK(
                  false,
                  "deterministic all-reduce supports float32, float16, and bfloat16; got ",
                  output.scalar_type());
          }
          AT_CUDA_CHECK(cudaGetLastError());
          for (int peer = 1; peer < world_size_; ++peer) {
            AT_CUDA_CHECK(cudaMemcpyAsync(
                const_cast<void*>(peers_.values[peer]), owner_output,
                staged_bytes_, cudaMemcpyDeviceToDevice, stream));
          }
          AT_CUDA_CHECK(cudaMemcpyAsync(
              output.data_ptr(), owner_output, staged_bytes_,
              cudaMemcpyDeviceToDevice, stream));
        }
        publish_done(stream);
      } else {
        // Owner completion is published only after its push into this rank's
        // local IPC frame. Followers therefore perform only a local copy.
        wait_for_owner_done_kernel<<<1, 1, 0, stream>>>(
            peers_, local_stage_sequence_);
        AT_CUDA_CHECK(cudaGetLastError());
        if (staged_bytes_ > 0) {
          AT_CUDA_CHECK(cudaMemcpyAsync(
              output.data_ptr(), peers_.values[rank_], staged_bytes_,
              cudaMemcpyDeviceToDevice, stream));
        }
        publish_done(stream);
      }
      return;
    }

    // Small collectives are launch-bound. The fast kernel folds the peer
    // stage wait, fixed-tree reduction, and completion publication into one
    // launch while preserving the exact reduction order.
    if (staged_fast_path_ && staged_bytes_ <= kSingleBlockFastPathMaxBytes) {
      if (element_count > 0) {
        switch (output.scalar_type()) {
          case at::ScalarType::Float:
            launch_all_reduce_fast<float>(
                peers_,
                local_stage_sequence_,
                local_done_sequence_,
                static_cast<float*>(output.data_ptr()),
                element_count,
                world_size_,
                stream);
            break;
          case at::ScalarType::Half:
            launch_all_reduce_fast<half>(
                peers_,
                local_stage_sequence_,
                local_done_sequence_,
                static_cast<half*>(output.data_ptr()),
                element_count,
                world_size_,
                stream);
            break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
          case at::ScalarType::BFloat16:
            launch_all_reduce_fast<nv_bfloat16>(
                peers_,
                local_stage_sequence_,
                local_done_sequence_,
                static_cast<nv_bfloat16*>(output.data_ptr()),
                element_count,
                world_size_,
                stream);
            break;
#endif
          default:
            TORCH_CHECK(
                false,
                "deterministic all-reduce supports float32, float16, and bfloat16; got ",
                output.scalar_type());
        }
        AT_CUDA_CHECK(cudaGetLastError());
      } else {
        publish_done(stream);
      }
      has_staged_input_ = false;
      return;
    }

    wait_for_staged_peers(stream);
    if (element_count == 0) {
      publish_done(stream);
      return;
    }
    const int blocks = static_cast<int>(std::min<int64_t>(
        kMaxBlocks,
        (element_count + kThreads - 1) / kThreads));

    switch (output.scalar_type()) {
      case at::ScalarType::Float:
        launch_all_reduce<float>(
            peers_,
            static_cast<float*>(output.data_ptr()),
            element_count,
            blocks,
            world_size_,
            stream);
        break;
      case at::ScalarType::Half:
        launch_all_reduce<half>(
            peers_,
            static_cast<half*>(output.data_ptr()),
            element_count,
            blocks,
            world_size_,
            stream);
        break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
      case at::ScalarType::BFloat16:
        launch_all_reduce<nv_bfloat16>(
            peers_,
            static_cast<nv_bfloat16*>(output.data_ptr()),
            element_count,
            blocks,
            world_size_,
            stream);
        break;
#endif
      default:
        TORCH_CHECK(
            false,
            "deterministic all-reduce supports float32, float16, and bfloat16; got ",
            output.scalar_type());
    }
    AT_CUDA_CHECK(cudaGetLastError());
    publish_done(stream);
  }

  void all_reduce_fused(
      torch::Tensor& input,
      torch::Tensor& output,
      cudaStream_t stream) {
    check_tensor(input, "input");
    check_tensor(output, "output");
    TORCH_CHECK(!has_staged_input_, "cannot fuse all-reduce with a pending stage()");
    const int64_t input_bytes = input.numel() * input.element_size();
    TORCH_CHECK(
        input_bytes <= capacity_bytes_,
        "input requires ", input_bytes,
        " bytes but staging capacity is ", capacity_bytes_);
    TORCH_CHECK(
        output.scalar_type() == input.scalar_type(),
        "all-reduce output dtype must match the input dtype");
    TORCH_CHECK(
        output.numel() == input.numel(),
        "all-reduce output size must match the input size");

    // Fuse the hot small-message path without changing the graph-safe
    // single-slot sequence protocol or the fixed-tree reduction order. The
    // experimental two-slot protocol remains disabled across graph shapes.
    if (input_bytes <= kSingleBlockFastPathMaxBytes) {
      auto* payload = const_cast<uint8_t*>(
          static_cast<const uint8_t*>(peers_.values[rank_]));
      switch (input.scalar_type()) {
        case at::ScalarType::Float:
          launch_all_reduce_graph_safe_fused_fast<float>(
              peers_, local_stage_sequence_, local_done_sequence_,
              static_cast<const uint8_t*>(input.data_ptr()), payload,
              static_cast<float*>(output.data_ptr()), output.numel(),
              input_bytes, world_size_, stream);
          break;
        case at::ScalarType::Half:
          launch_all_reduce_graph_safe_fused_fast<half>(
              peers_, local_stage_sequence_, local_done_sequence_,
              static_cast<const uint8_t*>(input.data_ptr()), payload,
              static_cast<half*>(output.data_ptr()), output.numel(),
              input_bytes, world_size_, stream);
          break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
        case at::ScalarType::BFloat16:
          launch_all_reduce_graph_safe_fused_fast<nv_bfloat16>(
              peers_, local_stage_sequence_, local_done_sequence_,
              static_cast<const uint8_t*>(input.data_ptr()), payload,
              static_cast<nv_bfloat16*>(output.data_ptr()), output.numel(),
              input_bytes, world_size_, stream);
          break;
#endif
        default:
          TORCH_CHECK(
              false,
              "deterministic all-reduce supports float32, float16, and bfloat16; got ",
              input.scalar_type());
      }
      AT_CUDA_CHECK(cudaGetLastError());
      return;
    }

    stage(input, stream);
    if (use_two_shot(input_bytes)) {
      two_shot_all_reduce(output, stream);
      return;
    }
    all_reduce(output, stream, /*allow_owner_path=*/false);
  }

  // Negative disables the two-shot schedule; otherwise large fused
  // all-reduces of at least this many bytes use it on TP >= 2.
  void set_two_shot_min_bytes(int64_t min_bytes) { two_shot_min_bytes_ = min_bytes; }

  int64_t two_shot_min_bytes() const { return two_shot_min_bytes_; }

  bool use_two_shot(int64_t input_bytes) const {
    return world_size_ >= 2 && two_shot_min_bytes_ >= 0 &&
        input_bytes > kSingleBlockFastPathMaxBytes && input_bytes >= two_shot_min_bytes_;
  }

  // Reduce-scatter then all-gather over the staged payloads. Every element
  // is still evaluated exactly once by the same fixed tree (with the same
  // vector/scalar split, because slices start on 16-byte boundaries), so the
  // result is bitwise identical to the one-shot schedule; only the rank that
  // evaluates each element changes. Each rank writes its reduced slice over
  // its own staged slice, which no peer reads during the reduce phase.
  void two_shot_all_reduce(torch::Tensor& output, cudaStream_t stream) {
    TORCH_CHECK(has_staged_input_, "stage() must be called before the two-shot all-reduce");
    TORCH_CHECK(
        output.scalar_type() == staged_scalar_type_,
        "all-reduce output dtype must match the staged input dtype");
    TORCH_CHECK(
        output.numel() * output.element_size() == staged_bytes_,
        "all-reduce output size must match the staged input size");
    const int64_t element_count = output.numel();
    const int64_t element_size = output.element_size();
    const int64_t align_elements = 16 / element_size;
    const int64_t per_rank = (element_count + world_size_ - 1) / world_size_;
    const int64_t slice_elements =
        (per_rank + align_elements - 1) / align_elements * align_elements;
    const int64_t begin = std::min<int64_t>(element_count, rank_ * slice_elements);
    const int64_t count = std::min<int64_t>(element_count - begin, slice_elements);

    wait_for_staged_peers(stream);
    if (count > 0) {
      PeerPointers slice_peers = peers_;
      for (int peer = 0; peer < world_size_; ++peer) {
        slice_peers.values[peer] =
            static_cast<const uint8_t*>(peers_.values[peer]) + begin * element_size;
      }
      auto* local_slice = const_cast<uint8_t*>(
          static_cast<const uint8_t*>(peers_.values[rank_])) + begin * element_size;
      const int blocks = static_cast<int>(std::min<int64_t>(
          kMaxBlocks, (count + kThreads - 1) / kThreads));
      switch (output.scalar_type()) {
        case at::ScalarType::Float:
          launch_all_reduce<float>(
              slice_peers, reinterpret_cast<float*>(local_slice),
              count, blocks, world_size_, stream);
          break;
        case at::ScalarType::Half:
          launch_all_reduce<half>(
              slice_peers, reinterpret_cast<half*>(local_slice),
              count, blocks, world_size_, stream);
          break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
        case at::ScalarType::BFloat16:
          launch_all_reduce<nv_bfloat16>(
              slice_peers, reinterpret_cast<nv_bfloat16*>(local_slice),
              count, blocks, world_size_, stream);
          break;
#endif
        default:
          TORCH_CHECK(
              false,
              "deterministic all-reduce supports float32, float16, and bfloat16; got ",
              output.scalar_type());
      }
      AT_CUDA_CHECK(cudaGetLastError());
    }
    // Publish the reduced slice, then wait until every peer has published.
    publish_done_sequence_kernel<<<1, 1, 0, stream>>>(
        local_reduced_sequence_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
    wait_for_staged_peers_kernel<<<1, 1, 0, stream>>>(
        reduced_peers_, world_size_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
    if (staged_bytes_ > 0) {
      const int64_t slice_bytes = slice_elements * element_size;
      const int blocks = static_cast<int>(std::min<int64_t>(
          kMaxBlocks, (staged_bytes_ / 16 + kThreads) / kThreads));
      two_shot_gather_kernel<<<blocks, kThreads, 0, stream>>>(
          peers_,
          static_cast<uint8_t*>(output.data_ptr()),
          slice_bytes,
          staged_bytes_,
          static_cast<int>(world_size_));
      AT_CUDA_CHECK(cudaGetLastError());
    }
    publish_done(stream);
  }

  // Stage input and gather every rank's copy into output in rank order. Outputs up to
  // kAllGatherSingleBlockMaxBytes use the one-launch fused kernel; larger outputs fall
  // back to stage() followed by all_gather().
  void all_gather_fused(
      torch::Tensor& input,
      torch::Tensor& output,
      cudaStream_t stream) {
    check_tensor(input, "input");
    check_tensor(output, "output");
    TORCH_CHECK(!has_staged_input_, "cannot fuse all-gather with a pending stage()");
    const int64_t input_bytes = input.numel() * input.element_size();
    const int64_t output_bytes = output.numel() * output.element_size();
    TORCH_CHECK(
        input_bytes <= capacity_bytes_,
        "input requires ", input_bytes,
        " bytes but staging capacity is ", capacity_bytes_);
    TORCH_CHECK(
        output_bytes == input_bytes * world_size_,
        "all-gather output size must contain one input per rank");

    if (output_bytes > kAllGatherSingleBlockMaxBytes) {
      stage(input, stream);
      all_gather(output, stream);
      return;
    }

    launch_all_gather_fused_fast(
        peers_,
        local_stage_sequence_,
        local_done_sequence_,
        static_cast<const uint8_t*>(input.data_ptr()),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(peers_.values[rank_])),
        static_cast<uint8_t*>(output.data_ptr()),
        input_bytes,
        world_size_,
        stream);
    AT_CUDA_CHECK(cudaGetLastError());
  }

  // Gather several tensors under one stage/done sequence: inputs are packed into this
  // rank's IPC payload at 16-byte-aligned offsets, then each output receives every rank's
  // copy in rank order through cudaMemcpyAsync.
  void all_gather_many(
      const std::vector<torch::Tensor>& inputs,
      const std::vector<torch::Tensor>& outputs,
      cudaStream_t stream) {
    TORCH_CHECK(!inputs.empty(), "all_gather_many requires at least one input");
    TORCH_CHECK(
        inputs.size() == outputs.size(),
        "all_gather_many inputs and outputs must have the same length");
    TORCH_CHECK(
        !has_staged_input_,
        "cannot run all_gather_many with a pending stage()");

    std::vector<int64_t> offsets(inputs.size());
    std::vector<int64_t> input_bytes(inputs.size());
    int64_t total_bytes = 0;
    for (size_t index = 0; index < inputs.size(); ++index) {
      const auto& input = inputs[index];
      const auto& output = outputs[index];
      check_tensor(input, "input");
      check_tensor(output, "output");
      TORCH_CHECK(
          output.scalar_type() == input.scalar_type(),
          "all_gather_many output dtype must match its input dtype");
      const int64_t bytes = input.numel() * input.element_size();
      TORCH_CHECK(
          output.numel() * output.element_size() == bytes * world_size_,
          "all_gather_many output must contain one input per rank");
      total_bytes = (total_bytes + 15) & ~int64_t{15};
      offsets[index] = total_bytes;
      input_bytes[index] = bytes;
      total_bytes += bytes;
    }
    TORCH_CHECK(
        total_bytes <= capacity_bytes_,
        "all_gather_many inputs require ", total_bytes,
        " bytes but staging capacity is ", capacity_bytes_);

    wait_for_previous_done_kernel<<<1, 1, 0, stream>>>(
        peers_, world_size_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
    auto* local_payload = const_cast<uint8_t*>(
        static_cast<const uint8_t*>(peers_.values[rank_]));
    for (size_t index = 0; index < inputs.size(); ++index) {
      if (input_bytes[index] == 0) continue;
      AT_CUDA_CHECK(cudaMemcpyAsync(
          local_payload + offsets[index],
          inputs[index].data_ptr(),
          input_bytes[index],
          cudaMemcpyDeviceToDevice,
          stream));
    }
    publish_next_stage_sequence_kernel<<<1, 1, 0, stream>>>(
        local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
    wait_for_staged_peers(stream);

    for (size_t index = 0; index < inputs.size(); ++index) {
      auto* output = static_cast<uint8_t*>(outputs[index].data_ptr());
      for (int peer = 0; peer < world_size_; ++peer) {
        if (input_bytes[index] == 0) continue;
        const auto* peer_payload =
            static_cast<const uint8_t*>(peers_.values[peer]);
        AT_CUDA_CHECK(cudaMemcpyAsync(
            output + static_cast<int64_t>(peer) * input_bytes[index],
            peer_payload + offsets[index],
            input_bytes[index],
            cudaMemcpyDeviceToDevice,
            stream));
      }
    }
    publish_done(stream);
  }

  void reduce_scatter(torch::Tensor& output, cudaStream_t stream) {
    check_tensor(output, "output");
    TORCH_CHECK(has_staged_input_, "stage() must be called before reduce_scatter()");
    TORCH_CHECK(
        output.scalar_type() == staged_scalar_type_,
        "reduce-scatter output dtype must match the staged input dtype");
    TORCH_CHECK(
        output.numel() * output.element_size() * world_size_ == staged_bytes_,
        "reduce-scatter output must contain one world-size fraction of the staged input");

    const int64_t output_element_count = output.numel();
    if (staged_fast_path_) {
      switch (output.scalar_type()) {
        case at::ScalarType::Float:
          launch_reduce_scatter_fast<float>(
              peers_,
              local_stage_sequence_,
              local_done_sequence_,
              static_cast<float*>(output.data_ptr()),
              output_element_count,
              static_cast<int>(rank_),
              world_size_,
              stream);
          break;
        case at::ScalarType::Half:
          launch_reduce_scatter_fast<half>(
              peers_,
              local_stage_sequence_,
              local_done_sequence_,
              static_cast<half*>(output.data_ptr()),
              output_element_count,
              static_cast<int>(rank_),
              world_size_,
              stream);
          break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
        case at::ScalarType::BFloat16:
          launch_reduce_scatter_fast<nv_bfloat16>(
              peers_,
              local_stage_sequence_,
              local_done_sequence_,
              static_cast<nv_bfloat16*>(output.data_ptr()),
              output_element_count,
              static_cast<int>(rank_),
              world_size_,
              stream);
          break;
#endif
        default:
          TORCH_CHECK(
              false,
              "deterministic reduce-scatter supports float32, float16, and bfloat16; got ",
              output.scalar_type());
      }
      AT_CUDA_CHECK(cudaGetLastError());
      has_staged_input_ = false;
      return;
    }

    wait_for_staged_peers(stream);
    if (output_element_count == 0) {
      publish_done(stream);
      return;
    }
    const int blocks = static_cast<int>(std::min<int64_t>(
        kMaxBlocks,
        (output_element_count + kThreads - 1) / kThreads));

    switch (output.scalar_type()) {
      case at::ScalarType::Float:
        launch_reduce_scatter<float>(
            peers_,
            static_cast<float*>(output.data_ptr()),
            output_element_count,
            rank_,
            blocks,
            world_size_,
            stream);
        break;
      case at::ScalarType::Half:
        launch_reduce_scatter<half>(
            peers_,
            static_cast<half*>(output.data_ptr()),
            output_element_count,
            rank_,
            blocks,
            world_size_,
            stream);
        break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
      case at::ScalarType::BFloat16:
        launch_reduce_scatter<nv_bfloat16>(
            peers_,
            static_cast<nv_bfloat16*>(output.data_ptr()),
            output_element_count,
            rank_,
            blocks,
            world_size_,
            stream);
        break;
#endif
      default:
        TORCH_CHECK(
            false,
            "deterministic reduce-scatter supports float32, float16, and bfloat16; got ",
            output.scalar_type());
    }
    AT_CUDA_CHECK(cudaGetLastError());
    publish_done(stream);
  }

  // Gather every rank's staged input into output in rank order. Fast-staged inputs with
  // output <= kAllGatherSingleBlockMaxBytes use the one-block kernel; otherwise the grid
  // is sized from 16-byte vectors when the copy can vectorize, else from bytes, capped at
  // kMaxBlocks.
  void all_gather(torch::Tensor& output, cudaStream_t stream) {
    check_tensor(output, "output");
    TORCH_CHECK(has_staged_input_, "stage() must be called before all_gather()");
    TORCH_CHECK(
        output.scalar_type() == staged_scalar_type_,
        "all-gather output dtype must match the staged input dtype");
    TORCH_CHECK(
        output.numel() * output.element_size() ==
            staged_bytes_ * world_size_,
        "all-gather output must contain one staged input per rank");

    const int64_t output_bytes = output.numel() * output.element_size();
    if (staged_fast_path_ && output_bytes <= kAllGatherSingleBlockMaxBytes) {
      deterministic_all_gather_fast_kernel<<<1, kThreads, 0, stream>>>(
          peers_,
          world_size_,
          local_stage_sequence_,
          local_done_sequence_,
          static_cast<uint8_t*>(output.data_ptr()),
          staged_bytes_);
      AT_CUDA_CHECK(cudaGetLastError());
      has_staged_input_ = false;
      return;
    }

    wait_for_staged_peers(stream);
    if (output_bytes == 0) {
      publish_done(stream);
      return;
    }
    const int64_t work_items = can_vectorize_all_gather_copy(
        peers_, world_size_, output.data_ptr(), staged_bytes_)
        ? output_bytes / static_cast<int64_t>(sizeof(uint4))
        : output_bytes;
    const int blocks = static_cast<int>(std::min<int64_t>(
        kMaxBlocks,
        (work_items + kThreads - 1) / kThreads));
    deterministic_all_gather_kernel<<<blocks, kThreads, 0, stream>>>(
        peers_,
        static_cast<uint8_t*>(output.data_ptr()),
        staged_bytes_,
        world_size_);
    AT_CUDA_CHECK(cudaGetLastError());
    publish_done(stream);
  }

 private:
  void wait_for_staged_peers(cudaStream_t stream) const {
    wait_for_staged_peers_kernel<<<1, 1, 0, stream>>>(
        peers_, world_size_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
  }

  void publish_done(cudaStream_t stream) {
    publish_done_sequence_kernel<<<1, 1, 0, stream>>>(
        local_done_sequence_, local_stage_sequence_);
    AT_CUDA_CHECK(cudaGetLastError());
    has_staged_input_ = false;
  }

  void check_tensor(const torch::Tensor& tensor, const char* name) const {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        tensor.get_device() == device_index_,
        name,
        " must be on cuda:",
        device_index_,
        ", got ",
        tensor.device());
  }

  void close_imports() noexcept {
    for (int peer = 0; peer < world_size_; ++peer) {
      if (imported_bases_[peer] != nullptr) {
        cudaIpcCloseMemHandle(imported_bases_[peer]);
        imported_bases_[peer] = nullptr;
      }
    }
  }

  int64_t rank_;
  int64_t world_size_;
  int device_index_;
  int64_t frame_bytes_;
  int64_t capacity_bytes_;
  int64_t staged_bytes_{0};
  at::ScalarType staged_scalar_type_{at::ScalarType::Undefined};
  bool has_staged_input_{false};
  bool staged_fast_path_{false};
  bool staged_owner_path_{false};
  uint64_t* local_stage_sequence_{nullptr};
  uint64_t* local_done_sequence_{nullptr};
  uint64_t* local_fused_sequence_{nullptr};
  uint64_t* local_reduced_sequence_{nullptr};
  int64_t two_shot_min_bytes_{-1};
  PeerPointers reduced_peers_{};
  PeerPointers peers_{};
  FusedPeerPointers fused_peer_slots_{};
  std::array<void*, kMaxDeterministicWorldSize> imported_bases_{};
};

std::atomic<int64_t> next_collective_handle{1};
std::mutex collective_states_mutex;
std::unordered_map<int64_t, std::shared_ptr<DeterministicCollectiveState>>
    collective_states;

std::shared_ptr<DeterministicCollectiveState> state_from_handle(int64_t handle) {
  TORCH_CHECK(handle != 0, "deterministic collective handle is closed");
  std::lock_guard<std::mutex> lock(collective_states_mutex);
  const auto it = collective_states.find(handle);
  TORCH_CHECK(
      it != collective_states.end(),
      "deterministic collective handle ",
      handle,
      " is unknown or already closed");
  return it->second;
}

}  // namespace

std::tuple<std::vector<int64_t>, int64_t> deterministic_collective_ipc_meta(
    torch::Tensor& tensor) {
  const c10::cuda::CUDAGuard device_guard(tensor.device());
  TORCH_CHECK(tensor.is_cuda(), "IPC tensor must be CUDA");
  TORCH_CHECK(tensor.is_contiguous(), "IPC tensor must be contiguous");
  TORCH_CHECK(tensor.numel() > 0, "cannot export an empty CUDA allocation");

  CUdeviceptr allocation_base = 0;
  size_t allocation_size = 0;
  const auto pointer = reinterpret_cast<CUdeviceptr>(tensor.data_ptr());
  TORCH_CHECK(
      cuPointerGetAttribute(
          &allocation_base,
          kPointerRangeStartAttribute,
          pointer) == CUDA_SUCCESS,
      "failed to query CUDA allocation base");
  TORCH_CHECK(
      cuPointerGetAttribute(
          &allocation_size,
          kPointerRangeSizeAttribute,
          pointer) == CUDA_SUCCESS,
      "failed to query CUDA allocation size");

#if defined(__HIP_PLATFORM_AMD__)
  const int64_t offset = static_cast<int64_t>(
      reinterpret_cast<uintptr_t>(pointer) -
      reinterpret_cast<uintptr_t>(allocation_base));
#else
  const int64_t offset = static_cast<int64_t>(pointer - allocation_base);
#endif
  const int64_t tensor_bytes = tensor.numel() * tensor.element_size();
  TORCH_CHECK(offset >= 0, "invalid negative CUDA allocation offset");
  TORCH_CHECK(
      static_cast<size_t>(offset + tensor_bytes) <= allocation_size,
      "IPC tensor exceeds its CUDA allocation");

  cudaIpcMemHandle_t handle{};
  AT_CUDA_CHECK(cudaIpcGetMemHandle(
      &handle,
      reinterpret_cast<void*>(allocation_base)));
  const auto* raw_handle = reinterpret_cast<const uint8_t*>(&handle);
  std::vector<int64_t> bytes(sizeof(handle));
  for (size_t byte = 0; byte < sizeof(handle); ++byte) {
    bytes[byte] = raw_handle[byte];
  }
  return std::make_tuple(bytes, offset);
}

int64_t deterministic_collective_create(
    torch::Tensor& staging,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<int64_t>& offsets,
    int64_t rank) {
  const c10::cuda::CUDAGuard device_guard(staging.device());
  auto state = std::make_shared<DeterministicCollectiveState>(
      staging,
      handles,
      offsets,
      rank);
  const int64_t handle = next_collective_handle.fetch_add(
      1, std::memory_order_relaxed);
  TORCH_CHECK(handle > 0, "deterministic collective handle space exhausted");
  {
    std::lock_guard<std::mutex> lock(collective_states_mutex);
    const bool inserted = collective_states.emplace(handle, state).second;
    TORCH_CHECK(inserted, "duplicate deterministic collective handle ", handle);
  }
  return handle;
}

void deterministic_collective_destroy(int64_t handle) {
  std::shared_ptr<DeterministicCollectiveState> state;
  {
    std::lock_guard<std::mutex> lock(collective_states_mutex);
    const auto it = collective_states.find(handle);
    TORCH_CHECK(
        it != collective_states.end(),
        "deterministic collective handle ",
        handle,
        " is unknown or already closed");
    state = std::move(it->second);
    collective_states.erase(it);
  }
}

void deterministic_collective_stage(int64_t handle, torch::Tensor& input) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->stage(input, stream);
}

void deterministic_collective_all_reduce(int64_t handle, torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(output.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_reduce(output, stream);
}

void deterministic_collective_prepare_staged(
    int64_t handle,
    torch::Tensor& input) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->prepare_staged(input, stream);
}

void deterministic_collective_all_reduce_staged(
    int64_t handle,
    torch::Tensor& input,
    torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_reduce_staged(input, output, stream);
}

void deterministic_collective_all_reduce_fused(
    int64_t handle,
    torch::Tensor& input,
    torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_reduce_fused(input, output, stream);
}

void deterministic_collective_set_two_shot_min_bytes(int64_t handle, int64_t min_bytes) {
  state_from_handle(handle)->set_two_shot_min_bytes(min_bytes);
}

int64_t deterministic_collective_two_shot_min_bytes(int64_t handle) {
  return state_from_handle(handle)->two_shot_min_bytes();
}

// Run the fused stage + all-gather for handle on the current stream of input's device.
void deterministic_collective_all_gather_fused(
    int64_t handle,
    torch::Tensor& input,
    torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_gather_fused(input, output, stream);
}

// Run all_gather_many for handle on the current stream of the first input's device.
void deterministic_collective_all_gather_many(
    int64_t handle,
    std::vector<torch::Tensor> inputs,
    std::vector<torch::Tensor> outputs) {
  TORCH_CHECK(!inputs.empty(), "all_gather_many requires at least one input");
  const c10::cuda::CUDAGuard device_guard(inputs.front().device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_gather_many(inputs, outputs, stream);
}

void deterministic_collective_reduce_scatter(int64_t handle, torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(output.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->reduce_scatter(output, stream);
}

// Gather every rank's previously staged input into output on the current stream of
// output's device.
void deterministic_collective_all_gather(int64_t handle, torch::Tensor& output) {
  const c10::cuda::CUDAGuard device_guard(output.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  state_from_handle(handle)->all_gather(output, stream);
}
