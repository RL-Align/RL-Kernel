// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Target-id narrowing for the Muse softcap LM-head forwards (CUDA-graph capturable).
//
// Eager calls keep the host range check (it reads min/max back to the host and raises
// "target_ids out of range"). A host read is illegal while the current stream is
// capturing a CUDA graph, so a capturing call instead narrows the ids on the device:
// an id outside [min_id, V) becomes -2, which never equals a vocabulary column and is
// not the non-owning-rank sentinel -1. A saturating narrow means an int64 id can never
// wrap into a valid int32 id. Valid ids pass unchanged, so the bits of every in-range
// call are the same in eager mode and under graph replay.
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

inline bool softcap_stream_is_capturing() {
    return c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;
}

template <typename T>
__global__ void softcap_narrow_target_ids_kernel(const T *__restrict__ src, int *__restrict__ dst,
                                                 int64_t n, int64_t min_id, int64_t vocab) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t id = static_cast<int64_t>(src[i]);
        dst[i] = (id >= min_id && id < vocab) ? static_cast<int>(id) : -2;
    }
}

// Device-side replacement for target.to(kInt32) during capture (no host sync).
inline torch::Tensor softcap_narrow_target_ids_on_device(const torch::Tensor &target,
                                                         int64_t min_id, int64_t vocab) {
    auto src = target.contiguous();
    auto dst = torch::empty({src.numel()}, src.options().dtype(torch::kInt32));
    const int64_t n = src.numel();
    if (n == 0)
        return dst;
    constexpr int kThreads = 256;
    const int64_t blocks = (n + kThreads - 1) / kThreads;
    TORCH_CHECK(blocks <= 0x7fffffffLL, "too many target ids");
    auto stream = at::cuda::getCurrentCUDAStream();
    if (src.scalar_type() == at::kLong) {
        softcap_narrow_target_ids_kernel<int64_t><<<static_cast<unsigned>(blocks), kThreads, 0,
                                                    stream>>>(
            src.data_ptr<int64_t>(), dst.data_ptr<int>(), n, min_id, vocab);
    } else {
        TORCH_CHECK(src.scalar_type() == at::kInt, "target must be int32 or int64");
        softcap_narrow_target_ids_kernel<int><<<static_cast<unsigned>(blocks), kThreads, 0,
                                                stream>>>(
            src.data_ptr<int>(), dst.data_ptr<int>(), n, min_id, vocab);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

} // namespace
