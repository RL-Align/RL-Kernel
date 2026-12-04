// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cmath>
#include <optional>
#include <tuple>

namespace {

constexpr int kLatentWidth = 64;
constexpr int kMaxTokens = 4096;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTile = kThreads * 4;
constexpr float kLogSqrt2Pi = 0.9189385332046727f;

struct StepCoefficients {
    float drift;
    float velocity_scale;
    float stddev;
    float inv_std;
    float log_normalizer;
};

StepCoefficients step_coefficients(float t, float next_t, float eta) {
#ifdef KERNEL_ALIGN_USE_FAST_MATH
    TORCH_CHECK(false, "BAGEL SDE requires a build with KERNEL_ALIGN_USE_FAST_MATH=0");
#endif
    TORCH_CHECK(0.0f <= next_t && next_t < t && t <= 1.0f,
                "expected 0 <= next_timestep < timestep <= 1");
    TORCH_CHECK(std::isfinite(eta) && eta > 0.0f, "invalid SDE noise level");

    const float dt = t - next_t;
    // Flow-GRPO uses the second schedule entry in the denominator at sigma=1.
    const float denominator = 1.0f - (t == 1.0f ? next_t : t);
    const float scaled_variance = (eta * eta) * (dt / denominator);
    const float variance = scaled_variance * t;
    TORCH_CHECK(std::isfinite(variance) && variance > 0.0f, "invalid FP32 SDE variance");

    // Combine dt with the drift factor before applying it to each latent element.
    const float drift = 0.5f * scaled_variance;
    const float stddev = std::sqrt(variance);
    return {drift, -std::fma(drift, 1.0f - t, dt), stddev, 1.0f / stddev,
            std::log(stddev) + kLogSqrt2Pi};
}

void check_latents(const at::Tensor& sample, const at::Tensor& other) {
    TORCH_CHECK(other.device() == sample.device() && other.sizes() == sample.sizes() &&
                    other.scalar_type() == at::kFloat && other.is_contiguous(),
                "BAGEL SDE latents must be matching contiguous CUDA FP32 tensors");
}

const int* check_inputs(
    const at::Tensor& sample, const at::Tensor& velocity, const at::Tensor& data,
    const std::optional<at::Tensor>& lengths) {
    TORCH_CHECK(sample.is_cuda() && sample.dim() == 3 && sample.size(2) == kLatentWidth &&
                    sample.size(0) > 0 && sample.size(0) <= 65535 &&
                    sample.size(1) > 0 && sample.size(1) <= kMaxTokens,
                "expected CUDA latents [batch, tokens, 64] with at most 4096 tokens");
    check_latents(sample, sample);
    check_latents(sample, velocity);
    check_latents(sample, data);
    if (!lengths) {
        return nullptr;
    }
    TORCH_CHECK(lengths->device() == sample.device() && lengths->scalar_type() == at::kInt &&
                    lengths->is_contiguous() && lengths->dim() == 1 &&
                    lengths->size(0) == sample.size(0),
                "BAGEL SDE lengths must be contiguous int32 [batch] on the sample device");
    return lengths->data_ptr<int>();
}

__device__ __forceinline__ int valid_elements(const int* lengths, int row, int width) {
    return lengths == nullptr ? width : max(0, min(lengths[row], width / kLatentWidth)) * kLatentWidth;
}

__device__ __forceinline__ float mean_offset(float x, float v, StepCoefficients step) {
    return __fmaf_rn(-step.drift, x, __fmul_rn(v, step.velocity_scale));
}

__device__ __forceinline__ float standardized_residual(
    float next, float x, float offset, StepCoefficients step) {
    // Subtract the original latent before the small drift, avoiding a rounded
    // x + offset in the residual when the final transition variance is small.
    return __fmul_rn(__fsub_rn(__fsub_rn(next, x), offset), step.inv_std);
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int stride = 16; stride > 0; stride /= 2) {
        value = __fadd_rn(value, __shfl_down_sync(0xffffffff, value, stride));
    }
    return value;
}

__global__ void sde_forward(
    const float* __restrict__ sample, const float* __restrict__ velocity,
    const float* __restrict__ data, const int* __restrict__ lengths,
    float* __restrict__ action, float* __restrict__ partials, int width,
    StepCoefficients step, bool replay) {
    __shared__ float warp_sums[kWarps];
    const int row = blockIdx.y;
    const int tile_start = blockIdx.x * kTile;
    const int end = valid_elements(lengths, row, width);
    const int64_t offset = static_cast<int64_t>(row) * width;
    float lane_sum = 0.0f;
    for (int i = tile_start + threadIdx.x; i < tile_start + kTile && i < width; i += kThreads) {
        const int64_t index = offset + i;
        if (i < end) {
            const float x = sample[index];
            const float offset = mean_offset(x, velocity[index], step);
            const float next =
                replay ? data[index] : __fadd_rn(x, __fmaf_rn(data[index], step.stddev, offset));
            action[index] = next;
            const float z = standardized_residual(next, x, offset, step);
            const float q = __fmul_rn(-0.5f, __fmul_rn(z, z));
            lane_sum = __fadd_rn(lane_sum, __fsub_rn(q, step.log_normalizer));
        } else {
            action[index] = 0.0f;
        }
    }

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float sum = warp_sum(lane_sum);
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const float tile_sum = warp_sum(lane < kWarps ? warp_sums[lane] : 0.0f);
        if (lane == 0) {
            partials[static_cast<int64_t>(row) * gridDim.x + blockIdx.x] = tile_sum;
        }
    }
}

__global__ void sum_tiles(
    const float* __restrict__ partials, const int* __restrict__ lengths,
    float* __restrict__ logp, int batch, int width, int tiles) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) {
        return;
    }

    const int active_tiles = (valid_elements(lengths, row, width) + kTile - 1) / kTile;
    const auto* request = partials + static_cast<int64_t>(row) * tiles;
    // Skip entirely padded tiles so padding never changes the request's arithmetic.
    float sum = request[0];
    for (int tile = 1; tile < active_tiles; ++tile) {
        sum = __fadd_rn(sum, request[tile]);
    }
    logp[row] = sum;
}

__global__ void sde_backward(
    const float* __restrict__ sample, const float* __restrict__ velocity,
    const float* __restrict__ action, const float* __restrict__ grad_logp,
    const int* __restrict__ lengths, float* __restrict__ dx, float* __restrict__ dv,
    int width, StepCoefficients step) {
    const int row = blockIdx.y;
    const int tile_start = blockIdx.x * kTile;
    const int end = valid_elements(lengths, row, width);
    const int64_t offset = static_cast<int64_t>(row) * width;
    const float grad_scale = __fmul_rn(grad_logp[row], step.inv_std);
    for (int i = tile_start + threadIdx.x; i < tile_start + kTile && i < width; i += kThreads) {
        const int64_t index = offset + i;
        if (i < end) {
            const float x = sample[index];
            const float offset = mean_offset(x, velocity[index], step);
            // The recorded action is constant. d(logp)/d(mean) = (action - mean) / variance.
            const float z = standardized_residual(action[index], x, offset, step);
            const float d_mean = __fmul_rn(z, grad_scale);
            dx[index] = __fmul_rn(d_mean, __fsub_rn(1.0f, step.drift));
            dv[index] = __fmul_rn(d_mean, step.velocity_scale);
        } else {
            dx[index] = 0.0f;
            dv[index] = 0.0f;
        }
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> bagel_flow_sde_forward(
    at::Tensor sample, at::Tensor velocity, at::Tensor data, std::optional<at::Tensor> lengths,
    float t, float next_t, float eta, bool replay) {
    const int* counts = check_inputs(sample, velocity, data, lengths);
    const auto step = step_coefficients(t, next_t, eta);
    const c10::cuda::CUDAGuard guard(sample.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int batch = sample.size(0);
    const int width = sample.size(1) * kLatentWidth;
    const int tiles = (width + kTile - 1) / kTile;
    auto action = at::empty_like(sample);
    auto logp = at::empty({batch}, sample.options());
    auto partials = tiles == 1 ? logp : at::empty({batch, tiles}, sample.options());
    const dim3 grid(tiles, batch);
    sde_forward<<<grid, kThreads, 0, stream>>>(
        sample.data_ptr<float>(), velocity.data_ptr<float>(), data.data_ptr<float>(), counts,
        action.data_ptr<float>(), partials.data_ptr<float>(), width, step, replay);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (tiles > 1) {
        sum_tiles<<<(batch + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            partials.data_ptr<float>(), counts, logp.data_ptr<float>(), batch, width, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {action, logp};
}

std::tuple<at::Tensor, at::Tensor> bagel_flow_sde_backward(
    at::Tensor sample, at::Tensor velocity, at::Tensor action, at::Tensor grad_logp,
    std::optional<at::Tensor> lengths, float t, float next_t, float eta) {
    const int* counts = check_inputs(sample, velocity, action, lengths);
    const auto step = step_coefficients(t, next_t, eta);
    const int batch = sample.size(0);
    TORCH_CHECK(grad_logp.device() == sample.device() && grad_logp.scalar_type() == at::kFloat &&
                    grad_logp.is_contiguous() && grad_logp.dim() == 1 && grad_logp.size(0) == batch,
                "grad_logp must be contiguous CUDA FP32 [batch]");

    const c10::cuda::CUDAGuard guard(sample.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int width = sample.size(1) * kLatentWidth;
    const dim3 grid((width + kTile - 1) / kTile, batch);
    auto dx = at::empty_like(sample);
    auto dv = at::empty_like(velocity);
    sde_backward<<<grid, kThreads, 0, stream>>>(
        sample.data_ptr<float>(), velocity.data_ptr<float>(), action.data_ptr<float>(),
        grad_logp.data_ptr<float>(), counts, dx.data_ptr<float>(), dv.data_ptr<float>(), width, step);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dv};
}
