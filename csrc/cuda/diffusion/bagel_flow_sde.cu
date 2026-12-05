// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <optional>
#include <tuple>

namespace {

constexpr int kLatentWidth = 64;
constexpr int kMaxTokens = 4096;
constexpr int kThreads = 256;
constexpr int kTile = kThreads * 4;
constexpr float kTwoPiE = 17.0794677734375f;
constexpr float kTwoPiETail = 6.719096177221218e-7f;  // FP32 remainder of 2 * pi * e
constexpr float kLogTwoPiE = 2.8378770664093453f;
using TileReduce = cub::BlockReduce<float, kThreads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;

struct StepCoefficients {
    float drift;
    float velocity_scale;
    float variance;
    float residual_scale;
    float unit_variance;
    float inv_unit_variance;
};

StepCoefficients step_coefficients(float t, float next_t, float eta) {
    TORCH_CHECK(0.0f <= next_t && next_t < t && t <= 1.0f,
                "expected 0 <= next_timestep < timestep <= 1");
    TORCH_CHECK(std::isfinite(eta) && eta > 0.0f, "invalid SDE noise level");

    const float dt = t - next_t;
    const float denominator = 1.0f - (t == 1.0f ? next_t : t);
    const float scaled_variance = (eta * eta) * (dt / denominator);
    const float variance = scaled_variance * t;
    TORCH_CHECK(std::isfinite(variance) && variance > 0.0f, "invalid FP32 SDE variance");

    const float drift = 0.5f * scaled_variance;
    // Scale by a power of two so centered squares can be summed before normalization.
    const int shift = std::ilogb(variance) / 2 + 2;
    const float unit_variance = std::ldexp(variance, -2 * shift);
    return {drift, -std::fma(drift, 1.0f - t, dt), variance,
            std::ldexp(1.0f, -shift), unit_variance, 1.0f / unit_variance};
}

float gaussian_log_center(float variance) {
    const float relative = std::fma(kTwoPiE, variance, -1.0f);
    return 0.5f * (std::abs(relative) < 0.5f
        ? std::log1p(std::fma(kTwoPiETail, variance, relative))
        : std::log(variance) + kLogTwoPiE);
}

const int* check_inputs(
    const at::Tensor& sample, const at::Tensor& velocity, const at::Tensor& data,
    const std::optional<at::Tensor>& lengths) {
    TORCH_CHECK(sample.is_cuda() && sample.dim() == 3 && sample.size(2) == kLatentWidth &&
                    sample.size(0) > 0 && sample.size(0) <= 65535 &&
                    sample.size(1) > 0 && sample.size(1) <= kMaxTokens,
                "expected CUDA latents [batch, tokens, 64] with at most 4096 tokens");
    for (const auto* tensor : {&sample, &velocity, &data}) {
        TORCH_CHECK(tensor->device() == sample.device() && tensor->sizes() == sample.sizes() &&
                        tensor->scalar_type() == at::kFloat && tensor->is_contiguous(),
                    "BAGEL SDE latents must be matching contiguous CUDA FP32 tensors");
    }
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

struct RequestTile {
    int64_t row_offset;
    int first;
    int end;
    int valid;
};

__device__ __forceinline__ RequestTile request_tile(const int* lengths, int width) {
    const int start = blockIdx.x * kTile;
    return {static_cast<int64_t>(blockIdx.y) * width, start + int(threadIdx.x),
            min(start + kTile, width), valid_elements(lengths, blockIdx.y, width)};
}

__device__ __forceinline__ float mean_offset(float x, float v, const StepCoefficients& step) {
    return __fmaf_rn(-step.drift, x, __fmul_rn(v, step.velocity_scale));
}

__device__ __forceinline__ float scaled_residual(
    float next, float x, float offset, const StepCoefficients& step) {
    return __fmul_rn(__fsub_rn(__fsub_rn(next, x), offset), step.residual_scale);
}

__device__ __forceinline__ float finish_logp(
    float centered_sum, int count, float inv_unit_variance, float log_center) {
    // Sum (residual^2 - variance), then apply the normalizer once per request.
    return __fmaf_rn(-0.5f * inv_unit_variance, centered_sum,
                     __fmul_rn(-static_cast<float>(count), log_center));
}

__global__ void sde_forward(
    const float* __restrict__ sample, const float* __restrict__ velocity,
    const float* __restrict__ data, const int* __restrict__ lengths,
    float* __restrict__ action, float* __restrict__ partials, int width,
    StepCoefficients step, float stddev, float log_center, bool replay) {
    __shared__ TileReduce::TempStorage storage;
    const auto tile = request_tile(lengths, width);
    float lane_sum = 0.0f;
    for (int i = tile.first; i < tile.end; i += kThreads) {
        const int64_t index = tile.row_offset + i;
        if (i >= tile.valid) {
            action[index] = 0.0f;
            continue;
        }
        const float x = sample[index];
        const float offset = mean_offset(x, velocity[index], step);
        const float next =
            replay ? data[index] : __fadd_rn(x, __fmaf_rn(data[index], stddev, offset));
        action[index] = next;
        const float r = scaled_residual(next, x, offset, step);
        lane_sum = __fadd_rn(lane_sum, __fmaf_rn(r, r, -step.unit_variance));
    }

    const float tile_sum = TileReduce(storage).Sum(lane_sum);
    if (threadIdx.x == 0) {
        partials[static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] =
            gridDim.x == 1 ? finish_logp(tile_sum, tile.valid, step.inv_unit_variance, log_center)
                           : tile_sum;
    }
}

__global__ void sum_tiles(
    const float* __restrict__ partials, const int* __restrict__ lengths,
    float* __restrict__ logp, int batch, int width, int tiles,
    float inv_unit_variance, float log_center) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) {
        return;
    }

    const int valid = valid_elements(lengths, row, width);
    const int active_tiles = (valid + kTile - 1) / kTile;
    const auto* request = partials + static_cast<int64_t>(row) * tiles;
    float sum = request[0];
    for (int tile = 1; tile < active_tiles; ++tile) {
        sum = __fadd_rn(sum, request[tile]);
    }
    logp[row] = finish_logp(sum, valid, inv_unit_variance, log_center);
}

__global__ void sde_backward(
    const float* __restrict__ sample, const float* __restrict__ velocity,
    const float* __restrict__ action, const float* __restrict__ grad_logp,
    const int* __restrict__ lengths, float* __restrict__ dx, float* __restrict__ dv,
    int width, StepCoefficients step) {
    const auto tile = request_tile(lengths, width);
    const float grad_scale = __fmul_rn(
        __fmul_rn(grad_logp[blockIdx.y], step.residual_scale), step.inv_unit_variance);
    for (int i = tile.first; i < tile.end; i += kThreads) {
        const int64_t index = tile.row_offset + i;
        if (i >= tile.valid) {
            dx[index] = 0.0f;
            dv[index] = 0.0f;
            continue;
        }
        const float x = sample[index];
        const float offset = mean_offset(x, velocity[index], step);
        const float r = scaled_residual(action[index], x, offset, step);
        const float d_mean = __fmul_rn(r, grad_scale);
        dx[index] = __fmul_rn(d_mean, __fsub_rn(1.0f, step.drift));
        dv[index] = __fmul_rn(d_mean, step.velocity_scale);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> bagel_flow_sde_forward(
    at::Tensor sample, at::Tensor velocity, at::Tensor data, std::optional<at::Tensor> lengths,
    float t, float next_t, float eta, bool replay) {
    const int* counts = check_inputs(sample, velocity, data, lengths);
    const auto step = step_coefficients(t, next_t, eta);
    const float log_center = gaussian_log_center(step.variance);
    const float stddev = replay ? 0.0f : std::sqrt(step.variance);
    const c10::cuda::CUDAGuard guard(sample.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int batch = sample.size(0);
    const int width = sample.size(1) * kLatentWidth;
    const int tiles = (width + kTile - 1) / kTile;
    auto action = at::empty_like(sample);
    auto logp = at::empty({batch}, sample.options());
    auto partials = tiles == 1 ? logp : at::empty({batch, tiles}, sample.options());
    sde_forward<<<dim3(tiles, batch), kThreads, 0, stream>>>(
        sample.data_ptr<float>(), velocity.data_ptr<float>(), data.data_ptr<float>(), counts,
        action.data_ptr<float>(), partials.data_ptr<float>(), width, step, stddev, log_center, replay);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (tiles > 1) {
        sum_tiles<<<(batch + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            partials.data_ptr<float>(), counts, logp.data_ptr<float>(), batch, width, tiles,
            step.inv_unit_variance, log_center);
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
