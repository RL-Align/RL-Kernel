// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>

namespace {

constexpr int kLatentWidth = 64;
constexpr int kMaxTokens = 4096;
constexpr int kThreads = 256;
constexpr int kBackwardThreads = 64;
constexpr int kVectorWidth = 4;
constexpr int kTile = kThreads * kVectorWidth;
constexpr int kInlineLengths = 8;
constexpr int kWarpSize = 32;
constexpr int kMergeRows = 4;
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

struct RequestLengths {
    const int* device = nullptr;
    // Four uint16 lengths per word when counts fit in launch parameters.
    uint64_t packed[2] = {};
    bool inline_counts = false;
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

RequestLengths check_inputs(
    const at::Tensor& sample, const at::Tensor& velocity, const at::Tensor& data,
    const std::optional<at::Tensor>& lengths) {
    TORCH_CHECK(sample.is_cuda() && sample.dim() == 3 && sample.size(2) == kLatentWidth &&
                    sample.size(0) > 0 && sample.size(0) <= 65535 &&
                    sample.size(1) > 0 && sample.size(1) <= kMaxTokens,
                "expected CUDA latents [batch, tokens, 64] with at most 4096 tokens");
    for (const auto* tensor : {&sample, &velocity, &data}) {
        TORCH_CHECK(tensor->device() == sample.device() && tensor->sizes() == sample.sizes() &&
                        tensor->is_contiguous(),
                    "BAGEL SDE latents must be matching contiguous CUDA tensors");
    }
    TORCH_CHECK(data.scalar_type() == at::kFloat, "BAGEL SDE noise and observed actions must be FP32");
    if (!lengths) {
        return {};
    }
    TORCH_CHECK(lengths->scalar_type() == at::kInt && lengths->is_contiguous() &&
                    lengths->dim() == 1 && lengths->size(0) == sample.size(0),
                "BAGEL SDE lengths must be contiguous int32 [batch]");
    RequestLengths result;
    if (lengths->device() == sample.device()) {
        result.device = lengths->data_ptr<int>();
    } else {
        TORCH_CHECK(lengths->device().is_cpu() && sample.size(0) <= kInlineLengths,
                    "BAGEL SDE CPU lengths support up to eight requests");
        result.inline_counts = true;
        const auto* counts = lengths->data_ptr<int>();
        for (int row = 0; row < sample.size(0); ++row) {
            const int count = std::max(0, std::min(counts[row], int(sample.size(1))));
            result.packed[row / 4] |= uint64_t(count) << (16 * (row % 4));
        }
    }
    return result;
}

template <typename Launch>
void dispatch_latent(const at::Tensor& tensor, Launch launch) {
    switch (tensor.scalar_type()) {
        case at::kFloat: return launch(tensor.data_ptr<float>());
        case at::kHalf: return launch(tensor.data_ptr<at::Half>());
        case at::kBFloat16: return launch(tensor.data_ptr<at::BFloat16>());
        default: TORCH_CHECK(false, "BAGEL SDE latents must be FP32, FP16, or BF16");
    }
}

template <typename T>
struct alignas(sizeof(T) * kVectorWidth) Vector4 {
    T values[kVectorWidth];
};

bool aligned_io(const void* x, const void* v, const void* data) {
    const auto addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(v) |
                           reinterpret_cast<uintptr_t>(data);
    return addresses % alignof(Vector4<float>) == 0;
}

template <typename T>
__device__ __forceinline__ Vector4<T> load4(const T* ptr, bool aligned) {
    if (aligned) return *reinterpret_cast<const Vector4<T>*>(ptr);
    return {{ptr[0], ptr[1], ptr[2], ptr[3]}};
}

__device__ __forceinline__ int valid_elements(const RequestLengths& lengths, int row, int width) {
    if (lengths.inline_counts) {
        const uint64_t counts = row < 4 ? lengths.packed[0] : lengths.packed[1];
        return int((counts >> (16 * (row % 4))) & 0xffff) * kLatentWidth;
    }
    return lengths.device == nullptr ? width
        : max(0, min(lengths.device[row], width / kLatentWidth)) * kLatentWidth;
}

struct RequestTile {
    int64_t row_offset;
    int first;
    int end;
    int valid;
};

template <int Threads>
__device__ __forceinline__ RequestTile request_tile(const RequestLengths& lengths, int width) {
    constexpr int tile_width = Threads * kVectorWidth;
    const int start = blockIdx.x * tile_width;
    return {static_cast<int64_t>(blockIdx.y) * width, start + int(threadIdx.x) * kVectorWidth,
            min(start + tile_width, width), valid_elements(lengths, blockIdx.y, width)};
}

__device__ __forceinline__ float mean_offset(float x, float v, const StepCoefficients& step) {
    return __fmaf_rn(-step.drift, x, __fmul_rn(v, step.velocity_scale));
}

__device__ __forceinline__ float transition_residual(float next, float x, float offset) {
    return __fsub_rn(__fsub_rn(next, x), offset);
}

__device__ __forceinline__ float finish_logp(
    float centered_sum, int count, float inv_unit_variance, float log_center) {
    // Sum (residual^2 - variance), then apply the normalizer once per request.
    return __fmaf_rn(-0.5f * inv_unit_variance, centered_sum,
                     __fmul_rn(-static_cast<float>(count), log_center));
}

template <typename Sample, typename Velocity>
__global__ void sde_forward(
    const Sample* sample, const Velocity* velocity,
    const float* __restrict__ data, RequestLengths lengths,
    float* __restrict__ action, float* __restrict__ partials, int width,
    StepCoefficients step, float stddev, float log_center, bool replay, bool aligned) {
    __shared__ TileReduce::TempStorage storage;
    const auto tile = request_tile<kThreads>(lengths, width);
    float lane_sum = 0.0f;
    if (tile.first < tile.end) {
        const int64_t index = tile.row_offset + tile.first;
        Vector4<float> next_latent{};
        if (tile.first < tile.valid) {
            const auto xs = load4(sample + index, aligned);
            const auto vs = load4(velocity + index, aligned);
            const auto ds = load4(data + index, aligned);
#pragma unroll
            for (int i = 0; i < kVectorWidth; ++i) {
                const float x = static_cast<float>(xs.values[i]);
                const float offset = mean_offset(x, static_cast<float>(vs.values[i]), step);
                const float next = replay ? ds.values[i]
                    : __fadd_rn(x, __fmaf_rn(ds.values[i], stddev, offset));
                next_latent.values[i] = next;
                const float r = __fmul_rn(transition_residual(next, x, offset), step.residual_scale);
                lane_sum = __fadd_rn(lane_sum, __fmaf_rn(r, r, -step.unit_variance));
            }
        }
        *reinterpret_cast<Vector4<float>*>(action + index) = next_latent;
    }

    const float tile_sum = TileReduce(storage).Sum(lane_sum);
    if (threadIdx.x == 0) {
        partials[static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] =
            gridDim.x == 1 ? finish_logp(tile_sum, tile.valid, step.inv_unit_variance, log_center)
                           : tile_sum;
    }
}

__global__ void sum_tiles(
    const float* __restrict__ partials, RequestLengths lengths,
    float* __restrict__ logp, int batch, int width, int tiles,
    float inv_unit_variance, float log_center) {
    const int row = blockIdx.x * kMergeRows + threadIdx.x / kWarpSize;
    if (row >= batch) {
        return;
    }

    const int lane = threadIdx.x % kWarpSize;
    const int valid = valid_elements(lengths, row, width);
    const int active_tiles = (valid + kTile - 1) / kTile;
    const auto* request = partials + static_cast<int64_t>(row) * tiles;
    float sum = 0.0f;
    for (int tile = lane; tile < active_tiles; tile += kWarpSize) {
        sum = __fadd_rn(sum, request[tile]);
    }
    // Use the same tree for the request regardless of the surrounding padding.
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    }
    if (lane == 0) {
        logp[row] = finish_logp(active_tiles <= 1 ? request[0] : sum, valid,
                                inv_unit_variance, log_center);
    }
}

template <typename T>
__device__ __forceinline__ void store_gradient(
    T* output, int64_t index, const Vector4<float>& d_mean, float scale) {
    Vector4<T> grad;
#pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        grad.values[i] = static_cast<T>(__fmul_rn(d_mean.values[i], scale));
    }
    *reinterpret_cast<Vector4<T>*>(output + index) = grad;
}

template <typename T>
__device__ __noinline__ void store_rescaled_gradient(
    T* output, int64_t index, Vector4<float> residuals, float upstream, float scale,
    float residual_scale, float inv_unit_variance) {
    // Multiply FP32 fractions first, then apply the combined power of two once.
    int upstream_exp, scale_exp;
    const float upstream_frac = frexpf(upstream, &upstream_exp);
    const float scale_frac = frexpf(scale, &scale_exp);
    const float factor = __fmul_rn(__fmul_rn(upstream_frac, scale_frac), inv_unit_variance);
    const int exponent = upstream_exp + scale_exp + 2 * ilogbf(residual_scale);
    Vector4<T> grad;
#pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        const float residual = residuals.values[i];
        int residual_exp = 0;
        const float fraction = isfinite(residual) ? frexpf(residual, &residual_exp) : residual;
        grad.values[i] = static_cast<T>(ldexpf(__fmul_rn(fraction, factor), exponent + residual_exp));
    }
    *reinterpret_cast<Vector4<T>*>(output + index) = grad;
}

template <typename Sample, typename Velocity>
__global__ void sde_backward(
    const Sample* sample, const Velocity* velocity,
    const float* __restrict__ action, const float* __restrict__ grad_logp,
    RequestLengths lengths, Sample* __restrict__ dx, Velocity* __restrict__ dv,
    int width, StepCoefficients step, bool aligned) {
    const auto tile = request_tile<kBackwardThreads>(lengths, width);
    if (tile.first >= tile.end) return;
    const int64_t index = tile.row_offset + tile.first;
    if (tile.first >= tile.valid) {
        if (dx) *reinterpret_cast<Vector4<Sample>*>(dx + index) = {};
        if (dv) *reinterpret_cast<Vector4<Velocity>*>(dv + index) = {};
        return;
    }
    const auto xs = load4(sample + index, aligned);
    const auto vs = load4(velocity + index, aligned);
    const auto next = load4(action + index, aligned);
    const float upstream = grad_logp[blockIdx.y];
    const float scaled_upstream = __fmul_rn(upstream, step.residual_scale);
    const float grad_scale = __fmul_rn(scaled_upstream, step.inv_unit_variance);
    const float sample_scale = __fsub_rn(1.0f, step.drift);
    // A finite score bounds each scaled residual below 2^64. Very large upstream
    // factors can still overflow before the final input scale attenuates them.
    const bool rescale = isfinite(upstream) && upstream != 0.0f &&
        (fabsf(grad_scale) >= 0x1p63f || fabsf(scaled_upstream) < FLT_MIN ||
         fabsf(sample_scale) > 1.0f || fabsf(step.velocity_scale) > 1.0f);
    Vector4<float> values;
#pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        const float x = static_cast<float>(xs.values[i]);
        const float offset = mean_offset(x, static_cast<float>(vs.values[i]), step);
        const float r = transition_residual(next.values[i], x, offset);
        values.values[i] = rescale ? r : __fmul_rn(__fmul_rn(r, step.residual_scale), grad_scale);
    }
    if (rescale) {
        if (dx) store_rescaled_gradient(dx, index, values, upstream, sample_scale,
                                        step.residual_scale, step.inv_unit_variance);
        if (dv) store_rescaled_gradient(dv, index, values, upstream, step.velocity_scale,
                                        step.residual_scale, step.inv_unit_variance);
    } else {
        if (dx) store_gradient(dx, index, values, sample_scale);
        if (dv) store_gradient(dv, index, values, step.velocity_scale);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> bagel_flow_sde_forward(
    at::Tensor sample, at::Tensor velocity, at::Tensor data, std::optional<at::Tensor> lengths,
    float t, float next_t, float eta, bool replay) {
    const auto counts = check_inputs(sample, velocity, data, lengths);
    const auto step = step_coefficients(t, next_t, eta);
    const float log_center = gaussian_log_center(step.variance);
    const float stddev = replay ? 0.0f : std::sqrt(step.variance);
    const c10::cuda::CUDAGuard guard(sample.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int batch = sample.size(0);
    const int width = sample.size(1) * kLatentWidth;
    const int tiles = (width + kTile - 1) / kTile;
    const auto options = sample.options().dtype(at::kFloat);
    auto action = at::empty(sample.sizes(), options);
    auto logp = at::empty({batch}, options);
    auto partials = tiles == 1 ? logp : at::empty({batch, tiles}, options);
    const auto* input = data.data_ptr<float>();
    const bool aligned = aligned_io(sample.data_ptr(), velocity.data_ptr(), input);
    dispatch_latent(sample, [&](auto* x) {
        dispatch_latent(velocity, [&](auto* v) {
            sde_forward<<<dim3(tiles, batch), kThreads, 0, stream>>>(
                x, v, input, counts, action.data_ptr<float>(), partials.data_ptr<float>(),
                width, step, stddev, log_center, replay, aligned);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (tiles > 1) {
        sum_tiles<<<(batch + kMergeRows - 1) / kMergeRows, kMergeRows * kWarpSize, 0, stream>>>(
            partials.data_ptr<float>(), counts, logp.data_ptr<float>(), batch, width, tiles,
            step.inv_unit_variance, log_center);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {action, logp};
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> bagel_flow_sde_backward(
    at::Tensor sample, at::Tensor velocity, at::Tensor action, at::Tensor grad_logp,
    std::optional<at::Tensor> lengths, float t, float next_t, float eta,
    bool need_sample_grad, bool need_velocity_grad) {
    const auto counts = check_inputs(sample, velocity, action, lengths);
    const auto step = step_coefficients(t, next_t, eta);
    const int batch = sample.size(0);
    TORCH_CHECK(grad_logp.device() == sample.device() && grad_logp.scalar_type() == at::kFloat &&
                    grad_logp.is_contiguous() && grad_logp.dim() == 1 && grad_logp.size(0) == batch,
                "grad_logp must be contiguous CUDA FP32 [batch]");

    const c10::cuda::CUDAGuard guard(sample.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int width = sample.size(1) * kLatentWidth;
    constexpr int tile_width = kBackwardThreads * kVectorWidth;
    const dim3 grid((width + tile_width - 1) / tile_width, batch);
    auto dx = need_sample_grad ? std::make_optional(at::empty_like(sample)) : std::nullopt;
    auto dv = need_velocity_grad ? std::make_optional(at::empty_like(velocity)) : std::nullopt;
    if (!dx && !dv) return {};
    const auto* observed = action.data_ptr<float>();
    const bool aligned = aligned_io(sample.data_ptr(), velocity.data_ptr(), observed);
    dispatch_latent(sample, [&](auto* x) {
        using Sample = std::remove_pointer_t<decltype(x)>;
        dispatch_latent(velocity, [&](auto* v) {
            using Velocity = std::remove_pointer_t<decltype(v)>;
            sde_backward<<<grid, kBackwardThreads, 0, stream>>>(
                x, v, observed, grad_logp.data_ptr<float>(), counts,
                dx ? dx->data_ptr<Sample>() : nullptr, dv ? dv->data_ptr<Velocity>() : nullptr,
                width, step, aligned);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dv};
}
