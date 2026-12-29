// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#ifdef __USE_FAST_MATH__
#error "Kimi-K3.1 DSA indexer requires IEEE FP32 arithmetic"
#endif

namespace {
using at::Tensor;
constexpr int kDim = 128;
constexpr int kHeads = 32;
constexpr int kTile = 32;  // One key per lane.
constexpr int kHeadWarps = 4;
constexpr int kThreads = kTile * kHeadWarps;
constexpr float kFp8Max = 448.0f;
constexpr float kAmaxFloor = 1e-4f;

// Exactly rounded FP32 constants for 32**-0.5 and 128**-0.5.
constexpr float kGateScale = 0.1767766952966369f;
constexpr float kSoftmaxScale = 0.08838834764831845f;

void check_sm90(const Tensor& tensor) {
    TORCH_CHECK(tensor.is_cuda(), "DSA indexer requires NVIDIA CUDA SM90");
    const auto* props = at::cuda::getDeviceProperties(tensor.get_device());
    TORCH_CHECK(props->major == 9 && props->minor == 0, "DSA indexer requires CUDA SM90");
}

void check_dense(const Tensor& x, const Tensor& like, at::ScalarType dtype) {
    TORCH_CHECK(x.device() == like.device() && x.scalar_type() == dtype && x.is_contiguous(),
                "DSA indexer requires contiguous inputs of the expected dtype on one device");
}

void check_cache(const Tensor& cache, const Tensor& like, int64_t page_size) {
    TORCH_CHECK(page_size > 0 && page_size <= INT32_MAX / (kDim + 4),
                "invalid DSA index cache page size");
    const int64_t bytes = page_size * (kDim + 4);
    TORCH_CHECK(cache.device() == like.device() && cache.scalar_type() == at::kByte &&
                    cache.dim() == 2 && cache.size(1) == bytes && cache.stride(1) == 1 &&
                    cache.stride(0) >= bytes && cache.stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0,
                "invalid DSA FP8 index cache shape, strides or alignment");
}

__global__ void layer_norm_kernel(const __nv_bfloat16* raw, const __nv_bfloat16* weight,
                                  const __nv_bfloat16* bias, __nv_bfloat16* key) {
    __shared__ float values[kDim];
    __shared__ float mean, stddev;
    const int d = threadIdx.x;
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * kDim + d;
    const float x = __bfloat162float(raw[offset]);
    values[d] = x;
    __syncthreads();
    if (d == 0) {
        float sum = 0.0f;
        for (int i = 0; i < kDim; ++i) sum = __fadd_rn(sum, values[i]);
        mean = __fmul_rn(sum, 1.0f / kDim);
        float variance = 0.0f;
        for (int i = 0; i < kDim; ++i) {
            const float centered = __fsub_rn(values[i], mean);
            variance = __fadd_rn(variance, __fmul_rn(centered, centered));
        }
        stddev = __fsqrt_rn(__fadd_rn(__fmul_rn(variance, 1.0f / kDim), 1e-5f));
    }
    __syncthreads();
    const float normalized = __fdiv_rn(__fsub_rn(x, mean), stddev);
    key[offset] = __float2bfloat16_rn(
        __fadd_rn(__fmul_rn(normalized, __bfloat162float(weight[d])), __bfloat162float(bias[d])));
}

template <bool Query, bool Paged>
__global__ void quantize_kernel(const __nv_bfloat16* input, const __nv_bfloat16* gate,
                               uint8_t* codes, float* scales, float* weights, int64_t rows,
                               const int64_t* slots, uint8_t* cache, int64_t pages,
                               int64_t page_size, int64_t page_stride) {
    const int lane = threadIdx.x % 32;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (kThreads / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    int64_t slot = 0;
    if constexpr (Paged) {
        slot = slots[row];
        if (slot < 0 || slot / page_size >= pages) return;
    }
    float x[kDim / 32];
    float amax = kAmaxFloor;
    #pragma unroll
    for (int i = 0; i < kDim / 32; ++i) {
        x[i] = __bfloat162float(input[row * kDim + i * 32 + lane]);
        amax = fmaxf(amax, fabsf(x[i]));
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
    }
    const float scale = Query ? __fmul_rn(amax, 1.0f / kFp8Max) : __fdiv_rn(amax, kFp8Max);
    const float inverse = Query ? 0.0f : __fdiv_rn(1.0f, scale);

    uint8_t* row_codes;
    float* row_scale;
    if constexpr (Paged) {
        auto* page = cache + (slot / page_size) * page_stride;
        const auto offset = slot % page_size;
        row_codes = page + offset * kDim;
        row_scale = reinterpret_cast<float*>(page + page_size * kDim) + offset;
    } else {
        row_codes = codes + row * kDim;
        row_scale = scales + row;
    }
    #pragma unroll
    for (int i = 0; i < kDim / 32; ++i) {
        const float value = Query ? __fdiv_rn(x[i], scale) : __fmul_rn(x[i], inverse);
        // NVIDIA's E4M3 conversion is round-to-nearest-even with saturation at +/-448.
        row_codes[i * 32 + lane] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) {
        *row_scale = scale;
        if constexpr (Query) {
            const float rounded_gate = __bfloat162float(
                __float2bfloat16_rn(__fmul_rn(__bfloat162float(gate[row]), kGateScale)));
            weights[row] = __fmul_rn(__fmul_rn(rounded_gate, scale), kSoftmaxScale);
        }
    }
}

__device__ float decode(__nv_bfloat16 value) { return __bfloat162float(value); }

__device__ float decode(uint8_t value) {
    __nv_fp8_e4m3 fp8;
    fp8.__x = value;
    return static_cast<float>(fp8);
}

template <typename Code, bool Paged>
__global__ void score_kernel(const Code* q, const Code* keys, const float* weights,
                            const float* scales, const int32_t* starts, const int32_t* ends,
                            const int32_t* table, int64_t table_width, int64_t page_size,
                            int64_t page_stride, int64_t pages, int64_t width,
                            int64_t tiles_per_row, float* scores) {
    constexpr bool fp8 = std::is_same_v<Code, uint8_t>;
    const int64_t r = blockIdx.x / tiles_per_row;
    const int64_t first = (blockIdx.x % tiles_per_row) * kTile;
    const int lane = threadIdx.x % kTile;
    const int warp = threadIdx.x / kTile;
    const int64_t c = first + lane;
    const int start = starts[r];
    const int end = ends[r];
    if (first >= end || first + kTile <= start || start >= end) {
        if (warp == 0 && c < width) scores[r * width + c] = -CUDART_INF_F;
        return;
    }

    __shared__ int64_t key_offsets[kTile];
    __shared__ float key_scales[kTile];
    // Pad the lane dimension for conflict-free transpose on load and lane reads in the dot.
    __shared__ float key_tile[kDim][kTile + 1];
    __shared__ float query[kHeads][kDim];
    __shared__ float terms[kHeads][kTile];

    if (warp == 0) {
        int64_t offset = -1;
        float scale = 1.0f;
        if (c >= start && c < end && c < width) {
            if constexpr (Paged) {
                if (c / page_size < table_width) {
                    const int page = table[r * table_width + c / page_size];
                    if (page >= 0 && page < pages) {
                        const int64_t within = c % page_size;
                        offset = page * page_stride + within * kDim;
                        if constexpr (fp8) {
                            const Code* page_base = keys + page * page_stride;
                            scale = reinterpret_cast<const float*>(page_base + page_size * kDim)
                                        [within];
                        }
                    }
                }
            } else {
                offset = c * kDim;
                if constexpr (fp8) scale = scales[c];
            }
        }
        key_offsets[lane] = offset;
        if constexpr (fp8) key_scales[lane] = scale;
    }
    for (int i = threadIdx.x; i < kHeads * kDim; i += kThreads) {
        query[i / kDim][i % kDim] = decode(q[r * kHeads * kDim + i]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kTile * kDim; i += kThreads) {
        const int64_t offset = key_offsets[i / kDim];
        const int d = i % kDim;
        key_tile[d][i / kDim] = offset < 0 ? 0.0f : decode(keys[offset + d]);
    }
    __syncthreads();
    if (key_offsets[lane] >= 0) {
        for (int h = warp; h < kHeads; h += kHeadWarps) {
            float dot = 0.0f;
            #pragma unroll 8
            for (int d = 0; d < kDim; ++d) {
                dot = __fadd_rn(dot, __fmul_rn(query[h][d], key_tile[d][lane]));
            }
            const float activated = dot < 0.0f ? 0.0f : dot;
            terms[h][lane] = __fmul_rn(activated, weights[r * kHeads + h]);
        }
    }
    __syncthreads();
    if (warp == 0 && c < width) {
        float score = -CUDART_INF_F;
        if (key_offsets[lane] >= 0) {
            score = 0.0f;
            #pragma unroll
            for (int h = 0; h < kHeads; ++h) score = __fadd_rn(score, terms[h][lane]);
            if constexpr (fp8) score = __fmul_rn(score, key_scales[lane]);
        }
        scores[r * width + c] = score;
    }
}

template <typename Code, bool Paged>
void launch_scores(const Tensor& q, const Tensor& keys, const Tensor& weights,
                   const std::optional<Tensor>& scales, const Tensor& starts, const Tensor& ends,
                   const std::optional<Tensor>& table, int64_t page_size, Tensor& scores) {
    const auto width = scores.size(1);
    const auto tiles = (width + kTile - 1) / kTile;
    TORCH_CHECK(q.size(0) <= INT32_MAX / tiles, "DSA indexer score grid is too large");
    score_kernel<Code, Paged><<<q.size(0) * tiles, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const Code*>(q.data_ptr()), static_cast<const Code*>(keys.data_ptr()),
        weights.data_ptr<float>(), scales ? scales->data_ptr<float>() : nullptr,
        starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
        table ? table->data_ptr<int32_t>() : nullptr, table ? table->size(1) : 0,
        page_size, Paged ? keys.stride(0) : 0, Paged ? keys.size(0) : 0, width, tiles,
        scores.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Query, bool Paged>
void launch_quantize(const Tensor& input, const Tensor& gate, Tensor& codes, Tensor& scales,
                     Tensor& weights, const Tensor& slots, Tensor& cache, int64_t page_size) {
    const auto rows = input.numel() / kDim;
    if (!rows) return;
    const auto blocks = (rows + kThreads / 32 - 1) / (kThreads / 32);
    TORCH_CHECK(blocks <= INT32_MAX, "DSA indexer quantization grid is too large");
    quantize_kernel<Query, Paged><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const __nv_bfloat16*>(input.data_ptr()),
        Query ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr,
        Paged ? nullptr : static_cast<uint8_t*>(codes.data_ptr()),
        Paged ? nullptr : scales.data_ptr<float>(), Query ? weights.data_ptr<float>() : nullptr,
        rows, Paged ? slots.data_ptr<int64_t>() : nullptr, Paged ? cache.data_ptr<uint8_t>() : nullptr,
        Paged ? cache.size(0) : 0, page_size, Paged ? cache.stride(0) : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

Tensor dsa_indexer_layer_norm_cuda(const Tensor& raw, const Tensor& weight, const Tensor& bias) {
    check_sm90(raw);
    const c10::cuda::CUDAGuard guard(raw.device());
    for (const auto* x : {&raw, &weight, &bias}) check_dense(*x, raw, at::kBFloat16);
    TORCH_CHECK(raw.dim() == 2 && raw.size(1) == kDim && raw.size(0) <= INT32_MAX &&
                    weight.sizes() == at::IntArrayRef{kDim} && bias.sizes() == weight.sizes(),
                "invalid DSA indexer LayerNorm shapes");
    auto result = at::empty_like(raw);
    if (raw.size(0)) {
        layer_norm_kernel<<<raw.size(0), kDim, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const __nv_bfloat16*>(raw.data_ptr()),
            static_cast<const __nv_bfloat16*>(weight.data_ptr()),
            static_cast<const __nv_bfloat16*>(bias.data_ptr()),
            static_cast<__nv_bfloat16*>(result.data_ptr()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

std::vector<Tensor> dsa_indexer_quantize_q_cuda(const Tensor& q, const Tensor& gate) {
    check_sm90(q);
    const c10::cuda::CUDAGuard guard(q.device());
    check_dense(q, q, at::kBFloat16);
    check_dense(gate, q, at::kBFloat16);
    TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kDim &&
                    gate.sizes() == (at::IntArrayRef{q.size(0), kHeads}),
                "invalid DSA indexer query or gate shape");
    auto codes = at::empty(q.sizes(), q.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty(gate.sizes(), q.options().dtype(at::kFloat));
    auto weights = at::empty_like(scales);
    Tensor unused;
    launch_quantize<true, false>(q, gate, codes, scales, weights, unused, unused, 0);
    return {codes, scales, weights};
}

std::vector<Tensor> dsa_indexer_quantize_k_cuda(const Tensor& k) {
    check_sm90(k);
    const c10::cuda::CUDAGuard guard(k.device());
    check_dense(k, k, at::kBFloat16);
    TORCH_CHECK(k.dim() == 2 && k.size(1) == kDim, "invalid DSA indexer key shape");
    auto codes = at::empty(k.sizes(), k.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({k.size(0)}, k.options().dtype(at::kFloat));
    Tensor unused;
    launch_quantize<false, false>(k, unused, codes, scales, unused, unused, unused, 0);
    return {codes, scales};
}

void dsa_indexer_store_k_cuda(const Tensor& k, Tensor cache, const Tensor& slots, int64_t page_size) {
    check_sm90(k);
    const c10::cuda::CUDAGuard guard(k.device());
    check_dense(k, k, at::kBFloat16);
    check_dense(slots, k, at::kLong);
    check_cache(cache, k, page_size);
    TORCH_CHECK(k.dim() == 2 && k.size(1) == kDim &&
                    slots.sizes() == at::IntArrayRef{k.size(0)},
                "invalid DSA indexer key or slot shape");
    Tensor unused;
    launch_quantize<false, true>(k, unused, unused, unused, unused, slots, cache, page_size);
}

Tensor dsa_indexer_scores_cuda(const Tensor& q, const Tensor& keys, const Tensor& weights,
                              const std::optional<Tensor>& scales, const Tensor& starts,
                              const Tensor& ends, int64_t width, const std::optional<Tensor>& table,
                              int64_t page_size, const std::optional<Tensor>& out) {
    check_sm90(q);
    const c10::cuda::CUDAGuard guard(q.device());
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    const auto dtype = fp8 ? at::kFloat8_e4m3fn : at::kBFloat16;
    check_dense(q, q, dtype);
    check_dense(weights, q, at::kFloat);
    check_dense(starts, q, at::kInt);
    check_dense(ends, q, at::kInt);
    TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kDim &&
                    weights.sizes() == (at::IntArrayRef{q.size(0), kHeads}) &&
                    starts.sizes() == at::IntArrayRef{q.size(0)} && ends.sizes() == starts.sizes() &&
                    width >= 0 && width <= INT32_MAX,
                "invalid DSA indexer scoring shapes");
    TORCH_CHECK(scales.has_value() == (fp8 && !table), "unexpected DSA key scales");
    if (table) {
        check_dense(*table, q, at::kInt);
        TORCH_CHECK(table->dim() == 2 && table->size(0) == q.size(0) && page_size > 0,
                    "invalid DSA indexer page table");
        if (fp8) {
            check_cache(keys, q, page_size);
        } else {
            check_dense(keys, q, dtype);
            TORCH_CHECK(keys.dim() == 3 && keys.size(1) == page_size && keys.size(2) == kDim,
                        "invalid DSA indexer BF16 cache");
        }
    } else {
        check_dense(keys, q, dtype);
        TORCH_CHECK(keys.sizes() == (at::IntArrayRef{width, kDim}), "invalid DSA key shape");
    }
    if (scales) {
        check_dense(*scales, q, at::kFloat);
        TORCH_CHECK(scales->sizes() == at::IntArrayRef{width}, "invalid DSA key scale shape");
    }
    Tensor scores;
    if (out) {
        check_dense(*out, q, at::kFloat);
        TORCH_CHECK(out->sizes() == (at::IntArrayRef{q.size(0), width}) && !out->requires_grad(),
                    "DSA score output must be a detached [R, width] tensor");
        TORCH_CHECK(!out->is_alias_of(q) && !out->is_alias_of(keys) &&
                        !out->is_alias_of(weights) && !out->is_alias_of(starts) &&
                        !out->is_alias_of(ends) && (!table || !out->is_alias_of(*table)) &&
                        (!scales || !out->is_alias_of(*scales)),
                    "DSA score output must use separate storage from inputs");
        scores = *out;
    } else {
        scores = at::empty({q.size(0), width}, q.options().dtype(at::kFloat));
    }
    if (!scores.numel()) return scores;
    if (fp8 && table) {
        launch_scores<uint8_t, true>(q, keys, weights, scales, starts, ends, table, page_size, scores);
    } else if (fp8) {
        launch_scores<uint8_t, false>(q, keys, weights, scales, starts, ends, table, page_size, scores);
    } else if (table) {
        launch_scores<__nv_bfloat16, true>(
            q, keys, weights, scales, starts, ends, table, page_size, scores);
    } else {
        launch_scores<__nv_bfloat16, false>(
            q, keys, weights, scales, starts, ends, table, page_size, scores);
    }
    return scores;
}
