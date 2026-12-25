// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Single-card SM90 batch-invariant embedding and LM-head kernels.
//
// Each LM-head tile owns its full K reduction independently of batch layout.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <torch/extension.h>
#include <type_traits>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxCachedDevices = 64;


template <typename T>
__device__ __forceinline__ float to_float(T value) {
    return static_cast<float>(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value) {
    return static_cast<T>(value);
}

__device__ __forceinline__ void two_sum_accumulate(float partial, float &sum, float &comp) {
    // Neumaier / FastTwoSum: subtracting s from the larger-magnitude operand
    // recovers the roundoff without intermediate overflow when s is finite.
    const float s = __fadd_rn(sum, partial);
    if (isfinite(s)) {
        const float err = fabsf(sum) >= fabsf(partial)
            ? __fadd_rn(__fsub_rn(sum, s), partial)
            : __fadd_rn(__fsub_rn(partial, s), sum);
        comp = __fadd_rn(comp, err);
    }
    sum = s;
}

__device__ __forceinline__ float two_sum_finalize(float sum, float comp) {
    return isfinite(sum) ? __fadd_rn(sum, comp) : sum;
}

__device__ __forceinline__ void two_prod_accumulate(float a, float b, float &sum, float &comp) {
    // Dot2 uses the fused product residual alongside the TwoSum residual.
    const float p = __fmul_rn(a, b);
    two_sum_accumulate(p, sum, comp);
    if (isfinite(p) && isfinite(sum)) {
        const float p_err = __fmaf_rn(a, b, -p);
        if (isfinite(p_err)) {
            comp = __fadd_rn(comp, p_err);
        }
    }
}

__device__ __forceinline__ void warp_sum(float &sum, float &comp) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_sum = __shfl_down_sync(0xffffffff, sum, offset);
        const float other_comp = __shfl_down_sync(0xffffffff, comp, offset);
        two_sum_accumulate(other_sum, sum, comp);
        if (isfinite(sum) && isfinite(other_comp)) {
            comp = __fadd_rn(comp, other_comp);
        }
    }
}

template <int BlockSize>
__device__ __forceinline__ void block_sum(float &sum, float &comp) {
    static_assert(BlockSize % 32 == 0, "BlockSize must be a warp multiple");
    __shared__ float2 shared[BlockSize / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    warp_sum(sum, comp);
    if (lane == 0) {
        shared[warp] = make_float2(sum, comp);
    }
    __syncthreads();

    if (warp == 0) {
        const float2 partial = lane < (BlockSize / 32) ? shared[lane] : make_float2(0.0f, 0.0f);
        sum = partial.x;
        comp = partial.y;
        warp_sum(sum, comp);
    }
}

template <typename input_t, typename output_t>
__global__ void embedding_sm90_forward_kernel(const int64_t *__restrict__ token_ids,
                                              const input_t *__restrict__ weight,
                                              output_t *__restrict__ output,
                                              int64_t num_tokens, int64_t hidden_size,
                                              int64_t /*vocab_size*/) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = num_tokens * hidden_size;
    if (idx >= total) {
        return;
    }

    const int64_t token_row = idx / hidden_size;
    const int64_t hidden_col = idx - token_row * hidden_size;
    const int64_t token_id = token_ids[token_row];
    output[idx] = static_cast<output_t>(weight[token_id * hidden_size + hidden_col]);
}

struct alignas(16) Bf16Pack {
    at::BFloat16 data[8];
};

template <typename scalar_t, typename output_t, bool RHS_KN = false>
__global__ void lm_head_sm90_forward_kernel(const scalar_t *__restrict__ hidden,
                                            const std::conditional_t<RHS_KN, at::BFloat16, scalar_t>
                                                *__restrict__ weight,
                                            const float *__restrict__ bias,
                                            output_t *__restrict__ output,
                                            int64_t num_tokens, int64_t hidden_size,
                                            int64_t vocab_size) {
    if (hidden_size <= 32) {
        // For short reductions (notably microbatch weight gradients), each
        // lane can finish a complete output without a shared-memory reduction.
        for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < num_tokens * vocab_size; idx += int64_t(gridDim.x) * blockDim.x) {
            const int64_t row = idx / vocab_size, col = idx % vocab_size;
            float acc = 0.0f, comp = 0.0f;
            const scalar_t *hidden_row = hidden + row * hidden_size;
            for (int64_t k = 0; k < hidden_size; ++k) {
                const auto index = RHS_KN ? k * vocab_size + col : col * hidden_size + k;
                two_prod_accumulate(to_float(hidden_row[k]), to_float(weight[index]), acc, comp);
            }
            acc = two_sum_finalize(acc, comp);
            output[idx] = from_float<output_t>(bias ? acc + bias[col] : acc);
        }
        return;
    }
    // For a contiguous [K,N] RHS, load a full vector per lane. Each column
    // keeps the same K indices per thread and the same block reduction tree.
    constexpr int width = RHS_KN ? 8 : 1;
    for (int64_t out_idx = int64_t(blockIdx.x) * width; out_idx < num_tokens * vocab_size;
         out_idx += int64_t(gridDim.x) * width) {
        const int64_t token_row = out_idx / vocab_size;
        const int64_t vocab_col = out_idx - token_row * vocab_size;
        const scalar_t *hidden_row = hidden + token_row * hidden_size;

        float acc[width] = {}, comp[width] = {};
        for (int64_t k = threadIdx.x; k < hidden_size; k += blockDim.x) {
            const float a = to_float(hidden_row[k]);
            if constexpr (RHS_KN) {
                const auto b = *reinterpret_cast<const Bf16Pack *>(weight + k * vocab_size + vocab_col);
#pragma unroll
                for (int j = 0; j < width; ++j) {
                    two_prod_accumulate(a, to_float(b.data[j]), acc[j], comp[j]);
                }
            } else {
                two_prod_accumulate(a, to_float(weight[vocab_col * hidden_size + k]), acc[0], comp[0]);
            }
        }
#pragma unroll
        for (int j = 0; j < width; ++j) {
            block_sum<kThreads>(acc[j], comp[j]);
            if (threadIdx.x == 0) {
                const float value = two_sum_finalize(acc[j], comp[j]);
                output[out_idx + j] = from_float<output_t>(bias ? value + bias[vocab_col + j] : value);
            }
            __syncthreads();
        }
    }
}

// A warp owns a 16x16 tile through the entire reduction. Accumulate
// tensor-core partials with FP32 compensation, including for a single decode row.
template <bool RHS_KN, bool LHS_KM = false, typename output_t>
__global__ void lm_head_bf16_tiles(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
                                   const float *bias, output_t *output,
                                   int64_t m, int64_t n, int64_t k) {
    namespace wmma = nvcuda::wmma;
    using LayoutA = std::conditional_t<LHS_KM, wmma::col_major, wmma::row_major>;
    using LayoutB = std::conditional_t<RHS_KN, wmma::row_major, wmma::col_major>;
    constexpr int warps = 4;
    __shared__ __align__(32) float values[warps][16 * 16];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t col_tiles = (n + 15) / 16;
    const int64_t tile_count = ((m + 15) / 16) * col_tiles;
    for (int64_t tile = int64_t(blockIdx.x) * warps + warp; tile < tile_count;
         tile += int64_t(gridDim.x) * warps) {
        const int64_t first_row = (tile / col_tiles) * 16;
        const int64_t first_col = (tile % col_tiles) * 16;
        // Slide a partial tile back inside the allocation. Each dot product is
        // independent, so only the tail owns stores for the new rows/columns.
        const int64_t row = m >= 16 && first_row + 16 > m ? m - 16 : first_row;
        const int64_t col = n >= 16 && first_col + 16 > n ? n - 16 : first_col;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum, comp;
        wmma::fill_fragment(sum, 0.0f);
        wmma::fill_fragment(comp, 0.0f);
        for (int64_t start = 0; start < k; start += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, LayoutA> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, LayoutB> b;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> partial;
            if constexpr (LHS_KM) {
                wmma::load_matrix_sync(a, hidden + start * m + row, m);
            } else {
                wmma::load_matrix_sync(a, hidden + row * k + start, k);
            }
            if constexpr (RHS_KN) {
                wmma::load_matrix_sync(b, weight + start * n + col, n);
            } else {
                wmma::load_matrix_sync(b, weight + col * k + start, k);
            }
            wmma::fill_fragment(partial, 0.0f);
            wmma::mma_sync(partial, a, b, partial);
#pragma unroll
            for (int i = 0; i < sum.num_elements; ++i) {
                two_sum_accumulate(partial.x[i], sum.x[i], comp.x[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < sum.num_elements; ++i) {
            sum.x[i] = two_sum_finalize(sum.x[i], comp.x[i]);
        }
        wmma::store_matrix_sync(values[warp], sum, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int64_t r = row + i / 16, c = col + i % 16;
            if (r >= first_row && c >= first_col && r < m && c < n) {
                float value = values[warp][i];
                if (bias) value += bias[c];
                output[r * n + c] = static_cast<output_t>(value);
            }
        }
        __syncwarp();
    }
}

// Only operands smaller than one tile need padding. K is a multiple of 16.
torch::Tensor tile_operand(torch::Tensor rows) {
    if (rows.size(0) < 16) return at::constant_pad_nd(rows, {0, 0, 0, 16 - rows.size(0)}, 0);
    if (reinterpret_cast<uintptr_t>(rows.data_ptr()) % 32) return rows.clone();
    return rows;
}

std::vector<int64_t> embedding_output_sizes(torch::Tensor token_ids, int64_t hidden_size) {
    std::vector<int64_t> sizes;
    sizes.reserve(static_cast<size_t>(token_ids.dim()) + 1);
    for (int64_t i = 0; i < token_ids.dim(); ++i) {
        sizes.push_back(token_ids.size(i));
    }
    sizes.push_back(hidden_size);
    return sizes;
}

std::vector<int64_t> lm_head_output_sizes(torch::Tensor hidden, int64_t vocab_size) {
    std::vector<int64_t> sizes;
    sizes.reserve(static_cast<size_t>(hidden.dim()));
    for (int64_t i = 0; i < hidden.dim() - 1; ++i) {
        sizes.push_back(hidden.size(i));
    }
    sizes.push_back(vocab_size);
    return sizes;
}

bool is_supported_float_dtype(at::ScalarType dtype) {
    return dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16;
}

void check_sm90_device() {
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    static std::array<int, kMaxCachedDevices> cached_major{};
    static std::array<int, kMaxCachedDevices> cached_minor{};
    static std::array<std::once_flag, kMaxCachedDevices> cached_once{};

    if (device >= 0 && device < kMaxCachedDevices) {
        std::call_once(cached_once[device], [device]() {
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&cached_major[device],
                                                  cudaDevAttrComputeCapabilityMajor, device));
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&cached_minor[device],
                                                  cudaDevAttrComputeCapabilityMinor, device));
        });
        TORCH_CHECK(cached_major[device] == 9,
                    "SM90 embedding/lm_head kernels require Hopper, got sm_",
                    cached_major[device], cached_minor[device]);
        return;
    }

    int major = 0;
    int minor = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    TORCH_CHECK(major == 9, "SM90 embedding/lm_head kernels require Hopper, got sm_",
                major, minor);
}

void check_cuda_same_device(torch::Tensor a, torch::Tensor b, const char *a_name,
                            const char *b_name) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), a_name, " and ", b_name,
                " must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), a_name, " and ", b_name,
                " must be on the same CUDA device");
}

torch::Tensor embedding_sm90_forward_impl(torch::Tensor token_ids, torch::Tensor weight,
                                          bool output_fp32) {
    TORCH_CHECK(token_ids.is_cuda() && weight.is_cuda(),
                "token_ids and weight must be CUDA tensors");
    TORCH_CHECK(token_ids.device() == weight.device(),
                "token_ids and weight must be on the same CUDA device");
    TORCH_CHECK(weight.dim() == 2, "embedding weight must be [vocab, hidden]");
    TORCH_CHECK(weight.is_contiguous(), "embedding weight must be contiguous");
    TORCH_CHECK(is_supported_float_dtype(weight.scalar_type()),
                "embedding_sm90 supports fp32, fp16, and bf16 weights");

    c10::cuda::CUDAGuard device_guard(weight.device());
    check_sm90_device();
    const int64_t vocab_size = weight.size(0);
    const int64_t hidden_size = weight.size(1);
    const int64_t num_tokens = token_ids.numel();
    auto ids = token_ids.reshape({num_tokens}).to(at::kLong).contiguous();
    if (num_tokens > 0) {
        const int64_t min_id = ids.min().item<int64_t>();
        const int64_t max_id = ids.max().item<int64_t>();
        TORCH_CHECK(min_id >= 0 && max_id < vocab_size,
                    "embedding_sm90 token ids must be in [0, ", vocab_size - 1,
                    "], got [", min_id, ", ", max_id, "]");
    }
    auto out_options = weight.options().dtype(output_fp32 ? at::kFloat : weight.scalar_type());
    auto output = torch::empty(embedding_output_sizes(token_ids, hidden_size), out_options);
    if (num_tokens == 0 || hidden_size == 0) {
        return output;
    }

    const int64_t total = num_tokens * hidden_size;
    TORCH_CHECK(total <= std::numeric_limits<int>::max(),
                "embedding_sm90 launch size exceeds CUDA grid limit");
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    auto output_2d = output.reshape({num_tokens, hidden_size});

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, weight.scalar_type(), "embedding_sm90_forward", [&] {
            if (output_fp32) {
                embedding_sm90_forward_kernel<scalar_t, float>
                    <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                        ids.data_ptr<int64_t>(), weight.data_ptr<scalar_t>(),
                        output_2d.data_ptr<float>(), num_tokens, hidden_size, vocab_size);
            } else {
                embedding_sm90_forward_kernel<scalar_t, scalar_t>
                    <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                        ids.data_ptr<int64_t>(), weight.data_ptr<scalar_t>(),
                        output_2d.data_ptr<scalar_t>(), num_tokens, hidden_size, vocab_size);
            }
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor lm_head_sm90_forward_impl(torch::Tensor hidden, torch::Tensor weight,
                                        torch::optional<torch::Tensor> bias,
                                        at::ScalarType output_dtype) {
    check_cuda_same_device(hidden, weight, "hidden", "weight");
    TORCH_CHECK(hidden.dim() >= 2, "hidden must have shape [..., hidden]");
    TORCH_CHECK(weight.dim() == 2, "lm_head weight must be [vocab, hidden]");
    TORCH_CHECK(hidden.size(-1) == weight.size(1), "hidden/weight hidden-dim mismatch");
    TORCH_CHECK(is_supported_float_dtype(hidden.scalar_type()),
                "lm_head_sm90 supports fp32, fp16, and bf16 hidden states");
    TORCH_CHECK(is_supported_float_dtype(weight.scalar_type()),
                "lm_head_sm90 supports fp32, fp16, and bf16 weights");

    c10::cuda::CUDAGuard device_guard(hidden.device());
    check_sm90_device();
    const int64_t hidden_size = hidden.size(-1);
    TORCH_CHECK(hidden_size > 0, "lm_head hidden dimension must be non-zero");
    const int64_t vocab_size = weight.size(0);
    const int64_t num_tokens = hidden.numel() / hidden_size;
    const at::ScalarType compute_dtype = hidden.scalar_type() == weight.scalar_type()
        ? hidden.scalar_type() : at::kFloat;

    auto hidden_2d = hidden.reshape({num_tokens, hidden_size}).to(compute_dtype);
    torch::Tensor bias_f;
    const float *bias_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda(), "lm_head bias must be a CUDA tensor");
        TORCH_CHECK(bias->device() == hidden.device(),
                    "lm_head bias must be on the same CUDA device as hidden");
        TORCH_CHECK(bias->dim() == 1, "lm_head bias must be 1-D [vocab]");
        TORCH_CHECK(bias->numel() == vocab_size, "lm_head bias must have vocab elements");
        TORCH_CHECK(is_supported_float_dtype(bias->scalar_type()),
                    "lm_head_sm90 supports fp32, fp16, and bf16 bias");
        bias_f = bias->reshape({vocab_size}).to(at::kFloat).contiguous();
        bias_ptr = bias_f.data_ptr<float>();
    }

    auto out_options = hidden.options().dtype(output_dtype);
    auto output = torch::empty(lm_head_output_sizes(hidden, vocab_size), out_options);
    if (num_tokens == 0 || vocab_size == 0) {
        return output;
    }

    const int64_t total = num_tokens * vocab_size;
    const auto stream = at::cuda::getCurrentCUDAStream();
    // A rowwise projection receives B[K,N] as a transposed view. Read the
    // original storage directly, including when dY is FP32 and B is BF16.
    const bool rhs_kn = weight.scalar_type() == at::kBFloat16 && weight.t().is_contiguous();
    if (compute_dtype == at::kBFloat16 && hidden_size % 16 == 0) {
        const bool direct = rhs_kn && vocab_size % 16 == 0 &&
                            reinterpret_cast<uintptr_t>(weight.data_ptr()) % 32 == 0;
        const bool lhs_km = direct && num_tokens % 16 == 0 && hidden_2d.t().is_contiguous() &&
                            reinterpret_cast<uintptr_t>(hidden_2d.data_ptr()) % 32 == 0;
        if (!lhs_km) hidden_2d = tile_operand(hidden_2d.contiguous());
        auto weight_2d = direct ? weight : tile_operand(weight.contiguous());
        auto a = reinterpret_cast<const __nv_bfloat16 *>(hidden_2d.data_ptr<at::BFloat16>());
        auto b = reinterpret_cast<const __nv_bfloat16 *>(weight_2d.data_ptr<at::BFloat16>());
        const int64_t tiles = ((num_tokens + 15) / 16) * ((vocab_size + 15) / 16);
        const int blocks = std::min<int64_t>((tiles + 3) / 4, 65535);
        auto launch = [&](auto *out) {
            if (lhs_km) {
                lm_head_bf16_tiles<true, true><<<blocks, 128, 0, stream>>>(
                    a, b, bias_ptr, out, num_tokens, vocab_size, hidden_size);
            } else if (direct) {
                lm_head_bf16_tiles<true><<<blocks, 128, 0, stream>>>(
                    a, b, bias_ptr, out, num_tokens, vocab_size, hidden_size);
            } else {
                lm_head_bf16_tiles<false><<<blocks, 128, 0, stream>>>(
                    a, b, bias_ptr, out, num_tokens, vocab_size, hidden_size);
            }
        };
        if (output_dtype == at::kFloat) {
            launch(output.data_ptr<float>());
        } else {
            launch(output.data_ptr<at::BFloat16>());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }
    hidden_2d = hidden_2d.contiguous();
    const bool packed = vocab_size % 8 == 0 &&
                        reinterpret_cast<uintptr_t>(weight.data_ptr()) % alignof(Bf16Pack) == 0;
    const bool direct = rhs_kn && output_dtype != at::kHalf && (hidden_size <= 32 || packed);
    const int64_t work = hidden_size <= 32 ? (total + kThreads - 1) / kThreads
                                           : (direct ? total / 8 : total);
    const int blocks = std::min<int64_t>(work, 65535);
    if (direct) {
        auto launch = [&](auto *a, auto *out) {
            using scalar_t = std::remove_pointer_t<decltype(a)>;
            using output_t = std::remove_pointer_t<decltype(out)>;
            lm_head_sm90_forward_kernel<scalar_t, output_t, true><<<blocks, kThreads, 0, stream>>>(
                a, weight.data_ptr<at::BFloat16>(), bias_ptr, out, num_tokens, hidden_size, vocab_size);
        };
        auto dispatch = [&](auto *out) {
            if (compute_dtype == at::kFloat) {
                launch(hidden_2d.data_ptr<float>(), out);
            } else {
                launch(hidden_2d.data_ptr<at::BFloat16>(), out);
            }
        };
        if (output_dtype == at::kFloat) {
            dispatch(output.data_ptr<float>());
        } else {
            dispatch(output.data_ptr<at::BFloat16>());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }
    auto weight_2d = weight.to(compute_dtype).contiguous();
    // Mixed inputs compute in FP32. Cast once, after adding bias.
    const bool float_store = output_dtype == at::kFloat || compute_dtype != output_dtype;
    auto output_2d = float_store && output.scalar_type() != at::kFloat
        ? torch::empty(output.sizes(), output.options().dtype(at::kFloat)) : output;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, compute_dtype, "lm_head_sm90_forward", [&] {
            if (float_store) {
                lm_head_sm90_forward_kernel<scalar_t, float>
                    <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                        hidden_2d.data_ptr<scalar_t>(), weight_2d.data_ptr<scalar_t>(),
                        bias_ptr, output_2d.data_ptr<float>(), num_tokens, hidden_size,
                        vocab_size);
            } else {
                lm_head_sm90_forward_kernel<scalar_t, scalar_t>
                    <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                        hidden_2d.data_ptr<scalar_t>(), weight_2d.data_ptr<scalar_t>(),
                        bias_ptr, output_2d.data_ptr<scalar_t>(), num_tokens, hidden_size,
                        vocab_size);
            }
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output_2d.to(output.scalar_type());
}

} // namespace

torch::Tensor embedding_sm90_forward(torch::Tensor token_ids, torch::Tensor weight) {
    return embedding_sm90_forward_impl(token_ids, weight, false);
}

torch::Tensor embedding_sm90_forward_fp32(torch::Tensor token_ids, torch::Tensor weight) {
    return embedding_sm90_forward_impl(token_ids, weight, true);
}

torch::Tensor lm_head_sm90_forward(torch::Tensor hidden, torch::Tensor weight,
                                   torch::optional<torch::Tensor> bias) {
    return lm_head_sm90_forward_impl(hidden, weight, bias, hidden.scalar_type());
}

torch::Tensor lm_head_sm90_forward_fp32(torch::Tensor hidden, torch::Tensor weight,
                                        torch::optional<torch::Tensor> bias) {
    return lm_head_sm90_forward_impl(hidden, weight, bias, at::kFloat);
}

torch::Tensor det_gemm_rowwise_fwd_fp32(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2,
                "det_gemm_rowwise_fwd_fp32 expects [M,K] @ [K,N]");
    TORCH_CHECK(a.size(1) == b.size(0),
                "det_gemm_rowwise_fwd_fp32: K mismatch");
    // Expose the same row-independent projection for logical [K,N] operands.
    return lm_head_sm90_forward_impl(
        a, b.transpose(0, 1), torch::nullopt, at::kFloat);
}

torch::Tensor det_gemm_rowwise_fwd_bf16(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
                "det_gemm_rowwise_fwd_bf16 expects [M,K] @ [K,N]");
    TORCH_CHECK(b.scalar_type() == at::kBFloat16,
                "det_gemm_rowwise_fwd_bf16 requires BF16 weights");
    return lm_head_sm90_forward_impl(a, b.transpose(0, 1), torch::nullopt, at::kBFloat16);
}
