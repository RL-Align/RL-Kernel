#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#if !defined(USE_ROCM)
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <assert.h>

#if !defined(USE_ROCM)
#define RMSNORM_DEVICE_GUARD(tensor) \
    const c10::cuda::CUDAGuard device_guard((tensor).device())
#else
#define RMSNORM_DEVICE_GUARD(tensor) ((void)(tensor))
#endif

template <typename scalar_t>
__device__ __forceinline__ float load_as_float(const scalar_t* ptr) {
    return static_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float load_as_float<at::Half>(const at::Half* ptr) {
    const __half* p = reinterpret_cast<const __half*>(ptr);
    return __half2float(*p);
}

template <>
__device__ __forceinline__ float load_as_float<at::BFloat16>(const at::BFloat16* ptr) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(ptr);
    return __bfloat162float(*p);
}


template <typename scalar_t>
__device__ __forceinline__ void store_from_float(scalar_t* ptr, float v) {
    *ptr = static_cast<scalar_t>(v);
}

template <>
__device__ __forceinline__ void store_from_float<at::Half>(at::Half* ptr, float v) {
    __half* p = reinterpret_cast<__half*>(ptr);
    *p = __float2half(v);
}

template <>
__device__ __forceinline__ void store_from_float<at::BFloat16>(at::BFloat16* ptr, float v) {
    __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(ptr);
    *p = __float2bfloat16(v);
}


__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int tid = threadIdx.x;
    assert((blockDim.x & (blockDim.x - 1)) == 0);

    smem[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    return smem[0];
}


static int choose_threads(int H) {
    if (H <= 64) return 64;
    if (H <= 128) return 128;
    if (H <= 256) return 256;
    return 512;
}

constexpr int RMSNORM_DW_ROWS_PER_CHUNK = 256;
constexpr int RMSNORM_DW_H_TILE = 128;

#if !defined(USE_ROCM)
constexpr int FP32_LEFT_FOLD_THREADS = 256;

__global__ void reduce_rows_fp32_left_fold_kernel(
    const float* __restrict__ rows,
    float* __restrict__ output,
    int64_t row_count,
    int64_t columns
) {
    int64_t column = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= columns) {
        return;
    }

    float acc = 0.0f;
#pragma unroll 1
    for (int64_t row = 0; row < row_count; ++row) {
        acc = __fadd_rn(acc, rows[row * columns + column]);
    }
    output[column] = acc;
}
#endif

int64_t rmsnorm_backward_dw_chunks_cuda(int64_t rows) {
    return (rows + RMSNORM_DW_ROWS_PER_CHUNK - 1) / RMSNORM_DW_ROWS_PER_CHUNK;
}

template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_fwd_kernel(
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    scalar_t* __restrict__ y,
    float* __restrict__ rstd,
    int T,
    int H,
    float eps,
    float weight_offset
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* x_row = x + row * H;
    scalar_t* y_row = y + row * H;

    float local_sum = 0.0f;

    // Compute sum(x^2), with each thread handling a subset of columns.
    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        local_sum += xv * xv;
    }

    // Reduce within the block in a fixed order.
    float sum = block_reduce_sum(local_sum, smem);

    float row_rstd = rsqrtf(sum / static_cast<float>(H) + eps);

    if (tid == 0) {
        rstd[row] = row_rstd;
    }

    __syncthreads();

    // Write y = x * rstd * w_eff, where w_eff = w (weight_offset == 0) or
    // w + weight_offset (weight_offset == 1 for zero-centered gamma). The
    // offset is added to the FP32-widened weight, freezing the cast point of
    // (1 + w) before the multiply.
    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        float w_eff = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) {
            w_eff += weight_offset;
        }
        float out = xv * row_rstd * w_eff;
        store_from_float<scalar_t>(y_row + col, out);
    }
}


template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_bwd_dx_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const float* __restrict__ rstd,
    scalar_t* __restrict__ dx,
    int T,
    int H,
    float weight_offset
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* dy_row = dy + row * H;
    const scalar_t* x_row = x + row * H;
    scalar_t* dx_row = dx + row * H;

    float local_dot = 0.0f;

    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float w_eff = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) {
            w_eff += weight_offset;
        }
        local_dot += dyv * w_eff * xv;
    }

    float dot = block_reduce_sum(local_dot, smem);

    float r = rstd[row];
    float coeff = dot * r * r * r / static_cast<float>(H);

    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float w_eff = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) {
            w_eff += weight_offset;
        }

        float out = r * dyv * w_eff - xv * coeff;
        store_from_float<scalar_t>(dx_row + col, out);
    }
}


template <typename scalar_t>
__global__ void rmsnorm_partial_dw_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const float* __restrict__ rstd,
    const bool* __restrict__ mask,
    float* __restrict__ partial_dw,
    int T,
    int H
) {
    int chunk = blockIdx.x;
    int h = blockIdx.y * RMSNORM_DW_H_TILE + threadIdx.x;
    if (h >= H) {
        return;
    }

    int t0 = chunk * RMSNORM_DW_ROWS_PER_CHUNK;
    float acc = 0.0f;

#pragma unroll
    for (int i = 0; i < RMSNORM_DW_ROWS_PER_CHUNK; ++i) {
        int row = t0 + i;
        float contrib = 0.0f;
        if (row < T && mask[row]) {
            int idx = row * H + h;
            float dyv = load_as_float<scalar_t>(dy + idx);
            float xv = load_as_float<scalar_t>(x + idx);
            contrib = dyv * xv * rstd[row];
        }
        acc += contrib;
    }

    partial_dw[chunk * H + h] = acc;
}


__global__ void rmsnorm_reduce_dw_kernel(
    const float* __restrict__ partial_dw,
    float* __restrict__ dw,
    int chunks,
    int H
) {
    int h = blockIdx.x * RMSNORM_DW_H_TILE + threadIdx.x;
    if (h >= H) {
        return;
    }

    float acc = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        acc += partial_dw[chunk * H + h];
    }
    dw[h] = acc;
}


void rmsnorm_forward_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor y,
    torch::Tensor rstd,
    double eps,
    double weight_offset
) {
    int T = x.size(0);
    int H = x.size(1);
    if (T == 0) {
        return;
    }
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_forward_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_forward_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_fwd_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                y.data_ptr<x_t>(),
                rstd.data_ptr<float>(),
                T,
                H,
                static_cast<float>(eps),
                static_cast<float>(weight_offset)
            );
        });
    });
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}


void rmsnorm_backward_dx_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dx,
    double weight_offset
) {
    int T = x.size(0);
    int H = x.size(1);
    if (T == 0) {
        return;
    }
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_backward_dx_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_backward_dx_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_bwd_dx_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                dy.data_ptr<x_t>(),
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                rstd.data_ptr<float>(),
                dx.data_ptr<x_t>(),
                T,
                H,
                static_cast<float>(weight_offset)
            );
        });
    });
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}


// ---------------------------------------------------------------------------
// Vectorized (128-bit) fast path, opt-in, bitwise equal to the scalar kernel.
// Each row is staged into shared memory with 128-bit transactions and then
// reduced in the scalar column order (col = tid; col += blockDim) with the
// scalar block_reduce_sum tree and scalar dX association, so rstd / y / dx are
// bitwise identical to the scalar path. Requires 16-byte aligned pointers,
// H divisible by VEC (VEC = 16 / sizeof(scalar_t)), and shared memory within
// the default 48 KiB limit.
// ---------------------------------------------------------------------------

template <typename scalar_t>
__device__ __forceinline__ unsigned short rmsnorm_float_to_half_bits(float f) {
    return 0;
}

template <>
__device__ __forceinline__ unsigned short rmsnorm_float_to_half_bits<at::Half>(float f) {
    return __half_as_ushort(__float2half(f));
}

template <>
__device__ __forceinline__ unsigned short rmsnorm_float_to_half_bits<at::BFloat16>(float f) {
    return __bfloat16_as_ushort(__float2bfloat16(f));
}

template <typename scalar_t>
__device__ __forceinline__ float rmsnorm_half_bits_to_float(unsigned short bits) {
    return 0.0f;
}

template <>
__device__ __forceinline__ float rmsnorm_half_bits_to_float<at::Half>(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
}

template <>
__device__ __forceinline__ float rmsnorm_half_bits_to_float<at::BFloat16>(unsigned short bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

template <typename scalar_t>
__device__ __forceinline__ void rmsnorm_vec_load(const scalar_t* ptr, float* out) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    static_assert(VEC == 4 || VEC == 8, "vectorized RMSNorm supports 4-byte and 2-byte scalars");
    float4 v = *reinterpret_cast<const float4*>(ptr);
    if constexpr (VEC == 4) {
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else {
        unsigned int b[4] = {
            __float_as_uint(v.x), __float_as_uint(v.y),
            __float_as_uint(v.z), __float_as_uint(v.w)};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = rmsnorm_half_bits_to_float<scalar_t>(
                static_cast<unsigned short>(b[i] & 0xffffu));
            out[2 * i + 1] = rmsnorm_half_bits_to_float<scalar_t>(
                static_cast<unsigned short>(b[i] >> 16));
        }
    }
}

template <typename scalar_t>
__device__ __forceinline__ void rmsnorm_vec_store(scalar_t* ptr, const float* in) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    static_assert(VEC == 4 || VEC == 8, "vectorized RMSNorm supports 4-byte and 2-byte scalars");
    float4 v;
    if constexpr (VEC == 4) {
        v.x = in[0];
        v.y = in[1];
        v.z = in[2];
        v.w = in[3];
    } else {
        unsigned int b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned short lo = rmsnorm_float_to_half_bits<scalar_t>(in[2 * i]);
            unsigned short hi = rmsnorm_float_to_half_bits<scalar_t>(in[2 * i + 1]);
            b[i] = (static_cast<unsigned int>(hi) << 16) | static_cast<unsigned int>(lo);
        }
        v.x = __uint_as_float(b[0]);
        v.y = __uint_as_float(b[1]);
        v.z = __uint_as_float(b[2]);
        v.w = __uint_as_float(b[3]);
    }
    *reinterpret_cast<float4*>(ptr) = v;
}


template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_fwd_vec_kernel(
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    scalar_t* __restrict__ y,
    float* __restrict__ rstd,
    int T,
    int H,
    float eps,
    float weight_offset
) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int Hv = H / VEC;

    // Dynamic shared memory: [blockDim.x floats for block_reduce_sum][raw x row].
    extern __shared__ float4 smem_vec[];
    float* red = reinterpret_cast<float*>(smem_vec);
    scalar_t* stash = reinterpret_cast<scalar_t*>(red + blockDim.x);

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const scalar_t* x_row = x + row_off;
    scalar_t* y_row = y + row_off;

    for (int c = tid; c < Hv; c += blockDim.x) {
        *reinterpret_cast<uint4*>(stash + c * VEC) =
            *reinterpret_cast<const uint4*>(x_row + c * VEC);
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(stash + col);
        local_sum += xv * xv;
    }
    float sum = block_reduce_sum(local_sum, red);
    float row_rstd = rsqrtf(sum / static_cast<float>(H) + eps);
    if (tid == 0) {
        rstd[row] = row_rstd;
    }

    for (int c = tid; c < Hv; c += blockDim.x) {
        float buf[VEC];
        rmsnorm_vec_load<scalar_t>(stash + c * VEC, buf);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float w_eff = load_as_float<weight_t>(weight + c * VEC + i);
            if (weight_offset != 0.0f) {
                w_eff += weight_offset;
            }
            buf[i] = buf[i] * row_rstd * w_eff;
        }
        rmsnorm_vec_store<scalar_t>(y_row + c * VEC, buf);
    }
}

template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_bwd_dx_vec_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const float* __restrict__ rstd,
    scalar_t* __restrict__ dx,
    int T,
    int H,
    float weight_offset
) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int Hv = H / VEC;

    // Dynamic shared memory: [blockDim.x floats reduce][raw dy row][raw x row].
    extern __shared__ float4 smem_vec[];
    float* red = reinterpret_cast<float*>(smem_vec);
    scalar_t* dy_stash = reinterpret_cast<scalar_t*>(red + blockDim.x);
    scalar_t* x_stash = dy_stash + H;

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const scalar_t* dy_row = dy + row_off;
    const scalar_t* x_row = x + row_off;
    scalar_t* dx_row = dx + row_off;

    for (int c = tid; c < Hv; c += blockDim.x) {
        *reinterpret_cast<uint4*>(dy_stash + c * VEC) =
            *reinterpret_cast<const uint4*>(dy_row + c * VEC);
        *reinterpret_cast<uint4*>(x_stash + c * VEC) =
            *reinterpret_cast<const uint4*>(x_row + c * VEC);
    }
    __syncthreads();

    float local_dot = 0.0f;
    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_stash + col);
        float xv = load_as_float<scalar_t>(x_stash + col);
        float w_eff = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) {
            w_eff += weight_offset;
        }
        local_dot += dyv * w_eff * xv;
    }
    float dot = block_reduce_sum(local_dot, red);

    float r = rstd[row];
    float coeff = dot * r * r * r / static_cast<float>(H);

    for (int c = tid; c < Hv; c += blockDim.x) {
        float d[VEC];
        float xv[VEC];
        float buf[VEC];
        rmsnorm_vec_load<scalar_t>(dy_stash + c * VEC, d);
        rmsnorm_vec_load<scalar_t>(x_stash + c * VEC, xv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float w_eff = load_as_float<weight_t>(weight + c * VEC + i);
            if (weight_offset != 0.0f) {
                w_eff += weight_offset;
            }
            buf[i] = r * d[i] * w_eff - xv[i] * coeff;
        }
        rmsnorm_vec_store<scalar_t>(dx_row + c * VEC, buf);
    }
}

void rmsnorm_forward_vec_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor y,
    torch::Tensor rstd,
    double eps,
    double weight_offset
) {
    int T = x.size(0);
    int H = x.size(1);
    if (T == 0) {
        return;
    }
    int elem = static_cast<int>(x.element_size());
    TORCH_CHECK(elem == 2 || elem == 4, "vectorized RMSNorm supports 2- and 4-byte scalars");
    int vec = 16 / elem;
    TORCH_CHECK(H % vec == 0, "vectorized RMSNorm requires H divisible by ", vec);
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0,
        "vectorized RMSNorm requires 16-byte aligned x and y");

    // Same block shape as the scalar kernel so the reduction tree (and hence
    // rstd) matches bitwise; the shared-memory stage holds the reduction
    // scratch (threads floats) plus the raw row (H elements).
    int threads = choose_threads(H);
    size_t smem = static_cast<size_t>(threads) * sizeof(float) +
                  static_cast<size_t>(H) * static_cast<size_t>(elem);
    TORCH_CHECK(smem <= 48 * 1024,
                "vectorized RMSNorm requires shared memory within 48 KiB (H too large)");

    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch_x = [&](auto x_tag) {
        using x_t = decltype(x_tag);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_forward_vec_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_fwd_vec_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                y.data_ptr<x_t>(),
                rstd.data_ptr<float>(),
                T,
                H,
                static_cast<float>(eps),
                static_cast<float>(weight_offset)
            );
        });
    };
    switch (x.scalar_type()) {
        case at::kFloat: launch_x(float{}); break;
        case at::kHalf: launch_x(at::Half{}); break;
        case at::kBFloat16: launch_x(at::BFloat16{}); break;
        default:
            TORCH_CHECK(false, "vectorized RMSNorm supports float, half and bfloat16");
    }
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

void rmsnorm_backward_dx_vec_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dx,
    double weight_offset
) {
    int T = x.size(0);
    int H = x.size(1);
    if (T == 0) {
        return;
    }
    int elem = static_cast<int>(x.element_size());
    TORCH_CHECK(elem == 2 || elem == 4, "vectorized RMSNorm supports 2- and 4-byte scalars");
    int vec = 16 / elem;
    TORCH_CHECK(H % vec == 0, "vectorized RMSNorm requires H divisible by ", vec);
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(dy.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(dx.data_ptr()) % 16 == 0,
        "vectorized RMSNorm requires 16-byte aligned dy, x and dx");

    int threads = choose_threads(H);
    size_t smem = static_cast<size_t>(threads) * sizeof(float) +
                  2 * static_cast<size_t>(H) * static_cast<size_t>(elem);
    TORCH_CHECK(smem <= 48 * 1024,
                "vectorized RMSNorm requires shared memory within 48 KiB (H too large)");

    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch_x = [&](auto x_tag) {
        using x_t = decltype(x_tag);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_backward_dx_vec_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_bwd_dx_vec_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                dy.data_ptr<x_t>(),
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                rstd.data_ptr<float>(),
                dx.data_ptr<x_t>(),
                T,
                H,
                static_cast<float>(weight_offset)
            );
        });
    };
    switch (x.scalar_type()) {
        case at::kFloat: launch_x(float{}); break;
        case at::kHalf: launch_x(at::Half{}); break;
        case at::kBFloat16: launch_x(at::BFloat16{}); break;
        default:
            TORCH_CHECK(false, "vectorized RMSNorm supports float, half and bfloat16");
    }
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

void rmsnorm_backward_partial_dw_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor rstd,
    torch::Tensor mask,
    torch::Tensor partial_dw
) {
    int T = x.size(0);
    int H = x.size(1);

    int chunks = (T + RMSNORM_DW_ROWS_PER_CHUNK - 1) / RMSNORM_DW_ROWS_PER_CHUNK;
    dim3 blocks(chunks, (H + RMSNORM_DW_H_TILE - 1) / RMSNORM_DW_H_TILE);
    dim3 threads(RMSNORM_DW_H_TILE);

    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_partial_dw_cuda", [&] {
        rmsnorm_partial_dw_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dy.data_ptr<scalar_t>(),
            x.data_ptr<scalar_t>(),
            rstd.data_ptr<float>(),
            mask.data_ptr<bool>(),
            partial_dw.data_ptr<float>(),
            T,
            H
        );
    });
}


void rmsnorm_backward_reduce_dw_cuda(
    torch::Tensor partial_dw,
    torch::Tensor dw
) {
    int chunks = partial_dw.size(0);
    int H = partial_dw.size(1);

    dim3 blocks((H + RMSNORM_DW_H_TILE - 1) / RMSNORM_DW_H_TILE);
    dim3 threads(RMSNORM_DW_H_TILE);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rmsnorm_reduce_dw_kernel<<<blocks, threads, 0, stream>>>(
        partial_dw.data_ptr<float>(),
        dw.data_ptr<float>(),
        chunks,
        H
    );
}

#if !defined(USE_ROCM)
void reduce_rows_fp32_left_fold_cuda(
    torch::Tensor rows,
    torch::Tensor output
) {
    const c10::cuda::CUDAGuard device_guard(rows.device());
    int64_t columns = rows.size(1);
    int64_t blocks = (columns + FP32_LEFT_FOLD_THREADS - 1) / FP32_LEFT_FOLD_THREADS;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    reduce_rows_fp32_left_fold_kernel<<<blocks, FP32_LEFT_FOLD_THREADS, 0, stream>>>(
        rows.data_ptr<float>(),
        output.data_ptr<float>(),
        rows.size(0),
        columns
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

#if !defined(USE_ROCM)
// ---------------------------------------------------------------------------
// Fused dW: for each column h, left-fold ascending rows of
//   (((float)dy[r,h] * (float)x[r,h]) * rstd[r]) * mask[r]
// in FP32. The per-row multiply order and the ascending-row __fadd_rn chain
// reproduce rmsnorm_dweight_rows_fp32 -> mask multiply -> reduce_rows_fp32
// bitwise, while reading x/dy once (no FP32 row intermediates).
// ---------------------------------------------------------------------------
// One warp per block spreads the H column chains across more SMs; the 32-row
// prefetch depth keeps enough loads in flight for the latency-bound left fold.
constexpr int RMSNORM_FUSED_DW_THREADS = 32;
constexpr int RMSNORM_FUSED_DW_UNROLL = 32;

template <typename scalar_t>
__global__ void rmsnorm_backward_dw_fused_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const float* __restrict__ rstd,
    const bool* __restrict__ mask,
    float* __restrict__ dw,
    int64_t T,
    int64_t H
) {
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= H) {
        return;
    }

    float acc = 0.0f;
    int64_t row = 0;
    for (; row + RMSNORM_FUSED_DW_UNROLL <= T; row += RMSNORM_FUSED_DW_UNROLL) {
        float contrib[RMSNORM_FUSED_DW_UNROLL];
#pragma unroll
        for (int u = 0; u < RMSNORM_FUSED_DW_UNROLL; ++u) {
            int64_t r = row + u;
            float g = load_as_float<scalar_t>(dy + r * H + col);
            float xv = load_as_float<scalar_t>(x + r * H + col);
            float product = __fmul_rn(__fmul_rn(g, xv), rstd[r]);
            float m = mask[r] ? 1.0f : 0.0f;
            contrib[u] = __fmul_rn(product, m);
        }
#pragma unroll
        for (int u = 0; u < RMSNORM_FUSED_DW_UNROLL; ++u) {
            acc = __fadd_rn(acc, contrib[u]);
        }
    }
    for (; row < T; ++row) {
        float g = load_as_float<scalar_t>(dy + row * H + col);
        float xv = load_as_float<scalar_t>(x + row * H + col);
        float product = __fmul_rn(__fmul_rn(g, xv), rstd[row]);
        float m = mask[row] ? 1.0f : 0.0f;
        acc = __fadd_rn(acc, __fmul_rn(product, m));
    }
    dw[col] = acc;
}

// ---------------------------------------------------------------------------
// Tiled dW: a multi-stage cp.async pipeline copies TILE_R x TILE_C tiles of dy
// and x into shared memory with 16-byte vector transactions, then each thread
// owns one column and left-folds the tile's rows in ascending order (8-row
// load grouping; the adds stay in strict ascending-row order). The per-row
// arithmetic and the ascending-row __fadd_rn chain are identical to the scalar
// fused kernel (bitwise equal). Requires 16-byte aligned dy/x and H divisible
// by VEC (falls back to the scalar kernel otherwise).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rmsnorm_cp_async_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned int smem_addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void rmsnorm_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
__device__ __forceinline__ void rmsnorm_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <typename scalar_t, int TILE_R, int TILE_C>
__device__ __forceinline__ void rmsnorm_dw_issue_tile(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const float* __restrict__ rstd,
    const bool* __restrict__ mask,
    scalar_t* __restrict__ s_dy,
    scalar_t* __restrict__ s_x,
    float2* __restrict__ s_rm,  // [rstd[r], mask[r]] per row
    int64_t row0,
    int rows_this,
    int64_t H,
    int64_t col0,
    int64_t chunk_col,
    bool chunk_valid,
    int local_row,
    int tid
) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    constexpr int CHUNKS_PER_ROW = TILE_C / VEC;
    constexpr int ROWS_PER_WAVE = TILE_C / CHUNKS_PER_ROW;
    constexpr int WAVES = TILE_R / ROWS_PER_WAVE;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) {
        const int r_in_tile = w * ROWS_PER_WAVE + local_row;
        if (r_in_tile < rows_this && chunk_valid) {
            const int64_t g = (row0 + r_in_tile) * H + col0 + chunk_col;
            rmsnorm_cp_async_16(s_dy + r_in_tile * TILE_C + chunk_col, dy + g);
            rmsnorm_cp_async_16(s_x + r_in_tile * TILE_C + chunk_col, x + g);
        }
    }
    constexpr int RM_ITERS = (TILE_R + TILE_C - 1) / TILE_C;
#pragma unroll
    for (int k = 0; k < RM_ITERS; ++k) {
        const int r = tid + k * TILE_C;  // blockDim == TILE_C
        if (r < rows_this) {
            s_rm[r] = make_float2(rstd[row0 + r], mask[row0 + r] ? 1.0f : 0.0f);
        }
    }
    rmsnorm_cp_async_commit();
}

template <typename scalar_t, int TILE_R, int TILE_C, int STAGES>
__global__ void __launch_bounds__(TILE_C, 1) rmsnorm_backward_dw_tiled_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const float* __restrict__ rstd,
    const bool* __restrict__ mask,
    float* __restrict__ dw,
    int64_t T,
    int64_t H
) {
    constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
    static_assert(TILE_C % VEC == 0, "tile columns must be a multiple of VEC");
    static_assert(STAGES >= 2 && STAGES <= 8, "pipeline stage count out of range");
    constexpr int CHUNKS_PER_ROW = TILE_C / VEC;
    constexpr int ROWS_PER_WAVE = TILE_C / CHUNKS_PER_ROW;  // == VEC (blockDim == TILE_C)
    static_assert(TILE_R % ROWS_PER_WAVE == 0, "tile rows must be a multiple of the wave height");
    static_assert(TILE_R % 8 == 0, "fold row unroll expects TILE_R divisible by 8");
    constexpr int TILE_ELEMS = TILE_R * TILE_C;

    extern __shared__ float smem[];
    scalar_t* s_bufs = reinterpret_cast<scalar_t*>(smem);
    __shared__ float2 s_rm[STAGES][TILE_R];

    const int tid = threadIdx.x;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TILE_C;
    const int64_t cols_this = min(static_cast<int64_t>(TILE_C), H - col0);

    const int local_row = tid / CHUNKS_PER_ROW;
    const int chunk = tid % CHUNKS_PER_ROW;
    const int64_t chunk_col = static_cast<int64_t>(chunk) * VEC;
    const bool chunk_valid = chunk_col < cols_this;

    float acc = 0.0f;
    if (T > 0) {
        const int64_t n_tiles = (T + TILE_R - 1) / TILE_R;
        // Prologue: fill STAGES - 1 pipeline slots. Always commit STAGES - 1
        // groups (empty past the last tile) so the group accounting in the
        // main loop holds even when n_tiles is small.
        for (int s = 0; s < STAGES - 1; ++s) {
            const int64_t r0 = static_cast<int64_t>(s) * TILE_R;
            int rows = 0;
            if (static_cast<int64_t>(s) < n_tiles) {
                rows = static_cast<int>(min(static_cast<int64_t>(TILE_R), T - r0));
            }
            const int sbuf = s % STAGES;
            scalar_t* base = s_bufs + static_cast<int64_t>(sbuf) * (2 * TILE_ELEMS);
            rmsnorm_dw_issue_tile<scalar_t, TILE_R, TILE_C>(
                dy, x, rstd, mask, base, base + TILE_ELEMS,
                s_rm[sbuf],
                r0, rows, H, col0, chunk_col, chunk_valid, local_row, tid);
        }
        int64_t issued = STAGES - 1;

        for (int64_t tile = 0; tile < n_tiles; ++tile) {
            // Always commit one group per iteration (empty past the end) so
            // wait_group(STAGES - 1) always guarantees the current tile is done.
            {
                const int64_t r0 = issued * TILE_R;
                int rows = 0;
                int sbuf = static_cast<int>(issued % STAGES);
                if (issued < n_tiles) {
                    rows = static_cast<int>(min(static_cast<int64_t>(TILE_R), T - r0));
                }
                scalar_t* base = s_bufs + static_cast<int64_t>(sbuf) * (2 * TILE_ELEMS);
                rmsnorm_dw_issue_tile<scalar_t, TILE_R, TILE_C>(
                    dy, x, rstd, mask, base, base + TILE_ELEMS,
                    s_rm[sbuf],
                    r0, rows, H, col0, chunk_col, chunk_valid, local_row, tid);
                ++issued;
            }

            rmsnorm_cp_async_wait_group<STAGES - 1>();
            __syncthreads();

            const int buf = static_cast<int>(tile % STAGES);
            const int64_t row0 = tile * TILE_R;
            const int rows_this = static_cast<int>(
                min(static_cast<int64_t>(TILE_R), T - row0));
            const scalar_t* c_dy = s_bufs + static_cast<int64_t>(buf) * (2 * TILE_ELEMS);
            const scalar_t* c_x = c_dy + TILE_ELEMS;
            const float2* rm = s_rm[buf];
            if (tid < cols_this) {
                if (rows_this == TILE_R) {
#pragma unroll
                    for (int r = 0; r < TILE_R; r += 8) {
                        // Load 8 rows' operands first so the shared-memory
                        // latency overlaps across rows; the adds stay in
                        // strict ascending-row order (bit-exact).
                        float g[8];
                        float xv[8];
                        float2 v[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            g[j] = load_as_float<scalar_t>(
                                c_dy + (r + j) * TILE_C + tid);
                            xv[j] = load_as_float<scalar_t>(
                                c_x + (r + j) * TILE_C + tid);
                            v[j] = rm[r + j];
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float product =
                                __fmul_rn(__fmul_rn(g[j], xv[j]), v[j].x);
                            acc = __fadd_rn(acc, __fmul_rn(product, v[j].y));
                        }
                    }
                } else {
                    for (int r = 0; r < rows_this; ++r) {
                        const float g = load_as_float<scalar_t>(c_dy + r * TILE_C + tid);
                        const float xv = load_as_float<scalar_t>(c_x + r * TILE_C + tid);
                        const float2 v = rm[r];
                        const float product = __fmul_rn(__fmul_rn(g, xv), v.x);
                        acc = __fadd_rn(acc, __fmul_rn(product, v.y));
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < cols_this) {
        dw[col0 + tid] = acc;
    }
}

template <typename scalar_t, int TILE_R, int TILE_C, int STAGES>
static void launch_rmsnorm_backward_dw_tiled(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& rstd,
    const torch::Tensor& mask,
    const torch::Tensor& dw,
    int64_t T,
    int64_t H,
    cudaStream_t stream
) {
    constexpr int ELEM = static_cast<int>(sizeof(scalar_t));
    const size_t smem = static_cast<size_t>(STAGES) * 2 * TILE_R * TILE_C * ELEM;
    dim3 grid(static_cast<unsigned int>((H + TILE_C - 1) / TILE_C));
    dim3 block(TILE_C);
    rmsnorm_backward_dw_tiled_kernel<scalar_t, TILE_R, TILE_C, STAGES><<<grid, block, smem, stream>>>(
        dy.data_ptr<scalar_t>(),
        x.data_ptr<scalar_t>(),
        rstd.data_ptr<float>(),
        mask.data_ptr<bool>(),
        dw.data_ptr<float>(),
        T,
        H
    );
}

void rmsnorm_backward_dw_fused_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor rstd,
    torch::Tensor mask,
    torch::Tensor dw
) {
    int64_t T = x.size(0);
    int64_t H = x.size(1);
    RMSNORM_DEVICE_GUARD(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int elem = static_cast<int>(x.element_size());
    const int vec = elem > 0 ? 16 / elem : 0;
    const bool aligned =
        reinterpret_cast<uintptr_t>(dy.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0;
    const at::ScalarType st = x.scalar_type();
    const bool tiled_ok =
        aligned && (elem == 2 || elem == 4) && vec > 0 && (H % vec == 0) &&
        (st == at::kFloat || st == at::kHalf || st == at::kBFloat16);

    if (tiled_ok) {
        constexpr int STAGES = 4;
        if (st == at::kFloat) {
            launch_rmsnorm_backward_dw_tiled<float, 32, 32, STAGES>(
                dy, x, rstd, mask, dw, T, H, stream);
        } else if (st == at::kHalf) {
            launch_rmsnorm_backward_dw_tiled<at::Half, 64, 32, STAGES>(
                dy, x, rstd, mask, dw, T, H, stream);
        } else {
            launch_rmsnorm_backward_dw_tiled<at::BFloat16, 64, 32, STAGES>(
                dy, x, rstd, mask, dw, T, H, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    int64_t blocks = (H + RMSNORM_FUSED_DW_THREADS - 1) / RMSNORM_FUSED_DW_THREADS;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_backward_dw_fused_cuda", [&] {
        rmsnorm_backward_dw_fused_kernel<scalar_t><<<blocks, RMSNORM_FUSED_DW_THREADS, 0, stream>>>(
            dy.data_ptr<scalar_t>(),
            x.data_ptr<scalar_t>(),
            rstd.data_ptr<float>(),
            mask.data_ptr<bool>(),
            dw.data_ptr<float>(),
            T,
            H
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

// ---------------------------------------------------------------------------
// Gated RMSNorm (RFC #954 row 22, Gated DeltaNet output norm)
//
//   y = ((x * rstd) * w) * silu(gate)       rstd = rsqrt(sum(x^2) / H + eps)
//
// Every operation is FP32 (inputs widened exactly), with a single cast at the
// store. The weight is plain (no 1 + w), as in the GDN `norm`. silu is
// g / (1 + expf(-g)) with IEEE expf (the build rejects fast math). Rows are
// independent and reduced with the same fixed tree as rmsnorm_fwd_kernel, so
// the result of a row does not depend on the number of rows or their position.
// The backward writes dx and dgate (row local, no cross-row reduction) and the
// per-row FP32 dweight contributions; the caller folds them in ascending row
// order (reduce_rows_fp32).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float gdn_silu_fp32(float g) {
    return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float gdn_silu_grad_fp32(float g) {
    float s = 1.0f / (1.0f + expf(-g));
    return s * (1.0f + g * (1.0f - s));
}

template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_gated_fwd_kernel(
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const scalar_t* __restrict__ gate,
    scalar_t* __restrict__ y,
    float* __restrict__ rstd,
    int64_t H,
    float eps
) {
    extern __shared__ float smem[];
    int64_t row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* x_row = x + row * H;
    const scalar_t* g_row = gate + row * H;
    scalar_t* y_row = y + row * H;

    float local_sum = 0.0f;
    for (int64_t col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        local_sum += xv * xv;
    }
    float sum = block_reduce_sum(local_sum, smem);
    float row_rstd = rsqrtf(sum / static_cast<float>(H) + eps);
    if (tid == 0) {
        rstd[row] = row_rstd;
    }
    __syncthreads();

    for (int64_t col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        float gv = load_as_float<scalar_t>(g_row + col);
        float out = xv * row_rstd * wv * gdn_silu_fp32(gv);
        store_from_float<scalar_t>(y_row + col, out);
    }
}

template <typename scalar_t, typename weight_t>
__global__ void rmsnorm_gated_bwd_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const scalar_t* __restrict__ gate,
    const float* __restrict__ rstd,
    scalar_t* __restrict__ dx,
    scalar_t* __restrict__ dgate,
    float* __restrict__ dw_rows,
    int64_t H
) {
    extern __shared__ float smem[];
    int64_t row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* dy_row = dy + row * H;
    const scalar_t* x_row = x + row * H;
    const scalar_t* g_row = gate + row * H;

    float r = rstd[row];

    float local_dot = 0.0f;
    for (int64_t col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        float gv = load_as_float<scalar_t>(g_row + col);
        float dyg = dyv * gdn_silu_fp32(gv);
        local_dot += dyg * wv * xv;
    }
    float dot = block_reduce_sum(local_dot, smem);
    float coeff = dot * r * r * r / static_cast<float>(H);

    for (int64_t col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        float gv = load_as_float<scalar_t>(g_row + col);
        float dyg = dyv * gdn_silu_fp32(gv);

        float dxv = r * dyg * wv - xv * coeff;
        store_from_float<scalar_t>(dx + row * H + col, dxv);

        float normed = xv * r;
        float dgv = dyv * normed * wv * gdn_silu_grad_fp32(gv);
        store_from_float<scalar_t>(dgate + row * H + col, dgv);

        dw_rows[row * H + col] = dyg * xv * r;
    }
}

void rmsnorm_gated_forward_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor gate,
    torch::Tensor y,
    torch::Tensor rstd,
    double eps
) {
    int64_t T = x.size(0);
    int64_t H = x.size(1);
    if (T == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(x.device());
#endif
    int threads = choose_threads(static_cast<int>(H));
    size_t smem = threads * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_gated_forward_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_gated_forward_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_gated_fwd_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                gate.data_ptr<x_t>(),
                y.data_ptr<x_t>(),
                rstd.data_ptr<float>(),
                H,
                static_cast<float>(eps)
            );
        });
    });
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

void rmsnorm_gated_backward_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor gate,
    torch::Tensor rstd,
    torch::Tensor dx,
    torch::Tensor dgate,
    torch::Tensor dw_rows
) {
    int64_t T = x.size(0);
    int64_t H = x.size(1);
    if (T == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(x.device());
#endif
    int threads = choose_threads(static_cast<int>(H));
    size_t smem = threads * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_gated_backward_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_gated_backward_weight_cuda", [&] {
            using w_t = scalar_t;
            rmsnorm_gated_bwd_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                dy.data_ptr<x_t>(),
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                gate.data_ptr<x_t>(),
                rstd.data_ptr<float>(),
                dx.data_ptr<x_t>(),
                dgate.data_ptr<x_t>(),
                dw_rows.data_ptr<float>(),
                H
            );
        });
    });
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}
