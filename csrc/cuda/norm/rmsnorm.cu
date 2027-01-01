#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// Unconditional: the launchers' device guards are compiled for ROCm too
// (hipified, as in activation.cu).
#include <c10/cuda/CUDAGuard.h>
#if !defined(USE_ROCM)
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <assert.h>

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


__device__ __forceinline__ float block_reduce_sum(float v) {
    extern __shared__ float smem[];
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

// Fixed-shape two-stage FP32 row reduction (``tile-tree``): the reduction tree is a function
// of the row count and ``tile_rows`` only, never of the launch grid.
//   stage 1: tile t = rows [t * tile_rows, (t + 1) * tile_rows) folded in ascending row order
//            from +0.0f (rows past the end are skipped, which equals adding +0.0f);
//   stage 2: a pairwise tree over the tile partials, level by level: at stride s = 1, 2, 4, ...
//            partial[i] += partial[i + s] for every i that is a multiple of 2s with i + s < n.
// Every add is __fadd_rn, so no FMA contraction can change the bits.
constexpr int TILE_TREE_COLS = 32;
constexpr int TILE_TREE_PAIR_LANES = 32;
constexpr int TILE_TREE_STAGE1_THREADS = 128;

__global__ void reduce_rows_fp32_tile_partial_kernel(
    const float* __restrict__ rows,
    float* __restrict__ partials,
    int64_t row_count,
    int64_t columns,
    int64_t tile_rows
) {
    int64_t tile = blockIdx.x;
    int64_t column = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (column >= columns) {
        return;
    }
    int64_t r0 = tile * tile_rows;
    int64_t r1 = min(r0 + tile_rows, row_count);
    float acc = 0.0f;
#pragma unroll 8
    for (int64_t row = r0; row < r1; ++row) {
        acc = __fadd_rn(acc, rows[row * columns + column]);
    }
    partials[tile * columns + column] = acc;
}

__global__ void reduce_rows_fp32_tile_tree_kernel(
    float* __restrict__ partials,
    float* __restrict__ output,
    int64_t tiles,
    int64_t columns
) {
    // one block owns TILE_TREE_COLS columns entirely, so __syncthreads orders the levels
    int64_t column = static_cast<int64_t>(blockIdx.x) * TILE_TREE_COLS + threadIdx.x;
    bool active = column < columns;
    for (int64_t stride = 1; stride < tiles; stride <<= 1) {
        if (active) {
            for (int64_t i = static_cast<int64_t>(threadIdx.y) * 2 * stride; i + stride < tiles;
                 i += static_cast<int64_t>(TILE_TREE_PAIR_LANES) * 2 * stride) {
                partials[i * columns + column] =
                    __fadd_rn(partials[i * columns + column], partials[(i + stride) * columns + column]);
            }
        }
        __syncthreads();
    }
    if (active && threadIdx.y == 0) {
        output[column] = tiles > 0 ? partials[column] : 0.0f;
    }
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
    float eps
) {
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
    float sum = block_reduce_sum(local_sum);

    float row_rstd = rsqrtf(sum / static_cast<float>(H) + eps);

    if (tid == 0) {
        rstd[row] = row_rstd;
    }

    __syncthreads();

    // Write y = x * rstd * weight.
    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        float out = xv * row_rstd * wv;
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
    int H
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* dy_row = dy + row * H;
    const scalar_t* x_row = x + row * H;
    scalar_t* dx_row = dx + row * H;

    float local_dot = 0.0f;

    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        local_dot += dyv * wv * xv;
    }

    float dot = block_reduce_sum(local_dot);

    float r = rstd[row];
    float coeff = dot * r * r * r / static_cast<float>(H);

    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);

        float out = r * dyv * wv - xv * coeff;
        store_from_float<scalar_t>(dx_row + col, out);
    }
}


#if !defined(USE_ROCM)
// ---------------------------------------------------------------------------
// Gated RMSNorm (Qwen3-Next GDN block, Kimi-K3.1 KDA output norm).
//
//   y = x * rstd * (weight_offset + weight) * act(gate)
//
// The gate activation and the weight multiply are both evaluated in fp32 and
// there is exactly one cast, at the store. This mirrors vLLM's RMSNormGated
// with norm_before_gate=True, which is how the GDN block constructs it.
//
// ACT selects the gate activation: 0 = silu/swish, 1 = sigmoid. expf (not the
// __expf intrinsic) is used deliberately -- the fast intrinsic trades accuracy
// for speed and would put the result further from the fp32 reference.
// ---------------------------------------------------------------------------

template <int ACT>
__device__ __forceinline__ float gate_activation(float z) {
    const float sigma = 1.0f / (1.0f + expf(-z));
    return (ACT == 0) ? z * sigma : sigma;
}


template <typename scalar_t, typename weight_t, int ACT>
__global__ void rmsnorm_gated_fwd_kernel(
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const scalar_t* __restrict__ gate,
    scalar_t* __restrict__ y,
    float* __restrict__ rstd,
    int T,
    int H,
    float eps,
    float weight_offset
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* x_row = x + row * H;
    const scalar_t* gate_row = gate + row * H;
    scalar_t* y_row = y + row * H;

    float local_sum = 0.0f;

    // The statistic is over x only; the gate never enters the reduction, so
    // rstd here is bit-identical to the ungated kernel's for the same x.
    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        local_sum += xv * xv;
    }

    float sum = block_reduce_sum(local_sum);

    float row_rstd = rsqrtf(sum / static_cast<float>(H) + eps);

    if (tid == 0) {
        rstd[row] = row_rstd;
    }

    __syncthreads();

    for (int col = tid; col < H; col += blockDim.x) {
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) wv += weight_offset;
        float zv = load_as_float<scalar_t>(gate_row + col);
        float out = xv * row_rstd * wv * gate_activation<ACT>(zv);
        store_from_float<scalar_t>(y_row + col, out);
    }
}


template <typename scalar_t, typename weight_t, int ACT>
__global__ void rmsnorm_gated_bwd_dx_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    const weight_t* __restrict__ weight,
    const scalar_t* __restrict__ gate,
    const float* __restrict__ rstd,
    scalar_t* __restrict__ dx,
    int T,
    int H,
    float weight_offset
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const scalar_t* dy_row = dy + row * H;
    const scalar_t* x_row = x + row * H;
    const scalar_t* gate_row = gate + row * H;
    scalar_t* dx_row = dx + row * H;

    float local_dot = 0.0f;

    // Identical to the ungated dx, with the per-column scale (w + offset)
    // replaced by (w + offset) * act(gate): the gate is a constant wrt x.
    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) wv += weight_offset;
        float zv = load_as_float<scalar_t>(gate_row + col);
        local_dot += dyv * (wv * gate_activation<ACT>(zv)) * xv;
    }

    float dot = block_reduce_sum(local_dot);

    float r = rstd[row];
    float coeff = dot * r * r * r / static_cast<float>(H);

    for (int col = tid; col < H; col += blockDim.x) {
        float dyv = load_as_float<scalar_t>(dy_row + col);
        float xv = load_as_float<scalar_t>(x_row + col);
        float wv = load_as_float<weight_t>(weight + col);
        if (weight_offset != 0.0f) wv += weight_offset;
        float zv = load_as_float<scalar_t>(gate_row + col);

        float out = r * dyv * (wv * gate_activation<ACT>(zv)) - xv * coeff;
        store_from_float<scalar_t>(dx_row + col, out);
    }
}
#endif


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
    double eps
) {
    int T = x.size(0);
    int H = x.size(1);
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_forward_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_forward_weight_cuda", [&] {
            using w_t = scalar_t;
            if (T == 0) return;  // zero blocks is an invalid launch
            rmsnorm_fwd_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                y.data_ptr<x_t>(),
                rstd.data_ptr<float>(),
                T,
                H,
                static_cast<float>(eps)
            );
        });
    });
}


void rmsnorm_backward_dx_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dx
) {
    int T = x.size(0);
    int H = x.size(1);
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_backward_dx_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_backward_dx_weight_cuda", [&] {
            using w_t = scalar_t;
            if (T == 0) return;  // zero blocks is an invalid launch
            rmsnorm_bwd_dx_kernel<x_t, w_t><<<T, threads, smem, stream>>>(
                dy.data_ptr<x_t>(),
                x.data_ptr<x_t>(),
                weight.data_ptr<w_t>(),
                rstd.data_ptr<float>(),
                dx.data_ptr<x_t>(),
                T,
                H
            );
        });
    });
}


#if !defined(USE_ROCM)
void rmsnorm_gated_forward_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor gate,
    torch::Tensor y,
    torch::Tensor rstd,
    double eps,
    double weight_offset,
    int64_t activation
) {
    int T = x.size(0);
    int H = x.size(1);
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_gated_forward_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_gated_forward_weight_cuda", [&] {
            using w_t = scalar_t;
            if (T == 0) return;  // zero blocks is an invalid launch
            if (activation == 0) {
                rmsnorm_gated_fwd_kernel<x_t, w_t, 0><<<T, threads, smem, stream>>>(
                    x.data_ptr<x_t>(), weight.data_ptr<w_t>(), gate.data_ptr<x_t>(),
                    y.data_ptr<x_t>(), rstd.data_ptr<float>(),
                    T, H, static_cast<float>(eps), static_cast<float>(weight_offset));
            } else {
                rmsnorm_gated_fwd_kernel<x_t, w_t, 1><<<T, threads, smem, stream>>>(
                    x.data_ptr<x_t>(), weight.data_ptr<w_t>(), gate.data_ptr<x_t>(),
                    y.data_ptr<x_t>(), rstd.data_ptr<float>(),
                    T, H, static_cast<float>(eps), static_cast<float>(weight_offset));
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void rmsnorm_gated_backward_dx_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor gate,
    torch::Tensor rstd,
    torch::Tensor dx,
    double weight_offset,
    int64_t activation
) {
    int T = x.size(0);
    int H = x.size(1);
    int threads = choose_threads(H);
    size_t smem = threads * sizeof(float);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_gated_backward_dx_cuda", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "rmsnorm_gated_backward_dx_weight_cuda", [&] {
            using w_t = scalar_t;
            if (T == 0) return;  // zero blocks is an invalid launch
            if (activation == 0) {
                rmsnorm_gated_bwd_dx_kernel<x_t, w_t, 0><<<T, threads, smem, stream>>>(
                    dy.data_ptr<x_t>(), x.data_ptr<x_t>(), weight.data_ptr<w_t>(),
                    gate.data_ptr<x_t>(), rstd.data_ptr<float>(), dx.data_ptr<x_t>(),
                    T, H, static_cast<float>(weight_offset));
            } else {
                rmsnorm_gated_bwd_dx_kernel<x_t, w_t, 1><<<T, threads, smem, stream>>>(
                    dy.data_ptr<x_t>(), x.data_ptr<x_t>(), weight.data_ptr<w_t>(),
                    gate.data_ptr<x_t>(), rstd.data_ptr<float>(), dx.data_ptr<x_t>(),
                    T, H, static_cast<float>(weight_offset));
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif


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

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_partial_dw_cuda", [&] {
        if (T == 0) return;  // zero blocks is an invalid launch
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

    const c10::cuda::CUDAGuard device_guard(partial_dw.device());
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

void reduce_rows_fp32_tile_tree_cuda(
    torch::Tensor rows,
    torch::Tensor partials,
    torch::Tensor output,
    int64_t tile_rows
) {
    const c10::cuda::CUDAGuard device_guard(rows.device());
    int64_t row_count = rows.size(0);
    int64_t columns = rows.size(1);
    int64_t tiles = partials.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (tiles > 0) {
        dim3 grid1(
            static_cast<unsigned int>(tiles),
            static_cast<unsigned int>((columns + TILE_TREE_STAGE1_THREADS - 1) / TILE_TREE_STAGE1_THREADS));
        reduce_rows_fp32_tile_partial_kernel<<<grid1, TILE_TREE_STAGE1_THREADS, 0, stream>>>(
            rows.data_ptr<float>(), partials.data_ptr<float>(), row_count, columns, tile_rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    dim3 grid2(static_cast<unsigned int>((columns + TILE_TREE_COLS - 1) / TILE_TREE_COLS));
    dim3 block2(TILE_TREE_COLS, TILE_TREE_PAIR_LANES);
    reduce_rows_fp32_tile_tree_kernel<<<grid2, block2, 0, stream>>>(
        partials.data_ptr<float>(), output.data_ptr<float>(), tiles, columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
