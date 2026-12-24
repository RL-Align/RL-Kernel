// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <limits>

namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerTile = 256;

__device__ __forceinline__ float warp_sum(float value) {
    for (int step = 16; step; step >>= 1) {
        value = __fadd_rn(value, __shfl_down_sync(0xffffffff, value, step));
    }
    return value;
}

// One CTA per row. Neither the tree nor the column stride depends on batch size.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_sum(lane < kThreads / 32 ? scratch[lane] : 0.f);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();  // All warps must read before the next reduction.
    return result;
}

template <typename T>
__global__ void forward_kernel(const T* x, const T* w, const T* b, T* y,
                               float* stats, int64_t width, float eps) {
    __shared__ float scratch[kThreads / 32];
    const int64_t row = blockIdx.x;
    x += row * width;
    y += row * width;
    float sum = 0.f;
    for (int64_t j = threadIdx.x; j < width; j += kThreads)
        sum = __fadd_rn(sum, float(x[j]));
    const float mean = __fdiv_rn(block_sum(sum, scratch), float(width));
    float ss = 0.f;
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const float c = __fsub_rn(float(x[j]), mean);
        ss = __fadd_rn(ss, __fmul_rn(c, c));
    }
    const float var = __fdiv_rn(block_sum(ss, scratch), float(width));
    const float rstd = rsqrtf(__fadd_rn(var, eps));
    if (threadIdx.x == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = rstd;
    }
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const float z = __fmul_rn(__fsub_rn(float(x[j]), mean), rstd);
        y[j] = T(__fadd_rn(__fmul_rn(z, float(w[j])), float(b[j])));
    }
}

template <typename T>
__global__ void backward_kernel(const T* dy, const T* x, const T* w, const float* stats,
                                T* dx, float* contributions, int64_t width) {
    __shared__ float scratch[kThreads / 32];
    const int64_t row = blockIdx.x;
    dy += row * width;
    x += row * width;
    dx += row * width;
    if (contributions) contributions += row * (2 * width);
    const float mean = stats[2 * row], rstd = stats[2 * row + 1];
    float su = 0.f, suz = 0.f;
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const float z = __fmul_rn(__fsub_rn(float(x[j]), mean), rstd);
        const float g = float(dy[j]);
        const float u = __fmul_rn(g, float(w[j]));
        su = __fadd_rn(su, u);
        suz = __fadd_rn(suz, __fmul_rn(u, z));
        if (contributions) {
            // Defer the BF16 cast until all logical rows are present.
            contributions[j] = __fmul_rn(g, z);
            contributions[j + width] = g;
        }
    }
    const float a = __fdiv_rn(block_sum(su, scratch), float(width));
    const float b = __fdiv_rn(block_sum(suz, scratch), float(width));
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const float z = __fmul_rn(__fsub_rn(float(x[j]), mean), rstd);
        const float u = __fmul_rn(float(dy[j]), float(w[j]));
        dx[j] = T(__fmul_rn(rstd, __fsub_rn(__fsub_rn(u, a), __fmul_rn(z, b))));
    }
}

// Load independent rows ahead, but keep the dependency chain of FP32 adds.
// A one-warp CTA spreads narrow reductions across more SMs.
__global__ void fold_kernel(const float* rows, float* out, int64_t n, int64_t cols,
                            int64_t tile_rows) {
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const int64_t tile = blockIdx.y;
    int64_t i = tile * tile_rows;
    const int64_t end = i + tile_rows < n ? i + tile_rows : n;
    float acc = 0.f;
    constexpr int kAhead = 16;
    for (; i + kAhead <= end; i += kAhead) {
        float v[kAhead];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) v[k] = rows[(i + k) * cols + col];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) acc = __fadd_rn(acc, v[k]);
    }
    for (; i < end; ++i) acc = __fadd_rn(acc, rows[i * cols + col]);
    out[tile * cols + col] = acc;
}

void check_input(const at::Tensor& x, const at::Tensor& w) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.size(1) > 0,
                "x must be contiguous CUDA [rows, width] with positive width");
    TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max(), "too many rows");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "expected BF16 or FP32");
    TORCH_CHECK(w.device() == x.device() && w.scalar_type() == x.scalar_type() &&
                w.is_contiguous() && w.dim() == 1 && w.size(0) == x.size(1),
                "weight must match x's width, device and dtype");
}

}  // namespace

std::vector<at::Tensor> affine_layernorm_forward(at::Tensor x, at::Tensor w, at::Tensor b, double eps) {
    check_input(x, w);
    TORCH_CHECK(b.device() == x.device() && b.scalar_type() == x.scalar_type() &&
                b.is_contiguous() && b.sizes() == w.sizes(), "bias must match weight");
    TORCH_CHECK(std::isfinite(float(eps)) && float(eps) > 0, "eps must be finite and positive");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty_like(x);
    auto stats = at::empty({x.size(0), 2}, x.options().dtype(at::kFloat));
    if (x.size(0)) {
        auto launch = [&](auto tag) {
            using T = decltype(tag);
            forward_kernel<T><<<x.size(0), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                x.data_ptr<T>(), w.data_ptr<T>(), b.data_ptr<T>(), y.data_ptr<T>(),
                stats.data_ptr<float>(), x.size(1), float(eps));
        };
        if (x.scalar_type() == at::kFloat) launch(float{});
        else launch(at::BFloat16{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {y, stats};
}

std::vector<at::Tensor> affine_layernorm_backward(at::Tensor dy, at::Tensor x, at::Tensor w,
                                                 at::Tensor stats, bool need_params) {
    check_input(x, w);
    TORCH_CHECK(dy.device() == x.device() && dy.scalar_type() == x.scalar_type() &&
                dy.is_contiguous() && dy.sizes() == x.sizes(), "dy must match x");
    TORCH_CHECK(stats.device() == x.device() && stats.scalar_type() == at::kFloat &&
                stats.is_contiguous() && stats.dim() == 2 && stats.size(0) == x.size(0) &&
                stats.size(1) == 2, "expected contiguous FP32 stats [rows, 2]");
    const c10::cuda::CUDAGuard guard(x.device());
    auto dx = at::empty_like(x);
    auto rows = at::empty({need_params ? x.size(0) : 0, 2 * x.size(1)}, stats.options());
    if (x.size(0)) {
        auto launch = [&](auto tag) {
            using T = decltype(tag);
            backward_kernel<T><<<x.size(0), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                dy.data_ptr<T>(), x.data_ptr<T>(), w.data_ptr<T>(), stats.data_ptr<float>(),
                dx.data_ptr<T>(), need_params ? rows.data_ptr<float>() : nullptr, x.size(1));
        };
        if (x.scalar_type() == at::kFloat) launch(float{});
        else launch(at::BFloat16{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx, rows};
}

at::Tensor affine_layernorm_reduce(at::Tensor rows, bool blocked) {
    TORCH_CHECK(rows.is_cuda() && rows.is_contiguous() && rows.dim() == 2 &&
                rows.scalar_type() == at::kFloat, "expected contiguous FP32 [rows, columns]");
    const c10::cuda::CUDAGuard guard(rows.device());
    const int64_t n = rows.size(0), cols = rows.size(1);
    if (n == 0 || cols == 0) return at::zeros({cols}, rows.options());
    const int64_t tiles = blocked ? (n + kRowsPerTile - 1) / kRowsPerTile : 1;
    TORCH_CHECK(tiles <= 65535 && cols <= std::numeric_limits<int>::max(), "grid too large");
    auto result = at::empty({cols}, rows.options());
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (tiles > 1) {
        // Split only after restoring logical order. Partial sums stay FP32.
        auto partial = at::empty({tiles, cols}, rows.options());
        const dim3 grid((cols + 127) / 128, tiles);
        fold_kernel<<<grid, 128, 0, stream>>>(rows.data_ptr<float>(), partial.data_ptr<float>(),
                                            n, cols, kRowsPerTile);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        fold_kernel<<<(cols + 31) / 32, 32, 0, stream>>>(
            partial.data_ptr<float>(), result.data_ptr<float>(), tiles, cols, tiles);
    } else {
        fold_kernel<<<(cols + 31) / 32, 32, 0, stream>>>(
            rows.data_ptr<float>(), result.data_ptr<float>(), n, cols, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

namespace {

// Only small descriptors move when the backward session restores logical order.
// The pointed-to tensors stay live until all CUDA work has been enqueued.
template <typename T>
struct RowRef {
    const T* x;
    const T* dy;
    float mean, rstd;
};

template <typename T>
__global__ void describe_rows(const T* x, const T* dy, const float* stats,
                              RowRef<T>* refs, int64_t n, int64_t width) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < n) {
        refs[row] = {x + row * width, dy + row * width, stats[2 * row], stats[2 * row + 1]};
    }
}

constexpr int kDirectWidth = 16;
constexpr int kDirectThreads = 1024;

// One consumer warp folds both gradients in logical order. The other 31
// warps generate independent VJPs for the next tile. All partial terms stay
// on chip (2 buffers x 186 rows x 32 floats = 47,616 bytes per CTA).
template <typename T, bool Indirect>
__global__ __launch_bounds__(kDirectThreads) void direct_kernel(const T* x, const T* dy, const float* stats,
                                    const RowRef<T>* refs, float* out, int64_t n, int64_t width) {
    constexpr int W = kDirectWidth;
    constexpr int Consumers = 2 * W;
    constexpr int R = (kDirectThreads - Consumers) / W;
    constexpr int K = 3;
    constexpr int Rows = R * K;
    __shared__ float tile[2][Rows][2 * W];
    const int tid = threadIdx.x;
    const int64_t col = int64_t(blockIdx.x) * W + tid % W;
    float acc = 0.f;
    int phase = 0;
    for (int64_t i = 0; i < n; i += Rows, phase ^= 1) {
        if (tid < Consumers) {
            if (i && col < width) {
#pragma unroll 16
                for (int j = 0; j < Rows; ++j)
                    acc = __fadd_rn(acc, tile[phase ^ 1][j][tid]);
            }
        } else {
            const int lane = tid % W;
            const int group = (tid - Consumers) / W;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const int j = group + k * R;
                const int64_t row = i + j;
                if (row < n && col < width) {
                    const auto r = Indirect ? refs[row] :
                        RowRef<T>{x + row * width, dy + row * width, stats[2 * row], stats[2 * row + 1]};
                    const float z = __fmul_rn(__fsub_rn(float(r.x[col]), r.mean), r.rstd);
                    const float g = float(r.dy[col]);
                    tile[phase][j][lane] = __fmul_rn(g, z);
                    tile[phase][j][lane + W] = g;
                }
            }
        }
        // Publish this tile and finish all reads before reusing the previous one.
        __syncthreads();
    }
    if (tid < Consumers && col < width) {
        // Drain only valid rows. Even adding a padded zero changes some signed zeros.
        const int tail = n == 0 ? 0 : (n - 1) % Rows + 1;
        for (int j = 0; j < tail; ++j)
            acc = __fadd_rn(acc, tile[phase ^ 1][j][tid]);
        out[(tid / W) * width + col] = acc;
    }
}

}  // namespace

at::Tensor affine_layernorm_direct(const std::vector<at::Tensor>& xs,
                                    const std::vector<at::Tensor>& dys,
                                    const std::vector<at::Tensor>& stats,
                                    c10::optional<at::Tensor> order) {
    TORCH_CHECK(!xs.empty() && xs.size() == dys.size() && xs.size() == stats.size(),
                "expected matching lists of inputs, gradients and statistics");
    const auto& x = xs.front();
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) > 0 &&
                x.size(1) <= std::numeric_limits<int>::max() &&
                (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat),
                "expected CUDA BF16 or FP32 input [rows, width]");
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t width = x.size(1);
    int64_t n = 0;
    for (size_t j = 0; j < xs.size(); ++j) {
        const auto& a = xs[j];
        const auto& g = dys[j];
        const auto& s = stats[j];
        TORCH_CHECK(a.device() == x.device() && a.scalar_type() == x.scalar_type() &&
                    a.dim() == 2 && a.size(1) == width && a.is_contiguous() &&
                    g.device() == x.device() && g.scalar_type() == x.scalar_type() &&
                    g.sizes() == a.sizes() && g.is_contiguous() &&
                    s.device() == x.device() && s.scalar_type() == at::kFloat &&
                    s.dim() == 2 && s.size(0) == a.size(0) && s.size(1) == 2 && s.is_contiguous(),
                    "invalid affine LayerNorm backward inputs");
        n += a.size(0);
    }
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "too many logical rows");
    if (order) {
        TORCH_CHECK(order->device() == x.device() && order->scalar_type() == at::kLong &&
                    order->dim() == 1 && order->numel() <= n, "invalid logical row order");
    } else {
        TORCH_CHECK(xs.size() == 1, "multiple inputs need a logical row order");
    }
    auto out = at::empty({2 * width}, stats.front().options());
    const int blocks = (width + kDirectWidth - 1) / kDirectWidth;
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (!order) {
            direct_kernel<T, false><<<blocks, kDirectThreads, 0, stream>>>(
                x.data_ptr<T>(), dys[0].data_ptr<T>(), stats[0].data_ptr<float>(),
                nullptr, out.data_ptr<float>(), n, width);
        } else {
            static_assert(sizeof(RowRef<T>) == 3 * sizeof(int64_t));
            auto refs = at::empty({n, 3}, x.options().dtype(at::kLong));
            int64_t offset = 0;
            for (size_t j = 0; j < xs.size(); ++j) {
                const int64_t count = xs[j].size(0);
                if (!count) continue;
                describe_rows<T><<<(count + 255) / 256, 256, 0, stream>>>(
                    xs[j].data_ptr<T>(), dys[j].data_ptr<T>(), stats[j].data_ptr<float>(),
                    reinterpret_cast<RowRef<T>*>(refs.data_ptr<int64_t>()) + offset, count, width);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                offset += count;
            }
            auto sorted = refs.index_select(0, *order);
            direct_kernel<T, true><<<blocks, kDirectThreads, 0, stream>>>(
                nullptr, nullptr, nullptr, reinterpret_cast<const RowRef<T>*>(sorted.data_ptr<int64_t>()),
                out.data_ptr<float>(), sorted.size(0), width);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (x.scalar_type() == at::kFloat) launch(float{});
    else launch(at::BFloat16{});
    return out;
}
