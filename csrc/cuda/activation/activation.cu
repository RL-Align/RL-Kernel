// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant SiLU / SwiGLU CUDA kernels (WS1 elementwise activations).
//
// Semantics match NativeSiLUOp / NativeSwiGLUOp:
//   silu(x)      = x * sigmoid(x)                 (math in fp32)
//   swiglu(g, u) = silu(g) * u                    (math in fp32)
//
// Pure elementwise / token-local: no cross-row reduction, so batch size and
// padding cannot change a row's result (Axis-A bitwise invariance).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  // sigmoid(x) = 1 / (1 + exp(-x)); use expf for device fp32.
  const float s = 1.0f / (1.0f + expf(-x));
  return x * s;
}

__device__ __forceinline__ float silu_grad_f32(float x) {
  // d/dx [x * s] = s + x * s * (1 - s) = s * (1 + x * (1 - s)), s = sigmoid(x)
  const float s = 1.0f / (1.0f + expf(-x));
  return s * (1.0f + x * (1.0f - s));
}

template <typename scalar_t>
__global__ void silu_forward_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const int64_t n) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float xv = static_cast<float>(x[idx]);
  y[idx] = static_cast<scalar_t>(silu_f32(xv));
}

template <typename scalar_t>
__global__ void silu_backward_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ dx,
    const int64_t n) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float dyv = static_cast<float>(dy[idx]);
  const float xv = static_cast<float>(x[idx]);
  dx[idx] = static_cast<scalar_t>(dyv * silu_grad_f32(xv));
}

template <typename scalar_t>
__global__ void swiglu_forward_kernel(
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    scalar_t* __restrict__ y,
    const int64_t n) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float gv = static_cast<float>(gate[idx]);
  const float uv = static_cast<float>(up[idx]);
  y[idx] = static_cast<scalar_t>(silu_f32(gv) * uv);
}

template <typename scalar_t>
__global__ void swiglu_backward_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    scalar_t* __restrict__ d_gate,
    scalar_t* __restrict__ d_up,
    const int64_t n) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float dyv = static_cast<float>(dy[idx]);
  const float gv = static_cast<float>(gate[idx]);
  const float uv = static_cast<float>(up[idx]);
  const float s = silu_f32(gv);
  // d_up = dy * silu(gate); d_gate = dy * up * silu'(gate)
  d_up[idx] = static_cast<scalar_t>(dyv * s);
  d_gate[idx] = static_cast<scalar_t>(dyv * uv * silu_grad_f32(gv));
}

template <typename scalar_t>
__global__ void swiglu_packed_forward_kernel(
    const scalar_t* __restrict__ gate_up,
    scalar_t* __restrict__ y,
    const int64_t n,
    const int64_t width) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const int64_t row = idx / width;
  const int64_t column = idx - row * width;
  const int64_t gate_index = row * (2 * width) + column;
  const float gv = static_cast<float>(gate_up[gate_index]);
  const float uv = static_cast<float>(gate_up[gate_index + width]);
  y[idx] = static_cast<scalar_t>(silu_f32(gv) * uv);
}

template <typename scalar_t>
__global__ void swiglu_packed_backward_kernel(
    const scalar_t* __restrict__ dy,
    const scalar_t* __restrict__ gate_up,
    scalar_t* __restrict__ d_gate,
    scalar_t* __restrict__ d_up,
    const int64_t n,
    const int64_t width) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const int64_t row = idx / width;
  const int64_t column = idx - row * width;
  const int64_t gate_index = row * (2 * width) + column;
  const float dyv = static_cast<float>(dy[idx]);
  const float gv = static_cast<float>(gate_up[gate_index]);
  const float uv = static_cast<float>(gate_up[gate_index + width]);
  const float s = silu_f32(gv);
  d_up[idx] = static_cast<scalar_t>(dyv * s);
  d_gate[idx] = static_cast<scalar_t>(dyv * uv * silu_grad_f32(gv));
}

// ---------------------------------------------------------------------------------------------
// Vectorized packed SwiGLU (BF16, intermediate width % 8 == 0), for the strict gate/up + F5 op.
// One thread owns 8 consecutive columns of one row and moves them with one 16-byte load / store
// per operand. The grid is (column groups, rows) with row = blockIdx.y (grid-stride beyond 65535
// rows), so there is no per-element index division. Per element it evaluates exactly the
// expressions of swiglu_packed_{forward,backward}_kernel above (silu_f32 / silu_grad_f32 in this
// TU with the same nvcc flags: expf, IEEE division, x * s then * u, in the same order) and rounds
// to BF16 with the same conversion, so the bytes equal the scalar kernels'.
// ---------------------------------------------------------------------------------------------
constexpr int kSwigluVecElems = 8;
constexpr int kSwigluVecThreads = 256;
constexpr int64_t kSwigluVecMaxGridY = 65535;

__device__ __forceinline__ void swiglu_vec_unpack_bf16x8(
    const uint4 v,
    float (&f)[kSwigluVecElems]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Little endian: the lower address (column 2i) is the low half of the 32-bit word.
    f[2 * i] = static_cast<float>(
        c10::BFloat16(static_cast<uint16_t>(w[i] & 0xFFFFu), c10::BFloat16::from_bits()));
    f[2 * i + 1] = static_cast<float>(
        c10::BFloat16(static_cast<uint16_t>(w[i] >> 16), c10::BFloat16::from_bits()));
  }
}

__device__ __forceinline__ uint4 swiglu_vec_pack_bf16x8(const float (&f)[kSwigluVecElems]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // The scalar kernels' conversion: static_cast<c10::BFloat16>(float) (RNE).
    const uint32_t lo = static_cast<c10::BFloat16>(f[2 * i]).x;
    const uint32_t hi = static_cast<c10::BFloat16>(f[2 * i + 1]).x;
    w[i] = lo | (hi << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void swiglu_vec_store_bf16x8(c10::BFloat16* ptr, const uint4 v) {
#if defined(USE_ROCM) || defined(KERNEL_ALIGN_WITH_ROCM)
  *reinterpret_cast<uint4*>(ptr) = v;
#else
  // One 16-byte weak store (STG.E.128). A plain uint4 assignment can be split by NVVM into four
  // st.global.u32, and __stwb lowers to STG.E.128.STRONG.SM; only the access width changes.
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

// s [rows, width] = silu(g) * u for gate_up [rows, 2 * width] (g = cols [0, width)).
__global__ void __launch_bounds__(kSwigluVecThreads) swiglu_packed_forward_vec_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    c10::BFloat16* __restrict__ y,
    const int64_t rows,
    const int64_t width) {
  const int64_t column =
      (static_cast<int64_t>(blockIdx.x) * kSwigluVecThreads + threadIdx.x) * kSwigluVecElems;
  if (column >= width) {
    return;
  }
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const c10::BFloat16* gate_row = gate_up + row * (2 * width);
    const uint4 g_bits = *reinterpret_cast<const uint4*>(gate_row + column);
    const uint4 u_bits = *reinterpret_cast<const uint4*>(gate_row + width + column);
    float gv[kSwigluVecElems];
    float uv[kSwigluVecElems];
    float out[kSwigluVecElems];
    swiglu_vec_unpack_bf16x8(g_bits, gv);
    swiglu_vec_unpack_bf16x8(u_bits, uv);
#pragma unroll
    for (int e = 0; e < kSwigluVecElems; ++e) {
      out[e] = silu_f32(gv[e]) * uv[e];
    }
    swiglu_vec_store_bf16x8(y + row * width + column, swiglu_vec_pack_bf16x8(out));
  }
}

// Packed gradient d_gate_up [rows, 2 * width] (d_gate at cols [0, width), d_up at
// [width, 2 * width)), laid out like gate_up, so the backward GEMMs read both lanes from one
// tensor: dX as one K = 2 * width call, dW as one stacked [2 * width, K] call.
__global__ void __launch_bounds__(kSwigluVecThreads) swiglu_packed_backward_dgu_vec_kernel(
    const c10::BFloat16* __restrict__ dy,
    const c10::BFloat16* __restrict__ gate_up,
    c10::BFloat16* __restrict__ d_gate_up,
    const int64_t rows,
    const int64_t width) {
  const int64_t column =
      (static_cast<int64_t>(blockIdx.x) * kSwigluVecThreads + threadIdx.x) * kSwigluVecElems;
  if (column >= width) {
    return;
  }
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t packed_row = row * (2 * width);
    const uint4 dy_bits = *reinterpret_cast<const uint4*>(dy + row * width + column);
    const uint4 g_bits = *reinterpret_cast<const uint4*>(gate_up + packed_row + column);
    const uint4 u_bits = *reinterpret_cast<const uint4*>(gate_up + packed_row + width + column);
    float dyv[kSwigluVecElems];
    float gv[kSwigluVecElems];
    float uv[kSwigluVecElems];
    float dg[kSwigluVecElems];
    float du[kSwigluVecElems];
    swiglu_vec_unpack_bf16x8(dy_bits, dyv);
    swiglu_vec_unpack_bf16x8(g_bits, gv);
    swiglu_vec_unpack_bf16x8(u_bits, uv);
#pragma unroll
    for (int e = 0; e < kSwigluVecElems; ++e) {
      const float s = silu_f32(gv[e]);
      du[e] = dyv[e] * s;
      dg[e] = dyv[e] * uv[e] * silu_grad_f32(gv[e]);
    }
    swiglu_vec_store_bf16x8(d_gate_up + packed_row + column, swiglu_vec_pack_bf16x8(dg));
    swiglu_vec_store_bf16x8(d_gate_up + packed_row + width + column, swiglu_vec_pack_bf16x8(du));
  }
}

static void launch_swiglu_vec(int64_t rows, int64_t width, dim3& grid, dim3& block) {
  const int64_t groups = width / kSwigluVecElems;
  const int64_t blocks_x = (groups + kSwigluVecThreads - 1) / kSwigluVecThreads;
  TORCH_CHECK(blocks_x <= INT32_MAX, "vectorized packed SwiGLU: width too large");
  grid = dim3(
      static_cast<unsigned int>(blocks_x),
      static_cast<unsigned int>(rows < kSwigluVecMaxGridY ? rows : kSwigluVecMaxGridY));
  block = dim3(kSwigluVecThreads);
}

static void check_swiglu_vec_operand(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kBFloat16,
      name,
      " must be bf16 for the vectorized packed SwiGLU, got ",
      t.scalar_type());
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
      name,
      " must be 16-byte aligned for the vectorized packed SwiGLU");
}

static void launch_1d(int64_t n, int& threads, int64_t& blocks) {
  threads = 256;
  blocks = (n + threads - 1) / threads;
  if (blocks == 0) {
    blocks = 1;
  }
}

static void check_cuda_contig(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  // Supported activation dtypes only: fp16 / bf16 / fp32 (reject float64).
  TORCH_CHECK(
      t.scalar_type() == at::kHalf || t.scalar_type() == at::kBFloat16 ||
          t.scalar_type() == at::kFloat,
      name,
      " must be fp16, bf16, or fp32, got ",
      t.scalar_type());
}

static void check_same_device(
    const torch::Tensor& lhs,
    const torch::Tensor& rhs,
    const char* lhs_name,
    const char* rhs_name) {
  TORCH_CHECK(
      lhs.device() == rhs.device(),
      lhs_name,
      " and ",
      rhs_name,
      " must be on the same CUDA device, got ",
      lhs.device(),
      " and ",
      rhs.device());
}

}  // namespace

torch::Tensor silu_forward_cuda(torch::Tensor x) {
  check_cuda_contig(x, "x");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) {
    return y;
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "silu_forward_cuda", [&] {
        silu_forward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

torch::Tensor silu_backward_cuda(torch::Tensor dy, torch::Tensor x) {
  check_cuda_contig(dy, "dy");
  check_cuda_contig(x, "x");
  check_same_device(dy, x, "dy", "x");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must share shape");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy and x must share dtype");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto dx = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) {
    return dx;
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "silu_backward_cuda", [&] {
        silu_backward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dy.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(), dx.data_ptr<scalar_t>(), n);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

torch::Tensor swiglu_forward_cuda(torch::Tensor gate, torch::Tensor up) {
  check_cuda_contig(gate, "gate");
  check_cuda_contig(up, "up");
  check_same_device(gate, up, "gate", "up");
  TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must share shape");
  TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "gate and up must share dtype");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate));
  auto y = torch::empty_like(gate);
  const int64_t n = gate.numel();
  if (n == 0) {
    return y;
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gate.scalar_type(),
      "swiglu_forward_cuda",
      [&] {
        swiglu_forward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<torch::Tensor> swiglu_backward_cuda(
    torch::Tensor dy,
    torch::Tensor gate,
    torch::Tensor up) {
  check_cuda_contig(dy, "dy");
  check_cuda_contig(gate, "gate");
  check_cuda_contig(up, "up");
  check_same_device(dy, gate, "dy", "gate");
  check_same_device(gate, up, "gate", "up");
  TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must share shape");
  TORCH_CHECK(dy.sizes() == gate.sizes(), "dy and gate must share shape");
  TORCH_CHECK(dy.scalar_type() == gate.scalar_type(), "dy and gate must share dtype");
  TORCH_CHECK(up.scalar_type() == gate.scalar_type(), "up and gate must share dtype");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate));
  auto d_gate = torch::empty_like(gate);
  auto d_up = torch::empty_like(up);
  const int64_t n = gate.numel();
  if (n == 0) {
    return {d_gate, d_up};
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gate.scalar_type(),
      "swiglu_backward_cuda",
      [&] {
        swiglu_backward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dy.data_ptr<scalar_t>(),
            gate.data_ptr<scalar_t>(),
            up.data_ptr<scalar_t>(),
            d_gate.data_ptr<scalar_t>(),
            d_up.data_ptr<scalar_t>(),
            n);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_gate, d_up};
}

torch::Tensor swiglu_packed_forward_cuda(torch::Tensor gate_up) {
  check_cuda_contig(gate_up, "gate_up");
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be [rows, 2 * intermediate]");
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up width must be even");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  const int64_t width = gate_up.size(1) / 2;
  auto y = torch::empty({gate_up.size(0), width}, gate_up.options());
  const int64_t n = y.numel();
  if (n == 0) {
    return y;
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gate_up.scalar_type(),
      "swiglu_packed_forward_cuda",
      [&] {
        swiglu_packed_forward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gate_up.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n, width);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<torch::Tensor> swiglu_packed_backward_cuda(
    torch::Tensor dy,
    torch::Tensor gate_up) {
  check_cuda_contig(dy, "dy");
  check_cuda_contig(gate_up, "gate_up");
  check_same_device(dy, gate_up, "dy", "gate_up");
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be [rows, 2 * intermediate]");
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up width must be even");
  TORCH_CHECK(dy.dim() == 2, "dy must be [rows, intermediate]");
  TORCH_CHECK(
      dy.size(0) == gate_up.size(0) && dy.size(1) * 2 == gate_up.size(1),
      "dy shape must match the packed gate/up halves");
  TORCH_CHECK(dy.scalar_type() == gate_up.scalar_type(), "dy and gate_up must share dtype");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  auto d_gate = torch::empty_like(dy);
  auto d_up = torch::empty_like(dy);
  const int64_t n = dy.numel();
  if (n == 0) {
    return {d_gate, d_up};
  }
  int threads = 0;
  int64_t blocks = 0;
  launch_1d(n, threads, blocks);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gate_up.scalar_type(),
      "swiglu_packed_backward_cuda",
      [&] {
        swiglu_packed_backward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dy.data_ptr<scalar_t>(),
            gate_up.data_ptr<scalar_t>(),
            d_gate.data_ptr<scalar_t>(),
            d_up.data_ptr<scalar_t>(),
            n,
            dy.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_gate, d_up};
}

// Vectorized packed SwiGLU forward (BF16, width % 8 == 0): bytes equal swiglu_packed_forward_cuda.
torch::Tensor swiglu_packed_forward_vec_cuda(torch::Tensor gate_up) {
  check_cuda_contig(gate_up, "gate_up");
  check_swiglu_vec_operand(gate_up, "gate_up");
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be [rows, 2 * intermediate]");
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up width must be even");
  const int64_t width = gate_up.size(1) / 2;
  TORCH_CHECK(
      width % kSwigluVecElems == 0,
      "vectorized packed SwiGLU needs intermediate % ",
      kSwigluVecElems,
      " == 0, got ",
      width);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  const int64_t rows = gate_up.size(0);
  auto y = torch::empty({rows, width}, gate_up.options());
  if (y.numel() == 0) {
    return y;
  }
  check_swiglu_vec_operand(y, "y");
  dim3 grid;
  dim3 block;
  launch_swiglu_vec(rows, width, grid, block);
  auto stream = at::cuda::getCurrentCUDAStream();
  swiglu_packed_forward_vec_kernel<<<grid, block, 0, stream>>>(
      gate_up.data_ptr<c10::BFloat16>(), y.data_ptr<c10::BFloat16>(), rows, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// Vectorized packed SwiGLU backward with a packed gradient (BF16, width % 8 == 0): returns
// d_gate_up [rows, 2 * intermediate] (d_gate | d_up), whose bytes equal
// cat(swiglu_packed_backward_cuda(dy, gate_up), dim = 1).
torch::Tensor swiglu_packed_backward_dgu_vec_cuda(
    torch::Tensor dy,
    torch::Tensor gate_up) {
  check_cuda_contig(dy, "dy");
  check_cuda_contig(gate_up, "gate_up");
  check_same_device(dy, gate_up, "dy", "gate_up");
  check_swiglu_vec_operand(dy, "dy");
  check_swiglu_vec_operand(gate_up, "gate_up");
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be [rows, 2 * intermediate]");
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up width must be even");
  TORCH_CHECK(dy.dim() == 2, "dy must be [rows, intermediate]");
  TORCH_CHECK(
      dy.size(0) == gate_up.size(0) && dy.size(1) * 2 == gate_up.size(1),
      "dy shape must match the packed gate/up halves");
  const int64_t width = dy.size(1);
  TORCH_CHECK(
      width % kSwigluVecElems == 0,
      "vectorized packed SwiGLU needs intermediate % ",
      kSwigluVecElems,
      " == 0, got ",
      width);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  auto d_gate_up = torch::empty_like(gate_up);
  const int64_t rows = dy.size(0);
  if (dy.numel() == 0) {
    return d_gate_up;
  }
  check_swiglu_vec_operand(d_gate_up, "d_gate_up");
  dim3 grid;
  dim3 block;
  launch_swiglu_vec(rows, width, grid, block);
  auto stream = at::cuda::getCurrentCUDAStream();
  swiglu_packed_backward_dgu_vec_kernel<<<grid, block, 0, stream>>>(
      dy.data_ptr<c10::BFloat16>(),
      gate_up.data_ptr<c10::BFloat16>(),
      d_gate_up.data_ptr<c10::BFloat16>(),
      rows,
      width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return d_gate_up;
}
