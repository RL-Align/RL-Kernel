// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM80+ CUDA kernels for Qwen4-35B-A3B QSA NVFP4 (E2M1 + per-16 E4M3FN scale)
// KV cache quantization, dequantization, fused round-trip, and clamped STE
// backward.
//
// Each 16-element group is handled cooperatively by 2 lanes (BF16/FP16: 8 elems
// = 16 B uint4 per lane, 1 warp shuffle) or 4 lanes (FP32: 4 elems = 16 B float4
// per lane, 2 warp shuffles). Group reductions are local to 16 elements and
// strictly batch-invariant.

#include "nvfp4_kv_quant.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rlk_nvfp4_kv {
namespace {

constexpr int kBlockThreads = 256;
constexpr int64_t kMaxGridBlocks = 65535;

template <typename T>
struct LaneTraits;

template <>
struct LaneTraits<__nv_bfloat16> {
  static constexpr int kLanes = 2;
  static constexpr int kElems = 8;
};

template <>
struct LaneTraits<__half> {
  static constexpr int kLanes = 2;
  static constexpr int kElems = 8;
};

template <>
struct LaneTraits<float> {
  static constexpr int kLanes = 4;
  static constexpr int kElems = 4;
};

template <typename T>
__device__ __forceinline__ void load_vec(const T* ptr, float (&vals)[LaneTraits<T>::kElems]);

template <>
__device__ __forceinline__ void load_vec<__nv_bfloat16>(const __nv_bfloat16* ptr,
                                                        float (&vals)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) vals[i] = __bfloat162float(p[i]);
}

template <>
__device__ __forceinline__ void load_vec<__half>(const __half* ptr, float (&vals)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
  const __half* p = reinterpret_cast<const __half*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) vals[i] = __half2float(p[i]);
}

template <>
__device__ __forceinline__ void load_vec<float>(const float* ptr, float (&vals)[4]) {
  const float4 raw = *reinterpret_cast<const float4*>(ptr);
  vals[0] = raw.x;
  vals[1] = raw.y;
  vals[2] = raw.z;
  vals[3] = raw.w;
}

template <typename OutT, int kElems>
__device__ __forceinline__ void store_vec(OutT* ptr, const float (&vals)[kElems]);

template <>
__device__ __forceinline__ void store_vec<__nv_bfloat16, 8>(__nv_bfloat16* ptr,
                                                            const float (&vals)[8]) {
  uint4 raw;
  __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = __float2bfloat16_rn(vals[i]);
  *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_vec<__half, 8>(__half* ptr, const float (&vals)[8]) {
  uint4 raw;
  __half* p = reinterpret_cast<__half*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = __float2half_rn(vals[i]);
  *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_vec<float, 8>(float* ptr, const float (&vals)[8]) {
  float4 r0 = make_float4(vals[0], vals[1], vals[2], vals[3]);
  float4 r1 = make_float4(vals[4], vals[5], vals[6], vals[7]);
  *reinterpret_cast<float4*>(ptr) = r0;
  *reinterpret_cast<float4*>(ptr + 4) = r1;
}

template <>
__device__ __forceinline__ void store_vec<float, 4>(float* ptr, const float (&vals)[4]) {
  *reinterpret_cast<float4*>(ptr) = make_float4(vals[0], vals[1], vals[2], vals[3]);
}

template <>
__device__ __forceinline__ void store_vec<__nv_bfloat16, 4>(__nv_bfloat16* ptr,
                                                            const float (&vals)[4]) {
  uint2 raw;
  __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __float2bfloat16_rn(vals[i]);
  *reinterpret_cast<uint2*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_vec<__half, 4>(__half* ptr, const float (&vals)[4]) {
  uint2 raw;
  __half* p = reinterpret_cast<__half*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __float2half_rn(vals[i]);
  *reinterpret_cast<uint2*>(ptr) = raw;
}

template <int kLanes>
__device__ __forceinline__ uint32_t reduce_group_max(uint32_t m) {
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
  if constexpr (kLanes == 2) {
    const unsigned mask = 0x3u << (lane & 30u);
    m = max(m, __shfl_xor_sync(mask, m, 1));
  } else {
    const unsigned mask = 0xfu << (lane & 28u);
    m = max(m, __shfl_xor_sync(mask, m, 2));
    m = max(m, __shfl_xor_sync(mask, m, 1));
  }
  return m;
}

template <typename InT>
__global__ void __launch_bounds__(kBlockThreads)
    nvfp4_kv_quantize_kernel(const InT* __restrict__ x, uint8_t* __restrict__ packed,
                             uint8_t* __restrict__ scales, int64_t num_groups) {
  constexpr int kLanes = LaneTraits<InT>::kLanes;
  constexpr int kElems = LaneTraits<InT>::kElems;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t start_group = tid / kLanes;
  const int sub = static_cast<int>(tid % kLanes);
  const int64_t grid_groups = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kLanes;

  for (int64_t g = start_group; g < num_groups; g += grid_groups) {
    float vals[kElems];
    load_vec<InT>(x + g * kGroupSize + sub * kElems, vals);

    uint32_t amax_bits = 0u;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      amax_bits = max(amax_bits, abs_bits_nan_to_inf(vals[i]));
    }
    amax_bits = reduce_group_max<kLanes>(amax_bits);

    uint8_t scale_byte = 0u;
    float s_code = 0.0f;
    float s_dequant = 0.0f;
    compute_group_scale(amax_bits, scale_byte, s_code, s_dequant);
    if (sub == 0) {
      scales[g] = scale_byte;
    }

    if constexpr (kElems == 8) {
      uint32_t word = 0u;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t lo = quantize_e2m1_nibble(vals[2 * p], s_code);
        const uint32_t hi = quantize_e2m1_nibble(vals[2 * p + 1], s_code);
        word |= ((lo | (hi << 4)) << (8 * p));
      }
      *reinterpret_cast<uint32_t*>(packed + g * 8 + sub * 4) = word;
    } else {
      uint16_t half_word = 0u;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t lo = quantize_e2m1_nibble(vals[2 * p], s_code);
        const uint32_t hi = quantize_e2m1_nibble(vals[2 * p + 1], s_code);
        half_word |= static_cast<uint16_t>((lo | (hi << 4)) << (8 * p));
      }
      *reinterpret_cast<uint16_t*>(packed + g * 8 + sub * 2) = half_word;
    }
  }
}

template <typename OutT>
__global__ void __launch_bounds__(kBlockThreads)
    nvfp4_kv_dequantize_kernel(const uint8_t* __restrict__ packed,
                               const uint8_t* __restrict__ scales, OutT* __restrict__ out,
                               int64_t num_groups) {
  constexpr int kLanes = LaneTraits<OutT>::kLanes;
  constexpr int kElems = LaneTraits<OutT>::kElems;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t start_group = tid / kLanes;
  const int sub = static_cast<int>(tid % kLanes);
  const int64_t grid_groups = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kLanes;

  for (int64_t g = start_group; g < num_groups; g += grid_groups) {
    const float s = e4m3fn_to_fp32(scales[g]);
    float vals[kElems];
    if constexpr (kElems == 8) {
      const uint32_t word = *reinterpret_cast<const uint32_t*>(packed + g * 8 + sub * 4);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t byte = (word >> (8 * p)) & 0xffu;
        vals[2 * p] = dequantize_e2m1_nibble(byte & 0xfu, s);
        vals[2 * p + 1] = dequantize_e2m1_nibble(byte >> 4, s);
      }
    } else {
      const uint16_t half_word = *reinterpret_cast<const uint16_t*>(packed + g * 8 + sub * 2);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t byte = (half_word >> (8 * p)) & 0xffu;
        vals[2 * p] = dequantize_e2m1_nibble(byte & 0xfu, s);
        vals[2 * p + 1] = dequantize_e2m1_nibble(byte >> 4, s);
      }
    }
    store_vec<OutT, kElems>(out + g * kGroupSize + sub * kElems, vals);
  }
}

template <typename InT, typename OutT, bool kSaveScales>
__global__ void __launch_bounds__(kBlockThreads)
    nvfp4_kv_roundtrip_kernel(const InT* __restrict__ x, OutT* __restrict__ out,
                              uint8_t* __restrict__ scales, int64_t num_groups) {
  constexpr int kLanes = LaneTraits<InT>::kLanes;
  constexpr int kElems = LaneTraits<InT>::kElems;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t start_group = tid / kLanes;
  const int sub = static_cast<int>(tid % kLanes);
  const int64_t grid_groups = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kLanes;

  for (int64_t g = start_group; g < num_groups; g += grid_groups) {
    float vals[kElems];
    load_vec<InT>(x + g * kGroupSize + sub * kElems, vals);

    uint32_t amax_bits = 0u;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      amax_bits = max(amax_bits, abs_bits_nan_to_inf(vals[i]));
    }
    amax_bits = reduce_group_max<kLanes>(amax_bits);

    uint8_t scale_byte = 0u;
    float s_code = 0.0f;
    float s_dequant = 0.0f;
    compute_group_scale(amax_bits, scale_byte, s_code, s_dequant);
    if constexpr (kSaveScales) {
      if (sub == 0) {
        scales[g] = scale_byte;
      }
    }

    float out_vals[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const uint32_t nibble = quantize_e2m1_nibble(vals[i], s_code);
      out_vals[i] = dequantize_e2m1_nibble(nibble, s_dequant);
    }
    store_vec<OutT, kElems>(out + g * kGroupSize + sub * kElems, out_vals);
  }
}

template <typename InT, typename GradT>
__global__ void __launch_bounds__(kBlockThreads)
    nvfp4_kv_ste_clamped_backward_kernel(const GradT* __restrict__ grad_out,
                                         const InT* __restrict__ x,
                                         const uint8_t* __restrict__ scales,
                                         InT* __restrict__ grad_x, int64_t num_groups) {
  constexpr int kLanes = LaneTraits<InT>::kLanes;
  constexpr int kElems = LaneTraits<InT>::kElems;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t start_group = tid / kLanes;
  const int sub = static_cast<int>(tid % kLanes);
  const int64_t grid_groups = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kLanes;

  for (int64_t g = start_group; g < num_groups; g += grid_groups) {
    const float s = e4m3fn_to_fp32(scales[g]);
    const float bound = __fmul_rn(6.0f, s);

    float x_vals[kElems];
    load_vec<InT>(x + g * kGroupSize + sub * kElems, x_vals);

    const int64_t base = g * kGroupSize + sub * kElems;
    if constexpr (std::is_same_v<InT, GradT>) {
      if constexpr (kElems == 8) {
        const uint4 raw_g = *reinterpret_cast<const uint4*>(grad_out + base);
        uint4 raw_o;
        const InT* gp = reinterpret_cast<const InT*>(&raw_g);
        InT* op = reinterpret_cast<InT*>(&raw_o);
        const InT zero = from_float<InT>(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          op[i] = (fabsf(x_vals[i]) <= bound) ? gp[i] : zero;
        }
        *reinterpret_cast<uint4*>(grad_x + base) = raw_o;
      } else {
        const float4 raw_g = *reinterpret_cast<const float4*>(grad_out + base);
        float out_vals[4];
        const float gp[4] = {raw_g.x, raw_g.y, raw_g.z, raw_g.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          out_vals[i] = (fabsf(x_vals[i]) <= bound) ? gp[i] : 0.0f;
        }
        store_vec<float, 4>(grad_x + base, out_vals);
      }
    } else {
      float out_vals[kElems];
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float go = to_float(grad_out[base + i]);
        out_vals[i] = (fabsf(x_vals[i]) <= bound) ? go : 0.0f;
      }
      store_vec<InT, kElems>(grad_x + base, out_vals);
    }
  }
}

c10::ScalarType decode_dtype_code(int64_t code) {
  switch (code) {
    case 0:
      return torch::kBFloat16;
    case 1:
      return torch::kFloat16;
    case 2:
      return torch::kFloat32;
    default:
      TORCH_CHECK(false, "nvfp4_kv_quant: invalid out_dtype_code ", code,
                  " (expected 0=bf16, 1=fp16, 2=fp32)");
  }
  return torch::kFloat32;  // Unreachable; satisfies -Wreturn-type.
}

int compute_grid(int64_t num_groups, int lanes_per_group) {
  const int64_t total_threads = num_groups * lanes_per_group;
  const int64_t blocks = (total_threads + kBlockThreads - 1) / kBlockThreads;
  return static_cast<int>(std::min(blocks, kMaxGridBlocks));
}

template <typename InT>
void launch_roundtrip_for_in(const torch::Tensor& x, torch::Tensor& out, torch::Tensor& scales,
                             bool return_scales, int64_t num_groups, cudaStream_t stream) {
  const int grid = compute_grid(num_groups, LaneTraits<InT>::kLanes);
  const auto* x_ptr = reinterpret_cast<const InT*>(x.data_ptr());
  auto* s_ptr = return_scales ? reinterpret_cast<uint8_t*>(scales.data_ptr()) : nullptr;

  auto dispatch_out = [&](auto dummy_out) {
    using OutT = decltype(dummy_out);
    auto* out_ptr = reinterpret_cast<OutT*>(out.data_ptr());
    if (return_scales) {
      nvfp4_kv_roundtrip_kernel<InT, OutT, true>
          <<<grid, kBlockThreads, 0, stream>>>(x_ptr, out_ptr, s_ptr, num_groups);
    } else {
      nvfp4_kv_roundtrip_kernel<InT, OutT, false>
          <<<grid, kBlockThreads, 0, stream>>>(x_ptr, out_ptr, nullptr, num_groups);
    }
  };

  if (out.scalar_type() == torch::kBFloat16) {
    dispatch_out(__nv_bfloat16{});
  } else if (out.scalar_type() == torch::kFloat16) {
    dispatch_out(__half{});
  } else {
    dispatch_out(float{});
  }
}

template <typename InT>
void launch_ste_backward_for_in(const torch::Tensor& grad_out, const torch::Tensor& x,
                                const torch::Tensor& scales, torch::Tensor& grad_x,
                                int64_t num_groups, cudaStream_t stream) {
  const int grid = compute_grid(num_groups, LaneTraits<InT>::kLanes);
  const auto* x_ptr = reinterpret_cast<const InT*>(x.data_ptr());
  const auto* s_ptr = reinterpret_cast<const uint8_t*>(scales.data_ptr());
  auto* gx_ptr = reinterpret_cast<InT*>(grad_x.data_ptr());

  if (grad_out.scalar_type() == torch::kBFloat16) {
    nvfp4_kv_ste_clamped_backward_kernel<InT, __nv_bfloat16><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()), x_ptr, s_ptr, gx_ptr,
        num_groups);
  } else if (grad_out.scalar_type() == torch::kFloat16) {
    nvfp4_kv_ste_clamped_backward_kernel<InT, __half><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(grad_out.data_ptr()), x_ptr, s_ptr, gx_ptr, num_groups);
  } else {
    nvfp4_kv_ste_clamped_backward_kernel<InT, float><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const float*>(grad_out.data_ptr()), x_ptr, s_ptr, gx_ptr, num_groups);
  }
}

void check_input_tensor(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(x.dim() >= 1, name, " must have at least 1 dimension");
  TORCH_CHECK(x.size(-1) > 0 && (x.size(-1) % kGroupSize == 0), name,
              " last dimension must be a positive multiple of ", kGroupSize, ", got ", x.size(-1));
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat16 ||
                  x.scalar_type() == torch::kFloat32,
              name, " must be BF16, FP16, or FP32");
  TORCH_CHECK(x.numel() == 0 || (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0), name,
              " data_ptr must be 16-byte aligned");
}

}  // namespace
}  // namespace rlk_nvfp4_kv

std::vector<torch::Tensor> nvfp4_kv_quantize_forward(torch::Tensor x) {
  using namespace rlk_nvfp4_kv;
  check_input_tensor(x, "x");
  c10::cuda::CUDAGuard device_guard(x.device());

  auto packed_sizes = x.sizes().vec();
  packed_sizes.back() = x.size(-1) / 2;
  auto scale_sizes = x.sizes().vec();
  scale_sizes.back() = x.size(-1) / kGroupSize;

  auto packed = torch::empty(packed_sizes, x.options().dtype(torch::kUInt8));
  auto scales = torch::empty(scale_sizes, x.options().dtype(torch::kFloat8_e4m3fn));

  const int64_t num_groups = x.numel() / kGroupSize;
  if (num_groups == 0) {
    return {packed, scales};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto* p_ptr = packed.data_ptr<uint8_t>();
  auto* s_ptr = reinterpret_cast<uint8_t*>(scales.data_ptr());

  if (x.scalar_type() == torch::kBFloat16) {
    const int grid = compute_grid(num_groups, LaneTraits<__nv_bfloat16>::kLanes);
    nvfp4_kv_quantize_kernel<__nv_bfloat16><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), p_ptr, s_ptr, num_groups);
  } else if (x.scalar_type() == torch::kFloat16) {
    const int grid = compute_grid(num_groups, LaneTraits<__half>::kLanes);
    nvfp4_kv_quantize_kernel<__half><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr()), p_ptr, s_ptr, num_groups);
  } else {
    const int grid = compute_grid(num_groups, LaneTraits<float>::kLanes);
    nvfp4_kv_quantize_kernel<float><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const float*>(x.data_ptr()), p_ptr, s_ptr, num_groups);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, scales};
}

torch::Tensor nvfp4_kv_dequantize_forward(torch::Tensor packed, torch::Tensor scales,
                                          int64_t out_dtype_code) {
  using namespace rlk_nvfp4_kv;
  TORCH_CHECK(packed.is_cuda() && scales.is_cuda(), "packed and scales must be CUDA tensors");
  TORCH_CHECK(packed.device() == scales.device(), "packed and scales must be on the same device");
  TORCH_CHECK(packed.is_contiguous() && scales.is_contiguous(),
              "packed and scales must be contiguous");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat8_e4m3fn ||
                  scales.scalar_type() == torch::kUInt8,
              "scales must be float8_e4m3fn or uint8");
  TORCH_CHECK(packed.dim() >= 1 && scales.dim() == packed.dim(),
              "packed and scales must have matching rank >= 1");
  TORCH_CHECK(packed.size(-1) > 0 && (packed.size(-1) % 8 == 0),
              "packed last dimension must be a positive multiple of 8");
  for (int64_t d = 0; d + 1 < packed.dim(); ++d) {
    TORCH_CHECK(packed.size(d) == scales.size(d), "packed and scales leading dims must match");
  }
  TORCH_CHECK(scales.size(-1) * 8 == packed.size(-1),
              "scales last dimension must equal packed.size(-1) // 8");
  TORCH_CHECK(packed.numel() == 0 || (reinterpret_cast<uintptr_t>(packed.data_ptr()) % 4 == 0),
              "packed data_ptr must be 4-byte aligned");

  const c10::ScalarType out_dtype = decode_dtype_code(out_dtype_code);
  c10::cuda::CUDAGuard device_guard(packed.device());

  auto out_sizes = packed.sizes().vec();
  out_sizes.back() = packed.size(-1) * 2;
  auto out = torch::empty(out_sizes, packed.options().dtype(out_dtype));

  const int64_t num_groups = scales.numel();
  if (num_groups == 0) {
    return out;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* p_ptr = packed.data_ptr<uint8_t>();
  const auto* s_ptr = reinterpret_cast<const uint8_t*>(scales.data_ptr());

  if (out_dtype == torch::kBFloat16) {
    const int grid = compute_grid(num_groups, LaneTraits<__nv_bfloat16>::kLanes);
    nvfp4_kv_dequantize_kernel<__nv_bfloat16><<<grid, kBlockThreads, 0, stream>>>(
        p_ptr, s_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), num_groups);
  } else if (out_dtype == torch::kFloat16) {
    const int grid = compute_grid(num_groups, LaneTraits<__half>::kLanes);
    nvfp4_kv_dequantize_kernel<__half><<<grid, kBlockThreads, 0, stream>>>(
        p_ptr, s_ptr, reinterpret_cast<__half*>(out.data_ptr()), num_groups);
  } else {
    const int grid = compute_grid(num_groups, LaneTraits<float>::kLanes);
    nvfp4_kv_dequantize_kernel<float><<<grid, kBlockThreads, 0, stream>>>(
        p_ptr, s_ptr, reinterpret_cast<float*>(out.data_ptr()), num_groups);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> nvfp4_kv_roundtrip_forward(torch::Tensor x, int64_t out_dtype_code,
                                                      bool return_scales) {
  using namespace rlk_nvfp4_kv;
  check_input_tensor(x, "x");
  const c10::ScalarType out_dtype = decode_dtype_code(out_dtype_code);
  c10::cuda::CUDAGuard device_guard(x.device());

  auto out = torch::empty_like(x, x.options().dtype(out_dtype));
  auto scale_sizes = x.sizes().vec();
  scale_sizes.back() = x.size(-1) / kGroupSize;
  auto scales = return_scales
                    ? torch::empty(scale_sizes, x.options().dtype(torch::kFloat8_e4m3fn))
                    : torch::empty({0}, x.options().dtype(torch::kFloat8_e4m3fn));

  const int64_t num_groups = x.numel() / kGroupSize;
  if (num_groups == 0) {
    return {out, scales};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == torch::kBFloat16) {
    launch_roundtrip_for_in<__nv_bfloat16>(x, out, scales, return_scales, num_groups, stream);
  } else if (x.scalar_type() == torch::kFloat16) {
    launch_roundtrip_for_in<__half>(x, out, scales, return_scales, num_groups, stream);
  } else {
    launch_roundtrip_for_in<float>(x, out, scales, return_scales, num_groups, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, scales};
}

torch::Tensor nvfp4_kv_ste_clamped_backward(torch::Tensor grad_out, torch::Tensor x,
                                            torch::Tensor scales) {
  using namespace rlk_nvfp4_kv;
  check_input_tensor(x, "x");
  check_input_tensor(grad_out, "grad_out");
  TORCH_CHECK(grad_out.device() == x.device() && scales.device() == x.device(),
              "grad_out, x, and scales must be on the same CUDA device");
  TORCH_CHECK(grad_out.sizes() == x.sizes(), "grad_out and x must have identical shapes");
  TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat8_e4m3fn ||
                  scales.scalar_type() == torch::kUInt8,
              "scales must be float8_e4m3fn or uint8");
  TORCH_CHECK(scales.dim() == x.dim(), "scales and x must have matching rank");
  for (int64_t d = 0; d + 1 < x.dim(); ++d) {
    TORCH_CHECK(scales.size(d) == x.size(d), "scales and x leading dims must match");
  }
  TORCH_CHECK(scales.size(-1) * kGroupSize == x.size(-1),
              "scales last dimension must equal x.size(-1) // 16");

  c10::cuda::CUDAGuard device_guard(x.device());
  auto grad_x = torch::empty_like(x);

  const int64_t num_groups = x.numel() / kGroupSize;
  if (num_groups == 0) {
    return grad_x;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == torch::kBFloat16) {
    launch_ste_backward_for_in<__nv_bfloat16>(grad_out, x, scales, grad_x, num_groups, stream);
  } else if (x.scalar_type() == torch::kFloat16) {
    launch_ste_backward_for_in<__half>(grad_out, x, scales, grad_x, num_groups, stream);
  } else {
    launch_ste_backward_for_in<float>(grad_out, x, scales, grad_x, num_groups, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_x;
}
