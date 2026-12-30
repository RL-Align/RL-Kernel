// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Element types of the H3 kernels: load as FP32, store with one rounding to nearest even (as
// at::BFloat16 and at::Half do), and the mapping from ATen to device types.
#pragma once

#include <c10/core/ScalarType.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(double v) { return static_cast<float>(v); }

template <typename T>
__device__ __forceinline__ T from_f(float v) { return v; }  // float and double
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ __half from_f<__half>(float v) { return __float2half(v); }

// v after one store and load as T.
template <typename T>
__device__ __forceinline__ float round_t(float v) { return to_f(from_f<T>(v)); }

template <typename T>
struct CudaType { using type = T; };
template <>
struct CudaType<at::BFloat16> { using type = __nv_bfloat16; };
template <>
struct CudaType<at::Half> { using type = __half; };

}  // namespace

// Run the given lambda with T = the device type of TYPE.
#define H3_DISPATCH(TYPE, NAME, ...)                                                       \
  [&] {                                                                                    \
    switch (TYPE) {                                                                        \
      case at::kFloat: { using T = float; __VA_ARGS__(); break; }                          \
      case at::kHalf: { using T = __half; __VA_ARGS__(); break; }                          \
      case at::kBFloat16: { using T = __nv_bfloat16; __VA_ARGS__(); break; }               \
      default: TORCH_CHECK(false, NAME, ": unsupported dtype ", TYPE);                     \
    }                                                                                      \
  }()
