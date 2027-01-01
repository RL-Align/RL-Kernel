// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// HIP has no cuda_fp8.h, so the ROCm build finds this file. It gives the csrc/cuda kernels every
// CUDA intrinsic that HIP lacks or computes differently, not only the FP8 ones. Include it after
// ATen: it redefines __global__ and some of HIP's intrinsics.

#pragma once

#include <hip/hip_runtime.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include <cstdint>

// No packed FP32: on gfx950 it can return wrong results (ROCm/TheRock#10109). flatten keeps HIP's
// own functions inlined, which the differing target features would otherwise prevent.
#if defined(__HIP_DEVICE_COMPILE__)
#undef __global__
#define __global__ __attribute__((global, flatten, target("no-packed-fp32-ops")))
#endif

namespace rlk_rocm {

// hipcc contracts across calls: HIP's own __fadd_rn(__fmul_rn(a, b), c) is one FMA.
__device__ __forceinline__ float fadd_rn(float a, float b) {
#pragma clang fp contract(off)
  return a + b;
}
__device__ __forceinline__ float fsub_rn(float a, float b) {
#pragma clang fp contract(off)
  return a - b;
}
__device__ __forceinline__ float fmul_rn(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}

// E4M3 satfinite: HIP turns infinities into NaN, and its fp8x2 conversion does not saturate.
__device__ __forceinline__ float clamp_e4m3(float v) {  // NaN stays NaN
  return v > 448.0f ? 448.0f : v < -448.0f ? -448.0f : v;
}
__device__ __forceinline__ float2 clamp_e4m3(float2 v) {
  return make_float2(clamp_e4m3(v.x), clamp_e4m3(v.y));
}

}  // namespace rlk_rocm

#define __fadd_rn rlk_rocm::fadd_rn
#define __fsub_rn rlk_rocm::fsub_rn
#define __fmul_rn rlk_rocm::fmul_rn
#define __fsqrt_rn sqrtf  // HIP's is not correctly rounded

// With HIP's own, the compiler takes a signalling NaN for a quiet one: fminf / fmaxf then return
// that NaN instead of the number.
#define __bfloat162float(v) __uint_as_float(static_cast<uint32_t>(__bfloat16_as_ushort(v)) << 16)
#define __float2bfloat16_rn __float2bfloat16
#define __floats2bfloat162_rn(lo, hi) __float22bfloat162_rn(make_float2(lo, hi))

#define __nv_fp8x2_storage_t __hip_fp8x2_storage_t
#define __nv_cvt_float_to_fp8(v, sat, type) \
  __hip_cvt_float_to_fp8(rlk_rocm::clamp_e4m3(v), __HIP_NOSAT, __HIP_E4M3)
#define __nv_cvt_float2_to_fp8x2(v, sat, type) \
  __hip_cvt_float2_to_fp8x2(rlk_rocm::clamp_e4m3(v), __HIP_NOSAT, __HIP_E4M3)
#define __nv_cvt_fp8x2_to_halfraw2(v, type) __hip_cvt_fp8x2_to_halfraw2(v, __HIP_E4M3)

// A 32-bit mask means CUDA's 32-lane warp, one half of a 64-lane wave here: lanes and masks count
// within the caller's half.
#define __shfl_sync(mask, v, lane) __shfl(v, lane, 32)
#define __shfl_up_sync(mask, v, delta) __shfl_up(v, delta, 32)
#define __shfl_down_sync(mask, v, delta) __shfl_down(v, delta, 32)
#define __shfl_xor_sync(mask, v, lanes, ...) __shfl_xor(v, lanes, 32)
#define __match_any_sync(mask, v) static_cast<uint32_t>(__match_any(v) >> (__lane_id() & 32))

// Unsigned halfword pairs.
__device__ __forceinline__ uint32_t __vmaxu2(uint32_t a, uint32_t b) {
  return max(a & 0xFFFF0000U, b & 0xFFFF0000U) | max(a & 0xFFFFU, b & 0xFFFFU);
}
__device__ __forceinline__ uint32_t __vcmpgtu2(uint32_t a, uint32_t b) {
  return ((a & 0xFFFF0000U) > (b & 0xFFFF0000U) ? 0xFFFF0000U : 0U) |
         ((a & 0xFFFFU) > (b & 0xFFFFU) ? 0xFFFFU : 0U);
}

__device__ __forceinline__ __hip_bfloat16 __ldg(const __hip_bfloat16* p) { return *p; }

// CUDA's overload for a typed kernel pointer.
template <typename... Args>
hipError_t hipFuncSetAttribute(void (*kernel)(Args...), hipFuncAttribute attr, int value) {
  return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attr, value);
}
