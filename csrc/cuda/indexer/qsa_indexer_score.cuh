// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#endif
#include <cstdint>

#if defined(__USE_FAST_MATH__) || defined(__FAST_MATH__)
#error "QSA requires gradual underflow and strict FP32 arithmetic"
#endif

namespace qsa {

__device__ __forceinline__ float decode(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

__device__ __forceinline__ float decode(uint8_t bits) {
#if __has_include(<cuda_fp8.h>)
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
#else
  // Exact binary scaling also covers the E4M3FN subnormal lattice.
  const unsigned mag = bits & 127, exp = mag >> 3;
  const float value = exp ? __uint_as_float(((exp + 120) << 23) | ((mag & 7) << 20))
                          : (mag & 7) * 0x1p-9f;
  return __uint_as_float((mag == 127 ? 0x7fc00000u : __float_as_uint(value)) |
                         ((bits & 128u) << 24));
#endif
}

template <typename T>
__device__ __forceinline__ float4 load_four(const T* ptr) {
  struct alignas(4 * sizeof(T)) Four { T x, y, z, w; };
  const Four v = *reinterpret_cast<const Four*>(ptr);
  return make_float4(decode(v.x), decode(v.y), decode(v.z), decode(v.w));
}

__device__ __forceinline__ float dot128(float4 q, float4 k) {
  float left = __fadd_rn(__fmul_rn(q.x, k.x), __fmul_rn(q.y, k.y));
  float right = __fadd_rn(__fmul_rn(q.z, k.z), __fmul_rn(q.w, k.w));
  float v = __fadd_rn(left, right);
#pragma unroll
  for (int offset = 1; offset <= 16; offset *= 2)
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, offset));
  return v;
}

__device__ __forceinline__ float score(const float4 (&q)[4], float4 k) {
  float r[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float v = dot128(q[h], k);
    r[h] = v <= 0.f ? 0.f : v;  // includes -0; NaN propagates to final write
  }
  float s = __fadd_rn(__fadd_rn(__fadd_rn(r[0], r[1]), r[2]), r[3]);
  return isnan(s) ? __uint_as_float(0x7fc00000u) : s;
}

}  // namespace qsa
