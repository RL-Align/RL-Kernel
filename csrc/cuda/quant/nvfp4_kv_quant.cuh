// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Device helpers for Qwen4-35B-A3B QSA NVFP4 (E2M1 + per-16 E4M3FN scale)
// KV cache quantization, dequantization, and fused round-trip.
//
// Reference rollout writer: vLLM PR #71659 Triton qsa_nvfp4.py::_store_qat_row
// (SM89/SM90 path, commit 90d317c06a31765c1ab8326ac1afe60533be01a4). Numerics
// match bit for bit across SM80+ NVIDIA GPUs using explicit IEEE-754
// FP32 <-> E4M3FN bit math (no hardware FP8 instruction dependency, no
// --use_fast_math). SM100/SM103 FlashInfer NVFP4 quantisers (x * rcp(s) /
// swizzled scales) have not yet been compared against this contract.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "nvfp4_kv_quant requires precise FP32 math; disable --use_fast_math"
#endif

namespace rlk_nvfp4_kv {

constexpr int kGroupSize = 16;
constexpr uint32_t kAbsMask = 0x7fffffffu;
constexpr uint32_t kInfBits = 0x7f800000u;
constexpr uint32_t kCanonicalQNaNBits = 0x7fc00000u;
constexpr uint8_t kE4M3NaNByte = 0x7fu;
constexpr float kInvSix = 1.0f / 6.0f;      // 0x3e2aaaab in IEEE FP32
constexpr float kScaleMin = 1.0f / 512.0f;  // 2^-9, E4M3FN min subnormal (0x01)
constexpr float kScaleMax = 448.0f;         // E4M3FN max finite (0x7E)

__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
  return v;
}

// |x| as uint32 bits; NaN maps to +inf (0x7f800000) matching vLLM's
// `amax = max(where(abs_x == abs_x, abs_x, +inf))`.
__device__ __forceinline__ uint32_t abs_bits_nan_to_inf(float v) {
  const uint32_t a = __float_as_uint(v) & kAbsMask;
  return a > kInfBits ? kInfBits : a;
}

// Exact IEEE-754 RNE conversion from positive FP32 clamped to [2^-9, 448.0]
// into FP8 E4M3FN byte in [0x01, 0x7E]. Works identically on SM80+.
__device__ __forceinline__ uint8_t fp32_to_e4m3fn_positive_clamped(float val) {
  const uint32_t bits = __float_as_uint(val);
  const int fp32_exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
  const uint32_t fp32_mant = bits & 0x7fffffu;

  if (fp32_exp >= -6) {
    const uint32_t e4m3_exp = static_cast<uint32_t>(fp32_exp + 7);
    const uint32_t m = fp32_mant >> 20;
    const uint32_t rem = fp32_mant & 0xfffffu;
    const uint32_t round_up = (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) ? 1u : 0u;
    return static_cast<uint8_t>(((e4m3_exp << 3) | m) + round_up);
  }

  // Subnormal E4M3FN: val in [2^-9, 2^-6), fp32_exp in {-9, -8, -7}.
  const uint32_t sig = 0x800000u | fp32_mant;
  const uint32_t shift = static_cast<uint32_t>(14 - fp32_exp);  // 21, 22, or 23
  const uint32_t q = sig >> shift;
  const uint32_t half = 1u << (shift - 1u);
  const uint32_t rem = sig & ((1u << shift) - 1u);
  const uint32_t round_up = (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
  return static_cast<uint8_t>(q + round_up);
}

// Exact bit-level decode of all 256 FP8 E4M3FN bytes to FP32.
__device__ __forceinline__ float e4m3fn_to_fp32(uint8_t byte) {
  const uint32_t sign = static_cast<uint32_t>(byte >> 7) << 31;
  const uint32_t exp = static_cast<uint32_t>((byte >> 3) & 0xfu);
  const uint32_t mant = static_cast<uint32_t>(byte & 0x7u);

  if (exp == 0xfu && mant == 0x7u) {
    return __uint_as_float(sign | kCanonicalQNaNBits);
  }
  if (exp == 0u) {
    if (mant == 0u) {
      return __uint_as_float(sign);
    }
    const float mag = static_cast<float>(mant) * kScaleMin;
    return __uint_as_float(sign | __float_as_uint(mag));
  }
  const uint32_t fp32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(fp32_bits);
}

// Compute the per-16-element E4M3FN scale byte and the FP32 scale `s_code`
// used for E2M1 midpoint comparisons (448.0 on non-finite groups, matching
// vLLM's `_store_qat_row`).
__device__ __forceinline__ void compute_group_scale(uint32_t amax_bits, uint8_t& scale_byte,
                                                    float& s_code, float& s_dequant) {
  if (amax_bits >= kInfBits) {
    scale_byte = kE4M3NaNByte;
    s_code = kScaleMax;
    s_dequant = __uint_as_float(kCanonicalQNaNBits);
    return;
  }
  const float amax = __uint_as_float(amax_bits);
  float raw = __fmul_rn(amax, kInvSix);
  raw = raw < kScaleMin ? kScaleMin : (raw > kScaleMax ? kScaleMax : raw);
  scale_byte = fp32_to_e4m3fn_positive_clamped(raw);
  const float s = e4m3fn_to_fp32(scale_byte);
  s_code = s;
  s_dequant = s;
}

// Exact RNE E2M1 quantization using scaled midpoints (zero division rounding
// error because E4M3FN s * 3-bit midpoint is mathematically exact in FP32).
__device__ __forceinline__ uint32_t quantize_e2m1_nibble(float x_f32, float s) {
  const uint32_t x_bits = __float_as_uint(x_f32);
  const float abs_x = __uint_as_float(x_bits & kAbsMask);
  const uint32_t sign = (x_bits >> 31) & 1u;

  uint32_t code = 0u;
  code += (abs_x > __fmul_rn(0.25f, s)) ? 1u : 0u;
  code += (abs_x >= __fmul_rn(0.75f, s)) ? 1u : 0u;
  code += (abs_x > __fmul_rn(1.25f, s)) ? 1u : 0u;
  code += (abs_x >= __fmul_rn(1.75f, s)) ? 1u : 0u;
  code += (abs_x > __fmul_rn(2.50f, s)) ? 1u : 0u;
  code += (abs_x >= __fmul_rn(3.50f, s)) ? 1u : 0u;
  code += (abs_x > __fmul_rn(5.00f, s)) ? 1u : 0u;
  return (sign << 3) | code;
}

__device__ __forceinline__ float e2m1_grid_mag(uint32_t code) {
  constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return kGrid[code & 7u];
}

__device__ __forceinline__ float dequantize_e2m1_nibble(uint32_t nibble, float scale) {
  const float mag = e2m1_grid_mag(nibble);
  const uint32_t sign = (nibble & 8u) << 28;
  const float signed_val = __uint_as_float(sign | __float_as_uint(mag));
  return __fmul_rn(signed_val, scale);
}

}  // namespace rlk_nvfp4_kv
