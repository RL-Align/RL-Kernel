// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 deterministic fused FP32 epilogue for the MX path (RFC #924 item 49).
//
// One pass over the FP32 (or BF16) GEMM result of an MXFP4-weight x MXFP8-activation
// linear:
//
//   y   = acc                                   (FP32; BF16 acc is widened exactly)
//   y  *= 2^(row_scale[m] - 127)                (optional E8M0 pre-scale per row)
//   y  *= 2^(col_scale[n] - 127)                (optional E8M0 pre-scale per column)
//   y   = y + lora_scale * delta[m, n]          (optional FP32 LoRA delta, IEEE mul then add)
//   y  *= out_scale                             (FP32 output scale)
//   out = BF16_rne(y)                           (the one and only rounding of the value)
//   [requant]  codes, scales = MXFP8(out)       (block 32 along n, E8M0 shared exponent)
//
// The requant is byte-identical to csrc/cuda/moe/mxfp8_act_quant.cu (and therefore to
// rl_engine.moe.mx_format.mx_quantize(out, "e4m3")); the helpers below are copied from it on
// purpose: it quantizes the BF16-rounded value, exactly what the next layer's activation quant
// sees, so the fused bytes equal quantizing `out` in a separate launch.
//
// Every FP32 operation is an explicit IEEE round-to-nearest intrinsic (__fmul_rn / __fadd_rn),
// so nvcc cannot contract mul+add into an FMA, and the build rejects --use_fast_math (the
// kernel relies on non-flush-to-zero arithmetic for subnormals). BF16 rounding is done on the
// bit pattern like torch's CUDA cast (NaN -> 0x7FFF), so even NaN payloads match. The result
// of a row depends only on that row's inputs: batch size, row order and grid shape cannot change
// a byte.
//
// Layout: 8 lanes own one 32-element MX block (4 contiguous elements each, 16-byte FP32 or
// 8-byte BF16 loads, coalesced across the warp); the block amax is an integer max over the
// FP32 bit patterns reduced with xor shuffles inside the 8-lane group.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#ifdef __USE_FAST_MATH__
#error "k31_mx_epilogue requires precise IEEE FP32 math (no --use_fast_math)"
#endif

namespace {

constexpr int MX_BLOCK = 32;
constexpr int E8M0_BIAS = 127;
constexpr int EMAX_E4M3 = 8;
constexpr float E4M3_MAX = 448.0f;
constexpr int LANES = 8;  // lanes per MX block
constexpr int VEC = 4;    // elements per lane
constexpr int kThreads = 256;
constexpr unsigned int BITS_2POW_M127 = 0x00400000u;
constexpr unsigned int ABS_MASK = 0x7FFFFFFFu;
constexpr unsigned int EXP_MASK = 0x7F800000u;
constexpr unsigned int FLT_MIN_NORMAL_BITS = 0x00800000u;

__device__ __forceinline__ unsigned int abs_bits(float x) {
  return __float_as_uint(x) & ABS_MASK;
}

__device__ __forceinline__ float div_rn_no_ftz(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ unsigned char e8m0_code_from_amax_bits(unsigned int amax_bits) {
  if (amax_bits == 0u) {
    return static_cast<unsigned char>(E8M0_BIAS);
  }
  const unsigned int a = max(amax_bits, FLT_MIN_NORMAL_BITS);
  const int floor_log2 = static_cast<int>(a >> 23) - E8M0_BIAS;
  int shared_exp = floor_log2 - EMAX_E4M3;
  shared_exp = max(-E8M0_BIAS, min(E8M0_BIAS, shared_exp));
  return static_cast<unsigned char>(shared_exp + E8M0_BIAS);
}

__device__ __forceinline__ float e8m0_decode(unsigned char code) {
  const unsigned int bits = (code > 0) ? (static_cast<unsigned int>(code) << 23) : BITS_2POW_M127;
  return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned char quantize_e4m3(float x, float scale) {
  float scaled = div_rn_no_ftz(x, scale);
  scaled = fminf(fmaxf(scaled, -E4M3_MAX), E4M3_MAX);
  return static_cast<unsigned char>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
}

// BF16 round-to-nearest-even on the bit pattern; NaN -> 0x7FFF like __float2bfloat16_rn and
// torch's CUDA cast (the CPU cast would give 0x7FC0: only NaN payloads differ).
__device__ __forceinline__ unsigned short f32_to_bf16_bits_rne(float f) {
  const unsigned int u = __float_as_uint(f);
  if ((u & ABS_MASK) > EXP_MASK) {
    return 0x7FFF;
  }
  const unsigned int bias = ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<unsigned short>((u + bias) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(unsigned int bits) {
  return __uint_as_float(bits << 16);
}

template <typename T>
__device__ __forceinline__ void load4(const T* __restrict__ p, float* v);

template <>
__device__ __forceinline__ void load4<float>(const float* __restrict__ p, float* v) {
  const float4 t = *reinterpret_cast<const float4*>(p);
  v[0] = t.x;
  v[1] = t.y;
  v[2] = t.z;
  v[3] = t.w;
}

template <>
__device__ __forceinline__ void load4<__nv_bfloat16>(const __nv_bfloat16* __restrict__ p,
                                                     float* v) {
  const uint2 t = *reinterpret_cast<const uint2*>(p);
  v[0] = bf16_bits_to_f32(t.x & 0xFFFFu);
  v[1] = bf16_bits_to_f32(t.x >> 16);
  v[2] = bf16_bits_to_f32(t.y & 0xFFFFu);
  v[3] = bf16_bits_to_f32(t.y >> 16);
}

template <typename AccT, typename DeltaT, bool HAS_DELTA, bool HAS_ROW, bool HAS_COL,
          bool REQUANT>
__global__ void __launch_bounds__(kThreads) k31_mx_epilogue_kernel(
    const AccT* __restrict__ acc,
    const DeltaT* __restrict__ delta,
    const unsigned char* __restrict__ row_scale,
    const unsigned char* __restrict__ col_scale,
    const float lora_scale,
    const float out_scale,
    __nv_bfloat16* __restrict__ out,
    unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales,
    int* __restrict__ nonfinite_flag,
    const int64_t n_threads_total,
    const int64_t n_cols) {
  const int64_t tid = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const bool active = tid < n_threads_total;
  const int64_t base = tid * VEC;

  float y[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    y[i] = 0.0f;
  }
  if (active) {
    load4<AccT>(acc + base, y);
    const int64_t row = base / n_cols;
    const int64_t col = base - row * n_cols;
    if constexpr (HAS_ROW) {
      const float rs = e8m0_decode(row_scale[row]);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        y[i] = __fmul_rn(y[i], rs);
      }
    }
    if constexpr (HAS_COL) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        y[i] = __fmul_rn(y[i], e8m0_decode(col_scale[col + i]));
      }
    }
    if constexpr (HAS_DELTA) {
      float d[VEC];
      load4<DeltaT>(delta + base, d);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        y[i] = __fadd_rn(y[i], __fmul_rn(lora_scale, d[i]));
      }
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      y[i] = __fmul_rn(y[i], out_scale);
    }
  }

  unsigned short ob[VEC];
  float v[VEC];  // the BF16-rounded value, as FP32
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    ob[i] = f32_to_bf16_bits_rne(y[i]);
    v[i] = bf16_bits_to_f32(ob[i]);
  }

  if constexpr (REQUANT) {
    unsigned int amax_bits = 0u;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      amax_bits = max(amax_bits, abs_bits(v[i]));
    }
#pragma unroll
    for (int offset = 1; offset < LANES; offset <<= 1) {
      amax_bits = max(amax_bits, __shfl_xor_sync(0xFFFFFFFFu, amax_bits, offset, LANES));
    }
    if (active) {
      if ((amax_bits & EXP_MASK) == EXP_MASK) {
        atomicOr(nonfinite_flag, 1);
      }
      const unsigned char code = e8m0_code_from_amax_bits(amax_bits);
      const float scale = e8m0_decode(code);
      unsigned int packed = 0u;
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        packed |= static_cast<unsigned int>(quantize_e4m3(v[i], scale)) << (8 * i);
      }
      *reinterpret_cast<unsigned int*>(codes + base) = packed;
      if ((tid % LANES) == 0) {
        scales[tid / LANES] = code;
      }
    }
  }

  if (active) {
    uint2 o;
    o.x = static_cast<unsigned int>(ob[0]) | (static_cast<unsigned int>(ob[1]) << 16);
    o.y = static_cast<unsigned int>(ob[2]) | (static_cast<unsigned int>(ob[3]) << 16);
    *reinterpret_cast<uint2*>(out + base) = o;
  }
}

bool is_aligned(const void* p, size_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) % bytes) == 0;
}

void check_cuda_contig(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Returns `t` itself when its data pointer is 16-byte aligned, else an aligned copy.
torch::Tensor aligned16(const torch::Tensor& t) {
  return is_aligned(t.data_ptr(), 16) ? t : t.clone();
}

template <typename AccT, typename DeltaT, bool HAS_DELTA, bool HAS_ROW, bool HAS_COL,
          bool REQUANT>
void launch(const torch::Tensor& acc, const torch::Tensor& delta, const torch::Tensor& row_scale,
            const torch::Tensor& col_scale, float lora_scale, float out_scale,
            torch::Tensor& out, torch::Tensor& codes, torch::Tensor& scales,
            torch::Tensor& nonfinite, cudaStream_t stream) {
  const int64_t n = acc.numel();
  const int64_t n_threads = n / VEC;
  const int64_t blocks = (n_threads + kThreads - 1) / kThreads;
  k31_mx_epilogue_kernel<AccT, DeltaT, HAS_DELTA, HAS_ROW, HAS_COL, REQUANT>
      <<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
          reinterpret_cast<const AccT*>(acc.data_ptr()),
          HAS_DELTA ? reinterpret_cast<const DeltaT*>(delta.data_ptr()) : nullptr,
          HAS_ROW ? reinterpret_cast<const unsigned char*>(row_scale.data_ptr()) : nullptr,
          HAS_COL ? reinterpret_cast<const unsigned char*>(col_scale.data_ptr()) : nullptr,
          lora_scale,
          out_scale,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          REQUANT ? reinterpret_cast<unsigned char*>(codes.data_ptr()) : nullptr,
          REQUANT ? reinterpret_cast<unsigned char*>(scales.data_ptr()) : nullptr,
          REQUANT ? nonfinite.data_ptr<int>() : nullptr,
          n_threads,
          acc.size(1));
}

template <typename AccT, typename DeltaT, bool HAS_DELTA>
void dispatch_flags(bool has_row, bool has_col, bool requant, const torch::Tensor& acc,
                    const torch::Tensor& delta, const torch::Tensor& row_scale,
                    const torch::Tensor& col_scale, float lora_scale, float out_scale,
                    torch::Tensor& out, torch::Tensor& codes, torch::Tensor& scales,
                    torch::Tensor& nonfinite, cudaStream_t stream) {
#define K31_MX_LAUNCH(R, C, Q)                                                               \
  launch<AccT, DeltaT, HAS_DELTA, R, C, Q>(acc, delta, row_scale, col_scale, lora_scale,    \
                                           out_scale, out, codes, scales, nonfinite, stream)
  if (requant) {
    if (has_row) {
      has_col ? K31_MX_LAUNCH(true, true, true) : K31_MX_LAUNCH(true, false, true);
    } else {
      has_col ? K31_MX_LAUNCH(false, true, true) : K31_MX_LAUNCH(false, false, true);
    }
  } else {
    if (has_row) {
      has_col ? K31_MX_LAUNCH(true, true, false) : K31_MX_LAUNCH(true, false, false);
    } else {
      has_col ? K31_MX_LAUNCH(false, true, false) : K31_MX_LAUNCH(false, false, false);
    }
  }
#undef K31_MX_LAUNCH
}

}  // namespace

// Returns {out bf16 [M, N], codes uint8 [M, N], scales uint8 [M, N/32], nonfinite int32 [1]}.
// codes / scales are empty tensors when requant is false. The non-finite flag (set when the
// BF16 output of any MX block has an inf/NaN) is reported, not raised, so the caller decides
// when to pay for the device sync.
std::vector<torch::Tensor> k31_mx_epilogue_cuda(
    torch::Tensor acc,
    std::optional<torch::Tensor> delta,
    double lora_scale,
    std::optional<torch::Tensor> row_scale,
    std::optional<torch::Tensor> col_scale,
    double out_scale,
    bool requant) {
  check_cuda_contig(acc, "acc");
  TORCH_CHECK(acc.dim() == 2, "acc must be 2-D [M, N], got ", acc.dim(), " dims");
  TORCH_CHECK(acc.scalar_type() == torch::kFloat32 || acc.scalar_type() == torch::kBFloat16,
              "acc must be float32 or bfloat16, got ", acc.scalar_type());
  const int64_t m = acc.size(0);
  const int64_t n = acc.size(1);
  TORCH_CHECK(n % MX_BLOCK == 0, "N=", n, " is not divisible by the MX block size ", MX_BLOCK);
  TORCH_CHECK(std::isfinite(lora_scale) && std::isfinite(out_scale),
              "lora_scale and out_scale must be finite");
  const bool has_delta = delta.has_value();
  if (has_delta) {
    check_cuda_contig(*delta, "delta");
    TORCH_CHECK(delta->sizes() == acc.sizes(), "delta must have the shape of acc");
    TORCH_CHECK(delta->scalar_type() == torch::kFloat32 ||
                    delta->scalar_type() == torch::kBFloat16,
                "delta must be float32 or bfloat16, got ", delta->scalar_type());
    TORCH_CHECK(delta->device() == acc.device(), "delta must be on the device of acc");
  }
  const bool has_row = row_scale.has_value();
  if (has_row) {
    check_cuda_contig(*row_scale, "row_scale");
    TORCH_CHECK(row_scale->scalar_type() == torch::kUInt8 && row_scale->dim() == 1 &&
                    row_scale->size(0) == m,
                "row_scale must be uint8 [M] E8M0 codes");
    TORCH_CHECK(row_scale->device() == acc.device(), "row_scale must be on the device of acc");
  }
  const bool has_col = col_scale.has_value();
  if (has_col) {
    check_cuda_contig(*col_scale, "col_scale");
    TORCH_CHECK(col_scale->scalar_type() == torch::kUInt8 && col_scale->dim() == 1 &&
                    col_scale->size(0) == n,
                "col_scale must be uint8 [N] E8M0 codes");
    TORCH_CHECK(col_scale->device() == acc.device(), "col_scale must be on the device of acc");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(acc));
  auto out = torch::empty({m, n}, acc.options().dtype(torch::kBFloat16));
  auto codes = requant ? torch::empty({m, n}, acc.options().dtype(torch::kUInt8))
                       : torch::empty({0}, acc.options().dtype(torch::kUInt8));
  auto scales = requant ? torch::empty({m, n / MX_BLOCK}, acc.options().dtype(torch::kUInt8))
                        : torch::empty({0}, acc.options().dtype(torch::kUInt8));
  auto nonfinite = requant ? torch::zeros({1}, acc.options().dtype(torch::kInt32))
                           : torch::zeros({1}, acc.options().dtype(torch::kInt32));
  if (m * n == 0) {
    return {out, codes, scales, nonfinite};
  }

  // Misaligned storage offsets get an aligned copy (same bytes, same result).
  torch::Tensor acc_a = aligned16(acc);
  torch::Tensor delta_a = has_delta ? aligned16(*delta) : torch::Tensor();
  torch::Tensor row_a = has_row ? *row_scale : torch::Tensor();
  torch::Tensor col_a = has_col ? *col_scale : torch::Tensor();
  auto stream = at::cuda::getCurrentCUDAStream();
  const float lora_f = static_cast<float>(lora_scale);
  const float out_f = static_cast<float>(out_scale);

  const bool acc_bf16 = acc.scalar_type() == torch::kBFloat16;
  const bool d_bf16 = has_delta && delta->scalar_type() == torch::kBFloat16;
#define K31_MX_DISPATCH(A, D, HD)                                                          \
  dispatch_flags<A, D, HD>(has_row, has_col, requant, acc_a, delta_a, row_a, col_a, lora_f, \
                           out_f, out, codes, scales, nonfinite, stream)
  if (!has_delta) {
    acc_bf16 ? K31_MX_DISPATCH(__nv_bfloat16, float, false)
             : K31_MX_DISPATCH(float, float, false);
  } else if (acc_bf16) {
    d_bf16 ? K31_MX_DISPATCH(__nv_bfloat16, __nv_bfloat16, true)
           : K31_MX_DISPATCH(__nv_bfloat16, float, true);
  } else {
    d_bf16 ? K31_MX_DISPATCH(float, __nv_bfloat16, true) : K31_MX_DISPATCH(float, float, true);
  }
#undef K31_MX_DISPATCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, codes, scales, nonfinite};
}
