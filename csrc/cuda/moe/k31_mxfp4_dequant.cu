// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#ifdef __USE_FAST_MATH__
#error "K31 MXFP4 dequantization and epilogue require IEEE FP32 arithmetic"
#endif

std::vector<at::Tensor> mxfp8_act_quant_forward_cuda(at::Tensor x, bool check_finite);

namespace {

constexpr int kThreads = 256;
constexpr int kBlock = 32;
constexpr int kPackedBlock = 16;
constexpr int kGroupLanes = 4;
using OptionalTensor = std::optional<at::Tensor>;

__device__ __forceinline__ float decode_scale(uint8_t code) {
  return __uint_as_float(code == 0 ? 0x00400000u : static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ float decode_nibble(unsigned nibble, float scale) {
  // Nonzero E2M1 magnitudes have FP32 bits (252 + offset) << 22.
  // Store their eight lookup entries as nibbles so lookup stays in registers.
  constexpr uint32_t offsets = 0x76543200u;
  const unsigned magnitude = nibble & 7;
  const unsigned offset = (offsets >> (magnitude * 4)) & 0xf;
  const unsigned bits = magnitude == 0 ? 0 : (252 + offset) << 22;
  const unsigned sign = (nibble & 8) << 28;
  return __fmul_rn(__uint_as_float(bits | sign), scale);
}

template <bool BF16, bool Aligned, bool Selected = false>
__global__ void dequant_kernel(
    const uint8_t* packed, const uint8_t* scales, void* out, int64_t groups,
    const int* selected = nullptr, int experts = 0) {
  if constexpr (Selected) {
    // One grid slice per scratch slot. A sentinel leaves that slot unused.
    const int id = selected[blockIdx.y];
    CUDA_KERNEL_ASSERT(id >= 0 && id <= experts);
    if (id < 0 || id >= experts) return;
    packed += static_cast<int64_t>(id) * groups * kPackedBlock;
    scales += static_cast<int64_t>(id) * groups;
    out = static_cast<uint16_t*>(out) + static_cast<int64_t>(blockIdx.y) * groups * kBlock;
  }
  const int lane = threadIdx.x % kGroupLanes;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x / kGroupLanes;
  for (int64_t group = tid / kGroupLanes; group < groups; group += stride) {
    const uint8_t* bytes = packed + group * kPackedBlock;
    uint32_t word = 0;
    if constexpr (Aligned) {
      // Four consecutive lanes read the same 16-byte block. The memory
      // transaction is shared, and each lane decodes a different word.
      const uint4 chunk = *reinterpret_cast<const uint4*>(bytes);
      word = lane < 2 ? (lane == 0 ? chunk.x : chunk.y)
                      : (lane == 2 ? chunk.z : chunk.w);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        word |= static_cast<uint32_t>(bytes[lane * 4 + i]) << (8 * i);
      }
    }
    const float scale = decode_scale(scales[group]);
    const int64_t offset = group * kBlock + lane * 8;
    if constexpr (BF16) {
      uint32_t pairs[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float lo = decode_nibble(word >> (i * 8), scale);
        const float hi = decode_nibble(word >> (i * 8 + 4), scale);
        const __nv_bfloat162_raw pair = __floats2bfloat162_rn(lo, hi);
        pairs[i] = static_cast<uint32_t>(pair.x) | (static_cast<uint32_t>(pair.y) << 16);
      }
      reinterpret_cast<uint4*>(out)[offset / 8] =
          make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    } else {
      float4* dst = static_cast<float4*>(out) + offset / 4;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        dst[i] = make_float4(
            decode_nibble(word >> (i * 16), scale),
            decode_nibble(word >> (i * 16 + 4), scale),
            decode_nibble(word >> (i * 16 + 8), scale),
            decode_nibble(word >> (i * 16 + 12), scale));
      }
    }
  }
}

int grid_size(int64_t work, int work_per_block) {
  return static_cast<int>(std::min<int64_t>((work - 1) / work_per_block + 1, 65535));
}

void check_tensor(const at::Tensor& t, at::Device device, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device, " (CUDA)");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(!t.is_neg(), name, " must not have an unresolved negative view bit");
}

void check_hopper() {
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 9 && props->minor == 0, "K31 MXFP4 requires NVIDIA Hopper SM90");
}

template <bool BF16>
at::Tensor dequant(const at::Tensor& packed, const at::Tensor& scales) {
  check_tensor(packed, packed.device(), "packed");
  check_tensor(scales, packed.device(), "scales");
  TORCH_CHECK(packed.scalar_type() == at::kByte && scales.scalar_type() == at::kByte,
              "packed and scales must both be uint8");
  TORCH_CHECK((packed.dim() == 2 || packed.dim() == 3) && packed.dim() == scales.dim(),
              "packed and scales must have the same rank (2 or 3)");
  TORCH_CHECK(packed.sizes().slice(0, packed.dim() - 1) ==
                  scales.sizes().slice(0, scales.dim() - 1),
              "packed and scales leading dimensions must match exactly");
  const int64_t row_bytes = packed.size(-1);
  TORCH_CHECK(row_bytes > 0 && row_bytes % kPackedBlock == 0 &&
                  row_bytes / kPackedBlock == scales.size(-1) &&
                  row_bytes <= std::numeric_limits<int64_t>::max() / 2,
              "packed and scales must describe the same positive block-32 K");

  const c10::cuda::CUDAGuard guard(packed.device());
  check_hopper();
  auto sizes = packed.sizes().vec();
  sizes.back() = row_bytes * 2;
  auto out = at::empty(sizes, packed.options().dtype(BF16 ? at::kBFloat16 : at::kFloat));
  const int64_t groups = scales.numel();
  if (groups != 0) {
    const auto* bytes = packed.const_data_ptr<uint8_t>();
    const auto* codes = scales.const_data_ptr<uint8_t>();
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int grid = grid_size(groups, kThreads / kGroupLanes);
    if (reinterpret_cast<uintptr_t>(bytes) % 16 == 0 && row_bytes % 16 == 0) {
      dequant_kernel<BF16, true><<<grid, kThreads, 0, stream>>>(
          bytes, codes, out.mutable_data_ptr(), groups);
    } else {
      dequant_kernel<BF16, false><<<grid, kThreads, 0, stream>>>(
          bytes, codes, out.mutable_data_ptr(), groups);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

__device__ __forceinline__ float read_float(
    const float* fp32, const uint16_t* bf16, int64_t index) {
  return fp32 ? fp32[index] : __uint_as_float(static_cast<uint32_t>(bf16[index]) << 16);
}

__global__ void epilogue_kernel(
    const float* acc, const uint16_t* acc_bf16, const uint8_t* rows, const uint8_t* cols,
    const float* delta, const uint16_t* delta_bf16, float lora_scale, const float* routing,
    float out_scale, uint16_t* out, int64_t n, int64_t numel) {
  const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = start; i < numel; i += stride) {
    float y = read_float(acc, acc_bf16, i);
    if (rows) y = __fmul_rn(y, decode_scale(rows[i / n]));
    if (cols) y = __fmul_rn(y, decode_scale(cols[i % n]));
    if (delta || delta_bf16) {
      y = __fadd_rn(y, __fmul_rn(lora_scale, read_float(delta, delta_bf16, i)));
    }
    if (routing) y = __fmul_rn(y, routing[i / n]);
    if (out_scale != 1.0f) y = __fmul_rn(y, out_scale);
    out[i] = isnan(y) ? 0x7fffu : __bfloat16_as_ushort(__float2bfloat16_rn(y));
  }
}

// A single CTA owns the flag store, including for uint8 views with no room
// for a wider atomic. The caller clears the flag once before the check window.
template <typename Flag>
__global__ void check_routing_kernel(const float* routing, int64_t m, Flag* flag) {
  bool invalid = false;
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    if (!isfinite(routing[row])) {
      invalid = true;
      break;
    }
  }
  const bool any_invalid = __syncthreads_or(invalid);
  if (threadIdx.x == 0 && any_invalid) *flag = 1;
}

void check_optional(
    const OptionalTensor& t, const at::Tensor& acc, at::IntArrayRef shape,
    at::ScalarType dtype, const char* name) {
  if (t) {
    check_tensor(*t, acc.device(), name);
    TORCH_CHECK(t->sizes() == shape && t->scalar_type() == dtype,
                name, " must have shape ", shape, " and dtype ", dtype);
  }
}

bool is_float_input(at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kBFloat16;
}

const float* fp32_ptr(const at::Tensor& t) {
  return t.scalar_type() == at::kFloat ? t.const_data_ptr<float>() : nullptr;
}

const uint16_t* bf16_ptr(const at::Tensor& t) {
  return t.scalar_type() == at::kBFloat16
      ? reinterpret_cast<const uint16_t*>(t.const_data_ptr<at::BFloat16>())
      : nullptr;
}

}  // namespace

at::Tensor k31_mxfp4_dequant_bf16(const at::Tensor& packed, const at::Tensor& scales) {
  return dequant<true>(packed, scales);
}

at::Tensor k31_mxfp4_dequant_fp32(const at::Tensor& packed, const at::Tensor& scales) {
  return dequant<false>(packed, scales);
}

// Reuse the item 10 decoder for a bounded window of active experts. The
// caller owns the BF16 scratch and never reads slots marked with sentinel E.
void k31_mxfp4_dequant_selected(
    const at::Tensor& packed, const at::Tensor& scales, const at::Tensor& selected,
    at::Tensor scratch) {
  const auto device = packed.device();
  check_tensor(packed, device, "packed");
  check_tensor(scales, device, "scales");
  check_tensor(selected, device, "selected");
  check_tensor(scratch, device, "scratch");
  TORCH_CHECK(packed.dim() == 3 && packed.scalar_type() == at::kByte &&
              packed.size(0) > 0 && packed.size(0) <= 896, "invalid K31 packed bank");
  const int experts = packed.size(0);
  const auto n = packed.size(1);
  const auto bytes = packed.size(2);
  TORCH_CHECK((n == 6144 && bytes == 1792) || (n == 3584 && bytes == 1536),
              "invalid K31 projection dimensions");
  TORCH_CHECK(scales.scalar_type() == at::kByte &&
              scales.sizes() == at::IntArrayRef({experts, n, bytes / kPackedBlock}),
              "invalid K31 block scales");
  TORCH_CHECK(selected.dim() == 1 && selected.scalar_type() == at::kInt &&
              selected.numel() > 0 && selected.numel() <= experts,
              "invalid K31 expert selection");
  TORCH_CHECK(scratch.scalar_type() == at::kBFloat16 &&
              scratch.sizes() == at::IntArrayRef({selected.numel(), n, bytes * 2}) &&
              reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 16 == 0,
              "invalid K31 BF16 scratch");
  at::assert_no_overlap(scratch, packed);
  at::assert_no_overlap(scratch, scales);
  at::assert_no_overlap(scratch, selected);
  const c10::cuda::CUDAGuard guard(device);
  check_hopper();
  const int64_t groups = n * bytes / kPackedBlock;
  // Bound the number of CTAs sent to unused slots on sparse owners. The
  // decoder already advances by grid stride for large matrices.
  const int blocks = std::min(1024, grid_size(groups, kThreads / kGroupLanes));
  const dim3 grid(blocks, selected.numel());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* src = packed.const_data_ptr<uint8_t>();
  const auto* codes = scales.const_data_ptr<uint8_t>();
  const auto* ids = selected.const_data_ptr<int>();
  if (reinterpret_cast<uintptr_t>(src) % 16 == 0) {
    dequant_kernel<true, true, true><<<grid, kThreads, 0, stream>>>(
        src, codes, scratch.mutable_data_ptr(), groups, ids, experts);
  } else {
    dequant_kernel<true, false, true><<<grid, kThreads, 0, stream>>>(
        src, codes, scratch.mutable_data_ptr(), groups, ids, experts);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::variant<at::Tensor, std::vector<at::Tensor>> k31_mxfp4_epilogue(
    const at::Tensor& acc, const OptionalTensor& row_scale, const OptionalTensor& col_scale,
    const OptionalTensor& delta, float lora_scale, const OptionalTensor& out_scale_vec,
    float out_scale, bool requant, const OptionalTensor& out_nonfinite_flag) {
  check_tensor(acc, acc.device(), "acc");
  TORCH_CHECK(acc.dim() == 2 && acc.size(1) > 0 && is_float_input(acc.scalar_type()),
              "acc must be FP32 or BF16 [M,N] with N > 0");
  const int64_t m = acc.size(0);
  const int64_t n = acc.size(1);
  TORCH_CHECK(!requant || n % kBlock == 0, "requant requires N divisible by 32");
  TORCH_CHECK(std::isfinite(lora_scale) && std::isfinite(out_scale), "scalars must be finite FP32");
  check_optional(row_scale, acc, {m}, at::kByte, "row_scale");
  check_optional(col_scale, acc, {n}, at::kByte, "col_scale");
  check_optional(out_scale_vec, acc, {m}, at::kFloat, "out_scale_vec");
  if (delta) {
    TORCH_CHECK(is_float_input(delta->scalar_type()), "delta must be FP32 or BF16");
    check_optional(delta, acc, acc.sizes(), delta->scalar_type(), "delta");
  }
  if (out_nonfinite_flag) {
    const auto dtype = out_nonfinite_flag->scalar_type();
    TORCH_CHECK(out_scale_vec && (dtype == at::kByte || dtype == at::kInt),
                "out_nonfinite_flag requires out_scale_vec and a uint8 or int32 flag");
    check_optional(out_nonfinite_flag, acc, {1}, dtype, "out_nonfinite_flag");
  }

  const c10::cuda::CUDAGuard guard(acc.device());
  check_hopper();
  auto out = at::empty(acc.sizes(), acc.options().dtype(at::kBFloat16));
  if (m != 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* routing = out_scale_vec ? out_scale_vec->const_data_ptr<float>() : nullptr;
    epilogue_kernel<<<grid_size(acc.numel(), kThreads), kThreads, 0, stream>>>(
        fp32_ptr(acc), bf16_ptr(acc),
        row_scale ? row_scale->const_data_ptr<uint8_t>() : nullptr,
        col_scale ? col_scale->const_data_ptr<uint8_t>() : nullptr,
        delta ? fp32_ptr(*delta) : nullptr, delta ? bf16_ptr(*delta) : nullptr, lora_scale,
        routing, out_scale, reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>()),
        n, acc.numel());
    if (out_nonfinite_flag) {
      if (out_nonfinite_flag->scalar_type() == at::kByte) {
        check_routing_kernel<<<1, kThreads, 0, stream>>>(
            routing, m, out_nonfinite_flag->mutable_data_ptr<uint8_t>());
      } else {
        check_routing_kernel<<<1, kThreads, 0, stream>>>(
            routing, m, out_nonfinite_flag->mutable_data_ptr<int32_t>());
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (requant) {
    auto result = mxfp8_act_quant_forward_cuda(out, true);
    TORCH_CHECK_VALUE(result[2].item<int>() == 0, "non-finite MXFP4 epilogue output");
    result.pop_back();
    return result;
  }
  return out;
}
