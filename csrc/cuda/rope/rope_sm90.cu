// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// CUDA RoPE kernel for SM90 (GPT-NeoX / HF rotate-half), matching NativeRoPEOp.
//
// For a row (one [B, H, S] token vector of width D, rotary_half = rotary_dim / 2)
// at sequence index s = row % S and pair index i in [0, rotary_half):
//
//   c = cos[s, i]              (fp32, precomputed to match the reference math)
//   sn = sin[s, i] * sin_sign  (sin_sign = +1 forward, -1 backward)
//   out[i]                = x[i] * c - x[i + rotary_half] * sn
//   out[i + rotary_half]  = x[i + rotary_half] * c + x[i] * sn
//
// The elementwise rotation is done in fp32 and rounded back to the input dtype.
// Backward reuses the same kernel with sin_sign = -1 (RoPE is an orthogonal
// per-position rotation, so grad_x = grad_out * cos - rotate_half(grad_out) * sin).
//
// One launch writes the whole row: the first 2 * rotary_half columns are
// rotated and the non-rotated tail is copied unchanged in the same kernel
// (128-bit chunks when alignment allows, scalar otherwise).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <vector>

namespace {

// Per-row rotate/pair arithmetic, kept bit-identical to the original scalar
// kernel: out1 = (c * x1) - (sn * x2), out2 = fma(x1, sn, c * x2).
__device__ __forceinline__ float rope_load_position(
    const void* __restrict__ positions, int64_t idx, int pos_kind) {
  if (pos_kind == 0) {
    return static_cast<float>(static_cast<const int64_t*>(positions)[idx]);
  }
  if (pos_kind == 1) {
    return static_cast<float>(static_cast<const int32_t*>(positions)[idx]);
  }
  return static_cast<const float*>(positions)[idx];
}

template <typename scalar_t>
__global__ void rope_apply_sm90_kernel(
    const scalar_t* __restrict__ x,   // [n_rows, D]
    const float* __restrict__ cos,    // [table_len, rotary_half]
    const float* __restrict__ sin,    // [table_len, rotary_half]
    const void* __restrict__ positions,  // [table_len], used when inline_table
    const float* __restrict__ inv_freq,  // [rotary_half], used when inline_table
    const int pos_kind,                  // 0=int64 1=int32 2=float32 positions
    const bool inline_table,
    scalar_t* __restrict__ out,       // [n_rows, D]
    const int64_t n_rows,
    const int table_len,
    const int seq_len,
    const int heads,
    const int row_chunks,
    const int rotary_half,
    const int64_t D,
    const float sin_sign,
    const int tail_tasks,
    const int tail_elems_per_task,
    const bool vec_tail) {
  // One block per table row (grid.x) and row split (grid.y). All rows sharing
  // a table row (heads for the same token) reuse the cos/sin values loaded
  // once per thread, and the block count no longer scales with n_rows.
  const int64_t table_row = static_cast<int64_t>(blockIdx.x);
  if (table_row >= table_len) {
    return;
  }
  const int split = static_cast<int>(blockIdx.y);
  int64_t base_row;
  int64_t row_stride;
  int row_count;
  if (heads > 0) {
    // x rows are [batch, head, seq]; table rows are [batch, seq]. This lets
    // [B, H, S, D] + [B, S] run without the [H, B, S, D] permute copies.
    const int64_t batch = table_row / seq_len;
    const int64_t s = table_row - batch * seq_len;
    base_row = batch * static_cast<int64_t>(heads) * seq_len + s;
    row_stride = seq_len;
    row_count = heads;
  } else {
    // 1-D positions: table_len == seq_len; rows with row % table_len == s.
    base_row = table_row;
    row_stride = table_len;
    row_count = static_cast<int>(n_rows / table_len);
  }
  const int64_t rotary_dim = static_cast<int64_t>(rotary_half) * 2;
  const int tasks = rotary_half + tail_tasks;

  for (int task = threadIdx.x; task < tasks; task += blockDim.x) {
    if (task < rotary_half) {
      const int i = task;
      float c;
      float sn;
      if (inline_table) {
        // Same arithmetic as rope_build_cos_sin + the table load path:
        // angle = float(pos) * inv_freq; c = cosf(angle); sn = sinf(angle) * sign.
        const float angle = __fmul_rn(
            rope_load_position(positions, table_row, pos_kind), inv_freq[i]);
        c = cosf(angle);
        sn = __fmul_rn(sinf(angle), sin_sign);
      } else {
        c = cos[table_row * rotary_half + i];
        sn = __fmul_rn(sin[table_row * rotary_half + i], sin_sign);
      }
      for (int k = split; k < row_count; k += row_chunks) {
        const int64_t row = base_row + static_cast<int64_t>(k) * row_stride;
        const int64_t base = row * D;
        const float x1 = static_cast<float>(x[base + i]);
        const float x2 = static_cast<float>(x[base + i + rotary_half]);
        const float out1 = __fsub_rn(__fmul_rn(c, x1), __fmul_rn(sn, x2));
        const float out2 = __fmaf_rn(x1, sn, __fmul_rn(c, x2));
        out[base + i] = static_cast<scalar_t>(out1);
        out[base + i + rotary_half] = static_cast<scalar_t>(out2);
      }
    } else {
      const int t = task - rotary_half;
      for (int k = split; k < row_count; k += row_chunks) {
        const int64_t row = base_row + static_cast<int64_t>(k) * row_stride;
        const int64_t offset = row * D + rotary_dim;
        if (vec_tail) {
          const int64_t dst = offset + static_cast<int64_t>(t) * tail_elems_per_task;
          *reinterpret_cast<uint4*>(out + dst) = *reinterpret_cast<const uint4*>(x + dst);
        } else {
          const int64_t dst = offset + t;
          out[dst] = x[dst];
        }
      }
    }
  }
}

// Fused fp32 cos/sin builder: angle = float(pos) * inv_freq, then libdevice
// cosf/sinf (the same fp32 functions torch's cos/sin kernels use).
template <typename pos_t>
__global__ void rope_build_cos_sin_kernel(
    const pos_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    const int half) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
  if (j >= half) {
    return;
  }
  const float angle = __fmul_rn(static_cast<float>(positions[s]), inv_freq[j]);
  const int64_t idx = s * static_cast<int64_t>(half) + j;
  cos_out[idx] = cosf(angle);
  sin_out[idx] = sinf(angle);
}

}  // namespace

// positions: [S] contiguous int64/int32/fp32; inv_freq: [half] fp32 contiguous.
// Returns {cos, sin}, each [S, half] fp32 contiguous.
std::vector<torch::Tensor> rope_build_cos_sin(
    torch::Tensor positions,
    torch::Tensor inv_freq) {
  TORCH_CHECK(positions.is_cuda(), "rope_build_cos_sin: positions must be a CUDA tensor");
  TORCH_CHECK(positions.dim() == 1, "rope_build_cos_sin: positions must be 1-D");
  TORCH_CHECK(positions.is_contiguous(), "rope_build_cos_sin: positions must be contiguous");
  TORCH_CHECK(inv_freq.is_cuda() && inv_freq.scalar_type() == torch::kFloat32 &&
                  inv_freq.is_contiguous(),
              "rope_build_cos_sin: inv_freq must be contiguous fp32 CUDA");
  TORCH_CHECK(positions.device() == inv_freq.device(),
              "rope_build_cos_sin: positions and inv_freq must be on the same CUDA device");
  TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.size(0) > 0,
              "rope_build_cos_sin: inv_freq must be a non-empty 1-D tensor");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(positions));
  const int64_t S = positions.size(0);
  const int half = static_cast<int>(inv_freq.size(0));
  auto cos_out = torch::empty({S, static_cast<int64_t>(half)}, inv_freq.options());
  auto sin_out = torch::empty({S, static_cast<int64_t>(half)}, inv_freq.options());
  if (S == 0) {
    return {cos_out, sin_out};
  }
  constexpr int kBlock = 64;
  dim3 grid(static_cast<unsigned int>(S),
            static_cast<unsigned int>((half + kBlock - 1) / kBlock));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto dt = positions.scalar_type();
  if (dt == torch::kLong) {
    rope_build_cos_sin_kernel<int64_t><<<grid, kBlock, 0, stream>>>(
        positions.data_ptr<int64_t>(), inv_freq.data_ptr<float>(),
        cos_out.data_ptr<float>(), sin_out.data_ptr<float>(), half);
  } else if (dt == torch::kInt) {
    rope_build_cos_sin_kernel<int32_t><<<grid, kBlock, 0, stream>>>(
        positions.data_ptr<int32_t>(), inv_freq.data_ptr<float>(),
        cos_out.data_ptr<float>(), sin_out.data_ptr<float>(), half);
  } else if (dt == torch::kFloat32) {
    rope_build_cos_sin_kernel<float><<<grid, kBlock, 0, stream>>>(
        positions.data_ptr<float>(), inv_freq.data_ptr<float>(),
        cos_out.data_ptr<float>(), sin_out.data_ptr<float>(), half);
  } else {
    TORCH_CHECK(false, "rope_build_cos_sin: positions dtype must be int64, int32 or float32");
  }
  return {cos_out, sin_out};
}

namespace {

int rope_position_kind(torch::ScalarType dtype) {
  if (dtype == torch::kLong) {
    return 0;
  }
  if (dtype == torch::kInt) {
    return 1;
  }
  TORCH_CHECK(dtype == torch::kFloat32,
              "rope: positions dtype must be int64, int32 or float32");
  return 2;
}

torch::Tensor rope_apply_sm90_launch(
    torch::Tensor x,
    const float* cos_ptr,
    const float* sin_ptr,
    const void* positions_ptr,
    const float* inv_freq_ptr,
    int pos_kind,
    bool inline_table,
    const int table_len,
    const int rotary_half,
    double sin_sign,
    int64_t seq_len,
    int64_t heads) {
  const int64_t n_rows = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK(D % 2 == 0, "rope: head_dim must be even");
  TORCH_CHECK(rotary_half >= 1 && static_cast<int64_t>(rotary_half) * 2 <= D,
              "rope: cos/sin last dim must be in [1, head_dim/2] (partial RoPE)");
  TORCH_CHECK(seq_len >= 0 && heads >= 0,
              "rope: seq_len and heads must be non-negative");
  TORCH_CHECK((seq_len == 0) == (heads == 0),
              "rope: seq_len and heads must be both zero (1-D positions) or both positive");
  TORCH_CHECK(table_len > 0, "rope: cos/sin table must be non-empty");
  if (heads > 0) {
    TORCH_CHECK(n_rows % (heads * seq_len) == 0,
                "rope: n_rows must be divisible by heads * seq_len");
    TORCH_CHECK(static_cast<int64_t>(table_len) == n_rows / heads,
                "rope: table rows must equal batch * seq_len");
  } else {
    TORCH_CHECK(n_rows % table_len == 0,
                "rope: n_rows must be divisible by seq length S");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto out = torch::empty_like(x);
  if (n_rows == 0) {
    return out;
  }

  const int64_t rotary_dim = static_cast<int64_t>(rotary_half) * 2;
  const int64_t tail = D - rotary_dim;
  const int elem = static_cast<int>(x.element_size());
  const int vec = 16 / elem;
  const bool vec_tail =
      tail > 0 && tail % vec == 0 &&
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
      (rotary_dim * elem) % 16 == 0;
  const int tail_tasks = tail == 0 ? 0 : static_cast<int>(vec_tail ? tail / vec : tail);
  const int tail_elems_per_task = vec_tail ? vec : 1;

  const int tasks_per_row = rotary_half + tail_tasks;
  const int threads = std::min(256, ((tasks_per_row + 31) / 32) * 32);
  const int64_t row_count_max =
      heads > 0 ? heads : (table_len > 0 ? n_rows / table_len : 1);
  // One block per table row is the common case; small tables (decode) are
  // split across row chunks so the GPU still has enough blocks in flight.
  // 4224 blocks (~32 blocks/SM x 132 SMs on H100) fills occupancy for the
  // medium tables (S ~ 1-2k) without hurting the large-table case.
  constexpr int64_t kTargetBlocks = 4224;
  const int64_t chunks_wanted =
      (kTargetBlocks + table_len - 1) / std::max(1, table_len);
  const int row_chunks =
      static_cast<int>(std::max<int64_t>(1, std::min(row_count_max, chunks_wanted)));
  dim3 grid(static_cast<unsigned int>(table_len), static_cast<unsigned int>(row_chunks));
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "rope_apply_sm90", [&] {
        rope_apply_sm90_kernel<scalar_t><<<grid, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(),
            cos_ptr,
            sin_ptr,
            positions_ptr,
            inv_freq_ptr,
            pos_kind,
            inline_table,
            out.data_ptr<scalar_t>(),
            n_rows,
            table_len,
            static_cast<int>(seq_len),
            static_cast<int>(heads),
            row_chunks,
            rotary_half,
            D,
            static_cast<float>(sin_sign),
            tail_tasks,
            tail_elems_per_task,
            vec_tail);
      });
  return out;
}

}  // namespace

// x: [n_rows, D] contiguous (any float dtype); cos/sin: [S, half] fp32 contiguous.
// seq_len/heads default to 0 (1-D positions: table row = row % S). When both are
// positive, x rows are [batch, head, seq] and table rows are [batch, seq].
torch::Tensor rope_apply_sm90(
    torch::Tensor x,
    torch::Tensor cos,
    torch::Tensor sin,
    double sin_sign,
    int64_t seq_len,
    int64_t heads) {
  TORCH_CHECK(x.is_cuda(), "rope: x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "rope: x must be 2-D [n_rows, D]");
  TORCH_CHECK(x.is_contiguous(), "rope: x must be contiguous");
  TORCH_CHECK(cos.is_cuda() && sin.is_cuda(), "rope: cos/sin must be CUDA tensors");
  TORCH_CHECK(cos.scalar_type() == torch::kFloat32 && sin.scalar_type() == torch::kFloat32,
              "rope: cos/sin must be fp32");
  TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(), "rope: cos/sin must be contiguous");
  TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2 && sin.size(1) == cos.size(1),
              "rope: cos/sin must be 2-D [table_len, half] with matching last dims");
  return rope_apply_sm90_launch(
      x, cos.data_ptr<float>(), sin.data_ptr<float>(), nullptr, nullptr, 0, false,
      static_cast<int>(cos.size(0)), static_cast<int>(cos.size(1)), sin_sign,
      seq_len, heads);
}

// Inline-table variant: computes cos/sin inside the RoPE kernel from positions and
// inv_freq (the same libdevice fp32 cosf/sinf bits as rope_build_cos_sin), avoiding
// the separate table-builder kernel and the cos/sin allocations.
torch::Tensor rope_apply_sm90_inline(
    torch::Tensor x,
    torch::Tensor positions,
    torch::Tensor inv_freq,
    double sin_sign,
    int64_t seq_len,
    int64_t heads) {
  TORCH_CHECK(x.is_cuda(), "rope: x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "rope: x must be 2-D [n_rows, D]");
  TORCH_CHECK(x.is_contiguous(), "rope: x must be contiguous");
  TORCH_CHECK(positions.is_cuda(), "rope: positions must be a CUDA tensor");
  TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous(),
              "rope: positions must be a contiguous 1-D tensor");
  TORCH_CHECK(inv_freq.is_cuda() && inv_freq.dim() == 1 && inv_freq.is_contiguous() &&
                  inv_freq.scalar_type() == torch::kFloat32 && inv_freq.size(0) > 0,
              "rope: inv_freq must be a non-empty contiguous fp32 1-D CUDA tensor");
  TORCH_CHECK(positions.device() == x.device() && inv_freq.device() == x.device(),
              "rope: x, positions and inv_freq must be on the same CUDA device");
  const int pos_kind = rope_position_kind(positions.scalar_type());
  return rope_apply_sm90_launch(
      x, nullptr, nullptr, positions.data_ptr(), inv_freq.data_ptr<float>(), pos_kind,
      true, static_cast<int>(positions.size(0)), static_cast<int>(inv_freq.size(0)),
      sin_sign, seq_len, heads);
}
