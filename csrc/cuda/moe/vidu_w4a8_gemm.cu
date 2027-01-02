// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Vidu S3 W4A8 GEMM, dense and grouped by expert (RFC #1015 row 21). Byte-equal to
// rl_engine.reference.vidu_s3.w4a8, which defines the stored format and the arithmetic.
//
//   quantize    v = float(x) * inv_smooth;  s = max(max|v|, 1e-8) * (1/127)f
//               q = clamp(rint(v / s), -127, 127), padded columns 0
//   gemm        w = int8(+-magnitude * group_scale);  acc = sum_k q * w  (s32, exact)
//               y = cast((float(acc) * s) * channel_scale)
//   with LoRA   y = cast(base32 + low32 * scale),  low32 = (x A^T) B^T in a pinned fp32 order
//
// Batch invariance is structural: s reads one row, the s32 sum is exact in any order, and every
// fp32 step is elementwise or follows an order fixed per row. All fp32 products and sums are
// spelled __fmul_rn / __fadd_rn / __fdiv_rn, so nothing is contracted.
//
// The GEMM works on 128 x 64 tiles, 128 columns of K per step. A stored 32-bit word holds eight
// columns k..k+3 (low nibbles) and k+64..k+67 (high nibbles) of one output channel, and four
// columns share one group scale, so a word is decoded to two packed s8x4 words with plain
// integer arithmetic. mma.sync, cp.async and ldmatrix are the only architecture-specific
// instructions (SM80 and later).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <optional>

namespace {

constexpr int kThreads = 128;
constexpr int kTileM = 128;
constexpr int kTileN = 64;
constexpr int kStepK = 128;  // storage block
constexpr int kWarpM = 32;   // rows owned by one warp
constexpr int kBuffersA = 3;
constexpr int kBuffersB = 2;
constexpr int kBytesA = kTileM * kStepK;
constexpr int kBytesB = kTileN * kStepK;
constexpr int kSharedBytes = kBuffersA * kBytesA + kBuffersB * kBytesB;
constexpr int kMaxCachedK = 8192;
constexpr int kMaxPaddedK = 132096;  // 127 * 128 * K < 2^31

template <typename T>
__device__ __forceinline__ float to_float(T v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __uint_as_float(static_cast<uint32_t>(__bfloat16_as_ushort(v)) << 16);
}
template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}
template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }

// ------------------------------------------------------------------------------- quantize

// One block per routed row; each thread owns four columns out of every 512. The smoothed row
// stays in shared memory between the two passes when it fits (kCached).
template <typename InT, bool kCached>
__global__ void __launch_bounds__(kThreads)
    quantize_kernel(const InT* __restrict__ x, int64_t stride_x, const int* __restrict__ row_index,
                    const int* __restrict__ expert_ids, const float* __restrict__ inv_smooth,
                    int8_t* __restrict__ q, float* __restrict__ row_scale, int k, int kp) {
  __shared__ float partial[kThreads / 32];
  extern __shared__ float smoothed[];
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t src = row_index ? row_index[row] : row;
  const InT* xr = x + src * stride_x;
  const float* inv = inv_smooth + (expert_ids ? static_cast<int64_t>(expert_ids[row]) * kp : 0);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const auto value = [&](int c) { return __fmul_rn(to_float(xr[c]), inv[c]); };

  float amax = 0.f;
  for (int k0 = threadIdx.x * 4; k0 < k; k0 += kThreads * 4) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = k0 + i < k ? value(k0 + i) : 0.f;
      amax = fmaxf(amax, fabsf(v[i]));
    }
    if (kCached) *reinterpret_cast<float4*>(smoothed + k0) = make_float4(v[0], v[1], v[2], v[3]);
  }
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, step));
  if (lane == 0) partial[warp] = amax;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) amax = fmaxf(amax, partial[i]);
  const float scale = __fmul_rn(fmaxf(amax, 1.0e-8f), static_cast<float>(1.0 / 127.0));
  if (threadIdx.x == 0) row_scale[row] = scale;

  uint32_t* qr = reinterpret_cast<uint32_t*>(q + row * kp);
  for (int k0 = threadIdx.x * 4; k0 < kp; k0 += kThreads * 4) {
    uint32_t word = 0;
    float v[4];
    if (kCached && k0 < k) {
      const float4 held = *reinterpret_cast<const float4*>(smoothed + k0);
      v[0] = held.x; v[1] = held.y; v[2] = held.z; v[3] = held.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (k0 + i < k) {
        if (!kCached) v[i] = value(k0 + i);
        const float r = rintf(__fdiv_rn(v[i], scale));
        const float c = fminf(fmaxf(r, -127.f), 127.f);
        word |= (static_cast<uint32_t>(static_cast<int>(c)) & 0xffu) << (8 * i);
      }
    }
    qr[k0 / 4] = word;
  }
}

// ------------------------------------------------------------------------------- LoRA z = x A^T

// 64 lanes per rank (one warp pair), ascending k inside a lane, then neighbours fold first.
template <typename InT>
__global__ void __launch_bounds__(kThreads)
    lora_down_kernel(const InT* __restrict__ x, int64_t stride_x,
                     const int* __restrict__ row_index, const int* __restrict__ expert_ids,
                     const __nv_bfloat16* __restrict__ a, float* __restrict__ z, int k, int r) {
  constexpr int kLanes = 64, kPairs = kThreads / kLanes, kHeld = 8;
  __shared__ float upper[kPairs][kHeld];
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t src = row_index ? row_index[row] : row;
  const InT* xr = x + src * stride_x;
  const __nv_bfloat16* ar =
      a + (expert_ids ? static_cast<int64_t>(expert_ids[row]) * r * k : 0);
  const int l = threadIdx.x % kLanes, pair = threadIdx.x / kLanes, lane = threadIdx.x & 31;
  for (int r0 = 0; r0 < r; r0 += kPairs * kHeld) {
    float acc[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) acc[j] = 0.f;
    for (int c = l; c < k; c += kLanes) {
      const float v = to_float(xr[c]);
#pragma unroll
      for (int j = 0; j < kHeld; ++j) {
        const int rank = r0 + j * kPairs + pair;
        if (rank < r) {
          acc[j] = __fadd_rn(acc[j], __fmul_rn(v, to_float(ar[static_cast<int64_t>(rank) * k + c])));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
#pragma unroll
      for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_down_sync(~0u, acc[j], step);
        if ((lane & (2 * step - 1)) == 0) acc[j] = __fadd_rn(acc[j], other);
      }
      if (l == 32) upper[pair][j] = acc[j];
    }
    __syncthreads();
    if (l == 0) {
#pragma unroll
      for (int j = 0; j < kHeld; ++j) {
        const int rank = r0 + j * kPairs + pair;
        if (rank < r) z[row * r + rank] = __fadd_rn(acc[j], upper[pair][j]);
      }
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------- GEMM

// Four 4-bit codes in the low nibbles of the bytes of `code`, one group scale -> four s8.
__device__ __forceinline__ uint32_t decode4(uint32_t code, uint32_t scale) {
  const uint32_t mag = code & 0x07070707u;
  const uint32_t even = (mag & 0x00ff00ffu) * scale;          // at most 7 * 255 per 16 bits
  const uint32_t odd = ((mag >> 8) & 0x00ff00ffu) * scale;
  const uint32_t v = (even & 0x00ff00ffu) | ((odd & 0x00ff00ffu) << 8);  // modulo 2^8
  const uint32_t neg = (code >> 3) & 0x01010101u;
  const uint32_t flipped = v ^ (neg * 0xffu);
  return ((flipped & 0x7f7f7f7fu) + neg) ^ (flipped & 0x80808080u);  // bytewise two's complement
}

// Byte offset of 16-byte chunk c of tile line i. Eight neighbouring lines use distinct banks.
__device__ __forceinline__ int chunk_offset(int i, int c) {
  return i * kStepK + ((c ^ (i & 7)) << 4);
}

__device__ __forceinline__ void copy_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void copy_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int kPending>
__device__ __forceinline__ void copy_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}
__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix4(uint32_t (&d)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(address));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

struct GemmArgs {
  const int8_t* q;
  const float* row_scale;
  const uint8_t* weight;
  const uint8_t* group_scale;
  const float* channel_scale;
  const int* block_expert;  // null for the dense form
  const int* block_start;
  const int* expert_offsets;
  const float* z;  // [rows, r], null without LoRA
  const __nv_bfloat16* lora_b;
  float lora_scale;
  int rows, n, kp, r;
};

template <typename OutT, bool kLora>
__global__ void __launch_bounds__(kThreads) gemm_kernel(const GemmArgs args, OutT* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t shared[];
  uint8_t* const tile_a = shared;
  uint8_t* const tile_b = shared + kBuffersA * kBytesA;

  int64_t w_base = static_cast<int64_t>(blockIdx.x) * kTileN;
  const int col0 = blockIdx.x * kTileN;
  int row0, row_end;
  if (args.block_expert) {
    // Blocks past the last expert's rows start at or after row_end.
    const int expert = args.block_expert[blockIdx.y];
    row0 = args.block_start[blockIdx.y];
    row_end = args.expert_offsets[expert + 1];
    w_base += static_cast<int64_t>(expert) * args.n;
  } else {
    row0 = blockIdx.y * kTileM;
    row_end = args.rows;
  }
  if (row0 >= row_end) return;

  const int kp = args.kp;
  const int tid = threadIdx.x, lane = tid & 31, warp_row = (tid >> 5) * kWarpM;
  const bool warp_active = row0 + warp_row < row_end;
  // Activations: one row per thread, eight 16-byte chunks per step.
  const bool a_valid = row0 + tid < row_end;
  const uint4* a_src =
      reinterpret_cast<const uint4*>(args.q + static_cast<int64_t>(row0 + tid) * kp);
  // Weights: half of one column's 64 stored bytes per thread.
  const int b_col = tid >> 1, half = tid & 1;
  const bool b_valid = col0 + b_col < args.n;
  const uint4* w_src =
      reinterpret_cast<const uint4*>(args.weight + (w_base + b_col) * (kp / 2)) + 2 * half;
  const uint2* g_src =
      reinterpret_cast<const uint2*>(args.group_scale + (w_base + b_col) * (kp / 16));

  int acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][j][i] = 0;

  uint4 packed[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  uint2 scales = make_uint2(0, 0);
  const auto fetch = [&](int step) {
    if (a_valid) {
      const uint32_t dst = shared_address(tile_a + (step % kBuffersA) * kBytesA);
#pragma unroll
      for (int c = 0; c < 8; ++c) copy_async16(dst + chunk_offset(tid, c), a_src + step * 8 + c);
    }
    copy_async_commit();
    if (b_valid) {
      packed[0] = w_src[step * 4];
      packed[1] = w_src[step * 4 + 1];
      scales = g_src[step];
    }
  };

  const int steps = kp / kStepK;
  fetch(0);
  for (int step = 0; step < steps; ++step) {
    // The buffers written here were last read two steps ago; the barrier of the previous step
    // separates the two.
    uint8_t* b_dst = tile_b + (step % kBuffersB) * kBytesB;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int group = 2 * half + v;  // of columns 16 * group .. + 15, and 64 further
      const uint32_t g_low = (scales.x >> (8 * group)) & 0xffu;
      const uint32_t g_high = (scales.y >> (8 * group)) & 0xffu;
      const uint4 p = packed[v];
      *reinterpret_cast<uint4*>(b_dst + chunk_offset(b_col, group)) =
          make_uint4(decode4(p.x, g_low), decode4(p.y, g_low), decode4(p.z, g_low),
                     decode4(p.w, g_low));
      *reinterpret_cast<uint4*>(b_dst + chunk_offset(b_col, group + 4)) =
          make_uint4(decode4(p.x >> 4, g_high), decode4(p.y >> 4, g_high),
                     decode4(p.z >> 4, g_high), decode4(p.w >> 4, g_high));
    }
    if (step + 1 < steps) {
      fetch(step + 1);
    } else {
      copy_async_commit();
    }
    copy_async_wait<1>();
    __syncthreads();

    if (warp_active) {
      const uint32_t a_addr = shared_address(tile_a + (step % kBuffersA) * kBytesA);
      const uint32_t b_addr = shared_address(b_dst);
      const int line = lane & 7, matrix = lane >> 3;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[2][4], b[4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          // Matrices: rows 0-7 and 8-15 of chunk 2 ks, then of chunk 2 ks + 1.
          const int row = warp_row + m * 16 + (matrix & 1) * 8 + line;
          ldmatrix4(a[m], a_addr + chunk_offset(row, 2 * ks + (matrix >> 1)));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = (2 * j + (matrix >> 1)) * 8 + line;
          ldmatrix4(b[j], b_addr + chunk_offset(col, 2 * ks + (matrix & 1)));
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
          for (int j = 0; j < 8; ++j) mma_s8(acc[m][j], a[m], &b[j >> 1][(j & 1) * 2]);
      }
    }
  }
  if (!warp_active) return;

  // Fragment element i: rows lane / 4 and + 8, columns 2 (lane % 4) and + 1.
  int row_of[4], col_of[16];
  float s[4], c[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    row_of[i] = row0 + warp_row + (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2);
    s[i] = row_of[i] < row_end ? args.row_scale[row_of[i]] : 0.f;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    col_of[i] = (i >> 1) * 8 + (lane & 3) * 2 + (i & 1);
    c[i] = col0 + col_of[i] < args.n ? args.channel_scale[w_base + col_of[i]] : 0.f;
  }
  float low[4][16];
  if (kLora) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 16; ++j) low[i][j] = 0.f;
    for (int rank = 0; rank < args.r; ++rank) {
      float zr[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        zr[i] = row_of[i] < row_end ? args.z[static_cast<int64_t>(row_of[i]) * args.r + rank] : 0.f;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float br = col0 + col_of[j] < args.n
                             ? to_float(args.lora_b[(w_base + col_of[j]) * args.r + rank])
                             : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) low[i][j] = __fadd_rn(low[i][j], __fmul_rn(zr[i], br));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (row_of[i] >= row_end) continue;
    OutT* out = y + static_cast<int64_t>(row_of[i]) * args.n + col0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (col0 + col_of[j] >= args.n) continue;
      const int v = acc[i >> 1][j >> 1][(i & 1) * 2 + (j & 1)];
      float value = __fmul_rn(__fmul_rn(static_cast<float>(v), s[i]), c[j]);
      if (kLora) value = __fadd_rn(value, __fmul_rn(low[i][j], args.lora_scale));
      out[col_of[j]] = from_float<OutT>(value);
    }
  }
}

// ------------------------------------------------------------------------------- host

bool is_activation(at::ScalarType t) {
  return t == at::kHalf || t == at::kBFloat16 || t == at::kFloat;
}

void check_tensor(const at::Tensor& t, const char* name, at::ScalarType dtype, at::IntArrayRef shape,
                  const at::Device& device, int64_t alignment = 1) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type());
  TORCH_CHECK(t.sizes() == shape, name, " must be ", shape, ", got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, name, " must start on ",
              alignment, " bytes");
}

void check_input(const at::Tensor& x, const std::optional<at::Tensor>& row_index, int64_t rows) {
  TORCH_CHECK(x.is_cuda() && is_activation(x.scalar_type()), "x must be a CUDA fp16, bf16 or fp32 tensor");
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 1 && (x.size(1) == 1 || x.stride(1) == 1),
              "x must be [M, K] with unit column stride");
  if (row_index) {
    check_tensor(*row_index, "row_index", at::kInt, {rows}, x.device());
    TORCH_CHECK(rows == 0 || x.size(0) > 0, "row_index needs a nonempty x");
  } else {
    TORCH_CHECK(x.size(0) == rows, "x must have one row per output row");
  }
}

template <typename T>
const T* optional_ptr(const std::optional<at::Tensor>& t) {
  return t ? reinterpret_cast<const T*>(t->data_ptr()) : nullptr;
}

// Row programs: full 32768-row slabs in one 2-D launch, then the remainder.
template <typename F>
void launch_rows(int64_t rows, F&& launch) {
  constexpr int64_t kWide = 32768;
  const int64_t slabs = rows / kWide, done = slabs * kWide;
  TORCH_CHECK(slabs <= 65535, "too many rows: ", rows);
  if (slabs) launch(int64_t{0}, dim3(static_cast<unsigned>(kWide), static_cast<unsigned>(slabs), 1));
  if (rows > done) launch(done, dim3(static_cast<unsigned>(rows - done), 1, 1));
}

}  // namespace

void vidu_w4a8_quantize(torch::Tensor x, std::optional<torch::Tensor> row_index,
                        std::optional<torch::Tensor> expert_ids, torch::Tensor inv_smooth,
                        torch::Tensor q, torch::Tensor row_scale) {
  const int64_t rows = q.size(0), k = x.size(-1), kp = (k + kStepK - 1) / kStepK * kStepK;
  check_input(x, row_index, rows);
  TORCH_CHECK(kp <= kMaxPaddedK, "K = ", kp, " can overflow the int32 accumulator");
  const auto device = x.device();
  check_tensor(q, "q", at::kChar, {rows, kp}, device, 16);
  check_tensor(row_scale, "row_scale", at::kFloat, {rows}, device);
  if (expert_ids) {
    check_tensor(*expert_ids, "expert_ids", at::kInt, {rows}, device);
    TORCH_CHECK(inv_smooth.dim() == 2 && (rows == 0 || inv_smooth.size(0) > 0),
                "grouped inv_smooth must be [E, Kp] with E > 0");
    check_tensor(inv_smooth, "inv_smooth", at::kFloat, {inv_smooth.size(0), kp}, device);
  } else {
    check_tensor(inv_smooth, "inv_smooth", at::kFloat, {kp}, device);
  }
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t stride = x.stride(0);
  const int* index = optional_ptr<int>(row_index);
  const int* ids = optional_ptr<int>(expert_ids);
  const auto run = [&](auto tag) {
    using InT = decltype(tag);
    const InT* xp = reinterpret_cast<const InT*>(x.data_ptr());
    // Rows of up to 8192 columns fit the default 48 KB of shared memory.
    const bool cached = kp <= kMaxCachedK;
    const auto launch = [&](auto kernel) {
      launch_rows(rows, [&](int64_t first, dim3 grid) {
        kernel<<<grid, kThreads, cached ? kp * sizeof(float) : 0, stream>>>(
            index ? xp : xp + first * stride, stride, index ? index + first : nullptr,
            ids ? ids + first : nullptr, inv_smooth.data_ptr<float>(),
            q.data_ptr<int8_t>() + first * kp, row_scale.data_ptr<float>() + first,
            static_cast<int>(k), static_cast<int>(kp));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
    };
    if (cached) launch(quantize_kernel<InT, true>);
    else launch(quantize_kernel<InT, false>);
  };
  if (x.scalar_type() == at::kBFloat16) run(__nv_bfloat16{});
  else if (x.scalar_type() == at::kHalf) run(__half{});
  else run(float{});
}

void vidu_w4a8_lora_down(torch::Tensor x, std::optional<torch::Tensor> row_index,
                         std::optional<torch::Tensor> expert_ids, torch::Tensor a,
                         torch::Tensor z) {
  TORCH_CHECK(z.dim() == 2 && z.size(1) >= 1, "z must be [rows, r]");
  const int64_t rows = z.size(0), r = z.size(1), k = x.size(-1);
  check_input(x, row_index, rows);
  TORCH_CHECK(k <= INT32_MAX && r <= INT32_MAX, "K or the LoRA rank does not fit an int32");
  const auto device = x.device();
  check_tensor(z, "z", at::kFloat, {rows, r}, device);
  if (expert_ids) {
    TORCH_CHECK(a.dim() == 3 && (rows == 0 || a.size(0) > 0),
                "grouped lora A must be [E, r, K] with E > 0");
    check_tensor(*expert_ids, "expert_ids", at::kInt, {rows}, device);
    check_tensor(a, "lora A", at::kBFloat16, {a.size(0), r, k}, device);
  } else {
    check_tensor(a, "lora A", at::kBFloat16, {r, k}, device);
  }
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t stride = x.stride(0);
  const int* index = optional_ptr<int>(row_index);
  const int* ids = optional_ptr<int>(expert_ids);
  const auto run = [&](auto tag) {
    using InT = decltype(tag);
    const InT* xp = reinterpret_cast<const InT*>(x.data_ptr());
    launch_rows(rows, [&](int64_t first, dim3 grid) {
      lora_down_kernel<InT><<<grid, kThreads, 0, stream>>>(
          index ? xp : xp + first * stride, stride, index ? index + first : nullptr,
          ids ? ids + first : nullptr, reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
          z.data_ptr<float>() + first * r, static_cast<int>(k), static_cast<int>(r));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  };
  if (x.scalar_type() == at::kBFloat16) run(__nv_bfloat16{});
  else if (x.scalar_type() == at::kHalf) run(__half{});
  else run(float{});
}

int64_t vidu_w4a8_tile_rows() { return kTileM; }

// Dense: block tensors absent, weight [N, Kp/2]. Grouped: weight [E, N, Kp/2] and one entry of
// block_expert / block_start per 128-row block of one expert's rows.
void vidu_w4a8_gemm(torch::Tensor q, torch::Tensor row_scale, torch::Tensor weight,
                    torch::Tensor group_scale, torch::Tensor channel_scale, torch::Tensor y,
                    std::optional<torch::Tensor> block_expert,
                    std::optional<torch::Tensor> block_start,
                    std::optional<torch::Tensor> expert_offsets, std::optional<torch::Tensor> z,
                    std::optional<torch::Tensor> lora_b, double lora_scale) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 2 && y.dim() == 2, "q must be [rows, Kp] and y [rows, N]");
  const int64_t rows = q.size(0), kp = q.size(1), n = y.size(1);
  TORCH_CHECK(kp >= kStepK && kp % kStepK == 0 && kp <= kMaxPaddedK && n >= 1, "unsupported K or N");
  TORCH_CHECK(rows <= INT32_MAX && n <= INT32_MAX, "too many rows or columns");
  const auto device = q.device();
  const bool grouped = block_expert.has_value();
  TORCH_CHECK(grouped == block_start.has_value() && grouped == expert_offsets.has_value(),
              "block_expert, block_start and expert_offsets come together");
  TORCH_CHECK(z.has_value() == lora_b.has_value(), "z and lora B come together");
  check_tensor(q, "q", at::kChar, {rows, kp}, device, 16);
  check_tensor(row_scale, "row_scale", at::kFloat, {rows}, device);
  TORCH_CHECK(is_activation(y.scalar_type()), "y must be fp16, bf16 or fp32");
  check_tensor(y, "y", y.scalar_type(), {rows, n}, device);
  int64_t blocks = (rows + kTileM - 1) / kTileM, experts = 1;
  if (grouped) {
    TORCH_CHECK(weight.dim() == 3, "grouped weight must be [E, N, Kp/2]");
    experts = weight.size(0);
    blocks = block_expert->numel();
    check_tensor(weight, "weight", at::kByte, {experts, n, kp / 2}, device, 16);
    check_tensor(group_scale, "group_scale", at::kByte, {experts, n, kp / 16}, device, 8);
    check_tensor(channel_scale, "channel_scale", at::kFloat, {experts, n}, device);
    check_tensor(*block_expert, "block_expert", at::kInt, {blocks}, device);
    check_tensor(*block_start, "block_start", at::kInt, {blocks}, device);
    check_tensor(*expert_offsets, "expert_offsets", at::kInt, {experts + 1}, device);
  } else {
    check_tensor(weight, "weight", at::kByte, {n, kp / 2}, device, 16);
    check_tensor(group_scale, "group_scale", at::kByte, {n, kp / 16}, device, 8);
    check_tensor(channel_scale, "channel_scale", at::kFloat, {n}, device);
  }
  int64_t r = 0;
  if (z) {
    TORCH_CHECK(z->dim() == 2 && z->size(1) >= 1, "z must be [rows, r]");
    r = z->size(1);
    TORCH_CHECK(r <= INT32_MAX, "the LoRA rank does not fit an int32");
    check_tensor(*z, "z", at::kFloat, {rows, r}, device);
    if (grouped) check_tensor(*lora_b, "lora B", at::kBFloat16, {experts, n, r}, device);
    else check_tensor(*lora_b, "lora B", at::kBFloat16, {n, r}, device);
  }
  if (rows == 0 || blocks == 0) return;
  TORCH_CHECK(blocks <= 65535, "too many row blocks: ", blocks);
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const GemmArgs args{q.data_ptr<int8_t>(),
                      row_scale.data_ptr<float>(),
                      weight.data_ptr<uint8_t>(),
                      group_scale.data_ptr<uint8_t>(),
                      channel_scale.data_ptr<float>(),
                      optional_ptr<int>(block_expert),
                      optional_ptr<int>(block_start),
                      optional_ptr<int>(expert_offsets),
                      optional_ptr<float>(z),
                      optional_ptr<__nv_bfloat16>(lora_b),
                      static_cast<float>(lora_scale),
                      static_cast<int>(rows),
                      static_cast<int>(n),
                      static_cast<int>(kp),
                      static_cast<int>(r)};
  const dim3 grid(static_cast<unsigned>((n + kTileN - 1) / kTileN), static_cast<unsigned>(blocks), 1);
  const auto run = [&](auto tag) {
    using OutT = decltype(tag);
    OutT* out = reinterpret_cast<OutT*>(y.data_ptr());
    const auto launch = [&](auto kernel) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kSharedBytes));
      kernel<<<grid, kThreads, kSharedBytes, stream>>>(args, out);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (z) launch(gemm_kernel<OutT, true>);
    else launch(gemm_kernel<OutT, false>);
  };
  if (y.scalar_type() == at::kBFloat16) run(__nv_bfloat16{});
  else if (y.scalar_type() == at::kHalf) run(__half{});
  else run(float{});
}
