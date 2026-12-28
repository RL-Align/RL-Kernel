// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 MoonViT-V2 vision glue kernels (RFC #924 item 58 ``moonvit_vision_trace``).
// Numeric profile ``k31-moonvit-glue-cuda-v1``. Four pure gather / elementwise kernels, no
// atomics, no cross-row reduction except the fixed-order temporal sum in the merge pool, so a
// row's bytes never depend on which other images share the pack.
//
//  1. k31_moonvit_patchify   uint8 [T,H,W,3] -> normalised bf16 patch rows [T*gh*gw, 3*14*14]
//       value = LUT[c][u8], LUT[c][u] = bf16(float32(( float32(double(u)/255.0) - mean[c])
//       * (1/std[c]))) computed once on the host with the HF processor's exact numpy chain
//       (media_utils.normalize + navit_patchify). The kernel is a pure table gather, so it is
//       byte-equal to the processor path followed by the .to(bfloat16) cast of the model.
//  2. k31_moonvit_pos_add    out = bf16(x + pos), pos = bilinear interpolation of the learnable
//       [64,64,C] table to the image grid (h, w) (F.interpolate bilinear, align_corners=False
//       semantics of ATen's upsample_bilinear2d), plus bf16 time_weight[t] for t > 1.
//       Interpolation arithmetic (FP32, identical to ATen's opmath):
//         scale = float(in) / float(out)
//         src   = fmaf(scale, float(dst) + 0.5f, -0.5f), clamped to >= 0
//         i0 = int(src), i1 = i0 + (i0 < in - 1), l1 = src - i0, l0 = 1 - l1
//         row0 = fmaf(wl0, x00, wl1 * x01), row1 = fmaf(wl0, x10, wl1 * x11)
//         val  = fmaf(hl0, row0, hl1 * row1)            -> bf16 (RN)
//       With align_corners=true: scale = (in-1)/(out-1) (0 when out == 1), src = scale * dst.
//  3. k31_moonvit_rope2d     2D RoPE (interleaved complex pairs, axis order x, y) applied to q and
//       k of a packed qkv, writing a per-image head-major layout [3][H][S_i][D] so each image's
//       q/k/v is a contiguous [1,H,S_i,D] tensor for the attention core. Arithmetic (FP32, every
//       rounding explicit, no FMA contraction):
//         re = a*cr - b*ci ; im = a*ci + b*cr          (a + ib is the bf16 pair, cr/ci FP32)
//       v is copied.
//  4. k31_moonvit_merge_pool 2x2 spatial merge + temporal mean (sd2_tpool). Each output row
//       [ (ky,kx) block of C ] is mean over t of the input row (t, 2*ny+ky, 2*nx+kx):
//       acc = 0; for t ascending: acc = acc + float(x_t);  out = bf16(acc * (1.0f / T)).
//
// ``meta`` is an int64 [N, 8] table (one row per image):
//   0 in_row_off   first input token row of the image (patch / hidden-state rows)
//   1 T            temporal grid
//   2 gh           patch grid height   3 gw   patch grid width
//   4 pix_off      byte offset of the image's uint8 pixels (patchify only)
//   5 out_row_off  first merged (soft-token) row of the image (merge pool only)
//   6,7 unused
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "k31_moonvit.cu requires precise FP32 math; do not build with --use_fast_math"
#endif

namespace {

using bf16 = __nv_bfloat16;
constexpr int kMetaStride = 8;
constexpr int kPatch = 14;
constexpr int kPatchElems = 3 * kPatch * kPatch;  // 588

__device__ __forceinline__ int64_t meta_at(const int64_t* meta, int img, int field) {
  return meta[static_cast<int64_t>(img) * kMetaStride + field];
}

// Image index owning `row` by the monotone row-offset column `field` (largest i with off <= row).
__device__ __forceinline__ int find_image(const int64_t* meta, int n_img, int field, int64_t row) {
  int lo = 0, hi = n_img - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (meta_at(meta, mid, field) <= row) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// ---------------------------------------------------------------------------------------------
// 1. patchify
// ---------------------------------------------------------------------------------------------
__global__ void patchify_kernel(const uint8_t* __restrict__ pix, const bf16* __restrict__ lut,
                                const int64_t* __restrict__ meta, int n_img,
                                bf16* __restrict__ out) {
  const int64_t row = blockIdx.x;
  __shared__ int s_img;
  if (threadIdx.x == 0) s_img = find_image(meta, n_img, 0, row);
  __syncthreads();
  const int img = s_img;
  const int64_t local = row - meta_at(meta, img, 0);
  const int gh = static_cast<int>(meta_at(meta, img, 2));
  const int gw = static_cast<int>(meta_at(meta, img, 3));
  const int t = static_cast<int>(local / (static_cast<int64_t>(gh) * gw));
  const int rem = static_cast<int>(local % (static_cast<int64_t>(gh) * gw));
  const int gy = rem / gw, gx = rem % gw;
  const int64_t W = static_cast<int64_t>(gw) * kPatch;
  const int64_t H = static_cast<int64_t>(gh) * kPatch;
  const uint8_t* base = pix + meta_at(meta, img, 4) +
                        ((static_cast<int64_t>(t) * H + gy * kPatch) * W + gx * kPatch) * 3;
  // Each thread produces two consecutive px of one (c, py) line: 294 threads per row.
  for (int j = threadIdx.x; j < kPatchElems / 2; j += blockDim.x) {
    const int e = j * 2;  // element index inside the patch: c*196 + py*14 + px (px even)
    const int c = e / (kPatch * kPatch);
    const int r = e % (kPatch * kPatch);
    const int py = r / kPatch, px = r % kPatch;
    const uint8_t* p = base + (static_cast<int64_t>(py) * W + px) * 3 + c;
    const bf16 v0 = lut[c * 256 + p[0]];
    const bf16 v1 = lut[c * 256 + p[3]];
    __nv_bfloat162 pair;
    pair.x = v0;
    pair.y = v1;
    *reinterpret_cast<__nv_bfloat162*>(out + row * kPatchElems + e) = pair;
  }
}

// ---------------------------------------------------------------------------------------------
// 2. positional embedding: bilinear interpolation (+ time weight) + residual add
// ---------------------------------------------------------------------------------------------
struct Axis {
  int i0, i1;
  float l0, l1;
};

__device__ __forceinline__ Axis axis_params(int in_size, int out_size, int dst,
                                            bool align_corners) {
  float scale;
  float src;
  if (align_corners) {
    scale = out_size > 1 ? __fdiv_rn(static_cast<float>(in_size - 1),
                                     static_cast<float>(out_size - 1))
                         : 0.f;
    src = __fmul_rn(scale, static_cast<float>(dst));
  } else {
    scale = __fdiv_rn(static_cast<float>(in_size), static_cast<float>(out_size));
    src = fmaf(scale, __fadd_rn(static_cast<float>(dst), 0.5f), -0.5f);
    src = src < 0.f ? 0.f : src;
  }
  Axis a;
  a.i0 = static_cast<int>(src);
  a.i1 = a.i0 + (a.i0 < in_size - 1 ? 1 : 0);
  a.l1 = __fsub_rn(src, static_cast<float>(a.i0));
  a.l0 = __fsub_rn(1.f, a.l1);
  return a;
}

__global__ void pos_add_kernel(const bf16* __restrict__ x, const bf16* __restrict__ table,
                               const bf16* __restrict__ time_w, const int64_t* __restrict__ meta,
                               int n_img, int C, int th, int tw, bool align_corners,
                               bf16* __restrict__ out) {
  const int64_t row = blockIdx.x;
  __shared__ int s_img;
  if (threadIdx.x == 0) s_img = find_image(meta, n_img, 0, row);
  __syncthreads();
  const int img = s_img;
  const int64_t local = row - meta_at(meta, img, 0);
  const int gh = static_cast<int>(meta_at(meta, img, 2));
  const int gw = static_cast<int>(meta_at(meta, img, 3));
  const int T = static_cast<int>(meta_at(meta, img, 1));
  const int t = static_cast<int>(local / (static_cast<int64_t>(gh) * gw));
  const int rem = static_cast<int>(local % (static_cast<int64_t>(gh) * gw));
  const int y = rem / gw, xx = rem % gw;
  const bool identity = (gh == th && gw == tw);
  const Axis ay = axis_params(th, gh, y, align_corners);
  const Axis ax = axis_params(tw, gw, xx, align_corners);
  const bf16* r00 = table + (static_cast<int64_t>(ay.i0) * tw + ax.i0) * C;
  const bf16* r01 = table + (static_cast<int64_t>(ay.i0) * tw + ax.i1) * C;
  const bf16* r10 = table + (static_cast<int64_t>(ay.i1) * tw + ax.i0) * C;
  const bf16* r11 = table + (static_cast<int64_t>(ay.i1) * tw + ax.i1) * C;
  const bf16* tw_row = (T > 1) ? time_w + static_cast<int64_t>(t) * C : nullptr;
  const int vecs = C / 8;  // 8 bf16 (16 B) per item; C % 8 == 0 is checked by the wrapper
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    const int c0 = v * 8;
    uint4 rx = *reinterpret_cast<const uint4*>(x + row * C + c0);
    const bf16* ex = reinterpret_cast<const bf16*>(&rx);
    uint4 q00, q01, q10, q11, qt;
    const bf16 *e00 = nullptr, *e01 = nullptr, *e10 = nullptr, *e11 = nullptr, *et = nullptr;
    if (identity) {
      q00 = *reinterpret_cast<const uint4*>(table + (static_cast<int64_t>(y) * tw + xx) * C + c0);
      e00 = reinterpret_cast<const bf16*>(&q00);
    } else {
      q00 = *reinterpret_cast<const uint4*>(r00 + c0);
      q01 = *reinterpret_cast<const uint4*>(r01 + c0);
      q10 = *reinterpret_cast<const uint4*>(r10 + c0);
      q11 = *reinterpret_cast<const uint4*>(r11 + c0);
      e00 = reinterpret_cast<const bf16*>(&q00);
      e01 = reinterpret_cast<const bf16*>(&q01);
      e10 = reinterpret_cast<const bf16*>(&q10);
      e11 = reinterpret_cast<const bf16*>(&q11);
    }
    if (tw_row != nullptr) {
      qt = *reinterpret_cast<const uint4*>(tw_row + c0);
      et = reinterpret_cast<const bf16*>(&qt);
    }
    uint4 res;
    bf16* eo = reinterpret_cast<bf16*>(&res);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float pos;
      if (identity) {
        pos = __bfloat162float(e00[i]);
      } else {
        const float x00 = __bfloat162float(e00[i]), x01 = __bfloat162float(e01[i]);
        const float x10 = __bfloat162float(e10[i]), x11 = __bfloat162float(e11[i]);
        const float row0 = fmaf(ax.l0, x00, __fmul_rn(ax.l1, x01));
        const float row1 = fmaf(ax.l0, x10, __fmul_rn(ax.l1, x11));
        pos = fmaf(ay.l0, row0, __fmul_rn(ay.l1, row1));
        pos = __bfloat162float(__float2bfloat16_rn(pos));  // F.interpolate output is bf16
      }
      if (et != nullptr) {
        pos = __fadd_rn(pos, __bfloat162float(et[i]));
        pos = __bfloat162float(__float2bfloat16_rn(pos));  // pos_emb_3d is a bf16 tensor
      }
      eo[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(ex[i]), pos));
    }
    *reinterpret_cast<uint4*>(out + row * C + c0) = res;
  }
}

// ---------------------------------------------------------------------------------------------
// 3. 2D RoPE (+ per-image head-major repack of q, k, v)
// ---------------------------------------------------------------------------------------------
__global__ void rope2d_kernel(const bf16* __restrict__ qkv, const float* __restrict__ cos_x,
                              const float* __restrict__ sin_x, const float* __restrict__ cos_y,
                              const float* __restrict__ sin_y, const int64_t* __restrict__ meta,
                              int n_img, int heads, int head_dim, bf16* __restrict__ out) {
  const int64_t row = blockIdx.x;
  __shared__ int s_img;
  if (threadIdx.x == 0) s_img = find_image(meta, n_img, 0, row);
  __syncthreads();
  const int img = s_img;
  const int64_t in_off = meta_at(meta, img, 0);
  const int64_t local = row - in_off;
  const int T = static_cast<int>(meta_at(meta, img, 1));
  const int gh = static_cast<int>(meta_at(meta, img, 2));
  const int gw = static_cast<int>(meta_at(meta, img, 3));
  const int64_t S = static_cast<int64_t>(T) * gh * gw;
  const int rem = static_cast<int>(local % (static_cast<int64_t>(gh) * gw));
  const int y = rem / gw, xx = rem % gw;
  const int fq = head_dim / 4;  // frequencies per axis
  const int64_t hd = static_cast<int64_t>(heads) * head_dim;
  const int vecs = head_dim / 8;  // 16-byte vectors (4 complex pairs) per head
  const bf16* src = qkv + row * 3 * hd;
  bf16* dst = out + in_off * 3 * hd;  // image block: [3][H][S][D]
  // q, k (rotated) and v (copied): one 16-byte vector per item. Pairs c0..c0+3 of vector j use
  // frequency index 2j (c even -> x axis, c odd -> y axis) and 2j+1 likewise.
  for (int it = threadIdx.x; it < 3 * heads * vecs; it += blockDim.x) {
    const int part = it / (heads * vecs);
    const int r = it - part * heads * vecs;
    const int h = r / vecs, j = r - h * vecs;
    uint4 raw = *reinterpret_cast<const uint4*>(src + part * hd + h * head_dim + j * 8);
    if (part < 2) {
      __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int fi = 2 * j + (p >> 1);
        const float cr = (p & 1) ? cos_y[y * fq + fi] : cos_x[xx * fq + fi];
        const float ci = (p & 1) ? sin_y[y * fq + fi] : sin_x[xx * fq + fi];
        const float a = __bfloat162float(pr[p].x), b = __bfloat162float(pr[p].y);
        const float re = __fsub_rn(__fmul_rn(a, cr), __fmul_rn(b, ci));
        const float im = __fadd_rn(__fmul_rn(a, ci), __fmul_rn(b, cr));
        pr[p].x = __float2bfloat16_rn(re);
        pr[p].y = __float2bfloat16_rn(im);
      }
    }
    *reinterpret_cast<uint4*>(dst + (static_cast<int64_t>(part) * heads + h) * S * head_dim +
                              local * head_dim + j * 8) = raw;
  }
}

// ---------------------------------------------------------------------------------------------
// 4. 2x2 merge + temporal mean pool
// ---------------------------------------------------------------------------------------------
__global__ void merge_pool_kernel(const bf16* __restrict__ h, const int64_t* __restrict__ meta,
                                  int n_img, int C, bf16* __restrict__ out) {
  const int64_t orow = blockIdx.x;
  __shared__ int s_img;
  if (threadIdx.x == 0) s_img = find_image(meta, n_img, 5, orow);
  __syncthreads();
  const int img = s_img;
  const int64_t in_off = meta_at(meta, img, 0);
  const int T = static_cast<int>(meta_at(meta, img, 1));
  const int gh = static_cast<int>(meta_at(meta, img, 2));
  const int gw = static_cast<int>(meta_at(meta, img, 3));
  const int nw = gw / 2;
  const int64_t local = orow - meta_at(meta, img, 5);
  const int ny = static_cast<int>(local / nw), nx = static_cast<int>(local % nw);
  const float inv_t = __fdiv_rn(1.f, static_cast<float>(T));
  const int vecs = C / 8;  // 8 bf16 (16 B) per item
  for (int it = threadIdx.x; it < 4 * vecs; it += blockDim.x) {
    const int k = it / vecs;  // (ky, kx) block, k = ky * 2 + kx
    const int v = it % vecs;
    const int ky = k >> 1, kx = k & 1;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int t = 0; t < T; ++t) {
      const int64_t src_row =
          in_off + (static_cast<int64_t>(t) * gh + (2 * ny + ky)) * gw + (2 * nx + kx);
      const uint4 raw = *reinterpret_cast<const uint4*>(h + src_row * C + v * 8);
      const bf16* e = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fadd_rn(acc[i], __bfloat162float(e[i]));
    }
    uint4 res;
    bf16* o = reinterpret_cast<bf16*>(&res);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16_rn(__fmul_rn(acc[i], inv_t));
    *reinterpret_cast<uint4*>(out + orow * 4 * C + k * C + v * 8) = res;
  }
}

void check_meta(const torch::Tensor& meta) {
  TORCH_CHECK(meta.is_cuda() && meta.scalar_type() == torch::kInt64 && meta.dim() == 2 &&
                  meta.size(1) == kMetaStride && meta.is_contiguous() && meta.size(0) > 0,
              "k31_moonvit: meta must be a contiguous CUDA int64 [N>0, 8] tensor");
}

void check_bf16(const torch::Tensor& t, const char* name, int dim) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == dim &&
                  t.is_contiguous(),
              "k31_moonvit: ", name, " must be a contiguous CUDA bf16 ", dim, "-D tensor");
}

}  // namespace

torch::Tensor k31_moonvit_patchify(torch::Tensor pix, torch::Tensor lut, torch::Tensor meta,
                                   int64_t total_rows) {
  TORCH_CHECK(pix.is_cuda() && pix.scalar_type() == torch::kUInt8 && pix.is_contiguous(),
              "k31_moonvit_patchify: pix must be a contiguous CUDA uint8 tensor");
  check_bf16(lut, "lut", 2);
  TORCH_CHECK(lut.size(0) == 3 && lut.size(1) == 256, "k31_moonvit_patchify: lut must be [3,256]");
  check_meta(meta);
  TORCH_CHECK(total_rows > 0, "k31_moonvit_patchify: total_rows must be positive");
  const c10::cuda::CUDAGuard guard(pix.device());
  auto out = torch::empty({total_rows, kPatchElems}, pix.options().dtype(torch::kBFloat16));
  patchify_kernel<<<static_cast<unsigned>(total_rows), 160, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
      pix.data_ptr<uint8_t>(), reinterpret_cast<const bf16*>(lut.data_ptr()),
      meta.data_ptr<int64_t>(), static_cast<int>(meta.size(0)),
      reinterpret_cast<bf16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor k31_moonvit_pos_add(torch::Tensor x, torch::Tensor table, torch::Tensor time_w,
                                  torch::Tensor meta, bool align_corners) {
  check_bf16(x, "x", 2);
  check_bf16(table, "table", 3);
  check_meta(meta);
  const int64_t C = x.size(1);
  TORCH_CHECK(C % 8 == 0, "k31_moonvit_pos_add: C must be divisible by 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(table.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(time_w.data_ptr()) % 16 == 0,
              "k31_moonvit_pos_add: x, table and time_w must be 16-byte aligned");
  TORCH_CHECK(table.size(2) == C, "k31_moonvit_pos_add: table channel mismatch");
  TORCH_CHECK(time_w.is_cuda() && time_w.scalar_type() == torch::kBFloat16 && time_w.dim() == 2 &&
                  time_w.is_contiguous() && time_w.size(1) == C,
              "k31_moonvit_pos_add: time_w must be a contiguous CUDA bf16 [Tn, C] tensor");
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty_like(x);
  if (x.size(0) == 0) return out;
  pos_add_kernel<<<static_cast<unsigned>(x.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const bf16*>(table.data_ptr()),
      reinterpret_cast<const bf16*>(time_w.data_ptr()), meta.data_ptr<int64_t>(),
      static_cast<int>(meta.size(0)), static_cast<int>(C), static_cast<int>(table.size(0)),
      static_cast<int>(table.size(1)), align_corners, reinterpret_cast<bf16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor k31_moonvit_rope2d(torch::Tensor qkv, torch::Tensor cos_x, torch::Tensor sin_x,
                                 torch::Tensor cos_y, torch::Tensor sin_y, torch::Tensor meta,
                                 int64_t heads, int64_t head_dim) {
  check_bf16(qkv, "qkv", 2);
  check_meta(meta);
  TORCH_CHECK(head_dim % 8 == 0 && heads > 0, "k31_moonvit_rope2d: head_dim must be divisible by 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "k31_moonvit_rope2d: qkv must be 16-byte aligned");
  TORCH_CHECK(qkv.size(1) == 3 * heads * head_dim, "k31_moonvit_rope2d: qkv width mismatch");
  for (const torch::Tensor* t : {&cos_x, &sin_x, &cos_y, &sin_y}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kFloat32 && t->dim() == 2 &&
                    t->is_contiguous() && t->size(1) == head_dim / 4,
                "k31_moonvit_rope2d: tables must be contiguous CUDA fp32 [M, head_dim/4]");
  }
  const c10::cuda::CUDAGuard guard(qkv.device());
  auto out = torch::empty_like(qkv);
  if (qkv.size(0) == 0) return out;
  rope2d_kernel<<<static_cast<unsigned>(qkv.size(0)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(qkv.data_ptr()), cos_x.data_ptr<float>(),
      sin_x.data_ptr<float>(), cos_y.data_ptr<float>(), sin_y.data_ptr<float>(),
      meta.data_ptr<int64_t>(), static_cast<int>(meta.size(0)), static_cast<int>(heads),
      static_cast<int>(head_dim), reinterpret_cast<bf16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor k31_moonvit_merge_pool(torch::Tensor h, torch::Tensor meta, int64_t total_out) {
  check_bf16(h, "h", 2);
  check_meta(meta);
  const int64_t C = h.size(1);
  TORCH_CHECK(C % 8 == 0, "k31_moonvit_merge_pool: C must be divisible by 8");
  TORCH_CHECK(total_out > 0, "k31_moonvit_merge_pool: total_out must be positive");
  const c10::cuda::CUDAGuard guard(h.device());
  auto out = torch::empty({total_out, 4 * C}, h.options());
  merge_pool_kernel<<<static_cast<unsigned>(total_out), 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(h.data_ptr()), meta.data_ptr<int64_t>(),
      static_cast<int>(meta.size(0)), static_cast<int>(C),
      reinterpret_cast<bf16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
