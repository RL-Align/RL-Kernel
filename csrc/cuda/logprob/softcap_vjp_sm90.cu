// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Muse soft-capped LM-head backward, SM90 scope: the BF16 softcap forward recompute and the
// fused dz / softcap VJP of one vocabulary tile, as plain CUDA (no tensor cores).
//
// Contract lm-head-softcap-logprob-bf16-target-excluded-v3 (SM90 scope), elementwise part.
// These kernels keep the bytes of the PyTorch BF16 chain the shared backward ran per tile:
//   z  = (((p * multiplier) / cap).tanh()) * cap   on BF16 tensors with Python scalars,
//   dz = -exp(float(z) - lse[r]); dz[r, target[r]] = target_grad[r]; dz *= g[r]; bf16(dz),
//   dx = autograd VJP of z (MulBackward, MulBackward, TanhBackward, DivBackward, MulBackward).
// Every PyTorch op there is one FP32 operation followed by one BF16 store (torch 2.7.0 sm_90
// SASS: the scalar ops are AUnary/BUnary MulFunctor<float>; a divide by a CPU scalar is a multiply
// by the FP32 reciprocal 1.0f / float(cap) taken on the host; tanh_backward is
// bf16(a * bf16(1 - bf16(b * b))) with no FFMA; tanh and exp are the precise tanhf / expf).
// So each step here is an explicit __fmul_rn / __fsub_rn with an explicit __float2bfloat16_rn
// store, so nothing is contracted, and tanhf / expf are the same precise library calls. A fast-math
// build would change tanhf / expf and flush subnormals: it is refused at run time.
//
// softcap_z_bf16: z = bf16(bf16(tanhf(bf16(bf16(p * mult) * inv_cap))) * cap); p contiguous or a
// row-pitched 2-D view read in place (no copy of a cached-projection slice), z contiguous.
// softcap_dz_vjp_bf16, per element (r, c) of the [rows, Vt] tile at vocabulary offset v0:
//   e = expf(float(z) - lse[r]); dz = (c == target[r] - v0) ? target_grad[r] : -e;
//   dzb = bf16(dz * g[r]); s3 recomputed from p as above;
//   g3 = bf16(dzb * cap); sq = bf16(s3 * s3); om = bf16(1 - sq); g2 = bf16(g3 * om);
//   g1 = bf16(g2 * inv_cap); dx = bf16(g1 * mult).
// It writes dx [rows, Vt] (for dHidden) and, optionally, dx_t [Vt, rows] (K-major dW operand of
// softcap_dw_wgmma_sm90) through a 64 x 64 shared-memory transpose. Token columns of dx_t past
// `rows` up to the next multiple of 8 receive +0 (the dW kernel never reads them).
// Graph-capturable: no host syncs, no allocation besides the z output.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int kZThreads = 256;
constexpr int kTile = 64;        // VJP CTA tile: 64 token rows x 64 vocabulary columns
constexpr int kVjpThreads = 256; // two 8-column chunks per thread in the row-major phase

__device__ __forceinline__ float bf16_store(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t bf16_bits(float x) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x)));
}

// BF16 -> FP32 is exact (bit shift), NaN payloads included, like float(c10::BFloat16).
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float bf16_load(const __nv_bfloat16 *ptr) {
    return __bfloat162float(*ptr);
}

// tanh output of the softcap with its three BF16 stores (s1 = *mult, s2 = /cap, s3 = tanh).
__device__ __forceinline__ float softcap_s3(float p, float mult, float inv_cap) {
    const float s1 = bf16_store(__fmul_rn(p, mult));
    const float s2 = bf16_store(__fmul_rn(s1, inv_cap));
    return bf16_store(tanhf(s2));
}

__device__ __forceinline__ float softcap_z(float p, float mult, float inv_cap, float cap) {
    return __fmul_rn(softcap_s3(p, mult, inv_cap), cap); // caller stores BF16
}

struct RowScalars {
    float lse;
    float g;
    float tgrad;
    int tcol; // target column inside this tile, or -1
};

// dz of the target-excluded logprob for one element, then the 4-op softcap VJP.
__device__ __forceinline__ float vjp_element(float p, float zf, const RowScalars &rs,
                                             bool is_target, float mult, float inv_cap,
                                             float cap) {
    const float e = expf(__fsub_rn(zf, rs.lse));
    float dz = is_target ? rs.tgrad : -e;
    dz = __fmul_rn(dz, rs.g);
    const float dzb = bf16_store(dz);
    const float s3 = softcap_s3(p, mult, inv_cap);
    const float g3 = bf16_store(__fmul_rn(dzb, cap));
    const float sq = bf16_store(__fmul_rn(s3, s3));
    const float om = bf16_store(__fsub_rn(1.0f, sq));
    const float g2 = bf16_store(__fmul_rn(g3, om));
    const float g1 = bf16_store(__fmul_rn(g2, inv_cap));
    return __fmul_rn(g1, mult); // caller stores BF16
}

// ---- z ------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kZThreads)
    softcap_z_bf16_vec_kernel(const uint4 *__restrict__ p, uint4 *__restrict__ z, int64_t n_vec,
                              float mult, float inv_cap, float cap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kZThreads + threadIdx.x;
    if (i >= n_vec)
        return;
    const uint4 v = p[i];
    const uint32_t in[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = bf16_bits(softcap_z(bf16_lo(in[k]), mult, inv_cap, cap));
        const uint32_t hi = bf16_bits(softcap_z(bf16_hi(in[k]), mult, inv_cap, cap));
        out[k] = lo | (hi << 16);
    }
    z[i] = make_uint4(out[0], out[1], out[2], out[3]);
}

__global__ void __launch_bounds__(kZThreads)
    softcap_z_bf16_scalar_kernel(const __nv_bfloat16 *__restrict__ p, __nv_bfloat16 *__restrict__ z,
                                 int64_t begin, int64_t numel, float mult, float inv_cap,
                                 float cap) {
    const int64_t i = begin + static_cast<int64_t>(blockIdx.x) * kZThreads + threadIdx.x;
    if (i >= numel)
        return;
    z[i] = __float2bfloat16_rn(softcap_z(bf16_load(p + i), mult, inv_cap, cap));
}

// Row-pitched 2-D projection view [rows, cols] (unit column stride, row pitch ld_p; e.g. a
// vocabulary tile of the cached [N, V] projection), z contiguous [rows, cols]. The grid walks
// blocks_per_row CTAs per row, so no 64-bit division is needed. Vec: cols, ld_p multiples of 8,
// 16-byte bases.
__global__ void __launch_bounds__(kZThreads)
    softcap_z_bf16_pitched_vec_kernel(const uint4 *__restrict__ p, int64_t ld_p_vec,
                                      uint4 *__restrict__ z, int64_t row_vec,
                                      unsigned blocks_per_row, float mult, float inv_cap,
                                      float cap) {
    const unsigned r = blockIdx.x / blocks_per_row;
    const int64_t c =
        static_cast<int64_t>(blockIdx.x - r * blocks_per_row) * kZThreads + threadIdx.x;
    if (c >= row_vec)
        return;
    const uint4 v = p[static_cast<int64_t>(r) * ld_p_vec + c];
    const uint32_t in[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = bf16_bits(softcap_z(bf16_lo(in[k]), mult, inv_cap, cap));
        const uint32_t hi = bf16_bits(softcap_z(bf16_hi(in[k]), mult, inv_cap, cap));
        out[k] = lo | (hi << 16);
    }
    z[static_cast<int64_t>(r) * row_vec + c] = make_uint4(out[0], out[1], out[2], out[3]);
}

__global__ void __launch_bounds__(kZThreads)
    softcap_z_bf16_pitched_scalar_kernel(const __nv_bfloat16 *__restrict__ p, int64_t ld_p,
                                         __nv_bfloat16 *__restrict__ z, int64_t cols,
                                         unsigned blocks_per_row, float mult, float inv_cap,
                                         float cap) {
    const unsigned r = blockIdx.x / blocks_per_row;
    const int64_t c =
        static_cast<int64_t>(blockIdx.x - r * blocks_per_row) * kZThreads + threadIdx.x;
    if (c >= cols)
        return;
    z[static_cast<int64_t>(r) * cols + c] = __float2bfloat16_rn(
        softcap_z(bf16_load(p + static_cast<int64_t>(r) * ld_p + c), mult, inv_cap, cap));
}

// ---- dz + VJP -----------------------------------------------------------------------------------

// kVec: Vt and the p / z / dx row pitches are multiples of 8 elements and the bases are 16-byte
// aligned, so every 8-column chunk is either entirely inside the tile or entirely outside it.
template <bool kVec, bool kTranspose>
__global__ void __launch_bounds__(kVjpThreads)
    softcap_dz_vjp_bf16_kernel(const __nv_bfloat16 *__restrict__ p, int64_t ld_p,
                               const __nv_bfloat16 *__restrict__ z, int64_t ld_z,
                               const float *__restrict__ lse, const float *__restrict__ g,
                               const int64_t *__restrict__ target,
                               const float *__restrict__ target_grad, int64_t v0, int rows, int vt,
                               int col_tiles, float mult, float inv_cap, float cap,
                               __nv_bfloat16 *__restrict__ dx, int64_t ld_dx,
                               __nv_bfloat16 *__restrict__ dx_t, int64_t ld_t) {
    // 64 token rows x 64 BF16 columns as 32-bit words; the 16-byte chunk q of row r is stored at
    // chunk q ^ ((r >> 3) & 7), so both the row-major 16-byte writes and the column-pair reads of
    // the transpose phase are free of bank conflicts.
    __shared__ __align__(16) uint32_t tile[kTile * kTile / 2];
    const int t = threadIdx.x;
    const int ct = static_cast<int>(blockIdx.x % static_cast<unsigned>(col_tiles));
    const int rt = static_cast<int>(blockIdx.x / static_cast<unsigned>(col_tiles));
    const int r0 = rt * kTile;
    const int c0 = ct * kTile;
    const int q = t & 7; // 8-column chunk of the row-major phase

    // Row-major phase: rows (t >> 3) and (t >> 3) + 32 of the tile, columns q*8 .. q*8+7.
    RowScalars rs[2];
    bool row_ok[2];
    uint4 pv[2], zv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int r = r0 + (t >> 3) + 32 * j;
        row_ok[j] = r < rows;
        rs[j] = RowScalars{0.0f, 0.0f, 0.0f, -1};
        pv[j] = make_uint4(0u, 0u, 0u, 0u);
        zv[j] = make_uint4(0u, 0u, 0u, 0u);
        if (row_ok[j]) {
            const int64_t local = target[r] - v0;
            rs[j].lse = lse[r];
            rs[j].g = g[r];
            rs[j].tgrad = target_grad[r];
            rs[j].tcol = (local >= 0 && local < vt) ? static_cast<int>(local) : -1;
            if (kVec && c0 + q * 8 < vt) {
                pv[j] = *reinterpret_cast<const uint4 *>(p + static_cast<int64_t>(r) * ld_p + c0 +
                                                         q * 8);
                zv[j] = *reinterpret_cast<const uint4 *>(z + static_cast<int64_t>(r) * ld_z + c0 +
                                                         q * 8);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int lr = (t >> 3) + 32 * j;
        const int r = r0 + lr;
        const int cb = c0 + q * 8;
        uint32_t out[4] = {0u, 0u, 0u, 0u}; // +0 for rows / columns outside the tile
        if (kVec) {
            if (row_ok[j] && cb < vt) {
                const uint32_t pw[4] = {pv[j].x, pv[j].y, pv[j].z, pv[j].w};
                const uint32_t zw[4] = {zv[j].x, zv[j].y, zv[j].z, zv[j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c = cb + 2 * k;
                    const uint32_t lo = bf16_bits(vjp_element(bf16_lo(pw[k]), bf16_lo(zw[k]), rs[j],
                                                              c == rs[j].tcol, mult, inv_cap, cap));
                    const uint32_t hi =
                        bf16_bits(vjp_element(bf16_hi(pw[k]), bf16_hi(zw[k]), rs[j],
                                              c + 1 == rs[j].tcol, mult, inv_cap, cap));
                    out[k] = lo | (hi << 16);
                }
                *reinterpret_cast<uint4 *>(dx + static_cast<int64_t>(r) * ld_dx + cb) =
                    make_uint4(out[0], out[1], out[2], out[3]);
            }
        } else if (row_ok[j]) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int c = cb + e;
                if (c < vt) {
                    const float pf = bf16_load(p + static_cast<int64_t>(r) * ld_p + c);
                    const float zf = bf16_load(z + static_cast<int64_t>(r) * ld_z + c);
                    const __nv_bfloat16 d = __float2bfloat16_rn(
                        vjp_element(pf, zf, rs[j], c == rs[j].tcol, mult, inv_cap, cap));
                    dx[static_cast<int64_t>(r) * ld_dx + c] = d;
                    out[e >> 1] |= static_cast<uint32_t>(__bfloat16_as_ushort(d)) << (16 * (e & 1));
                }
            }
        }
        if (kTranspose) {
            const int slot = q ^ ((lr >> 3) & 7);
            reinterpret_cast<uint4 *>(tile)[lr * 8 + slot] =
                make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
    if (!kTranspose)
        return;
    __syncthreads();

    // Transpose phase: thread = (token chunk h of 8 rows, column pair cp); a warp covers 4 column
    // pairs x all 8 chunks, so each 16-byte store instruction writes 4 full 128-byte row segments.
    const int h = t & 7;
    const int cp = t >> 3;
    const int c = c0 + 2 * cp;
    const int tok = r0 + h * 8;
    if (tok >= rows) // the chunk holding the last real token still gets written (with +0 pads)
        return;
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lr = h * 8 + i;
        w[i] = tile[lr * 32 + ((((cp >> 2) ^ h) & 7) << 2) + (cp & 3)];
    }
    uint32_t a[4], b[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        a[k] = __byte_perm(w[2 * k], w[2 * k + 1], 0x5410); // column c: low halves
        b[k] = __byte_perm(w[2 * k], w[2 * k + 1], 0x7632); // column c + 1: high halves
    }
    if (c < vt)
        *reinterpret_cast<uint4 *>(dx_t + static_cast<int64_t>(c) * ld_t + tok) =
            make_uint4(a[0], a[1], a[2], a[3]);
    if (c + 1 < vt)
        *reinterpret_cast<uint4 *>(dx_t + static_cast<int64_t>(c + 1) * ld_t + tok) =
            make_uint4(b[0], b[1], b[2], b[3]);
}

void check_precise_build() {
#if defined(RL_KERNEL_USE_FAST_MATH)
    TORCH_CHECK(false, "softcap VJP kernels were built with fast math; rebuild with "
                       "KERNEL_ALIGN_USE_FAST_MATH=0");
#endif
}

void check_bf16_cuda(const torch::Tensor &t, const char *name, const torch::Device &device) {
    TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be a CUDA tensor on ", device);
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
}

bool aligned16(const void *ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; }

} // namespace

// z = model softcap of the BF16 projection p, with the PyTorch chain's BF16 stores. p is either
// contiguous (any shape) or a 2-D [rows, cols] view with unit column stride and a row pitch
// >= cols (a vocabulary tile of the cached [N, V] projection, read in place). z is contiguous.
torch::Tensor softcap_z_bf16(torch::Tensor p, double multiplier, double cap) {
    check_precise_build();
    TORCH_CHECK(p.is_cuda(), "softcap_z_bf16 expects a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(p.device());
    check_bf16_cuda(p, "p", p.device());
    const bool pitched = !p.is_contiguous();
    TORCH_CHECK(!pitched || (p.dim() == 2 && p.stride(1) == 1 && p.stride(0) >= p.size(1)),
                "softcap_z_bf16 expects a contiguous projection or a 2-D view with unit column "
                "stride and non-overlapping rows");
    // The PyTorch scalar ops take the Python floats as FP32 (MulFunctor<float>), and divide by a
    // CPU scalar as a multiply by its FP32 reciprocal computed on the host.
    const float mult = static_cast<float>(multiplier);
    const float cap_f = static_cast<float>(cap);
    const float inv_cap = 1.0f / cap_f;
    auto z = torch::empty(p.sizes(), p.options().memory_format(at::MemoryFormat::Contiguous));
    const int64_t numel = p.numel();
    if (numel == 0)
        return z;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (pitched) {
        const int64_t rows = p.size(0);
        const int64_t cols = p.size(1);
        const int64_t ld = p.stride(0);
        const auto *pp = reinterpret_cast<const __nv_bfloat16 *>(p.data_ptr<at::BFloat16>());
        auto *zp = reinterpret_cast<__nv_bfloat16 *>(z.data_ptr<at::BFloat16>());
        const bool vec = cols % 8 == 0 && ld % 8 == 0 && aligned16(pp) && aligned16(zp);
        const int64_t per_row = vec ? cols / 8 : cols;
        const int64_t bpr = (per_row + kZThreads - 1) / kZThreads;
        TORCH_CHECK(bpr * rows <= INT_MAX, "softcap_z_bf16 grid too large");
        const unsigned blocks = static_cast<unsigned>(bpr * rows);
        if (vec) {
            softcap_z_bf16_pitched_vec_kernel<<<blocks, kZThreads, 0, stream>>>(
                reinterpret_cast<const uint4 *>(pp), ld / 8, reinterpret_cast<uint4 *>(zp),
                per_row, static_cast<unsigned>(bpr), mult, inv_cap, cap_f);
        } else {
            softcap_z_bf16_pitched_scalar_kernel<<<blocks, kZThreads, 0, stream>>>(
                pp, ld, zp, cols, static_cast<unsigned>(bpr), mult, inv_cap, cap_f);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return z;
    }
    const auto *pp = reinterpret_cast<const __nv_bfloat16 *>(p.data_ptr<at::BFloat16>());
    auto *zp = reinterpret_cast<__nv_bfloat16 *>(z.data_ptr<at::BFloat16>());
    int64_t done = 0;
    if (aligned16(pp) && aligned16(zp)) {
        const int64_t n_vec = numel / 8;
        if (n_vec > 0) {
            const int64_t blocks = (n_vec + kZThreads - 1) / kZThreads;
            TORCH_CHECK(blocks <= INT_MAX, "softcap_z_bf16 grid too large");
            softcap_z_bf16_vec_kernel<<<static_cast<unsigned>(blocks), kZThreads, 0, stream>>>(
                reinterpret_cast<const uint4 *>(pp), reinterpret_cast<uint4 *>(zp), n_vec, mult,
                inv_cap, cap_f);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        done = n_vec * 8;
    }
    if (done < numel) {
        const int64_t blocks = (numel - done + kZThreads - 1) / kZThreads;
        TORCH_CHECK(blocks <= INT_MAX, "softcap_z_bf16 grid too large");
        softcap_z_bf16_scalar_kernel<<<static_cast<unsigned>(blocks), kZThreads, 0, stream>>>(
            pp, zp, done, numel, mult, inv_cap, cap_f);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return z;
}

// Fused dz + softcap VJP of one vocabulary tile [rows, Vt] at vocabulary offset v0.
// p, z: [rows, Vt] BF16 (unit column stride); lse, g, target_grad: [rows] FP32; target: [rows]
// int64 (global ids; ids outside [v0, v0 + Vt) own no column here). dx: [rows, Vt] BF16 output.
// dx_t (optional): [>= Vt, >= round_up(rows, 8)] BF16, unit column stride, row pitch a multiple of
// 8 elements, 16-byte aligned; receives dx^T in its first Vt rows.
torch::Tensor softcap_dz_vjp_bf16(torch::Tensor p, torch::Tensor z, torch::Tensor lse,
                                  torch::Tensor g, torch::Tensor target, torch::Tensor target_grad,
                                  int64_t v0, double multiplier, double cap, torch::Tensor dx,
                                  c10::optional<torch::Tensor> dx_t) {
    check_precise_build();
    TORCH_CHECK(p.is_cuda(), "softcap_dz_vjp_bf16 expects CUDA tensors");
    const auto device = p.device();
    c10::cuda::CUDAGuard device_guard(device);
    check_bf16_cuda(p, "p", device);
    check_bf16_cuda(z, "z", device);
    check_bf16_cuda(dx, "dx", device);
    TORCH_CHECK(p.dim() == 2 && z.sizes() == p.sizes() && dx.sizes() == p.sizes(),
                "p, z and dx must be [rows, Vt] tensors of one shape");
    const int64_t rows = p.size(0);
    const int64_t vt = p.size(1);
    for (const auto *pair : {&lse, &g, &target_grad}) {
        TORCH_CHECK(pair->is_cuda() && pair->device() == device &&
                        pair->scalar_type() == at::kFloat && pair->dim() == 1 &&
                        pair->size(0) == rows && pair->is_contiguous(),
                    "lse, g and target_grad must be contiguous FP32 [rows] on the tile device");
    }
    TORCH_CHECK(target.is_cuda() && target.device() == device &&
                    target.scalar_type() == at::kLong && target.dim() == 1 &&
                    target.size(0) == rows && target.is_contiguous(),
                "target must be a contiguous int64 [rows] tensor on the tile device");
    TORCH_CHECK(rows <= INT_MAX - kTile && vt <= INT_MAX - kTile, "softcap VJP tile too large");
    if (rows == 0 || vt == 0)
        return dx;
    TORCH_CHECK(p.stride(1) == 1 && z.stride(1) == 1 && dx.stride(1) == 1,
                "p, z and dx must have a unit column stride");
    TORCH_CHECK(rows == 1 || (p.stride(0) >= vt && z.stride(0) >= vt && dx.stride(0) >= vt),
                "p, z and dx rows must not overlap");
    const bool transpose = dx_t.has_value() && dx_t->defined();
    __nv_bfloat16 *dxt_ptr = nullptr;
    int64_t ld_t = 0;
    if (transpose) {
        const auto &dt = *dx_t;
        check_bf16_cuda(dt, "dx_t", device);
        TORCH_CHECK(dt.dim() == 2 && dt.stride(1) == 1, "dx_t must be 2-D with unit token stride");
        TORCH_CHECK(dt.size(0) >= vt && dt.size(1) >= (rows + 7) / 8 * 8,
                    "dx_t must hold [Vt, round_up(rows, 8)]");
        TORCH_CHECK(dt.stride(0) % 8 == 0 && aligned16(dt.data_ptr()),
                    "dx_t needs a 16-byte row pitch and a 16-byte-aligned base");
        dxt_ptr = reinterpret_cast<__nv_bfloat16 *>(dt.data_ptr<at::BFloat16>());
        ld_t = dt.stride(0);
    }
    const float mult = static_cast<float>(multiplier);
    const float cap_f = static_cast<float>(cap);
    const float inv_cap = 1.0f / cap_f;

    const auto *pp = reinterpret_cast<const __nv_bfloat16 *>(p.data_ptr<at::BFloat16>());
    const auto *zp = reinterpret_cast<const __nv_bfloat16 *>(z.data_ptr<at::BFloat16>());
    auto *dxp = reinterpret_cast<__nv_bfloat16 *>(dx.data_ptr<at::BFloat16>());
    const bool vec = vt % 8 == 0 && p.stride(0) % 8 == 0 && z.stride(0) % 8 == 0 &&
                     dx.stride(0) % 8 == 0 && aligned16(pp) && aligned16(zp) && aligned16(dxp);
    const int64_t col_tiles = (vt + kTile - 1) / kTile;
    const int64_t row_tiles = (rows + kTile - 1) / kTile;
    const int64_t blocks = col_tiles * row_tiles;
    TORCH_CHECK(blocks <= INT_MAX, "softcap VJP grid too large");
    auto kernel = vec ? (transpose ? softcap_dz_vjp_bf16_kernel<true, true>
                                   : softcap_dz_vjp_bf16_kernel<true, false>)
                      : (transpose ? softcap_dz_vjp_bf16_kernel<false, true>
                                   : softcap_dz_vjp_bf16_kernel<false, false>);
    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<static_cast<unsigned>(blocks), kVjpThreads, 0, stream>>>(
        pp, p.stride(0), zp, z.stride(0), lse.data_ptr<float>(), g.data_ptr<float>(),
        target.data_ptr<int64_t>(), target_grad.data_ptr<float>(), v0, static_cast<int>(rows),
        static_cast<int>(vt), static_cast<int>(col_tiles), mult, inv_cap, cap_f, dxp, dx.stride(0),
        dxt_ptr, ld_t);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}
