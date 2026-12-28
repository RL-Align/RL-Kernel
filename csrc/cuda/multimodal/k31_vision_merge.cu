// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 vision soft-token injection (RFC #924 item 59).
//
// The merge of KimiK3ForConditionalGeneration._merge_input_ids_with_image_features is a pure
// row permutation: every output row is a text row, a vision-feature row or a zero row (padding).
// Given a precomputed int32 map over the virtual source [text_rows ; vision_feats]:
//
//   forward : out[r]        = map[r] in [0, n_text)          ? text[map[r]]
//                           : map[r] in [n_text, n_text + F) ? feats[map[r] - n_text] : 0
//   backward: grad_text[i]  = inv_text[i] >= 0 ? grad_out[inv_text[i]] : 0   (same gather)
//             grad_feats[j] = inv_feat[j] >= 0 ? grad_out[inv_feat[j]] : 0
//
// (inv_* are the host-built inverse maps; the map must be injective, which the host wrapper
// verifies, so every source row has at most one output row and every grad row has exactly one
// writer.) One CTA owns one output row: no atomics, no cross-row order dependence, no
// scatter, the result is independent of grid shape. The data path is dtype-agnostic raw
// 16-byte copies, so it is byte-equal to masked_scatter / index_put / index_copy goldens.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>

namespace {

constexpr int kThreads = 128;
constexpr int kUnroll = 8;

__global__ void __launch_bounds__(kThreads)
    gather_rows_kernel(const uint4 *__restrict__ src_a, int64_t n_a,
                       const uint4 *__restrict__ src_b, int64_t n_b,
                       const int32_t *__restrict__ map, uint4 *__restrict__ out,
                       int64_t row_vec) {
    const int64_t r = blockIdx.x;
    const int64_t m = map[r];
    const uint4 *src = nullptr;
    if (m >= 0 && m < n_a) {
        src = src_a + m * row_vec;
    } else if (m >= n_a && m < n_a + n_b) {
        src = src_b + (m - n_a) * row_vec;
    }
    uint4 *dst = out + r * row_vec;
    if (src == nullptr) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int64_t i = threadIdx.x; i < row_vec; i += kThreads) __stcs(dst + i, z);
        return;
    }
    for (int64_t base = threadIdx.x; base < row_vec; base += int64_t(kUnroll) * kThreads) {
        uint4 v[kUnroll];
#pragma unroll
        for (int j = 0; j < kUnroll; ++j) {
            const int64_t i = base + int64_t(j) * kThreads;
            if (i < row_vec) v[j] = __ldcs(src + i);
        }
#pragma unroll
        for (int j = 0; j < kUnroll; ++j) {
            const int64_t i = base + int64_t(j) * kThreads;
            if (i < row_vec) __stcs(dst + i, v[j]);
        }
    }
}

int64_t check_rows(const at::Tensor &x, const char *name, int64_t *row_bytes) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), name, " must be a contiguous 2-D tensor");
    const int64_t rb = x.size(1) * x.element_size();
    TORCH_CHECK(rb % 16 == 0, name, " row bytes must be a multiple of 16, got ", rb);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, name, " must be 16B aligned");
    *row_bytes = rb;
    return x.size(0);
}

void check_map(const at::Tensor &map, const at::Tensor &like, const char *name) {
    TORCH_CHECK(map.is_cuda() && map.scalar_type() == at::kInt && map.dim() == 1 &&
                    map.is_contiguous() && map.device() == like.device(),
                name, " must be a contiguous CUDA int32 [R] tensor on the data device");
}

// out[r] = gather(map[r]) over [src_a ; src_b]; src_b may be empty.
torch::Tensor gather_rows(const at::Tensor &src_a, const at::Tensor *src_b,
                          const at::Tensor &map) {
    int64_t rb_a = 0;
    const int64_t n_a = check_rows(src_a, "source", &rb_a);
    int64_t n_b = 0;
    const void *pb = src_a.data_ptr();
    if (src_b != nullptr) {
        int64_t rb_b = 0;
        n_b = check_rows(*src_b, "vision_feats", &rb_b);
        TORCH_CHECK(src_b->scalar_type() == src_a.scalar_type() && rb_b == rb_a &&
                        src_b->device() == src_a.device(),
                    "text and vision rows must share dtype, hidden size and device "
                    "(no implicit cast)");
        pb = src_b->data_ptr();
    }
    check_map(map, src_a, "map");
    const int64_t R = map.size(0);
    torch::Tensor out = torch::empty({R, src_a.size(1)}, src_a.options());
    if (R == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    gather_rows_kernel<<<R, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src_a.data_ptr()), n_a,
        reinterpret_cast<const uint4 *>(pb), n_b, map.data_ptr<int32_t>(),
        reinterpret_cast<uint4 *>(out.data_ptr()), rb_a / 16);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

// text_rows [N, H], vision_feats [F, H], src_map int32 [R] over [text ; feats] (-1 = zero row).
torch::Tensor k31_vision_merge_forward(torch::Tensor text_rows, torch::Tensor vision_feats,
                                       torch::Tensor src_map) {
    c10::cuda::CUDAGuard guard(text_rows.device());
    return gather_rows(text_rows, &vision_feats, src_map);
}

// grad_out [R, H]; inv_text int32 [N], inv_feat int32 [F] (row of grad_out each source row
// received, -1 = none). Returns {grad_text [N, H], grad_feats [F, H]}.
std::vector<torch::Tensor> k31_vision_merge_backward(torch::Tensor grad_out,
                                                     torch::Tensor inv_text,
                                                     torch::Tensor inv_feat) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    torch::Tensor gt = gather_rows(grad_out, nullptr, inv_text);
    torch::Tensor gf = gather_rows(grad_out, nullptr, inv_feat);
    return {gt, gf};
}
