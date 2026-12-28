// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 rank-ordered balanced tree over 2, 4, 8, 16 or 32 BF16 tensors: the bits of
// ``fixed_tree_reference`` in rl_engine/integrations/common/kimi_k31_strict_math.py.
//
//   level = [bf16(fp32(level[i]) + fp32(level[i + 1])) for i = 0, 2, ...]   until one is left
//
// Every node rounds to BF16. Elementwise: a value depends on its own P inputs only. With ``live``
// (one int32 on the device) only the rows before it are added up, the rest is left unwritten.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#if defined(__USE_FAST_MATH__)
#error "k31_fixed_tree.cu needs IEEE FP32 math; do not build with --use_fast_math"
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kPerThread = 16;  // elements a thread adds up in one CTA
constexpr int kMaxParts = 32;

struct Parts {
  const __nv_bfloat16* p[kMaxParts];
};

template <int P>
__global__ void __launch_bounds__(kThreads)
k31_fixed_tree_kernel(Parts in, __nv_bfloat16* __restrict__ out, int64_t n, int64_t cols,
                      const int32_t* live) {
  if (live != nullptr) n = min(n, static_cast<int64_t>(*live) * cols);
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kThreads * kPerThread + threadIdx.x;
  for (int j = 0; j < kPerThread; ++j) {
    const int64_t i = first + static_cast<int64_t>(j) * kThreads;
    if (i >= n) return;
    float a[P];
#pragma unroll
    for (int k = 0; k < P; ++k) a[k] = __bfloat162float(in.p[k][i]);
#pragma unroll
    for (int m = P / 2; m >= 1; m >>= 1) {
#pragma unroll
      for (int k = 0; k < m; ++k) {
        a[k] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(a[2 * k], a[2 * k + 1])));
      }
    }
    out[i] = __float2bfloat16_rn(a[0]);  // exact: a[0] is a BF16 value
  }
}

}  // namespace

torch::Tensor k31_fixed_tree_cuda(std::vector<torch::Tensor> parts,
                                  std::optional<torch::Tensor> live) {
  const size_t count = parts.size();
  TORCH_CHECK(count == 2 || count == 4 || count == 8 || count == 16 || count == 32,
              "k31_fixed_tree: 2, 4, 8, 16 or 32 parts, got ", count);
  Parts in{};
  for (size_t k = 0; k < count; ++k) {
    TORCH_CHECK(parts[k].is_cuda() && parts[k].device() == parts[0].device() &&
                    parts[k].scalar_type() == torch::kBFloat16 &&
                    parts[k].sizes() == parts[0].sizes(),
                "k31_fixed_tree: parts must be CUDA BF16 tensors of one shape on one device");
    parts[k] = parts[k].contiguous();
    in.p[k] = reinterpret_cast<const __nv_bfloat16*>(parts[k].data_ptr<at::BFloat16>());
  }
  TORCH_CHECK(!live.has_value() || (live->device() == parts[0].device() && live->numel() == 1 &&
                                    live->scalar_type() == torch::kInt32 && parts[0].dim() > 0),
              "k31_fixed_tree: live must be one int32 on the device of the parts");
  auto out = torch::empty(parts[0].sizes(), parts[0].options());
  const int64_t n = out.numel();
  if (n == 0) return out;
  const int64_t per_cta = static_cast<int64_t>(kThreads) * kPerThread;
  const int64_t ctas = (n + per_cta - 1) / per_cta;
  TORCH_CHECK(ctas <= INT32_MAX, "k31_fixed_tree: launch grid is too large");
  const auto kernel = count == 2    ? k31_fixed_tree_kernel<2>
                      : count == 4  ? k31_fixed_tree_kernel<4>
                      : count == 8  ? k31_fixed_tree_kernel<8>
                      : count == 16 ? k31_fixed_tree_kernel<16>
                                    : k31_fixed_tree_kernel<32>;
  kernel<<<static_cast<unsigned int>(ctas), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      in, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n, n / out.size(0),
      live.has_value() ? live->data_ptr<int32_t>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
