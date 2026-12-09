// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Cached-algorithm cuBLASLt path for the strict `cublaslt_nosplitk` GEMM backend.
//
// `torch.mm(a, w.t())` with the cuBLASLt BLAS preference builds five cuBLASLt
// descriptors and runs `cublasLtMatmulAlgoGetHeuristic` on every call
// (aten/src/ATen/cuda/CUDABlas.cpp, `bgemm_internal_cublaslt`). For the many
// small per-expert GEMMs of a MoE layer that host work dominates. This op issues
// the same cuBLASLt call -- same descriptors, preference attributes, heuristic
// query and alpha/beta, from the same loaded libcublasLt and the same torch
// handle and workspace -- but keeps the descriptors and the returned algorithm
// per (device, shape, operand alignment, reduction mask, workspace size). The
// heuristic is a pure function of those inputs, so the cached algorithm is the
// one torch would pick and the bits are the same.
//
// Only the plain row-major case is handled: `a` [M, K] and `weight` [N, K] both
// contiguous, M >= 1, N > 1, K > 1, BF16 in and out, no SM carveout, no tunable
// ops. Anything else goes to `at::mm`, which is the reference path itself.

#include <torch/extension.h>

#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace {

#define RLK_CUBLASLT_CHECK(expr)                                                  \
  do {                                                                            \
    cublasStatus_t rlk_status_ = (expr);                                          \
    TORCH_CHECK(rlk_status_ == CUBLAS_STATUS_SUCCESS, #expr " failed with status ", \
                static_cast<int>(rlk_status_));                                   \
  } while (0)

uint32_t pointer_alignment(const void* ptr) {
  // Same rule as torch's _getAlignment: largest power of two <= 256 dividing ptr.
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  uint32_t alignment = 256;
  while (address % alignment) {
    alignment /= 2;
  }
  return alignment;
}

struct PlanKey {
  int device;
  int64_t m, n, k;  // cuBLAS column-major problem: m = N, n = M, k = K
  uint32_t align_a, align_b, align_c;
  uint32_t mask;  // 0xffffffff = no reduction-scheme preference set
  uint64_t workspace;
  bool fake_n;

  bool operator==(const PlanKey& o) const {
    return std::tie(device, m, n, k, align_a, align_b, align_c, mask, workspace, fake_n) ==
           std::tie(o.device, o.m, o.n, o.k, o.align_a, o.align_b, o.align_c, o.mask, o.workspace,
                    o.fake_n);
  }
};

struct PlanKeyHash {
  size_t operator()(const PlanKey& key) const {
    size_t h = std::hash<int64_t>()(key.m);
    auto mix = [&h](uint64_t v) { h ^= std::hash<uint64_t>()(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(static_cast<uint64_t>(key.device));
    mix(static_cast<uint64_t>(key.n));
    mix(static_cast<uint64_t>(key.k));
    mix((static_cast<uint64_t>(key.align_a) << 32) | key.align_b);
    mix((static_cast<uint64_t>(key.align_c) << 32) | key.mask);
    mix(key.workspace);
    mix(static_cast<uint64_t>(key.fake_n));
    return h;
  }
};

struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool found = false;

  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

std::mutex& plan_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<PlanKey, std::shared_ptr<Plan>, PlanKeyHash>& plan_cache() {
  // Leaked on purpose: destroying cuBLASLt descriptors after the CUDA context is
  // gone at interpreter exit is unsafe.
  static auto* cache = new std::unordered_map<PlanKey, std::shared_ptr<Plan>, PlanKeyHash>();
  return *cache;
}

uint64_t cached_heuristic_calls = 0;
uint64_t cached_hits = 0;

uint32_t bf16_reduction_mask() {
  // Mirrors bgemm_internal_cublaslt for BF16.
  const auto option = at::globalContext().allowBF16ReductionCuBLAS();
  if (option == at::CuBLASReductionOption::AllowReducedPrecisionWithSplitK) {
    return 0xffffffffu;
  }
  return option == at::CuBLASReductionOption::DisallowReducedPrecisionAllowSplitK
             ? static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE |
                                     CUBLASLT_REDUCTION_SCHEME_NONE)
             : static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
}

std::shared_ptr<Plan> build_plan(const PlanKey& key, cublasLtHandle_t handle) {
  auto plan = std::make_shared<Plan>();
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t opa = CUBLAS_OP_T;
  const cublasOperation_t opb = CUBLAS_OP_N;
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
  // torch: Adesc(abType, m, k, lda, transposed) -> layout (k, m, lda); lda = K.
  RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16BF, key.k, key.m, key.k));
  // torch: Bdesc(abType, k, n, ldb) -> layout (k, n, ldb); ldb = K.
  RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16BF, key.k, key.n, key.k));
  // torch: Cdesc(cType, m, n, ldc); ldc = N.
  RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_16BF, key.m, key.n, key.m));

  cublasLtMatmulPreference_t pref = nullptr;
  RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  std::unique_ptr<cublasLtMatmulPreferenceOpaque_t, decltype(&cublasLtMatmulPreferenceDestroy)> pref_guard(
      pref, &cublasLtMatmulPreferenceDestroy);
  if (key.mask != 0xffffffffu) {
    RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &key.mask, sizeof(key.mask)));
  }
  RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &key.align_a, sizeof(key.align_a)));
  RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &key.align_b, sizeof(key.align_b)));
  RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &key.align_c, sizeof(key.align_c)));
  const size_t workspace = static_cast<size_t>(key.workspace);
  RLK_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)));

  cublasLtMatmulHeuristicResult_t result{};
  int returned = 0;
  if (key.fake_n) {
    // torch on Blackwell+ with split-K disallowed and n == 1: query with n = 2 so
    // cuBLASLt does not pick a GEMV kernel.
    cublasLtMatrixLayout_t fake_b = nullptr;
    cublasLtMatrixLayout_t fake_c = nullptr;
    RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&fake_b, CUDA_R_16BF, key.k, 2, key.k));
    RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&fake_c, CUDA_R_16BF, key.m, 2, key.m));
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        handle, plan->op, plan->a, fake_b, fake_c, fake_c, pref, 1, &result, &returned);
    cublasLtMatrixLayoutDestroy(fake_c);
    cublasLtMatrixLayoutDestroy(fake_b);
    RLK_CUBLASLT_CHECK(status);
  } else {
    RLK_CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle, plan->op, plan->a, plan->b, plan->c, plan->c, pref, 1, &result, &returned));
  }
  plan->found = returned > 0;
  if (plan->found) {
    plan->algo = result.algo;
  }
  return plan;
}

size_t lt_workspace_size() {
  // CUBLASLT_WORKSPACE_SIZE is a process-start contract (see det_gemm.py).
  static const size_t size = at::cuda::getCUDABlasLtWorkspaceSize();
  return size;
}

bool cached_path_applies(const torch::Tensor& a, const torch::Tensor& weight) {
  return a.is_cuda() && weight.is_cuda() && a.scalar_type() == at::kBFloat16 &&
         weight.scalar_type() == at::kBFloat16 && a.dim() == 2 && weight.dim() == 2 &&
         a.size(1) == weight.size(1) && a.size(0) >= 1 && weight.size(0) > 1 && a.size(1) > 1 &&
         a.is_contiguous() && weight.is_contiguous() && a.get_device() == weight.get_device() &&
         at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublaslt &&
         !at::globalContext()._SMCarveout_EXPERIMENTAL().has_value() &&
         !at::cuda::tunable::getTuningContext()->IsTunableOpEnabled();
}

}  // namespace

torch::Tensor det_gemm_cublaslt_cached(torch::Tensor a, torch::Tensor weight,
                                       std::optional<torch::Tensor> out) {
  if (!cached_path_applies(a, weight) ||
      (out.has_value() && (!out->is_contiguous() || out->scalar_type() != at::kBFloat16 ||
                           out->dim() != 2 || out->size(0) != a.size(0) ||
                           out->size(1) != weight.size(0) || out->get_device() != a.get_device()))) {
    // Reference path: exactly what the strict backend called before this op.
    return out.has_value() ? at::mm_out(*out, a, weight.t()) : at::mm(a, weight.t());
  }
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = weight.size(0);
  torch::Tensor c = out.has_value() ? *out : at::empty({M, N}, a.options());

  const uint32_t mask = bf16_reduction_mask();
  const bool fake_n = mask == static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE) && M == 1 &&
                      at::cuda::getCurrentDeviceProperties()->major >= 10;
  const PlanKey key{a.get_device(),
                    N,
                    M,
                    K,
                    pointer_alignment(weight.const_data_ptr()),
                    pointer_alignment(a.const_data_ptr()),
                    pointer_alignment(c.const_data_ptr()),
                    mask,
                    static_cast<uint64_t>(lt_workspace_size()),
                    fake_n};

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  std::shared_ptr<Plan> plan;
  {
    std::lock_guard<std::mutex> lock(plan_mutex());
    auto& cache = plan_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      plan = it->second;
      ++cached_hits;
    }
  }
  if (!plan) {
    auto built = build_plan(key, handle);
    std::lock_guard<std::mutex> lock(plan_mutex());
    ++cached_heuristic_calls;
    plan = plan_cache().emplace(key, std::move(built)).first->second;
  }
  if (!plan->found) {
    // torch falls back to cublasGemmEx when cuBLASLt has no algorithm; so do we.
    return out.has_value() ? at::mm_out(*out, a, weight.t()) : at::mm(a, weight.t());
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  void* workspace = at::cuda::getCUDABlasLtWorkspace();
  TORCH_CHECK(workspace != nullptr, "OOM trying to allocate workspace for cublaslt");
  RLK_CUBLASLT_CHECK(cublasLtMatmul(handle, plan->op, &alpha, weight.const_data_ptr(), plan->a,
                                    a.const_data_ptr(), plan->b, &beta, c.data_ptr(), plan->c,
                                    c.data_ptr(), plan->c, &plan->algo, workspace,
                                    lt_workspace_size(), at::cuda::getCurrentCUDAStream()));
  return c;
}

std::vector<int64_t> det_gemm_cublaslt_cache_stats() {
  std::lock_guard<std::mutex> lock(plan_mutex());
  return {static_cast<int64_t>(plan_cache().size()), static_cast<int64_t>(cached_heuristic_calls),
          static_cast<int64_t>(cached_hits)};
}

void det_gemm_cublaslt_cache_clear() {
  std::lock_guard<std::mutex> lock(plan_mutex());
  plan_cache().clear();
  cached_heuristic_calls = 0;
  cached_hits = 0;
}
