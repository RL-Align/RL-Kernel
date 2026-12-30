// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Cached-algorithm cuBLASLt path for the strict `cublaslt_nosplitk` GEMM backend.
//
// `torch.mm(mat1, mat2)` with the cuBLASLt BLAS preference builds five cuBLASLt
// descriptors and runs `cublasLtMatmulAlgoGetHeuristic` on every call
// (aten/src/ATen/cuda/CUDABlas.cpp, `bgemm_internal_cublaslt`). For the many
// small per-expert GEMMs of a MoE layer that host work dominates. This op issues
// the same cuBLASLt call -- same transposes, leading dimensions, descriptors,
// preference attributes, heuristic query and alpha/beta, from the same loaded
// libcublasLt and a workspace of the same size -- but keeps the descriptors and
// the returned algorithm per (device, problem, operand alignment, reduction mask,
// workspace size). The heuristic is a pure function of those inputs, so the
// cached algorithm is the one torch would pick and the bits are the same.
// Token counts vary per batch, so a long run keeps meeting new problems: the cache
// holds a fixed number of plans and drops the least recently used one. A dropped
// plan is only built again, from the same inputs, so the limit cannot change bits.
//
// It also keeps its own cuBLASLt handle (per thread and device) and its own
// workspace (per device and stream) instead of asking torch for them on every
// call. In torch 2.10-2.12, `getCurrentCUDABlasLtHandle()` is the cuBLAS handle,
// whose getter calls `getChosenWorkspaceSize()`, which re-parses
// CUBLAS_WORKSPACE_CONFIG with a new std::regex on every call (torch 2.13 caches
// it). Under the strict contract that costs ~30 us per getter on H100, and the
// op called two getters per GEMM. A cuBLASLt handle carries no math state, and
// the workspace has the size torch would use, so the bits do not change.
//
// The argument mapping mirrors torch 2.10-2.13 `cublasCommonArgs` and
// `_cublasAdjustLdLevel3` for a contiguous result, so the forward `a @ w.T`, the
// input gradient `dY @ W` and the weight gradient `dY.T @ X` all take this path.
// Covered: BF16 in and out, 2-D, non-empty, both inputs non-overlapping and dense
// (contiguous or a transposed contiguous view), no SM carveout, no tunable ops.
// Anything else goes to `at::mm`, which is the reference path itself.

#include <torch/extension.h>

#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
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

struct GemmArgs {
  // cuBLAS column-major problem, exactly as torch passes it to bgemm_internal_cublaslt.
  bool transa, transb;
  int64_t m, n, k, lda, ldb, ldc;
};

struct PlanKey {
  int device;
  GemmArgs g;
  uint32_t align_a, align_b, align_c;
  uint32_t mask;  // 0xffffffff = no reduction-scheme preference set
  uint64_t workspace;
  bool fake_n;

  auto tied() const {
    return std::tie(device, g.transa, g.transb, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, align_a,
                    align_b, align_c, mask, workspace, fake_n);
  }
  bool operator==(const PlanKey& o) const { return tied() == o.tied(); }
};

struct PlanKeyHash {
  size_t operator()(const PlanKey& key) const {
    size_t h = 0;
    auto mix = [&h](uint64_t v) {
      h ^= std::hash<uint64_t>()(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(key.device));
    mix((static_cast<uint64_t>(key.g.transa) << 1) | static_cast<uint64_t>(key.g.transb));
    mix(static_cast<uint64_t>(key.g.m));
    mix(static_cast<uint64_t>(key.g.n));
    mix(static_cast<uint64_t>(key.g.k));
    mix(static_cast<uint64_t>(key.g.lda));
    mix(static_cast<uint64_t>(key.g.ldb));
    mix(static_cast<uint64_t>(key.g.ldc));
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

// Plans in order of last use, most recent first. Every method needs plan_mutex().
// Dropping a plan while its GEMM is queued or captured in a CUDA graph is safe:
// cuBLASLt reads the descriptors and the algorithm only during the call, and a
// thread that is still in the call holds its own shared_ptr.
class PlanCache {
 public:
  std::shared_ptr<Plan> find(const PlanKey& key) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      return nullptr;
    }
    plans_.splice(plans_.begin(), plans_, it->second);
    return it->second->second;
  }

  // Keeps the plan already there if another thread built the same one first.
  std::shared_ptr<Plan> insert(const PlanKey& key, std::shared_ptr<Plan> plan) {
    if (auto present = find(key)) {
      return present;
    }
    plans_.emplace_front(key, plan);
    index_.emplace(key, plans_.begin());
    trim();
    return plan;
  }

  void set_limit(size_t limit) {
    limit_ = limit;
    trim();
  }

  void clear() {
    index_.clear();
    plans_.clear();
  }

  size_t limit() const { return limit_; }
  size_t size() const { return plans_.size(); }

 private:
  using Entry = std::pair<PlanKey, std::shared_ptr<Plan>>;

  void trim() {
    while (plans_.size() > limit_) {
      index_.erase(plans_.back().first);
      plans_.pop_back();
    }
  }

  // One token count needs about a dozen plans (forward and both gradients of each
  // projection), and every layer reuses them, so this covers hundreds of recent
  // token counts in a few MB of host memory.
  size_t limit_ = 4096;
  std::list<Entry> plans_;
  std::unordered_map<PlanKey, std::list<Entry>::iterator, PlanKeyHash> index_;
};

PlanCache& plan_cache() {
  // Leaked on purpose: destroying cuBLASLt descriptors after the CUDA context is
  // gone at interpreter exit is unsafe.
  static auto* cache = new PlanCache();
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

// torch's CuBlasLtMatrixLayout(type, rows, cols, ld, t): created as (t ? cols : rows, t ? rows : cols, ld).
cublasLtMatrixLayout_t make_layout(int64_t rows, int64_t cols, int64_t ld, bool t) {
  cublasLtMatrixLayout_t layout = nullptr;
  RLK_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layout, CUDA_R_16BF, t ? cols : rows,
                                                t ? rows : cols, ld));
  return layout;
}

std::shared_ptr<Plan> build_plan(const PlanKey& key, cublasLtHandle_t handle) {
  const GemmArgs& g = key.g;
  auto plan = std::make_shared<Plan>();
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t opa = g.transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opb = g.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
  RLK_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
  plan->a = make_layout(g.m, g.k, g.lda, g.transa);  // torch: Adesc(abType, m, k, lda, opa == T)
  plan->b = make_layout(g.k, g.n, g.ldb, g.transb);  // torch: Bdesc(abType, k, n, ldb, opb == T)
  plan->c = make_layout(g.m, g.n, g.ldc, false);     // torch: Cdesc(cType, m, n, ldc)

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
    cublasLtMatrixLayout_t fake_b = make_layout(g.k, 2, g.ldb, g.transb);
    cublasLtMatrixLayout_t fake_c = make_layout(g.m, 2, g.ldc, false);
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

// Own cuBLASLt handle per (thread, device), from a pool like torch's: a thread takes
// a free handle (or creates one) on first use and returns it when the thread exits,
// so the number of handles is bounded by the peak number of threads. Pooled handles
// are never destroyed (no cuBLASLt calls after the CUDA context is gone at exit).
std::mutex& resource_mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}
int64_t owned_handles = 0;

std::unordered_map<int, std::vector<cublasLtHandle_t>>& free_handles() {
  static auto* pool = new std::unordered_map<int, std::vector<cublasLtHandle_t>>();
  return *pool;
}

struct ThreadHandles {
  std::unordered_map<int, cublasLtHandle_t> by_device;
  ~ThreadHandles() {
    std::lock_guard<std::mutex> lock(resource_mutex());
    for (const auto& entry : by_device) {
      free_handles()[entry.first].push_back(entry.second);
    }
  }
};

cublasLtHandle_t owned_lt_handle(int device) {
  thread_local ThreadHandles handles;
  auto it = handles.by_device.find(device);
  if (it != handles.by_device.end()) {
    return it->second;
  }
  cublasLtHandle_t handle = nullptr;
  {
    std::lock_guard<std::mutex> lock(resource_mutex());
    auto& pool = free_handles()[device];
    if (!pool.empty()) {
      handle = pool.back();
      pool.pop_back();
    }
  }
  if (handle == nullptr) {
    RLK_CUBLASLT_CHECK(cublasLtCreate(&handle));
    std::lock_guard<std::mutex> lock(resource_mutex());
    ++owned_handles;
  }
  handles.by_device.emplace(device, handle);
  return handle;
}

// Own workspace per (device, stream), of the size torch's cuBLASLt path uses. Kept
// for the life of the process: kernels already queued on the stream may still use it.
// Allocated from the caching allocator, so a first call during CUDA-graph capture
// takes it from the graph's pool, and the pointer stays valid because it is held here.
struct StreamKeyHash {
  size_t operator()(const std::pair<int, cudaStream_t>& key) const {
    return std::hash<uintptr_t>()(reinterpret_cast<uintptr_t>(key.second)) ^
           (std::hash<int>()(key.first) << 1);
  }
};

std::unordered_map<std::pair<int, cudaStream_t>, at::DataPtr, StreamKeyHash>& workspaces() {
  static auto* map = new std::unordered_map<std::pair<int, cudaStream_t>, at::DataPtr, StreamKeyHash>();
  return *map;
}

void* owned_workspace(int device, cudaStream_t stream, size_t size) {
  if (size == 0) {
    return nullptr;
  }
  const auto key = std::make_pair(device, stream);
  std::lock_guard<std::mutex> lock(resource_mutex());
  auto& map = workspaces();
  auto it = map.find(key);
  if (it == map.end()) {
    it = map.emplace(key, c10::cuda::CUDACachingAllocator::get()->allocate(size)).first;
  }
  return it->second.get();
}

bool context_allows_cached_path() {
  return at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublaslt &&
         !at::globalContext()._SMCarveout_EXPERIMENTAL().has_value() &&
         !at::cuda::tunable::getTuningContext()->IsTunableOpEnabled();
}

// torch _cublasAdjustLdLevel3.
void adjust_ld_level3(GemmArgs& g) {
  if (g.n <= 1) g.ldc = std::max<int64_t>(g.m, 1);
  if (g.transa) {
    if (g.m <= 1) g.lda = std::max<int64_t>(g.k, 1);
  } else {
    if (g.k <= 1) g.lda = std::max<int64_t>(g.m, 1);
  }
  if (g.transb) {
    if (g.k <= 1) g.ldb = std::max<int64_t>(g.n, 1);
  } else {
    if (g.n <= 1) g.ldb = std::max<int64_t>(g.k, 1);
  }
}

// torch cublasCommonArgs(mat1, mat2, result) for a contiguous result (transpose_result
// = true) and dense, non-conjugate inputs: operand A is mat2, operand B is mat1.
GemmArgs mirror_common_args(const torch::Tensor& mat1, const torch::Tensor& mat2,
                            const torch::Tensor& result) {
  GemmArgs g{};
  g.transa = !mat2.is_contiguous();
  g.transb = !mat1.is_contiguous();
  g.m = mat2.size(1);
  g.k = mat2.size(0);
  g.n = mat1.size(0);
  g.lda = mat2.stride(g.transa ? 1 : 0);
  g.ldb = mat1.stride(g.transb ? 1 : 0);
  g.ldc = result.stride(0);
  adjust_ld_level3(g);
  return g;
}

bool operands_apply(const torch::Tensor& mat1, const torch::Tensor& mat2) {
  return mat1.is_cuda() && mat2.is_cuda() && mat1.scalar_type() == at::kBFloat16 &&
         mat2.scalar_type() == at::kBFloat16 && mat1.dim() == 2 && mat2.dim() == 2 &&
         mat1.size(1) == mat2.size(0) && mat1.numel() > 0 && mat2.numel() > 0 &&
         mat1.get_device() == mat2.get_device() && mat1.is_non_overlapping_and_dense() &&
         mat2.is_non_overlapping_and_dense() && !mat1.is_conj() && !mat2.is_conj();
}

bool out_applies(const torch::Tensor& out, const torch::Tensor& mat1, const torch::Tensor& mat2) {
  return out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 &&
         out.size(0) == mat1.size(0) && out.size(1) == mat2.size(1) && out.is_contiguous() &&
         out.get_device() == mat1.get_device();
}

torch::Tensor reference_mm(const torch::Tensor& mat1, const torch::Tensor& mat2,
                           const std::optional<torch::Tensor>& out) {
  return out.has_value() ? at::mm_out(const_cast<torch::Tensor&>(*out), mat1, mat2)
                         : at::mm(mat1, mat2);
}

}  // namespace

torch::Tensor det_gemm_cublaslt_cached_mm(torch::Tensor mat1, torch::Tensor mat2,
                                          std::optional<torch::Tensor> out) {
  if (!context_allows_cached_path() || !operands_apply(mat1, mat2) ||
      (out.has_value() && !out_applies(*out, mat1, mat2))) {
    // Reference path: exactly what the strict backend called before this op.
    return reference_mm(mat1, mat2, out);
  }
  const c10::cuda::CUDAGuard guard(mat1.device());
  torch::Tensor c =
      out.has_value() ? *out : at::empty({mat1.size(0), mat2.size(1)}, mat1.options());

  const uint32_t mask = bf16_reduction_mask();
  const GemmArgs g = mirror_common_args(mat1, mat2, c);
  const bool fake_n = mask == static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE) && g.n == 1 &&
                      at::cuda::getCurrentDeviceProperties()->major >= 10;
  const PlanKey key{mat1.get_device(),
                    g,
                    pointer_alignment(mat2.const_data_ptr()),
                    pointer_alignment(mat1.const_data_ptr()),
                    pointer_alignment(c.const_data_ptr()),
                    mask,
                    static_cast<uint64_t>(lt_workspace_size()),
                    fake_n};

  const int device = static_cast<int>(mat1.get_device());
  cublasLtHandle_t handle = owned_lt_handle(device);
  std::shared_ptr<Plan> plan;
  {
    std::lock_guard<std::mutex> lock(plan_mutex());
    plan = plan_cache().find(key);
    if (plan) {
      ++cached_hits;
    }
  }
  if (!plan) {
    auto built = build_plan(key, handle);
    std::lock_guard<std::mutex> lock(plan_mutex());
    ++cached_heuristic_calls;
    plan = plan_cache().insert(key, std::move(built));
  }
  if (!plan->found) {
    // torch falls back to cublasGemmEx when cuBLASLt has no algorithm; so do we.
    return reference_mm(mat1, mat2, out);
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
  const size_t workspace_size = lt_workspace_size();
  void* workspace = owned_workspace(device, stream, workspace_size);
  TORCH_CHECK(workspace_size == 0 || workspace != nullptr,
              "OOM trying to allocate workspace for cublaslt");
  RLK_CUBLASLT_CHECK(cublasLtMatmul(handle, plan->op, &alpha, mat2.const_data_ptr(), plan->a,
                                    mat1.const_data_ptr(), plan->b, &beta, c.data_ptr(), plan->c,
                                    c.data_ptr(), plan->c, &plan->algo, workspace, workspace_size,
                                    stream));
  return c;
}

torch::Tensor det_gemm_cublaslt_cached(torch::Tensor a, torch::Tensor weight,
                                       std::optional<torch::Tensor> out) {
  return det_gemm_cublaslt_cached_mm(a, weight.t(), out);
}

std::vector<int64_t> det_gemm_cublaslt_cache_stats() {
  std::lock_guard<std::mutex> lock(plan_mutex());
  return {static_cast<int64_t>(plan_cache().size()), static_cast<int64_t>(cached_heuristic_calls),
          static_cast<int64_t>(cached_hits)};
}

std::vector<int64_t> det_gemm_cublaslt_resources() {
  // [own cuBLASLt handles created, of those free in the pool, own workspaces (device, stream)].
  std::lock_guard<std::mutex> lock(resource_mutex());
  int64_t free = 0;
  for (const auto& entry : free_handles()) {
    free += static_cast<int64_t>(entry.second.size());
  }
  return {owned_handles, free, static_cast<int64_t>(workspaces().size())};
}

int64_t det_gemm_cublaslt_cache_set_limit(int64_t limit) {
  TORCH_CHECK(limit >= 1, "the cached det_gemm plan limit must be at least 1, got ", limit);
  std::lock_guard<std::mutex> lock(plan_mutex());
  const auto previous = static_cast<int64_t>(plan_cache().limit());
  plan_cache().set_limit(static_cast<size_t>(limit));
  return previous;
}

void det_gemm_cublaslt_cache_clear() {
  std::lock_guard<std::mutex> lock(plan_mutex());
  plan_cache().clear();
  cached_heuristic_calls = 0;
  cached_hits = 0;
}
