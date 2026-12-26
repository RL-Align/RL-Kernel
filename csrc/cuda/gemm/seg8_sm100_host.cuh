// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Host side of the SM100 seg8 kernel template (seg8_sm100.cuh): operand checks, TMA maps, the
// schedule (never changes a byte) and the launch. Every *_sm100.cu that includes it is compiled only
// by KERNEL_ALIGN_SM100=1 builds (build_tools/extensions.py), for sm_100a.

#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "seg8_sm100.cuh"

namespace seg8s {

inline void encode_map(CUtensorMap *m, const void *ptr, int64_t rows, int64_t cols, int64_t pitch,
                       int box_cols, int box_rows, bool f32, CUtensorMapL2promotion promo) {
  const uint64_t esz = f32 ? 4 : 2;
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(pitch) * esz};
  cuuint32_t box[2] = {static_cast<cuuint32_t>(box_cols), static_cast<cuuint32_t>(box_rows)};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      m, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
      const_cast<void *>(ptr), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_sm100: cuTensorMapEncodeTiled failed (", int(r), ")");
}

// Output [rows, cols] row-major, stored in boxes of 128 rows x 128 bytes.
inline CUtensorMap out_map(void *ptr, int64_t rows, int64_t cols, bool f32, int64_t pitch = 0) {
  if (pitch == 0) pitch = cols;
  TORCH_CHECK(pitch * (f32 ? 4 : 2) % 16 == 0 && reinterpret_cast<uintptr_t>(ptr) % 16 == 0,
              "seg8_sm100: output rows must be 16-byte aligned");
  CUtensorMap m;
  encode_map(&m, ptr, rows, cols, pitch, f32 ? 32 : 64, kBM, f32, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  return m;
}

// Ticket array of `stream` on `dev`: the first kTicketSlots streams get one each; -1 = none left
// (the caller then folds whole trees inside one CTA: same bytes).
inline int ticket_slot(int dev, cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  static std::mutex mu;
  static cudaStream_t streams[kMaxDevices][seg8::kTicketSlots];
  static int used[kMaxDevices] = {};
  if (dev < 0 || dev >= kMaxDevices) return -1;
  const std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < used[dev]; ++i)
    if (streams[dev][i] == stream) return i;
  if (used[dev] == seg8::kTicketSlots) return -1;
  streams[dev][used[dev]] = stream;
  return used[dev]++;
}

struct Launch {
  const char *op;
  Maps maps{};
  Params p{};
  int segments, sms = 0, dev, a_rows = kBoxN;
  c10::TensorOptions options;
  int cg = 1;
  at::Tensor part, spill;  // workspaces; stream-ordered release by the caching allocator

  // 2-D BF16 operand with unit column stride -> TMA map of 64 x 64 boxes.
  void operand(CUtensorMap *m, const torch::Tensor &t, const char *name, int box_rows = kBoxN) const {
    TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.scalar_type() == at::kBFloat16 &&
                    t.dim() == 2,
                op, ": ", name, " must be a 2-D BF16 tensor on the device of the other operand");
    const int64_t pitch = t.size(0) > 1 ? t.stride(0) : (t.size(1) + 7) / 8 * 8;
    TORCH_CHECK((t.size(1) <= 1 || t.stride(1) == 1) && pitch >= t.size(1), op, ": ", name,
                " must have unit column stride");
    TORCH_CHECK(pitch % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, op, ": ",
                name, " rows must be 16-byte aligned");
    encode_map(m, t.data_ptr(), t.size(0), t.size(1), pitch, kBoxN, box_rows, false,
               CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  }

  Launch(const char *name, const torch::Tensor &a, const torch::Tensor &w, int64_t segs, bool a_mn,
         bool b_mn, int64_t k_total, Fold fold = Fold::kTree)
      : op(name), segments(static_cast<int>(segs)), dev(a.is_cuda() ? a.get_device() : -1) {
    TORCH_CHECK(dev >= 0, op, ": CUDA tensors only");
    int major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    TORCH_CHECK(major == 10, "seg8_fp32_sm100.v1 is scoped to SM100 (Blackwell); device is sm_",
                major, "x");
    TORCH_CHECK(a.dim() == 2 && w.dim() == 2, op, ": 2-D operands only");
    TORCH_CHECK(!a_mn || b_mn, op, ": an MN-major A needs an MN-major w");
    const int64_t K = a.size(a_mn ? 0 : 1), M = a.size(a_mn ? 1 : 0), N = w.size(b_mn ? 1 : 0);
    TORCH_CHECK(w.size(b_mn ? 0 : 1) == K, op, ": K mismatch");
    TORCH_CHECK(segs == 1 || segs == 2 || segs == 4 || segs == 8 ||
                    (fold == Fold::kChain && segs > 0 && segs < (1 << 24)),
                op, ": segments must be 1, 2, 4 or 8");
    if (k_total == 0) k_total = K;
    TORCH_CHECK(K > 0 && k_total >= K && k_total % segs == 0 && (k_total / segs) % kBK == 0, op,
                ": K = ", k_total, " must split into ", segs, " segments that are multiples of 64");
    TORCH_CHECK(N > 0 && (N % 8 == 0 || segs == 1) && M < (int64_t(1) << 31) - 256 &&
                    N < (int64_t(1) << 31) - 256,
                op, ": N must be a positive multiple of 8");
    p.M = static_cast<int>(M);
    p.N = p.n_live = static_cast<int>(N);
    p.n_step = kBN;
    p.n_mid = kLaneN;
    p.n_half = kBoxN;
    // Few rows (decode): one short A box; the tile rows it leaves out are never stored.
    a_rows = a_mn || M > kBoxN ? kBoxN : static_cast<int>((M + 7) / 8 * 8);
    p.a_boxes = M > kBoxN ? 2 : 1;
    p.a_bytes = a_rows * kBK * 2;
    p.seg_tiles = static_cast<int>(k_total / segs / kBK);
    p.a_mn = a_mn;
    p.b_mn = b_mn;
    p.scale = 1.0f;
    p.fold = fold;
    options = a.options();
    if (M == 0) return;
    operand(&maps.a, a, "a", a_mn ? kBoxN : a_rows);
    operand(&maps.b, w, "w");
  }

  // Lane boxes = 64 columns of the first half of N | the matching 64 columns of the second half.
  void split() {
    p.n_live = p.N / 2;
    p.n_step = kLaneN;
    p.n_mid = kBoxN;
    p.n_half = p.N / 2;
  }

  void lora(const torch::Tensor &la, const torch::Tensor &lb, bool lb_mn, int64_t slices,
            float scale) {
    const int64_t r = la.size(1) / std::max<int64_t>(slices, 1), ns = p.N / slices;
    TORCH_CHECK((slices == 1 || slices == 2) && la.dim() == 2 && la.size(0) == p.M &&
                    la.size(1) == slices * r && r >= 8 && r <= kBK && r % 8 == 0 &&
                    p.N % slices == 0 && (slices == 1 || ns % kBN == 0),
                op, ": la must be [M, slices * r] with r <= 64 and 256-aligned slices");
    TORCH_CHECK(lb.dim() == 2 && lb.size(lb_mn ? 1 : 0) == p.N && lb.size(lb_mn ? 0 : 1) == r, op,
                ": lb must hold N x r");
    for (int64_t i = 0; i < slices; ++i) operand(&maps.la[i], la.narrow(1, i * r, r), "la", a_rows);
    operand(&maps.lb, lb, "lb");
    p.lora = true;
    p.lb_mn = lb_mn;
    p.lora_ns = static_cast<int>(slices == 1 ? int64_t(1) << 30 : ns);
    p.scale = scale;
  }

  // Schedule only: the pair (cta_group, segments per CTA) with the smallest estimated time.
  void schedule(int64_t per_cta, int64_t cta_group) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    p.n_tiles = (p.n_live + p.n_step - 1) / p.n_step;
    const bool chain = p.fold == Fold::kChain;
    TORCH_CHECK(per_cta >= 0 && per_cta <= segments && (chain || (per_cta & (per_cta - 1)) == 0), op,
                ": per_cta must be 0 (auto) or a power of two up to segments");
    TORCH_CHECK(cta_group >= 0 && cta_group <= 2, op, ": cta_group must be 0 (auto), 1 or 2");
    TORCH_CHECK(cta_group != 2 || per_cta == 0 || per_cta == segments, op,
                ": cta_group 2 folds whole trees");
    int64_t best = -1;
    int slot = -2;
    for (int g = 1; g <= 2; ++g) {
      if (cta_group != 0 && g != cta_group) continue;
      const int64_t mt = (p.M + g * kBM - 1) / (g * kBM), tiles = mt * p.n_tiles;
      for (int c = segments; c >= (chain ? segments : 1); c /= 2) {
        if (per_cta != 0 && c != per_cta) continue;
        if (c < segments) {
          if (g == 2 || tiles > seg8::kTicketTiles) continue;
          if (slot == -2) slot = ticket_slot(dev, at::cuda::getCurrentCUDAStream());
          if (slot < 0) continue;
        }
        // Cycles: k-tiles at the MMA rate (cta_group 1 is bound by its 48 KB of loads), one
        // tensor-memory hand-off per item, and the workspace fold of a split tile.
        const int64_t items = tiles * (segments / c), waves = (items + sms / g - 1) / (sms / g);
        if (per_cta == 0 && c < segments && items > sms && p.M > 8) continue;
        const int64_t kt = static_cast<int64_t>(c) * p.seg_tiles + (p.lora ? 1 : 0);
        const int64_t rate = g == 2 ? 520 : p.a_boxes == 1 ? 540 : 640;
        const int64_t cost = waves * (kt * rate + 2000) + (c < segments ? 4000 : 0);
        if (best < 0 || cost < best) {
          best = cost;
          cg = g;
          p.cnt = c;
          p.m_tiles = static_cast<int>(mt);
        }
      }
    }
    // A split tree needs a free ticket slot: without one the call folds whole trees (same bytes).
    if (best < 0 && per_cta != 0) return schedule(0, cta_group);
    p.ticket_slot = std::max(slot, 0);
    p.z_count = segments / p.cnt;
    p.total_work = p.m_tiles * p.n_tiles * p.z_count;
    // One work item per CTA when a tile has several subtrees (the fold reuses the operand stages);
    // else a persistent grid of at most one CTA per SM.
    p.stride = p.z_count > 1 ? p.total_work : std::min(p.total_work, std::max(1, sms / cg));
    if (p.z_count > 1) {
      part = torch::empty({p.z_count, p.M, p.N}, options.dtype(at::kFloat));
      p.part = part.data_ptr<float>();
    }
    if (p.cnt == 8 && p.fold == Fold::kTree) {
      spill = torch::empty({static_cast<int64_t>(p.stride) * cg, kSpillFloats},
                           options.dtype(at::kFloat));
      p.spill = spill.data_ptr<float>();
    }
  }
};

// Internal linkage: nvcc gives every translation unit its own stub of a kernel template, so
// `configured` must not be merged across units by the linker.
template <int CG, class Epi> static void launch(const Launch &l, const Epi &epi) {
  auto kernel = seg8_sm100_kernel<CG, Epi>;
  static bool configured[64] = {};
  if (l.dev >= 64 || !configured[l.dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSmemBytes + Epi::kSmem));
    if (l.dev < 64) configured[l.dev] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(l.p.stride * CG), 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = kSmemBytes + Epi::kSmem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CG;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, l.maps, epi, l.p));
}

template <class Epi> static void run(const Launch &l, const Epi &epi) {
  if (l.cg == 1) launch<1>(l, epi);
  else launch<2>(l, epi);
}

}  // namespace seg8s
