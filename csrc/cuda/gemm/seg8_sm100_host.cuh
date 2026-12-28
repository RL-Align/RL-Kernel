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
#include <type_traits>
#include <utility>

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
inline OutMap out_map(void *ptr, int64_t rows, int64_t cols, bool f32, int64_t pitch = 0) {
  if (pitch == 0) pitch = cols;
  TORCH_CHECK(pitch * (f32 ? 4 : 2) % 16 == 0 && reinterpret_cast<uintptr_t>(ptr) % 16 == 0,
              "seg8_sm100: output rows must be 16-byte aligned");
  const int64_t esz = f32 ? 4 : 2;
  OutMap m{{}, static_cast<uint8_t *>(ptr), pitch * esz, cols * esz};
  encode_map(&m.map, ptr, rows, cols, pitch, f32 ? 32 : 64, kBM, f32, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  return m;
}

// True while the caller of this thread promises that no kernel in flight writes a w (or LoRA B)
// operand: a dependent stream kernel then reads its first boxes of w before the previous kernel ends.
inline bool &constant_weights() {
  static thread_local bool on = false;
  return on;
}

struct Launch {
  const char *op;
  Maps maps{};
  Params p{};
  Cuts cuts{};
  int segments, sms = 0, dev, a_rows = kBoxN;
  c10::TensorOptions options;
  int cg = 1;
  at::Tensor whole, part, spill;  // workspaces; stream-ordered release by the caching allocator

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
    p.mma_n = kBN;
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

  // One tile narrower than 256 columns: the MMA computes the live columns only. Columns past N are
  // then undefined in the epilogue, so only for epilogues that treat columns independently.
  void narrow() {
    if (p.N < kBN && p.n_step == kBN) p.mma_n = (p.N + 7) / 8 * 8;
  }

  // Schedule only: whole tiles (cta_group 1 or 2) or runs of segments (the stream kernel),
  // whichever is estimated faster. per_cta: 0 = auto, `segments` = whole tiles, less = that many
  // segments per CTA of the stream kernel.
  void schedule(int64_t per_cta, int64_t cta_group, bool lane_epilogue = false) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    p.n_tiles = (p.n_live + p.n_step - 1) / p.n_step;
    const bool chain = p.fold == Fold::kChain;
    TORCH_CHECK(per_cta >= 0 && per_cta <= segments && (chain || (per_cta & (per_cta - 1)) == 0), op,
                ": per_cta must be 0 (auto) or a power of two up to segments");
    TORCH_CHECK(cta_group >= 0 && cta_group <= 2, op, ": cta_group must be 0 (auto), 1 or 2");
    TORCH_CHECK(cta_group != 2 || per_cta == 0 || per_cta == segments, op,
                ": cta_group 2 folds whole trees");
    p.cnt = segments;
    const int halves = (p.n_live + p.n_mid - 1) / p.n_mid;  // 128-column lane halves
    double best = -1;
    // Cycles, fitted to B200 timings: `waves` tiles of `kt` k-tiles each, slower when all SMs read.
    for (int g = 1; g <= 2; ++g) {
      if ((cta_group != 0 && g != cta_group) || (per_cta != 0 && per_cta != segments)) continue;
      const int64_t mt = (p.M + g * kBM - 1) / (g * kBM), tiles = mt * p.n_tiles;
      const int64_t slots = std::max(1, sms / g), waves = (tiles + slots - 1) / slots;
      const double kt = static_cast<double>(segments) * p.seg_tiles + (p.lora ? 1 : 0);
      const double busy = static_cast<double>(std::min(tiles, slots)) / slots;
      const double cost = waves * (kt * (g == 2 ? 600 + 260 * busy : 700 + 350 * busy) + 2000);
      if (best < 0 || cost < best) {
        best = cost;
        cg = g;
        p.m_tiles = static_cast<int>(mt);
      }
    }
    if (!chain && cta_group != 2 && (per_cta != segments || segments == 1 || p.M <= kStrRows)) {
      const int rows = p.M <= kBoxN ? kBoxN : kStrRows;
      const int64_t mt = (p.M + rows - 1) / rows, items = mt * halves * segments;
      TORCH_CHECK(items < (int64_t(1) << 31), op, ": too many work items");
      // Up to 128 rows it streams w at the memory bandwidth; more rows read w again per row tile.
      const double cost = p.M <= kStrRows ? -1 : 850.0 * items / sms * p.seg_tiles + 8000;
      if (sms <= kMaxCuts && (best < 0 || cost < best))
        stream_schedule(items, rows, per_cta, lane_epilogue);
    }
    if (p.stream) return;
    if (best < 0) return schedule(segments, cta_group, lane_epilogue);  // too many SMs for the cut table
    if (cg == 2) p.mma_n = kBN;
    p.b_boxes = cg == 2 ? kBBoxes<2> : (p.mma_n + kBoxN - 1) / kBoxN;
    p.total_work = p.m_tiles * p.n_tiles;
    p.stride = std::min(p.total_work, std::max(1, sms / cg));  // persistent: at most one per SM
    if (p.cnt == 8 && p.fold == Fold::kTree) {
      spill = torch::empty({static_cast<int64_t>(p.stride) * cg, kSpillFloats},
                           options.dtype(at::kFloat));
      p.spill = spill.data_ptr<float>();
    }
  }

  // Whole trees of a split w on evenly spread output columns (seg8_sm100_column_kernel), if they fit.
  bool columns(const torch::Tensor &w) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int64_t width = (p.n_live + int64_t(8) * sms - 1) / (int64_t(8) * sms) * 8;
    // Very few rows store so few partial sums that the runs are faster.
    if (p.M <= 8 || p.M > kBoxN || p.a_mn || p.b_mn || p.lora || p.fold != Fold::kTree || segments != 8 ||
        p.n_live % 8 != 0 || p.n_half != p.n_live || 2 * p.n_live != p.N || width > kColWidth ||
        width * sms * 32 > int64_t(p.n_live) * 33)  // one SM has over 3% more than the mean
      return false;
    p.cnt = segments;
    p.width = static_cast<int>(width);
    p.stride = static_cast<int>((p.n_live + width - 1) / width);
    operand(&maps.b, w, "w", p.width);
    return true;
  }

  // `items` in runs of `chunk` (0: one run per SM), and the trees that the run boundaries cut.
  void stream_schedule(int64_t items, int rows, int64_t chunk, bool lane_epilogue) {
    // Few rows: single segments, dealt round robin, balance best. Otherwise runs of whole subtrees cut
    // fewer trees: take them when they are not longer than an even split.
    const int64_t longest = (items + sms - 1) / sms;
    if (chunk == 0 && p.M <= 32 && segments > 1) chunk = 1;
    if (chunk == 0 && longest <= segments && (longest & (longest - 1)) == 0) chunk = longest;
    p.stream = true;
    cg = 1;
    p.a_boxes = rows / kBoxN;
    p.m_tiles = (p.M + rows - 1) / rows;
    p.total_work = static_cast<int>(items);
    p.chunk = static_cast<int>(chunk);
    p.stride = static_cast<int>(std::min<int64_t>(chunk > 0 ? (items + chunk - 1) / chunk : items, sms));
    p.mma_n = std::min(p.mma_n, kLaneN);
    p.b_boxes = (p.mma_n + kBoxN - 1) / kBoxN;
    const int R = std::min(rows, p.M), trees = static_cast<int>(items / segments);
    int64_t slots = 0, cut = 0;
    auto cut_tree = [&](int t, int slot) {
      const int first = t * segments;
      int bits = p.lora ? 1 << 8 : 0;
      for (int a = 0; a < segments;) {
        const int b = std::min(run_begin(p, run_owner(p, first + a) + 1) - first, segments);
        for (; a < b; a += run_node(segments, a, b)) bits |= 1 << a;
      }
      cuts.have[slot] = static_cast<uint16_t>(bits);
    };
    if (p.chunk > 0 && p.chunk % segments != 0) {
      slots = cut = trees;
      cut_tree(0, 0);
    } else if (p.chunk == 0) {
      for (int c = 0; c + 1 < p.stride; ++c) {
        const int end = run_begin(p, c + 1), t = (end - 1) / segments;
        if (end % segments == 0 || run_begin(p, c) > t * segments) continue;  // whole, or not first
        cut_tree(t, c);
        slots = p.stride;
        ++cut;
      }
    }
    if (slots > 0) {
      part = torch::empty({slots, kStrParts, R, kLaneN}, options.dtype(at::kFloat));
      p.part = part.data_ptr<float>();
    }
    if (!lane_epilogue && cut < trees) {
      whole = torch::empty({trees, 3, R, kLaneN}, options.dtype(at::kFloat));
      p.whole = whole.data_ptr<float>();
    }
    const int64_t lanes = int64_t(trees) * R;
    p.fold_lanes = static_cast<int>(std::min<int64_t>((lanes + sms - 1) / sms, kFoldLanes));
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
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = CG;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, l.maps, epi, l.p));
}

// Contiguous runs, then roots and epilogue (ordered by the stream).
template <class Epi> static void launch_stream(const Launch &l, const Epi &epi) {
  using StreamEpi = std::conditional_t<Epi::kLane, Epi, RootEpi>;
  auto kernel = seg8_sm100_stream_kernel<StreamEpi>;
  static bool configured[64] = {};
  if (l.dev >= 64 || !configured[l.dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSmemLimit));
    if (l.dev < 64) configured[l.dev] = true;
  }
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(l.p.stride), 1, 1);
  cfg.blockDim = dim3(32 * kStrWarps, 1, 1);
  // As many stages as one SM has shared memory for: its CTAs, and those of the next stream kernel,
  // run one at a time, so that none waits for TMEM while it holds back another.
  Params p = l.p;
  const int stage = (p.a_boxes + 2) * kHalfBytes;
  p.stages = std::min(kStrStages, (kSmemLimit - kStrFixed - StreamEpi::kSmem) / stage);
  p.early = constant_weights();
  cfg.dynamicSmemBytes = kStrFixed + StreamEpi::kSmem + p.stages * stage;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if constexpr (Epi::kLane) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, l.maps, epi, p));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, l.maps, StreamEpi{}, p));
    const int64_t lanes = int64_t(l.p.total_work / l.p.cnt) * std::min(l.p.a_boxes * kBoxN, l.p.M);
    cfg.gridDim = dim3(static_cast<unsigned>((lanes + l.p.fold_lanes - 1) / l.p.fold_lanes), 1, 1);
    cfg.blockDim = dim3(kFoldThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, seg8_sm100_fold_kernel<Epi>, epi, l.cuts, l.p));
  }
}

// After Launch::columns().
template <class Epi> static void launch_columns(const Launch &l, const Epi &epi) {
  auto kernel = seg8_sm100_column_kernel<Epi>;
  static bool configured[64] = {};
  if (l.dev >= 64 || !configured[l.dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSmemLimit));
    if (l.dev < 64) configured[l.dev] = true;
  }
  Params p = l.p;
  const int stage = kHalfBytes + 2 * p.width * kBK * 2;
  p.stages = std::min(kStrStages, (kSmemLimit - kColFixed) / stage);  // one CTA per SM, as above
  p.early = constant_weights();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(p.stride), 1, 1);
  cfg.blockDim = dim3(32 * kStrWarps, 1, 1);
  cfg.dynamicSmemBytes = kColFixed + p.stages * stage;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, l.maps, epi, p));
}

template <class Epi> static void run(const Launch &l, const Epi &epi) {
  if (l.p.stream) launch_stream(l, epi);
  else if (l.cg == 1) launch<1>(l, epi);
  else launch<2>(l, epi);
}

}  // namespace seg8s
