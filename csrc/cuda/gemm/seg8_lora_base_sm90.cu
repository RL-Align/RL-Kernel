// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// gen2/lora: the fold-point base launch of contract seg8_lora_fp32_sm90.v1, kept in its own
// translation unit. This is csrc/cuda/gemm/seg8_gemm_sm90.cu of kernel/lora-gemm 73bd3817 (the
// lora_gemm loop's gated best, seg8 base 0098f8ef) with the namespace renamed seg8 -> seg8lb and
// the plain seg8 entry points (seg8_gemm_sm90*, probe) removed: those come from the gen2/seg8
// kernel (csrc/cuda/gemm/seg8_gemm_sm90.cu, kv2/seg8_gemm 43061265). Same contract arithmetic
// (seg8_fp32_sm90.v1 fixes every bit), so the two TUs give the same subtree roots; only the
// fold-point instances (FoldPointEpilogue, extra N-tile) are instantiated here.
//
// Contract seg8_fp32_sm90.v1 (docs/contracts/seg8-fp32-sm90.md): C = A @ W^T for A [M, K] and
// W [N, K] (BF16, K-major). K splits into `segments` equal segments aligned to the canonical
// TP8 shards (TP1: 8; a TP-r rank: 8 / r). Each segment is one FP32 WGMMA k-loop
// (wgmma.m64n128k16, ascending k, the first k-step starts the accumulator with scale-d = 0);
// segment partials fold with the fixed FP32 canonical tree; the root rounds to BF16 once (or
// is returned in FP32 for the deterministic TP collective).
//
// One tile configuration for all M (128 x 128 x 64, two consumer warpgroups), no split-K
// beyond the fixed segments, no M-dependent algorithm. The schedule (how many segments one
// CTA folds before handing partials to the tree-combine kernel) changes only where FP32
// partials live, never the arithmetic: every schedule evaluates the same tree.
//
// SM90 only. Non-SM90 builds compile host stubs that fail closed.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(RL_KERNEL_ENABLE_SM90)
#include <cudaTypedefs.h>

#include "seg8_lora_base_sm90.cuh"

namespace {

using seg8lb::bf16;

// ---------------------------------------------------------------------------------------------
// Epilogue hook. A consumer warpgroup hands its FP32 64 x 128 subtree root (64 registers per
// thread, wgmma D-fragment layout) to the epilogue. Register r of thread (warp w, lane l)
// holds row 16 w + l / 4 + 8 ((r / 2) % 2) and column 8 (r / 4) + 2 (l % 4) + (r % 2) of the
// sub-tile. Fused epilogues (activation, norm, RoPE) replace StoreEpilogue.
// ---------------------------------------------------------------------------------------------
template <bool OUT_F32> struct StoreEpilogue {
  void *out;   // [Z, M, N] row-major; Z = subtree count of the launch
  int64_t z_stride;

  __device__ __forceinline__ void operator()(const float (&v)[64], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    const int r0 = row_base + lane / 4;
    const int c0 = col_base + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = c0 + 8 * j;
      if (col >= N) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + 8 * h;
        if (row >= M) continue;
        const int64_t off = static_cast<int64_t>(z) * z_stride + static_cast<int64_t>(row) * N + col;
        const float x = v[4 * j + 2 * h], y = v[4 * j + 2 * h + 1];
        if constexpr (OUT_F32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(out) + off) = make_float2(x, y);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<bf16 *>(out) + off) =
              __floats2bfloat162_rn(x, y);
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------------------------
// Fold-point epilogue (contract seg8_lora_fp32_sm90.v1, docs/contracts/seg8-lora-fp32-sm90.md).
// The launch carries one extra N-tile after the ceil(N / 128) base tiles whose W operand is a
// second tensor map `tm_x` ([U, Kred], U <= 128: the LoRA A for the forward, Bbd^T for dX; rows
// U..127 are TMA zero fill). Base tiles store their FP32 subtree root in columns [0, N), the extra
// tile stores columns [0, U) of its product in columns [N, N + U) of the same rows of one FP32
// buffer [Z, M, N + U] (the payload of the fold point). Columns of the extra tile depend only on
// their own W rows, so they are exactly the tiles of a separate seg8 launch of a @ x^T with the
// same segments. With an even base tile count and CN = 2 the extra tile's cluster peer is a
// padding CTA (n0 > n_x0) that loads its half of the shared A tile and stores nothing.
// ---------------------------------------------------------------------------------------------
struct FoldPointEpilogue {
  CUtensorMap tm_x;   // first member: 64-byte aligned inside the __grid_constant__ parameter
  float *out;         // [Z, M, ld] FP32
  int64_t z_stride;   // M * ld
  int ld;             // N + U
  int n_x0;           // first column of the extra tile = 128 * ceil(N / 128)
  int u_cols;         // U

  __device__ __forceinline__ void operator()(const float (&v)[64], int z, int row_base,
                                             int col_base, int lane, int M, int N) const {
    int limit, shift;
    if (col_base < n_x0) {
      limit = N;
      shift = 0;
    } else if (col_base == n_x0) {
      limit = n_x0 + u_cols;
      shift = N - n_x0;
    } else {
      return;  // padding CTA
    }
    const int r0 = row_base + lane / 4;
    const int c0 = col_base + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = c0 + 8 * j;
      if (col >= limit) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + 8 * h;
        if (row >= M) continue;
        const int64_t off = static_cast<int64_t>(z) * z_stride + static_cast<int64_t>(row) * ld +
                            (col + shift);
        *reinterpret_cast<float2 *>(out + off) = make_float2(v[4 * j + 2 * h], v[4 * j + 2 * h + 1]);
      }
    }
  }
};

// Whether an epilogue carries the extra N-tile (second W tensor map). Everything the producer
// does differently for it is behind this compile-time flag, so StoreEpilogue instances compile
// to the same code as before.
template <class E> struct epi_extra_tile { static constexpr bool value = false; };
template <> struct epi_extra_tile<FoldPointEpilogue> { static constexpr bool value = true; };

// ---------------------------------------------------------------------------------------------
// Production kernel: grid.x = clusters x CTAs (grouped rasterization), work item = (subtree z of
// CNT segments, cluster group of CM x CN tiles). Warpgroup 0 issues TMA; warpgroups 1 and 2 run
// the WGMMA k-loop on rows [0, 64) and [64, 128) of the tile. Cluster CTA rank = rm + CM rn owns
// tile (CM gm + rm, CN gn + rn). With CN = 2 the CTAs of one M row (same rm) share the A tile:
// each loads the 64-row half rn of it and multicasts it to both. With CM = 2 the CTAs of one N
// column (same rn) share the W tile the same way (half rm). Per k-tile and CTA this cuts the
// L2 -> SM traffic from 32 KB to 24 KB (one of the two) or 16 KB (2 x 2). Data placement only:
// every CTA still sees exactly the same operand tiles in shared memory.
// ---------------------------------------------------------------------------------------------
// The kernel body; the __global__ entries below only differ in how the epilogue is passed.
template <int CNT, int CM, int CN, class Epi>
__device__ __forceinline__ void seg8_gemm_sm90_mainloop(const CUtensorMap &tm_a,
                                                        const CUtensorMap &tm_b, const Epi &epi,
                                                        int M, int N, int seg_len, int m_groups,
                                                        int n_groups, int z_count) {
  using namespace seg8lb;
  static_assert((CM == 1 || CM == 2) && (CN == 1 || CN == 2), "cluster dims must be 1 or 2");
  constexpr int CS = CM * CN;          // CTAs per cluster
  constexpr int kStages = stages_for(CNT);
  constexpr bool kExtraTile = epi_extra_tile<Epi>::value;
  static_assert(!kExtraTile || CM == 1, "the extra N-tile needs CM = 1 (no W multicast)");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t *smem = smem_raw + (base - raw);
  const uint32_t sa0 = base;
  const uint32_t sb0 = base + kStages * kTileBytesA;
  float *spill = reinterpret_cast<float *>(smem + kStages * kStageBytes);
  const uint32_t bar0 = base + kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0);
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStages + s); };

  // Work item = (subtree z, cluster group). A cluster walks work items w = c, c + C, c + 2C, ...
  // (C = clusters in the grid; one item per cluster when the grid is not capped). Inside one z,
  // groups follow the grouped order (Triton style): kGroupM M-tiles (kGroupM / CM groups) share
  // each sweep of N-groups.
  const uint32_t rank = CS > 1 ? cluster_ctarank() : 0u;
  const int rm = static_cast<int>(rank) % CM, rn = static_cast<int>(rank) / CM;
  const int groups = m_groups * n_groups;
  const int total_work = groups * z_count;
  const int first_work = blockIdx.x / CS;
  const int work_stride = gridDim.x / CS;
  constexpr int kGroupG = kGroupM / CM;
  const int per_group = kGroupG * n_groups;
  struct Work { int m0, n0, z; };
  auto decode = [&](int w) {
    const int z = w / groups, g = w % groups;
    const int first_g = (g / per_group) * kGroupG;
    const int group_g = min(m_groups - first_g, kGroupG);
    const int gm = first_g + (g % per_group) % group_g;
    const int gn = (g % per_group) / group_g;
    // m0 >= M / n0 >= N only for the padding CTAs of an odd tile count: they load zero-filled
    // (out-of-bounds) halves for their peers, run the k-loop and store nothing.
    return Work{(gm * CM + rm) * kBM, (gn * CN + rn) * kBN, z};
  };
  const int tiles_per_seg = seg_len / kBK;  // host checks seg_len % kBK == 0
  const int per_work = CNT * tiles_per_seg;

  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  // A stage of this CTA is written by this CTA and by its A peer (CN = 2) and W peer (CM = 2),
  // so it is free once the consumer warps of all of them released it.
  constexpr int kWriters = 1 + (CN == 2) + (CM == 2);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 8 * kWriters);  // one arrive per consumer warp of every writer
    }
    fence_barrier_init();
  }
  if constexpr (CS > 1) cluster_sync();
  else __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (threadIdx.x == 0) {
      prefetch_tmap(&tm_a);
      prefetch_tmap(&tm_b);
      if constexpr (kExtraTile) prefetch_tmap(&epi.tm_x);
      int it = 0;
      for (int w = first_work; w < total_work; w += work_stride) {
        const Work wk = decode(w);
        for (int j = 0; j < per_work; ++j, ++it) {
          const int s = it % kStages;
          const uint32_t ph = (it / kStages) & 1;
          mbar_wait(empty_bar(s), ph ^ 1);
          const int seg = wk.z * CNT + j / tiles_per_seg;
          const int k = seg * seg_len + (j % tiles_per_seg) * kBK;
          mbar_arrive_expect_tx(full_bar(s), kStageBytes);
          if constexpr (CN == 2) {  // A peers: ranks rm and rm + CM
            tma_load_2d_multicast(sa0 + s * kTileBytesA + rn * (kTileBytesA / 2), &tm_a, k,
                                  wk.m0 + rn * (kBM / 2), full_bar(s),
                                  static_cast<uint16_t>((1u << rm) | (1u << (rm + CM))));
          } else {
            tma_load_2d(sa0 + s * kTileBytesA, &tm_a, k, wk.m0, full_bar(s));
          }
          if constexpr (CM == 2) {  // W peers: ranks CM rn and CM rn + 1
            tma_load_2d_multicast(sb0 + s * kTileBytesB + rm * (kTileBytesB / 2), &tm_b, k,
                                  wk.n0 + rm * (kBN / 2), full_bar(s),
                                  static_cast<uint16_t>(0x3u << (CM * rn)));
          } else if constexpr (kExtraTile) {  // W operand from column n_x0 on: the extra map
            const bool xt = wk.n0 >= epi.n_x0;
            tma_load_2d(sb0 + s * kTileBytesB, xt ? &epi.tm_x : &tm_b, k,
                        xt ? wk.n0 - epi.n_x0 : wk.n0, full_bar(s));
          } else {
            tma_load_2d(sb0 + s * kTileBytesB, &tm_b, k, wk.n0, full_bar(s));
          }
        }
      }
      const int total = it;
      // Producer tail: wait until every stage was released for the last time, so no remote
      // arrive from a peer CTA can target this CTA after it exits.
      for (int it = total; it < total + kStages; ++it) {
        mbar_wait(empty_bar(it % kStages), ((it / kStages) & 1) ^ 1);
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  const int cw = wg - 1;               // consumer warpgroup: tile rows [64 cw, 64 cw + 64)
  const int ct = threadIdx.x - 128;    // consumer thread 0..255
  float acc[64], s0[64], s1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; s0[i] = 0.f; s1[i] = 0.f; }
  // Release a stage to every CTA that writes into it: this CTA, the A peer and the W peer.
  auto release = [&](int s) {
    if (lane == 0) {
      mbar_arrive(empty_bar(s));
      if constexpr (CN == 2) mbar_arrive_cluster(empty_bar(s), rm + CM * (1 - rn));
      if constexpr (CM == 2) mbar_arrive_cluster(empty_bar(s), (1 - rm) + CM * rn);
    }
  };

  // One WGMMA group stays in flight: after committing k-tile t, wait until tile t - 1 has
  // retired and release its stage. Each segment drains completely before it is folded. The
  // producer runs ahead into the next work item while this one folds and stores.
  int it = 0;
  for (int w = first_work; w < total_work; w += work_stride) {
    const Work wk = decode(w);
#pragma unroll
    for (int seg = 0; seg < CNT; ++seg) {
      int prev = -1;
      for (int t = 0; t < tiles_per_seg; ++t, ++it) {
        const int s = it % kStages;
        const uint32_t ph = (it / kStages) & 1;
        mbar_wait(full_bar(s), ph);
        const uint64_t da = desc_sw128(sa0 + s * kTileBytesA + cw * 64 * 128);
        const uint64_t db = desc_sw128(sb0 + s * kTileBytesB);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < kBK / kInstrK; ++kk) {
          wgmma_m64n128k16(acc, da + 2 * kk, db + 2 * kk, (t | kk) != 0);
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (prev >= 0) release(prev);
        prev = s;
      }
      wgmma_wait<0>();
      fence_regs(acc);
      release(prev);
      tree_fold<CNT>(seg, acc, s0, s1, spill + ct);
      fence_regs(acc);
    }
    epi(s0, wk.z, wk.m0 + cw * 64 + (warp % 4) * 16, wk.n0, lane, M, N);
  }
}

template <int CNT, int CM, int CN, class Epi>
__global__ void __launch_bounds__(seg8lb::kThreads, 1)
    seg8_gemm_sm90_kernel(const __grid_constant__ CUtensorMap tm_a,
                          const __grid_constant__ CUtensorMap tm_b, Epi epi, int M, int N,
                          int seg_len, int m_groups, int n_groups, int z_count) {
  seg8_gemm_sm90_mainloop<CNT, CM, CN>(tm_a, tm_b, epi, M, N, seg_len, m_groups, n_groups,
                                       z_count);
}

// Extra-tile instances (FoldPointEpilogue, CM = 1): the epilogue carries the extra tile's tensor
// map, so it is a __grid_constant__ parameter (TMA reads the map from parameter space).
template <int CNT, int CN>
__global__ void __launch_bounds__(seg8lb::kThreads, 1)
    seg8_gemm_sm90_xtile_kernel(const __grid_constant__ CUtensorMap tm_a,
                                const __grid_constant__ CUtensorMap tm_b,
                                const __grid_constant__ FoldPointEpilogue epi, int M, int N,
                                int seg_len, int m_groups, int n_groups, int z_count) {
  seg8_gemm_sm90_mainloop<CNT, 1, CN>(tm_a, tm_b, epi, M, N, seg_len, m_groups, n_groups,
                                      z_count);
}

// ---------------------------------------------------------------------------------------------
// Tree combine of Z subtree roots (FP32 [Z, elems]) in the canonical order.
// ---------------------------------------------------------------------------------------------
template <int Z, bool OUT_F32>
__global__ void seg8_tree_combine_kernel(const float *__restrict__ part, void *__restrict__ out,
                                         int64_t elems) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= elems) return;
  float4 p[Z];
#pragma unroll
  for (int zz = 0; zz < Z; ++zz) p[zz] = *reinterpret_cast<const float4 *>(part + zz * elems + i);
  auto add4 = [](float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z),
                       __fadd_rn(a.w, b.w));
  };
  float4 r;
  if constexpr (Z == 2) {
    r = add4(p[0], p[1]);
  } else if constexpr (Z == 4) {
    r = add4(add4(p[0], p[1]), add4(p[2], p[3]));
  } else {
    static_assert(Z == 8, "Z must be 2, 4 or 8");
    r = add4(add4(add4(p[0], p[1]), add4(p[2], p[3])), add4(add4(p[4], p[5]), add4(p[6], p[7])));
  }
  if constexpr (OUT_F32) {
    *reinterpret_cast<float4 *>(static_cast<float *>(out) + i) = r;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(r.x, r.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(r.z, r.w);
    uint2 packed;
    packed.x = *reinterpret_cast<uint32_t *>(&lo);
    packed.y = *reinterpret_cast<uint32_t *>(&hi);
    *reinterpret_cast<uint2 *>(static_cast<bf16 *>(out) + i) = packed;
  }
}

// ---------------------------------------------------------------------------------------------
// Probe kernel (simulated reference): the same wgmma.m64n128k16 sequence per segment, one
// warpgroup per 64 x 128 tile, operands copied from global memory into an unswizzled
// core-matrix layout with ordinary stores (no TMA, no pipelining, one k-step at a time).
// Writes the FP32 segment partials [segments, M, N]; the tree is evaluated in PyTorch.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 1)
    seg8_probe_sm90_kernel(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                           float *__restrict__ out, int M, int N, int K, int seg_len) {
  using namespace seg8lb;
  __shared__ __align__(1024) uint16_t sA[64 * 16];
  __shared__ __align__(1024) uint16_t sB[128 * 16];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 64, seg = blockIdx.z;
  const uint16_t *a16 = reinterpret_cast<const uint16_t *>(A);
  const uint16_t *b16 = reinterpret_cast<const uint16_t *>(B);
  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;
  const int steps = seg_len / kInstrK;
  for (int step = 0; step < steps; ++step) {
    const int k0 = seg * seg_len + step * kInstrK;
    __syncthreads();
    // Core matrix (row group g, k half h) holds 8 rows x 8 k at ((g * 2 + h) * 64) elements.
    for (int i = tid; i < 64 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = m0 + r;
      sA[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < M ? a16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    for (int i = tid; i < 128 * 16; i += 128) {
      const int r = i / 16, k = i % 16, gr = n0 + r;
      sB[((r / 8) * 2 + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)] =
          gr < N ? b16[static_cast<int64_t>(gr) * K + k0 + k] : 0;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint64_t da = desc_noswizzle(smem_u32(sA), 128, 256);
    const uint64_t db = desc_noswizzle(smem_u32(sB), 128, 256);
    fence_regs(d);
    wgmma_fence();
    wgmma_m64n128k16(d, da, db, step != 0);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(d);
  }
  const int w = tid / 32, l = tid % 32;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = m0 + 16 * w + l / 4 + 8 * h, col = n0 + 8 * j + 2 * (l % 4);
      if (row >= M || col >= N) continue;
      float *dst = out + (static_cast<int64_t>(seg) * M + row) * N + col;
      dst[0] = d[4 * j + 2 * h];
      dst[1] = d[4 * j + 2 * h + 1];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------------------------
CUtensorMap make_tmap_sw128(const void *ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * sizeof(bf16)};
  cuuint32_t box[2] = {static_cast<cuuint32_t>(seg8lb::kBK), box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "seg8_gemm_sm90: cuTensorMapEncodeTiled failed (", int(r), ")");
  return m;
}

// Cached map of a long-lived operand (seg8lb::TmapRecord in a CPU uint8 tensor), checked against
// the operand it was encoded for.
CUtensorMap read_tmap_record(const torch::Tensor &rec, const torch::Tensor &t, int64_t box_rows,
                             const char *what) {
  TORCH_CHECK(rec.device().is_cpu() && rec.scalar_type() == at::kByte && rec.is_contiguous() &&
                  rec.numel() == static_cast<int64_t>(sizeof(seg8lb::TmapRecord)),
              "seg8_gemm_sm90: ", what, " map must come from seg8_tmap_sw128_sm90");
  seg8lb::TmapRecord r;
  std::memcpy(&r, rec.data_ptr(), sizeof r);
  TORCH_CHECK(r.ptr == reinterpret_cast<uint64_t>(t.data_ptr()) && r.rows == t.size(0) &&
                  r.cols == t.size(1) && r.box_rows == box_rows,
              "seg8_gemm_sm90: ", what, " map was encoded for another tensor or box");
  return r.map;
}

// Launch one seg8 kernel instance over n_tiles N-tiles (ceil(N / 128), plus one for an epilogue
// that carries the extra tile).
template <int CNT, int CM, int CN, class Epi>
void launch_epi(const CUtensorMap &ta, const CUtensorMap &tb, const Epi &epi, int M, int N,
                int n_tiles, int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  using namespace seg8lb;
  constexpr int CS = CM * CN;
  const int m_tiles = (M + kBM - 1) / kBM;
  const int m_groups = (m_tiles + CM - 1) / CM, n_groups = (n_tiles + CN - 1) / CN;
  constexpr int kStages = stages_for(CNT);
  const int smem = kStages * kStageBytes + (CNT == 8 ? kSpillBytes : 0) + 16 * kStages + 1024;
  constexpr bool kExtraTile = epi_extra_tile<Epi>::value;
  static_assert(!kExtraTile || CM == 1, "the extra N-tile needs CM = 1");
  auto kernel = [] {
    if constexpr (kExtraTile) return seg8_gemm_sm90_xtile_kernel<CNT, CN>;
    else return seg8_gemm_sm90_kernel<CNT, CM, CN, Epi>;
  }();
  static bool configured[64] = {};  // per template instance and device
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !configured[dev]) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev < 64) configured[dev] = true;
  }
  cudaLaunchConfig_t cfg = {};
  // One cluster per work item, or a persistent grid of at most max_ctas CTAs (schedule only).
  int64_t clusters = static_cast<int64_t>(m_groups) * n_groups * z_count;
  if (max_ctas > 0) clusters = std::min<int64_t>(clusters, std::max(1, max_ctas / CS));
  cfg.gridDim = dim3(static_cast<unsigned>(clusters * CS), 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ta, tb, epi, M, N, seg_len, m_groups, n_groups,
                                    z_count));
}

template <int CNT, int CM, int CN, bool OUT_F32>
void launch_main(const CUtensorMap &ta, const CUtensorMap &tb, void *out, int64_t z_stride,
                 int M, int N, int seg_len, int z_count, int max_ctas, cudaStream_t stream) {
  const StoreEpilogue<OUT_F32> epi{out, z_stride};
  launch_epi<CNT, CM, CN>(ta, tb, epi, M, N, (N + seg8lb::kBN - 1) / seg8lb::kBN, seg_len, z_count,
                          max_ctas, stream);
}

template <bool OUT_F32>
void launch_main_cnt(int cnt, int cm, int cn, const CUtensorMap &ta, const CUtensorMap &tb,
                     void *out, int64_t z_stride, int M, int N, int seg_len, int z_count,
                     int max_ctas, cudaStream_t stream) {
#define SEG8_LAUNCH_CLUSTER(C, CMv, CNv)                                                    \
  launch_main<C, CMv, CNv, OUT_F32>(ta, tb, out, z_stride, M, N, seg_len, z_count, max_ctas, \
                                    stream)
#define SEG8_LAUNCH(C)                                                                      \
  (cm == 2 ? (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 2, 2) : SEG8_LAUNCH_CLUSTER(C, 2, 1))        \
           : (cn == 2 ? SEG8_LAUNCH_CLUSTER(C, 1, 2) : SEG8_LAUNCH_CLUSTER(C, 1, 1)))
  switch (cnt) {
    case 1: SEG8_LAUNCH(1); break;
    case 2: SEG8_LAUNCH(2); break;
    case 4: SEG8_LAUNCH(4); break;
    case 8: SEG8_LAUNCH(8); break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
#undef SEG8_LAUNCH
#undef SEG8_LAUNCH_CLUSTER
}

// Base GEMM plus the extra N-tile (FoldPointEpilogue), CM = 1.
void launch_foldpoint_cnt(int cnt, int cn, const CUtensorMap &ta, const CUtensorMap &tb,
                          const FoldPointEpilogue &epi, int M, int N, int seg_len, int z_count,
                          cudaStream_t stream) {
  const int n_tiles = (N + seg8lb::kBN - 1) / seg8lb::kBN + 1;
#define SEG8_LAUNCH_FP(C)                                                                    \
  (cn == 2 ? launch_epi<C, 1, 2>(ta, tb, epi, M, N, n_tiles, seg_len, z_count, 0, stream)   \
           : launch_epi<C, 1, 1>(ta, tb, epi, M, N, n_tiles, seg_len, z_count, 0, stream))
  switch (cnt) {
    case 1: SEG8_LAUNCH_FP(1); break;
    case 2: SEG8_LAUNCH_FP(2); break;
    case 4: SEG8_LAUNCH_FP(4); break;
    case 8: SEG8_LAUNCH_FP(8); break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: per_cta must be 1, 2, 4 or 8");
  }
#undef SEG8_LAUNCH_FP
}

template <bool OUT_F32>
void launch_combine(int z, const float *part, void *out, int64_t elems, cudaStream_t stream) {
  const int threads = 256;
  const int64_t blocks = (elems / 4 + threads - 1) / threads;
  switch (z) {
    case 2:
      seg8_tree_combine_kernel<2, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 4:
      seg8_tree_combine_kernel<4, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    case 8:
      seg8_tree_combine_kernel<8, OUT_F32><<<blocks, threads, 0, stream>>>(part, out, elems);
      break;
    default: TORCH_CHECK(false, "seg8_gemm_sm90: subtree count must be 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_operands(const torch::Tensor &a, const torch::Tensor &w, int64_t segments) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda(), "seg8_gemm_sm90: inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == w.device(), "seg8_gemm_sm90: inputs must share one device");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "seg8_gemm_sm90: BF16 inputs only");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2, "seg8_gemm_sm90: a [M, K] and w [N, K]");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous(), "seg8_gemm_sm90: contiguous inputs only");
  TORCH_CHECK(a.size(1) == w.size(1), "seg8_gemm_sm90: K mismatch");
  TORCH_CHECK(segments == 1 || segments == 2 || segments == 4 || segments == 8,
              "seg8_gemm_sm90: segments must be 1, 2, 4 or 8");
  const int64_t K = a.size(1), N = w.size(0);
  TORCH_CHECK(K > 0 && K % segments == 0 && (K / segments) % seg8lb::kBK == 0,
              "seg8_gemm_sm90: K = ", K, " must split into ", segments,
              " segments that are multiples of 64 (contract v1)");
  TORCH_CHECK(N > 0 && N % 8 == 0, "seg8_gemm_sm90: N must be a positive multiple of 8");
  TORCH_CHECK(a.size(0) < (int64_t(1) << 31) && N < (int64_t(1) << 31), "seg8_gemm_sm90: size");
  int dev = a.get_device();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  TORCH_CHECK(major == 9, "seg8_fp32_sm90.v1 is scoped to SM90 (H100); device is sm_", major, "x");
}

}  // namespace
#endif  // RL_KERNEL_ENABLE_SM90

// ---------------------------------------------------------------------------------------------
// Fold-point launches of contract seg8_lora_fp32_sm90.v1 (rl_engine/backends/cuda/gemm/seg8_lora.py)
// ---------------------------------------------------------------------------------------------

// TMA map (SWIZZLE_128B, box 64 x box_rows) of a BF16 [rows, cols] tensor, encoded once and kept as
// a CPU byte tensor (seg8lb::TmapRecord). The caller keeps `t` alive while the map is used.
torch::Tensor seg8_tmap_sw128_sm90(torch::Tensor t, int64_t box_rows) {
#if defined(RL_KERNEL_ENABLE_SM90)
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
              "seg8_tmap_sw128_sm90: contiguous BF16 CUDA [rows, cols] tensor");
  TORCH_CHECK(box_rows == 64 || box_rows == 128, "seg8_tmap_sw128_sm90: box_rows must be 64 or 128");
  TORCH_CHECK(t.size(0) > 0 && t.size(1) >= seg8lb::kBK && (t.size(1) * 2) % 16 == 0,
              "seg8_tmap_sw128_sm90: rows > 0, cols >= 64 and 16-byte rows");
  seg8lb::TmapRecord r{};
  r.map = make_tmap_sw128(t.data_ptr(), t.size(0), t.size(1), static_cast<uint32_t>(box_rows));
  r.ptr = reinterpret_cast<uint64_t>(t.data_ptr());
  r.rows = t.size(0);
  r.cols = t.size(1);
  r.box_rows = box_rows;
  auto out = torch::empty({static_cast<int64_t>(sizeof r)}, torch::dtype(torch::kUInt8));
  std::memcpy(out.data_ptr(), &r, sizeof r);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}

// FP32 subtree planes [Z, M, N + U] (Z = segments / per_cta) of a @ w^T (columns [0, N)) and, when
// `xw` [U, K] is given, of a @ xw^T (columns [N, N + U)) from ONE launch that carries xw as an
// extra N-tile. No combine: the fold kernel (seg8_lora_fold_sm90) folds the planes. CM = 1; W maps
// are the caller's cached maps (box 128 rows). Same per-tile arithmetic as seg8_gemm_sm90.
torch::Tensor seg8_gemm_sm90_foldpoint(torch::Tensor a, torch::Tensor w, torch::Tensor w_map,
                                       c10::optional<torch::Tensor> xw,
                                       c10::optional<torch::Tensor> xw_map, int64_t segments,
                                       int64_t per_cta, int64_t cluster_n) {
#if defined(RL_KERNEL_ENABLE_SM90)
  check_operands(a, w, segments);
  TORCH_CHECK(per_cta >= 1 && per_cta <= segments && segments % per_cta == 0,
              "seg8_gemm_sm90_foldpoint: per_cta must divide segments");
  TORCH_CHECK(cluster_n >= 0 && cluster_n <= 2, "seg8_gemm_sm90_foldpoint: cluster_n must be 0, 1 or 2");
  TORCH_CHECK(xw.has_value() == xw_map.has_value(), "seg8_gemm_sm90_foldpoint: xw needs xw_map");
  const c10::cuda::CUDAGuard guard(a.device());
  const int M = static_cast<int>(a.size(0)), N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(a.size(1));
  int U = 0;
  if (xw.has_value()) {
    const torch::Tensor &x = *xw;
    TORCH_CHECK(x.is_cuda() && x.device() == a.device() && x.scalar_type() == at::kBFloat16 &&
                    x.dim() == 2 && x.is_contiguous() && x.size(1) == K,
                "seg8_gemm_sm90_foldpoint: xw must be a contiguous BF16 [U, K] tensor on a's device");
    TORCH_CHECK(x.size(0) >= 8 && x.size(0) <= seg8lb::kBN && x.size(0) % 8 == 0,
                "seg8_gemm_sm90_foldpoint: U must be a multiple of 8 in [8, 128]");
    U = static_cast<int>(x.size(0));
  }
  const int seg_len = K / static_cast<int>(segments);
  const int z = static_cast<int>(segments / per_cta);
  const int ld = N + U;
  auto out = torch::empty({z, M, ld}, a.options().dtype(at::kFloat));
  if (M == 0) return out;
  const int m_tiles = (M + seg8lb::kBM - 1) / seg8lb::kBM;
  const int n_tiles = (N + seg8lb::kBN - 1) / seg8lb::kBN + (U > 0 ? 1 : 0);
  const int cn = cluster_n != 0 ? static_cast<int>(cluster_n)
                                : (m_tiles >= 2 && n_tiles >= 2 ? seg8lb::kClusterN : 1);
  const CUtensorMap ta = make_tmap_sw128(a.data_ptr(), M, K, cn == 2 ? seg8lb::kBM / 2 : seg8lb::kBM);
  const CUtensorMap tb = read_tmap_record(w_map, w, seg8lb::kBN, "w");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t z_stride = static_cast<int64_t>(M) * ld;
  if (U == 0) {
    launch_main_cnt<true>(static_cast<int>(per_cta), 1, cn, ta, tb, out.data_ptr(), z_stride, M, N,
                          seg_len, z, 0, stream);
    return out;
  }
  FoldPointEpilogue epi;
  epi.tm_x = read_tmap_record(*xw_map, *xw, seg8lb::kBN, "xw");
  epi.out = out.data_ptr<float>();
  epi.z_stride = z_stride;
  epi.ld = ld;
  epi.n_x0 = (n_tiles - 1) * seg8lb::kBN;
  epi.u_cols = U;
  launch_foldpoint_cnt(static_cast<int>(per_cta), cn, ta, tb, epi, M, N, seg_len, z, stream);
  return out;
#else
  TORCH_CHECK(false, "seg8_fp32_sm90.v1 requires an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1");
#endif
}
