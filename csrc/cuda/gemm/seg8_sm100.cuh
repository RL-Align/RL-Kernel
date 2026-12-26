// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// SM100 (Blackwell, sm_100a) core of contracts seg8_fp32_sm100.v1 and seg8_lora_fp32_sm100.v1
// (docs/contracts/seg8-fp32-sm100.md). One kernel template serves every gen-2 GEMM on SM100; an
// op is an epilogue. The arithmetic of one output element:
//
//   p_s  = FP32 accumulation of tcgen05.mma.kind::f16 (BF16 x BF16, K = 16 per instruction) over
//          segment s in ascending k; the first instruction of a segment starts the accumulator;
//   root = ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))            (FP32 RNE, aligned subtrees for S < 8)
//   LoRA = root + fl32(scale * l), l = one more accumulation over the rank, zero-padded to 64.
//
// Everything else is schedule and never changes a byte: which CTA folds which segments, the
// tensor-memory slot of a segment, cta_group::1 or ::2, persistence, tickets.
//
// Tile of one CTA: 128 rows x 256 columns x 64 K. N = 256 is what the SM100 tensor core needs for
// its full rate (a k-tile of 128 columns takes 450-477 cycles, one of 256 columns 512). The
// 512 x 128 FP32 tensor memory then holds two accumulators, so consecutive segments alternate
// between two slots and the partial tree lives in the registers of the epilogue warps; the first
// half of an 8-segment tree waits in a per-CTA global scratch (L2) while the second half folds.
// cta_group::2 (M > 128): a CTA pair computes 256 rows; each CTA loads its 128 rows of A and half
// of the B tile. cta_group::1 otherwise, with several CTAs per output tile when tiles are fewer
// than SMs (decode); the last CTA to arrive folds their FP32 subtree roots.
//
// CTA = warp 0 TMA producer, warp 1 MMA issuer, warps 2..9 epilogue in two halves of 128 columns:
// a lane owns 128 consecutive columns of one output row (warp w: rows [32 (w % 4), +32)).

#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "seg8_gemm_sm90.cuh"  // mbarrier / TMA / cluster / ticket primitives and add4

namespace seg8s {

using bf16 = __nv_bfloat16;

constexpr int kBM = 128, kBN = 256, kBK = 64;  // rows per CTA, columns, K per stage
constexpr int kLaneN = 128;                    // columns held by one epilogue lane
constexpr int kInstrK = 16;
constexpr int kBoxN = 64;                      // rows / columns of one TMA operand box
constexpr int kHalfBytes = kBoxN * kBK * 2;    // one 64 x 64 BF16 box
constexpr int kTileBytes = 2 * kHalfBytes;     // A of one stage: 128 x 64
template <int CG> constexpr int kBBoxes = 4 / CG;  // B boxes one CTA loads per stage
template <int CG> constexpr int kStageBytes = kTileBytes + kBBoxes<CG> * kHalfBytes;
template <int CG> constexpr int kStages = CG == 1 ? 4 : 6;
constexpr int kStageArea = 192 * 1024;
static_assert(kStages<1> * kStageBytes<1> == kStageArea && kStages<2> * kStageBytes<2> == kStageArea);
constexpr int kSlots = 2;                      // accumulators in tensor memory
constexpr int kTmemCols = kSlots * kBN;
constexpr int kEpiWarps = 8;
constexpr int kThreads = 32 * (2 + kEpiWarps);
constexpr int kBoxBytes = 128 * 128;           // output staging box: 128 rows x 128 bytes
constexpr int kGroupM = 16;                    // grouped rasterization (schedule only)
constexpr int kSpillFloats = kBM * kBN;        // per-CTA scratch of the first half tree
constexpr int kBarrierBytes = 8 * (2 * 6 + 2 * kSlots) + 32;
constexpr int kSmemBytes = 1024 + kStageArea + 2 * kBoxBytes + kBarrierBytes;  // + Epi::kSmem
constexpr int kSmemLimit = 227 * 1024;

// ---------------------------------------------------------------------------------------------
// tcgen05 / TMEM primitives
// ---------------------------------------------------------------------------------------------
template <int CG> __device__ __forceinline__ void tmem_alloc(uint32_t dst, uint32_t cols) {
  if constexpr (CG == 1)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst),
                 "r"(cols)
                 : "memory");
  else
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst),
                 "r"(cols)
                 : "memory");
}
template <int CG> __device__ __forceinline__ void tmem_free(uint32_t col, uint32_t cols) {
  if constexpr (CG == 1)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(col), "r"(cols)
                 : "memory");
  else
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(col), "r"(cols)
                 : "memory");
}
__device__ __forceinline__ void tc_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// D [CG * 128 x 256] (+)= A [.. x 16] B [256 x 16]^T; `keep` == 0 starts the accumulator.
template <int CG>
__device__ __forceinline__ void umma(uint32_t slot, uint64_t da, uint64_t db, uint32_t idesc,
                                     uint32_t keep) {
  if constexpr (CG == 1)
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(slot),
        "l"(da), "l"(db), "r"(idesc), "r"(keep)
        : "memory");
  else
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(slot),
        "l"(da), "l"(db), "r"(idesc), "r"(keep)
        : "memory");
}
// Arrive once on `bar` (of both CTAs of a cta_group::2) when every earlier tcgen05.mma of this
// thread has completed.
template <int CG> __device__ __forceinline__ void umma_commit(uint32_t bar) {
  if constexpr (CG == 1)
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
                     bar)
                 : "memory");
  else
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
        "[%0], %1;" ::"r"(bar),
        "h"(static_cast<uint16_t>(3))
        : "memory");
}

// One 64 x 64 operand box. cta_group::2: the bytes complete on the barrier of the pair's first CTA
// (bit 24 of a shared address selects the peer), where the MMA issuer waits.
template <int CG>
__device__ __forceinline__ void tma_box(uint32_t dst, const CUtensorMap *map, int k, int mn,
                                        bool mn_major, uint32_t bar) {
  const int x = mn_major ? mn : k, y = mn_major ? k : mn;
  if constexpr (CG == 1)
    seg8::tma_load_2d(dst, map, x, y, bar);
  else
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar & 0xFEFFFFFFu)
        : "memory");
}

// Instruction descriptor: BF16 operands, FP32 accumulator, M = CG * 128, N = 256.
template <int CG> __device__ __forceinline__ uint32_t make_idesc(bool a_mn, bool b_mn) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (a_mn ? 1u << 15 : 0u) | (b_mn ? 1u << 16 : 0u) |
         (static_cast<uint32_t>(kBN >> 3) << 17) | (static_cast<uint32_t>((CG * kBM) >> 4) << 24);
}
// Shared-memory descriptor (version 1) of an operand held as consecutive 64 x 64 SWIZZLE_128B
// boxes. K-major: 128-byte rows = k, 8-row atoms 1 KB apart (a box continues the previous one).
// MN-major: 128-byte rows = 64 MN elements, 8-k atoms 1 KB apart, next 64 MN elements 8 KB apart.
__device__ __forceinline__ uint64_t make_desc(uint32_t addr, bool mn) {
  uint64_t d = (addr >> 4) & 0x3FFFu;
  if (mn) d |= static_cast<uint64_t>(kHalfBytes >> 4) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 46;  // version
  d |= static_cast<uint64_t>(2) << 61;  // SWIZZLE_128B
  return d;
}
// Encoded start-address step of one k16 step: 32 bytes along a K-major row, 16 rows MN-major.
__device__ __forceinline__ uint32_t desc_step(bool mn) { return mn ? 128u : 2u; }

// tcgen05.ld: C consecutive FP32 columns of this lane's row into v[0..C) (asynchronous until
// tc_wait_ld). `addr` carries the warp's row base in its upper half.
__device__ __forceinline__ void tmem_ld16(uint32_t addr, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void tmem_ld32(uint32_t addr, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void st_shared_v4_b32(uint32_t addr, uint32_t a, uint32_t b, uint32_t c,
                                                 uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a), "r"(b), "r"(c),
               "r"(d)
               : "memory");
}
__device__ __forceinline__ void st_shared_v4_f32(uint32_t addr, float4 v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "f"(v.x), "f"(v.y),
               "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ float4 ld_shared_v4_f32(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
  __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<uint32_t *>(&p);
}
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// ---------------------------------------------------------------------------------------------
// Launch description
// ---------------------------------------------------------------------------------------------
enum class Fold : int {
  kTree = 0,   // canonical balanced tree over cnt (1, 2, 4, 8) segments
  kChain = 1,  // ((p0 + p1) + p2) + ... over cnt >= 1 segments, ascending; from `carry` if set
};

struct Params {
  int M, N;             // output rows; columns of B (for a split B: both halves together)
  int seg_tiles;        // 64-wide k-tiles per segment
  int cnt;              // segments folded by one work item
  int z_count;          // work items (subtrees) per output tile
  int m_tiles, n_tiles;
  // Columns of box j (0, 1: 64 columns each) of lane half h (0, 1) of tile tn:
  // [tn * n_step + h * n_mid + j * n_half, +64). Contiguous tile: 256 / 128 / 64.
  int n_step, n_mid, n_half;
  int n_live;           // a half with tn * n_step + h * n_mid < n_live owns output columns
  int total_work, stride;  // work items; CTA groups in the grid
  int a_boxes, a_bytes;    // A boxes per CTA and stage, bytes of one (shorter boxes for few rows)
  Fold fold;
  bool a_mn, b_mn;      // operand stored [K, MN] instead of [MN, K]
  bool lora, lb_mn;     // extra 64-wide k-tile: la [M, r] (K-major) x lb
  int lora_ns;          // columns per LoRA slice (la map = column / lora_ns); whole tiles
  float scale;          // LoRA scale
  float *part;          // [z_count, M, N] FP32 subtree roots (z_count > 1)
  float *spill;         // [CTAs, kSpillFloats] (cnt == 8)
  const float *carry;   // kChain: [M, ld_carry] FP32 start value of the chain, or null
  int64_t ld_carry;
  int ticket_slot;
};

struct Maps {
  CUtensorMap a, b, la[2], lb;
};

// Arrival tickets of launches with several subtrees per tile: [stream slot][output tile]. Zero at
// module load; the last arrival of a tile resets it, so every stream-ordered launch starts at zero.
static __device__ uint32_t g_tickets[seg8::kTicketSlots][seg8::kTicketTiles];

struct Work {
  int tm, tn, z;
};
__device__ __forceinline__ Work decode_work(const Params &p, int w) {
  const int tiles = p.m_tiles * p.n_tiles;
  const int z = w / tiles, t = w % tiles;
  const int per_group = kGroupM * p.n_tiles;
  const int first_m = (t / per_group) * kGroupM;
  const int group_m = min(p.m_tiles - first_m, kGroupM);
  return Work{first_m + (t % per_group) % group_m, (t % per_group) / group_m, z};
}

// ---------------------------------------------------------------------------------------------
// Epilogue view of one lane half of a finished work item: v[c] is the FP32 root (with the LoRA
// term) of lane column c of this lane's output row; columns [0, 64) are box 0, [64, 128) box 1.
// run() is called by all 128 threads of a half whose columns exist.
// ---------------------------------------------------------------------------------------------
struct Item {
  const Params &p;
  float (&v)[kLaneN];
  int m0;               // first output row of the CTA tile
  int row, lane;        // tile row of this lane; lane in the warp
  int tn, half;
  uint32_t box;         // staging box of this half
  bool elected;         // one thread per half
  uint32_t extra;       // Epi::kSmem bytes shared by all lanes (Epi::setup)

  __device__ __forceinline__ int col(int j) const {
    return tn * p.n_step + half * p.n_mid + j * p.n_half;
  }
  __device__ __forceinline__ bool row_ok() const { return m0 + row < p.M; }
  __device__ __forceinline__ bool warp_ok() const { return m0 + (row & ~31) < p.M; }
  __device__ __forceinline__ void sync() const { seg8::named_bar_sync(1 + half, 32 * kEpiWarps / 2); }

  // The staging box (128 rows x 128 bytes, SWIZZLE_128B) is free once the previous store read it.
  __device__ __forceinline__ void box_begin() const {
    if (elected) seg8::bulk_wait_group_read<0>();
    sync();
  }
  // 16-byte chunk j (0..7) of this lane's row of the box.
  __device__ __forceinline__ uint32_t box_chunk(int j) const {
    return box + row * 128 + ((j ^ (row & 7)) * 16);
  }
  __device__ __forceinline__ void box_store(const CUtensorMap *map, int x, bool on) const {
    seg8::fence_proxy_async_smem();
    sync();
    if (elected) {
      if (on) seg8::tma_store_2d(map, box, x, m0);
      seg8::bulk_commit_group();
    }
  }
  // Store 64 BF16 columns (two per word) or 32 FP32 columns of this lane's row at column x.
  __device__ __forceinline__ void put(const uint32_t *w, const CUtensorMap *map, int x,
                                      bool on) const {
    box_begin();
    if (warp_ok()) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        st_shared_v4_b32(box_chunk(j), w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    }
    box_store(map, x, on);
  }
  // All 128 columns, BF16 (one rounding) or FP32, at their output columns.
  template <bool F32> __device__ __forceinline__ void put_all(const CUtensorMap *map) const {
    constexpr int kCols = F32 ? 32 : 64;  // columns of one 128-byte box row
#pragma unroll
    for (int b = 0; b < kLaneN / kCols; ++b) {
      uint32_t w[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        if constexpr (F32) w[i] = __float_as_uint(v[b * kCols + i]);
        else w[i] = pack_bf16x2(v[b * kCols + 2 * i], v[b * kCols + 2 * i + 1]);
      }
      const int x = col(b * kCols / kBoxN) + (b * kCols) % kBoxN;
      put(w, map, x, x < p.N);
    }
  }
};

// v[c] += src[row][column c] style loads of a row-major FP32 [M, ld] array: x = src or 0 outside.
__device__ __forceinline__ void load_row4(const Item &it, const float *src, int64_t ld, int c,
                                          float (&x)[4]) {
  const int gc = it.col(c / kBoxN) + c % kBoxN;
  const float4 q = seg8::ld_global_cg_v4_f32_if(
      src + static_cast<int64_t>(it.m0 + it.row) * ld + gc, it.row_ok() && gc < it.p.N);
  x[0] = q.x; x[1] = q.y; x[2] = q.z; x[3] = q.w;
}

// Epilogues without shared state derive from this.
struct EpiBase {
  static constexpr int kSmem = 0;
  __device__ __forceinline__ void setup(uint32_t, int, int) const {}
};

// out = scale * root (+ `add`, or + (+0)): FP32, or BF16 with one rounding.
template <bool F32> struct StoreEpi : EpiBase {
  CUtensorMap out;
  float scale;
  bool plus_zero;        // the accumulator chain starts from +0 (a -0 root becomes +0)
  const float *add;      // [M, ld] FP32 addend or null: add.rn(add, scale * root)
  int64_t ld;

  __device__ __forceinline__ void run(const Item &it) const {
    float(&v)[kLaneN] = it.v;
#pragma unroll
    for (int c = 0; c < kLaneN; c += 4) {
      float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (add != nullptr) load_row4(it, add, ld, c, x);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[c + i] = __fmul_rn(scale, v[c + i]);
        if (plus_zero || add != nullptr) v[c + i] = __fadd_rn(x[i], v[c + i]);
      }
    }
    it.template put_all<F32>(&out);
  }
};

// ---------------------------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------------------------
template <int CG, class Epi>
__global__ void __launch_bounds__(kThreads, 1)
    seg8_sm100_kernel(const __grid_constant__ Maps maps, const __grid_constant__ Epi epi,
                      const Params p) {
  using namespace seg8;
  constexpr int kSt = kStages<CG>, kStB = kStageBytes<CG>;
  static_assert(kSmemBytes + Epi::kSmem <= kSmemLimit, "seg8_sm100: shared memory limit");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t boxes = base + kStageArea;
  const uint32_t bar0 = boxes + 2 * kBoxBytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kSt + s); };
  auto slot_full = [&](int s) { return bar0 + 8u * (2 * kSt + s); };
  auto slot_free = [&](int s) { return bar0 + 8u * (2 * kSt + kSlots + s); };
  const uint32_t scratch = bar0 + 8u * (2 * kSt + 2 * kSlots);  // TMEM base, ticket flag
  const uint32_t extra = bar0 + kBarrierBytes;

  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int rank = CG == 2 ? static_cast<int>(cluster_ctarank()) : 0;
  const int first_work = blockIdx.x / CG;
  const int seg_kt = p.cnt * p.seg_tiles;

  if (tid == 0) {
    for (int s = 0; s < kSt; ++s) {
      mbar_init(full_bar(s), 1);   // CG 2: used on the first CTA only
      mbar_init(empty_bar(s), 1);
    }
    for (int s = 0; s < kSlots; ++s) {
      mbar_init(slot_full(s), 1);
      mbar_init(slot_free(s), CG * kEpiWarps);  // CG 2: used on the first CTA only
    }
    fence_barrier_init();
  }
  if constexpr (CG == 2) cluster_sync();
  if (warp == 1) tmem_alloc<CG>(scratch, kTmemCols);
  if constexpr (CG == 2) cluster_sync();
  else __syncthreads();
  const uint32_t tm0 = ld_shared_b32(scratch);

  if (warp == 0) {
    // ------------------------------------------------------------------ TMA producer
    if (lane == 0) {
      prefetch_tmap(&maps.a);
      prefetch_tmap(&maps.b);
      int it = 0;
      auto acquire = [&](int bytes) {
        const int s = it % kSt, round = it / kSt;
        if (round > 0) mbar_wait(empty_bar(s), (round - 1) & 1);
        if (rank == 0) mbar_arrive_expect_tx(full_bar(s), CG * bytes);
        ++it;
        return s;
      };
      auto load_b = [&](uint32_t dst, const CUtensorMap *map, int k, int tn, bool mn, uint32_t bar) {
#pragma unroll
        for (int i = 0; i < kBBoxes<CG>; ++i) {
          const int b = rank * 2 + i;
          const int n = tn * p.n_step + (b / 2) * p.n_mid + (b % 2) * p.n_half;
          tma_box<CG>(dst + i * kHalfBytes, map, k, n, mn, bar);
        }
      };
      for (int w = first_work; w < p.total_work; w += p.stride) {
        const Work wk = decode_work(p, w);
        const int m0 = (wk.tm * CG + rank) * kBM;
        const int bytes = p.a_boxes * p.a_bytes + kBBoxes<CG> * kHalfBytes;
        for (int j = 0; j < seg_kt; ++j) {
          const int s = acquire(bytes);
          const uint32_t sa = base + s * kStB, bar = full_bar(s);
          const int k = (wk.z * seg_kt + j) * kBK;
          tma_box<CG>(sa, &maps.a, k, m0, p.a_mn, bar);
          if (p.a_boxes == 2) tma_box<CG>(sa + kHalfBytes, &maps.a, k, m0 + kBoxN, p.a_mn, bar);
          load_b(sa + kTileBytes, &maps.b, k, wk.tn, p.b_mn, bar);
        }
        if (p.lora) {
          const int s = acquire(bytes);
          const uint32_t sa = base + s * kStB, bar = full_bar(s);
          const CUtensorMap *la = &maps.la[min(wk.tn * p.n_step / p.lora_ns, 1)];
          tma_box<CG>(sa, la, 0, m0, false, bar);
          if (p.a_boxes == 2) tma_box<CG>(sa + kHalfBytes, la, 0, m0 + kBoxN, false, bar);
          load_b(sa + kTileBytes, &maps.lb, 0, wk.tn, p.lb_mn, bar);
        }
      }
      if constexpr (CG == 2) {
        // The commits of the first CTA arrive on this CTA's barriers: leave after the last one.
        for (int e = max(it - kSt, 0); e < it; ++e) mbar_wait(empty_bar(e % kSt), (e / kSt) & 1);
      }
    }
  } else if (warp == 1) {
    // ------------------------------------------------------------------ MMA issuer (first CTA)
    if (lane == 0 && rank == 0) {
      const uint32_t id = make_idesc<CG>(p.a_mn, p.b_mn), idl = make_idesc<CG>(false, p.lb_mn);
      int it = 0, step = 0;
      auto claim = [&]() {
        const int n = step / kSlots;
        if (n > 0) mbar_wait(slot_free(step % kSlots), (n - 1) & 1);
        tc_after_sync();
      };
      auto stage = [&](bool a_mn, bool b_mn, uint32_t idesc, bool first) {
        const int s = it % kSt;
        mbar_wait(full_bar(s), (it / kSt) & 1);
        tc_after_sync();
        const uint32_t sa = base + s * kStB;
        const uint64_t da = make_desc(sa, a_mn), db = make_desc(sa + kTileBytes, b_mn);
#pragma unroll
        for (int kk = 0; kk < kBK / kInstrK; ++kk) {
          umma<CG>(tm0 + (step % kSlots) * kBN, da + kk * desc_step(a_mn), db + kk * desc_step(b_mn),
                   idesc, !(first && kk == 0));
        }
        umma_commit<CG>(empty_bar(s));
        ++it;
      };
      for (int w = first_work; w < p.total_work; w += p.stride) {
        for (int seg = 0; seg < p.cnt; ++seg) {
          claim();
          for (int t = 0; t < p.seg_tiles; ++t) stage(p.a_mn, p.b_mn, id, t == 0);
          umma_commit<CG>(slot_full(step % kSlots));
          ++step;
        }
        if (p.lora) {
          claim();
          stage(false, p.lb_mn, idl, true);
          umma_commit<CG>(slot_full(step % kSlots));
          ++step;
        }
      }
      if constexpr (CG == 2) {
        // Arrivals of the second CTA's epilogue land on this CTA's barriers.
        for (int e = max(step - kSlots, 0); e < step; ++e)
          mbar_wait(slot_free(e % kSlots), (e / kSlots) & 1);
      }
    }
  } else {
    // ------------------------------------------------------------------ epilogue
    const int half = (warp - 2) / 4;
    const int row = (warp % 4) * 32 + lane;
    const uint32_t tm = (tm0 + half * kLaneN) | (static_cast<uint32_t>(row - lane) << 16);
    int step = 0;
    auto wait_step = [&](int e) {
      mbar_wait(slot_full(e % kSlots), (e / kSlots) & 1);
      tc_after_sync();
    };
    auto free_step = [&](int e) {
      tc_before_sync();
      if (lane == 0) {
        if constexpr (CG == 2) mbar_arrive_cluster(slot_free(e % kSlots), 0);
        else mbar_arrive(slot_free(e % kSlots));
      }
    };
    float v[kLaneN];
    // v = accumulator of the next step
    auto take = [&]() {
      wait_step(step);
#pragma unroll
      for (int c = 0; c < kLaneN; c += 32) tmem_ld32(tm + (step % kSlots) * kBN + c, v + c);
      tc_wait_ld();
      free_step(step++);
    };
    // v += next accumulator
    auto add1 = [&]() {
      wait_step(step);
#pragma unroll
      for (int c = 0; c < kLaneN; c += 32) {
        float x[32];
        tmem_ld32(tm + (step % kSlots) * kBN + c, x);
        tc_wait_ld();
#pragma unroll
        for (int i = 0; i < 32; ++i) v[c + i] = __fadd_rn(v[c + i], x[i]);
      }
      free_step(step++);
    };
    // v += (next + the one after)
    auto add2 = [&]() {
      wait_step(step);
      wait_step(step + 1);
      const uint32_t t0 = tm + (step % kSlots) * kBN, t1 = tm + ((step + 1) % kSlots) * kBN;
#pragma unroll
      for (int c = 0; c < kLaneN; c += 16) {
        float x[16], y[16];
        tmem_ld16(t0 + c, x);
        tmem_ld16(t1 + c, y);
        tc_wait_ld();
#pragma unroll
        for (int i = 0; i < 16; ++i) v[c + i] = __fadd_rn(v[c + i], __fadd_rn(x[i], y[i]));
      }
      free_step(step);
      free_step(step + 1);
      step += 2;
    };
    float *const spill = p.spill + (static_cast<int64_t>(blockIdx.x) * kSpillFloats +
                                    static_cast<int64_t>(warp - 2) * 32 * kLaneN + 4 * lane);
    const uint32_t box = boxes + half * kBoxBytes;
    const bool elected = lane == 0 && (warp - 2) % 4 == 0;
    if constexpr (Epi::kSmem > 0) {
      epi.setup(extra, tid - 64, 32 * kEpiWarps);
      named_bar_sync(3, 32 * kEpiWarps);
    }

    for (int w = first_work; w < p.total_work; w += p.stride) {
      const Work wk = decode_work(p, w);
      const Item it{p, v, (wk.tm * CG + rank) * kBM, row, lane, wk.tn, half, box, elected, extra};
      const bool live = wk.tn * p.n_step + half * p.n_mid < p.n_live;
      if (p.fold == Fold::kChain) {
        int seg = 0;
        if (p.carry != nullptr) {
#pragma unroll
          for (int c = 0; c < kLaneN; c += 4) {
            float x[4];
            load_row4(it, p.carry, p.ld_carry, c, x);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[c + i] = x[i];
          }
        } else {
          take();
          seg = 1;
        }
        for (; seg < p.cnt; ++seg) add1();
      } else {
        take();
        if (p.cnt >= 2) add1();
        if (p.cnt >= 4) add2();
        if (p.cnt == 8) {
#pragma unroll
          for (int c = 0; c < kLaneN; c += 4)
            st_global_v4_f32(spill + 32 * c, make_float4(v[c], v[c + 1], v[c + 2], v[c + 3]));
          take();
          add1();
          add2();
#pragma unroll
          for (int c = 0; c < kLaneN; c += 32) {
            float4 q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = ld_global_cg_v4_f32_if(spill + 32 * (c + 4 * i), true);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              v[c + 4 * i] = __fadd_rn(q[i].x, v[c + 4 * i]);
              v[c + 4 * i + 1] = __fadd_rn(q[i].y, v[c + 4 * i + 1]);
              v[c + 4 * i + 2] = __fadd_rn(q[i].z, v[c + 4 * i + 2]);
              v[c + 4 * i + 3] = __fadd_rn(q[i].w, v[c + 4 * i + 3]);
            }
          }
        }
      }
      bool run = live;
      if (p.z_count > 1) {
        // Subtree root -> workspace; the CTA whose ticket is the last one of the tile folds the
        // z_count roots in z order (schedule only: the ticket never touches data). This is the
        // only work item of the CTA, so its operand stages are free once the last step finished.
        const int64_t elems = static_cast<int64_t>(p.M) * p.N;
        if (live && it.warp_ok()) {
#pragma unroll
          for (int c = 0; c < kLaneN; c += 4) {
            const int gc = it.col(c / kBoxN) + c % kBoxN;
            if (it.row_ok() && gc < p.N)
              st_global_v4_f32(p.part + wk.z * elems + static_cast<int64_t>(it.m0 + row) * p.N + gc,
                               make_float4(v[c], v[c + 1], v[c + 2], v[c + 3]));
          }
        }
        if (p.lora) wait_step(step);
        named_bar_sync(3, 32 * kEpiWarps);
        if (tid == 64) {
          uint32_t *const ticket = &g_tickets[p.ticket_slot][wk.tm * p.n_tiles + wk.tn];
          const bool last = ticket_arrive(ticket) == static_cast<uint32_t>(p.z_count - 1);
          if (last) ticket_reset(ticket);
          st_shared_b32(scratch + 4, last ? 1u : 0u);
        }
        named_bar_sync(3, 32 * kEpiWarps);
        const bool last = ld_shared_b32(scratch + 4) != 0u;
        run = run && last;
        if (last) {
          const int total = min(kBM, p.M - it.m0) * (kBN / 4);
          for (int i = tid - 64; i < total; i += 32 * kEpiWarps) {
            const int r = i / (kBN / 4), tc = (i % (kBN / 4)) * 4, h = tc / kLaneN;
            const int gc = wk.tn * p.n_step + h * p.n_mid + (tc / kBoxN % 2) * p.n_half + tc % kBoxN;
            const float *src = p.part + static_cast<int64_t>(it.m0 + r) * p.N + gc;
            float4 q[8];
#pragma unroll
            for (int z = 0; z < 8; ++z)
              q[z] = ld_global_cg_v4_f32_if(src + z * elems, z < p.z_count && gc < p.N);
            float4 t = add4(q[0], q[1]);
            if (p.z_count >= 4) t = add4(t, add4(q[2], q[3]));
            if (p.z_count == 8) t = add4(t, add4(add4(q[4], q[5]), add4(q[6], q[7])));
            st_shared_v4_f32(base + r * (kBN * 4) + tc * 4, t);
          }
          named_bar_sync(3, 32 * kEpiWarps);
          const uint32_t src = base + row * (kBN * 4) + half * (kLaneN * 4);
#pragma unroll
          for (int c = 0; c < kLaneN; c += 4) {
            const float4 q = ld_shared_v4_f32(src + 4 * c);
            v[c] = q.x; v[c + 1] = q.y; v[c + 2] = q.z; v[c + 3] = q.w;
          }
        }
      }
      if (p.lora) {
        wait_step(step);
#pragma unroll
        for (int c = 0; c < kLaneN; c += 32) {
          float l[32];
          tmem_ld32(tm + (step % kSlots) * kBN + c, l);
          tc_wait_ld();
#pragma unroll
          for (int i = 0; i < 32; ++i) v[c + i] = __fadd_rn(v[c + i], __fmul_rn(p.scale, l[i]));
        }
        free_step(step++);
      }
      if (run) epi.run(it);
    }
    if (elected) bulk_wait_group<0>();  // the staging box stays valid until stored
  }

  if constexpr (CG == 2) cluster_sync();
  else __syncthreads();
  if (warp == 1) tmem_free<CG>(tm0, kTmemCols);
}

}  // namespace seg8s
