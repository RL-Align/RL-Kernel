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
// tensor-memory slot of a segment, cta_group::1 or ::2, persistence, workspaces.
//
// Tile of one CTA: 128 rows x 256 columns x 64 K. N = 256 is what the SM100 tensor core needs for
// its full rate (a k-tile of 128 columns takes 450-477 cycles, one of 256 columns 512). The
// 512 x 128 FP32 tensor memory then holds two accumulators, so consecutive segments alternate
// between two slots and the partial tree lives in the registers of the epilogue warps; the first
// half of an 8-segment tree waits in a per-CTA global scratch (L2) while the second half folds.
// cta_group::2 (M > 128): a CTA pair computes 256 rows; each CTA loads its 128 rows of A and half
// of the B tile. cta_group::1 otherwise.
//
// Up to 128 rows (decode) are bound by reading w, not by the MMA, and a grid of whole 256-column
// tiles leaves many SMs without work. seg8_sm100_stream_kernel cuts w into (128 columns, segment)
// items and gives every SM one contiguous run of them, so all SMs stream until the end. It writes
// aligned subtree sums of up to 4 segments (as large as its run allows) to a workspace;
// seg8_sm100_fold_kernel then finishes the roots and runs the epilogue, 8 columns per thread, spread
// over all SMs.
//
// Whole-tile CTA = warp 0 TMA producer, warp 1 MMA issuer, warps 2..9 epilogue in two halves of 128 columns:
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
// MMAs, their commits and the box loads are issued by one thread but take their operands from uniform
// registers. Code that only lane 0 runs makes the compiler wrap each of them in a loop over the active
// lanes (about 13 instructions, 70 to 100 cycles; an N = 128 step takes 64). So the whole warp runs the
// issuing code, with the same values in every lane, and `one` (elect_one, once per CTA) picks the thread.
__device__ __forceinline__ uint32_t elect_one() {
  uint32_t one;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.b32 %0, 1, 0, p;\n}\n" : "=r"(one));
  return one;
}
// D [CG * 128 x 256] (+)= A [.. x 16] B [256 x 16]^T; `keep` == 0 starts the accumulator.
template <int CG>
__device__ __forceinline__ void umma(uint32_t slot, uint64_t da, uint64_t db, uint32_t idesc,
                                     uint32_t keep, uint32_t one) {
  if constexpr (CG == 1)
    asm volatile(
        "{\n.reg .pred p, q;\nsetp.ne.b32 p, %4, 0;\nsetp.ne.b32 q, %5, 0;\n"
        "@q tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(slot),
        "l"(da), "l"(db), "r"(idesc), "r"(keep), "r"(one)
        : "memory");
  else
    asm volatile(
        "{\n.reg .pred p, q;\nsetp.ne.b32 p, %4, 0;\nsetp.ne.b32 q, %5, 0;\n"
        "@q tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(slot),
        "l"(da), "l"(db), "r"(idesc), "r"(keep), "r"(one)
        : "memory");
}
// Arrive once on `bar` (of both CTAs of a cta_group::2) when every earlier tcgen05.mma of the
// issuing thread has completed.
template <int CG> __device__ __forceinline__ void umma_commit(uint32_t bar, uint32_t one) {
  if constexpr (CG == 1)
    asm volatile(
        "{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n"
        "@q tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}\n" ::"r"(bar),
        "r"(one)
        : "memory");
  else
    asm volatile(
        "{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n"
        "@q tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
        "[%0], %1;\n}\n" ::"r"(bar),
        "h"(static_cast<uint16_t>(3)), "r"(one)
        : "memory");
}

// One 64 x 64 operand box. cta_group::2: the bytes complete on the barrier of the pair's first CTA
// (bit 24 of a shared address selects the peer), where the MMA issuer waits.
template <int CG>
__device__ __forceinline__ void tma_box(uint32_t dst, const CUtensorMap *map, int k, int mn,
                                        bool mn_major, uint32_t bar, uint32_t one) {
  const int x = mn_major ? mn : k, y = mn_major ? k : mn;
  if constexpr (CG == 1)
    asm volatile(
        "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
        "@q cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n}\n" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar), "r"(one)
        : "memory");
  else
    asm volatile(
        "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
        "@q cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n}\n" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar & 0xFEFFFFFFu), "r"(one)
        : "memory");
}

// Programmatic dependent launch: a kernel lets the next one of the stream set up while it still
// runs; the next one waits before it touches global memory. All launches of this file allow it, and
// a foreign kernel that does not opt in still starts after the last CTA.
__device__ __forceinline__ void grid_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Instruction descriptor: BF16 operands, FP32 accumulator, M = CG * 128, N = `n` (<= 256).
template <int CG> __device__ __forceinline__ uint32_t make_idesc(bool a_mn, bool b_mn, int n) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (a_mn ? 1u << 15 : 0u) | (b_mn ? 1u << 16 : 0u) |
         (static_cast<uint32_t>(n >> 3) << 17) | (static_cast<uint32_t>((CG * kBM) >> 4) << 24);
}
// The same MMA with M = 64 (one CTA).
__device__ __forceinline__ uint32_t idesc_m64(uint32_t idesc) {
  return (idesc & ~(31u << 24)) | static_cast<uint32_t>(kBoxN >> 4) << 24;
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
__device__ __forceinline__ void tmem_ld8(uint32_t addr, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void tmem_st8(uint32_t addr, const float *v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(addr),
               "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7])
               : "memory");
}
__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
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
// Four FP32 values, or -0 where `pred` is false.
__device__ __forceinline__ float4 ld_global_cg_v4_f32_or_negz(const float *p, bool pred) {
  float4 v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
      "mov.f32 %0, 0f80000000;\nmov.f32 %1, 0f80000000;\n"
      "mov.f32 %2, 0f80000000;\nmov.f32 %3, 0f80000000;\n"
      "@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=&f"(v.x), "=&f"(v.y), "=&f"(v.z), "=&f"(v.w)
      : "l"(p), "r"(static_cast<int>(pred))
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
  int cnt;              // segments of the tree or chain
  bool stream;          // seg8_sm100_stream_kernel instead of whole tiles
  int chunk;            // stream: items per run, or 0 = one run per CTA (total_work spread evenly)
  int fold_lanes;       // output lanes (row, 128 columns) of one fold CTA, <= kFoldLanes
  int m_tiles, n_tiles;
  // Columns of box j (0, 1: 64 columns each) of lane half h (0, 1) of tile tn:
  // [tn * n_step + h * n_mid + j * n_half, +64). Contiguous tile: 256 / 128 / 64.
  int n_step, n_mid, n_half;
  int n_live;           // a half with tn * n_step + h * n_mid < n_live owns output columns
  int total_work, stride;  // work items; CTA groups in the grid
  int mma_n, b_boxes;   // columns of one MMA (256; fewer when N is smaller), B boxes of a stage
  int a_boxes, a_bytes;    // A boxes per CTA and stage, bytes of one (shorter boxes for few rows)
  Fold fold;
  bool a_mn, b_mn;      // operand stored [K, MN] instead of [MN, K]
  bool lora, lb_mn;     // extra 64-wide k-tile: la [M, r] (K-major) x lb
  int lora_ns;          // columns per LoRA slice (la map = column / lora_ns); whole tiles
  float scale;          // LoRA scale
  // stream: FP32 subtree sums of the trees inside a run [trees, 3, rows, kLaneN] (segments 0-3, 4-7,
  // LoRA term) and of the trees cut by a run boundary [slots, 9, rows, kLaneN] (first segment, LoRA).
  float *whole, *part;
  int stages;           // stream, columns: of the shared-memory ring
  int width;            // seg8_sm100_column_kernel: output columns of one CTA in each half of N
  bool early;           // stream: the first boxes of B load before the previous kernel is done
  float *spill;         // [CTAs, kSpillFloats] (cnt == 8)
  const float *carry;   // kChain: [M, ld_carry] FP32 start value of the chain, or null
  int64_t ld_carry;
};

struct Maps {
  CUtensorMap a, b, la[2], lb;
};

// Row-major output [rows, cols]: TMA map (boxes of 128 rows x 128 bytes) and the plain address.
struct OutMap {
  CUtensorMap map;
  uint8_t *ptr;
  int64_t pitch, cols;  // bytes from row to row, bytes of a row
};

struct Tile {
  int tm, tn;
};
__device__ __forceinline__ Tile decode_tile(const Params &p, int t) {
  const int per_group = kGroupM * p.n_tiles;
  const int first_m = (t / per_group) * kGroupM;
  const int group_m = min(p.m_tiles - first_m, kGroupM);
  return Tile{first_m + (t % per_group) % group_m, (t % per_group) / group_m};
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
  int warp_row;         // first tile row of this warp

  __device__ __forceinline__ int col(int j) const {
    return tn * p.n_step + half * p.n_mid + j * p.n_half;
  }
  __device__ __forceinline__ bool row_ok() const { return m0 + row < p.M; }
  __device__ __forceinline__ bool warp_ok() const { return m0 + warp_row < p.M; }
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
  // Store 64 BF16 columns (two per word) or 32 FP32 columns of this lane's row at column x, all of
  // them inside or outside the output (`on`).
  template <bool F32 = false>
  __device__ __forceinline__ void put(const uint32_t *w, const OutMap *out, int x, bool on) const {
    if (p.stream) {
      if (!on || !row_ok()) return;
      uint8_t *const dst = out->ptr + (m0 + row) * out->pitch + static_cast<int64_t>(x) * (F32 ? 4 : 2);
      const int64_t left = out->cols - static_cast<int64_t>(x) * (F32 ? 4 : 2);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (16 * j < left)
          seg8::st_global_v4_f32(reinterpret_cast<float *>(dst + 16 * j),
                                 make_float4(__uint_as_float(w[4 * j]), __uint_as_float(w[4 * j + 1]),
                                             __uint_as_float(w[4 * j + 2]), __uint_as_float(w[4 * j + 3])));
      return;
    }
    const CUtensorMap *const map = &out->map;
    box_begin();
    if (warp_ok()) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        st_shared_v4_b32(box_chunk(j), w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    }
    box_store(map, x, on);
  }
  // All 128 columns, BF16 (one rounding) or FP32, at their output columns.
  template <bool F32> __device__ __forceinline__ void put_all(const OutMap *out) const {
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
      put<F32>(w, out, x, x < p.N);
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

// Epilogue view of one fold thread of the stream schedule: root columns x[0..4) = lane columns
// [c, c + 4) and x[4..8) = [c + 64, c + 68) of output row m. The 16 threads c = 0, 4, .. 60 of a lane
// are consecutive lanes of one warp. fold() is called by whole warps; `ok` = the row exists.
struct Unit {
  const Params &p;
  float (&x)[8];
  int m, tn, half, c;
  bool ok;

  __device__ __forceinline__ int col(int j) const {
    return tn * p.n_step + half * p.n_mid + j * p.n_half + c;
  }
  // Four values at output column `n`: FP32, or BF16 with one rounding.
  template <bool F32>
  __device__ __forceinline__ void put(const float *y, const OutMap &out, int n) const {
    const int64_t esz = F32 ? 4 : 2;
    if (!ok || n * esz >= out.cols) return;
    uint8_t *const dst = out.ptr + m * out.pitch + n * esz;
    if constexpr (F32) {
      seg8::st_global_v4_f32(reinterpret_cast<float *>(dst), make_float4(y[0], y[1], y[2], y[3]));
    } else {
      asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(pack_bf16x2(y[0], y[1])),
                   "r"(pack_bf16x2(y[2], y[3]))
                   : "memory");
    }
  }
};

// Epilogues without shared state derive from this. kLane: runs in the stream kernel on whole lanes
// (run()); otherwise the fold kernel runs it (fold()).
struct EpiBase {
  static constexpr int kSmem = 0;
  static constexpr bool kLane = false;
  __device__ __forceinline__ void setup(uint32_t, int, int) const {}
};

// out = scale * root (+ `add`, or + (+0)): FP32, or BF16 with one rounding.
template <bool F32> struct StoreEpi : EpiBase {
  OutMap out;
  float scale;
  bool plus_zero;        // the accumulator chain starts from +0 (a -0 root becomes +0)
  const float *add;      // [M, ld] FP32 addend or null: add.rn(add, scale * root)
  int64_t ld;

  __device__ __forceinline__ void run(const Item &it) const {
    float(&v)[kLaneN] = it.v;
    if (scale != 1.0f || plus_zero || add != nullptr) {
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
    }
    it.template put_all<F32>(&out);
  }
  __device__ __forceinline__ void fold(const Unit &u) const {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = u.col(j);
      float *const x = u.x + 4 * j;
      if (scale != 1.0f || plus_zero || add != nullptr) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (add != nullptr)
          a = seg8::ld_global_cg_v4_f32_if(add + static_cast<int64_t>(u.m) * ld + n, u.ok && n < u.p.N);
        const float y[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x[i] = __fmul_rn(scale, x[i]);
          if (plus_zero || add != nullptr) x[i] = __fadd_rn(y[i], x[i]);
        }
      }
      u.put<F32>(x, out, n);
    }
  }
};

// Stands for every fold() epilogue in the stream kernel, which only stores roots for them.
struct RootEpi : EpiBase {
  __device__ __forceinline__ void run(const Item &) const {}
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
  const uint32_t scratch = bar0 + 8u * (2 * kSt + 2 * kSlots);  // TMEM base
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
  grid_launch_dependents();
  if constexpr (CG == 2) cluster_sync();
  if (warp == 1) tmem_alloc<CG>(scratch, kTmemCols);
  if constexpr (CG == 2) cluster_sync();
  else __syncthreads();
  const uint32_t tm0 = ld_shared_b32(scratch);
  grid_wait();

  if (warp == 0) {
    // ------------------------------------------------------------------ TMA producer
    {
      const uint32_t one = elect_one();
      if (one) prefetch_tmap(&maps.a), prefetch_tmap(&maps.b);
      int it = 0;
      auto acquire = [&](int bytes) {
        const int s = it % kSt, round = it / kSt;
        if (round > 0) mbar_wait(empty_bar(s), (round - 1) & 1);
        if (rank == 0 && one) mbar_arrive_expect_tx(full_bar(s), CG * bytes);
        ++it;
        return s;
      };
      auto load_b = [&](uint32_t dst, const CUtensorMap *map, int k, int tn, bool mn, uint32_t bar) {
#pragma unroll
        for (int i = 0; i < kBBoxes<CG>; ++i) {
          if (i >= p.b_boxes) break;
          const int b = rank * 2 + i;
          const int n = tn * p.n_step + (b / 2) * p.n_mid + (b % 2) * p.n_half;
          tma_box<CG>(dst + i * kHalfBytes, map, k, n, mn, bar, one);
        }
      };
      for (int w = first_work; w < p.total_work; w += p.stride) {
        const Tile wk = decode_tile(p, w);
        const int m0 = (wk.tm * CG + rank) * kBM;
        const int bytes = p.a_boxes * p.a_bytes + p.b_boxes * kHalfBytes;
        for (int j = 0; j < seg_kt; ++j) {
          const int s = acquire(bytes);
          const uint32_t sa = base + s * kStB, bar = full_bar(s);
          const int k = j * kBK;
          tma_box<CG>(sa, &maps.a, k, m0, p.a_mn, bar, one);
          if (p.a_boxes == 2) tma_box<CG>(sa + kHalfBytes, &maps.a, k, m0 + kBoxN, p.a_mn, bar, one);
          load_b(sa + kTileBytes, &maps.b, k, wk.tn, p.b_mn, bar);
        }
        if (p.lora) {
          const int s = acquire(bytes);
          const uint32_t sa = base + s * kStB, bar = full_bar(s);
          const CUtensorMap *la = &maps.la[min(wk.tn * p.n_step / p.lora_ns, 1)];
          tma_box<CG>(sa, la, 0, m0, false, bar, one);
          if (p.a_boxes == 2) tma_box<CG>(sa + kHalfBytes, la, 0, m0 + kBoxN, false, bar, one);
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
    if (rank == 0) {
      const uint32_t one = elect_one();
      const uint32_t id = make_idesc<CG>(p.a_mn, p.b_mn, p.mma_n),
                     idl = make_idesc<CG>(false, p.lb_mn, p.mma_n);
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
                   idesc, !(first && kk == 0), one);
        }
        umma_commit<CG>(empty_bar(s), one);
        ++it;
      };
      for (int w = first_work; w < p.total_work; w += p.stride) {
        for (int seg = 0; seg < p.cnt; ++seg) {
          claim();
          for (int t = 0; t < p.seg_tiles; ++t) stage(p.a_mn, p.b_mn, id, t == 0);
          umma_commit<CG>(slot_full(step % kSlots), one);
          ++step;
        }
        if (p.lora) {
          claim();
          stage(false, p.lb_mn, idl, true);
          umma_commit<CG>(slot_full(step % kSlots), one);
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
      const Tile wk = decode_tile(p, w);
      const Item it{p, v, (wk.tm * CG + rank) * kBM, row, lane, wk.tn, half, box, elected, extra,
                    row & ~31};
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
      if (live) epi.run(it);
    }
    if (elected) bulk_wait_group<0>();  // the staging box stays valid until stored
  }

  if constexpr (CG == 2) cluster_sync();
  else __syncthreads();
  if (warp == 1) tmem_free<CG>(tm0, kTmemCols);
}

// ---------------------------------------------------------------------------------------------
// Up to 128 rows: contiguous runs of (row tile, 128 columns, segment) items, segments fastest.
// Warps 0-3 = output lanes (rows [32 w, +32) of 128 columns), warps 4-5 load (one thread cannot
// issue the TMA loads of 45 GB/s in 8 KB boxes), warp 6 issues the MMA.
// ---------------------------------------------------------------------------------------------
constexpr int kStrWarps = 7;
constexpr int kStrSlots = kTmemCols / kLaneN;  // 4 accumulators of 128 columns
constexpr int kStrStages = 9;                  // at most, of 24 KB (one A box) or 32 KB
constexpr int kStrParts = 9;
constexpr int kStrRows = 128;
constexpr int kNoRow = 1 << 20;                // tile row of a lane that holds none
constexpr int kStrFixed = 1024 + 8 * (2 * kStrStages + 2 * kStrSlots) + 16;

// Run r = items [run_begin(r), run_begin(r + 1)); tree t = items [t * cnt, +cnt). chunk > 0: runs of
// `chunk` items, CTA c takes runs c, c + grid, ...; chunk == 0: one run per CTA, of even length.
// Workspace slot of a cut tree: the tree (chunk > 0) or the run that owns its first item.
__host__ __device__ __forceinline__ int run_begin(const Params &p, int c) {
  if (p.chunk > 0) return c * p.chunk < p.total_work ? c * p.chunk : p.total_work;
  return static_cast<int>(static_cast<int64_t>(c) * p.total_work / p.stride);
}
__host__ __device__ __forceinline__ int run_owner(const Params &p, int i) {
  if (p.chunk > 0) return i / p.chunk;
  return static_cast<int>(((i + int64_t(1)) * p.stride - 1) / p.total_work);
}
// Size of the aligned subtree (at most 4 segments) stored for items [a, ...) of a tree by a CTA that
// owns them up to b.
__host__ __device__ __forceinline__ int run_node(int cnt, int a, int b) {
  int n = 1;
  while (n < cnt && n < 4 && a % (2 * n) == 0 && a + 2 * n <= b) n *= 2;
  return n;
}
__host__ __device__ __forceinline__ int tree_col(const Params &p, int half) {
  return half / 2 * p.n_step + half % 2 * p.n_mid;
}

template <class Epi>
__global__ void __launch_bounds__(32 * kStrWarps, 1)
    seg8_sm100_stream_kernel(const __grid_constant__ Maps maps, const __grid_constant__ Epi epi,
                             const Params p) {
  using namespace seg8;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int kSt = p.stages;
  const uint32_t stage_bytes = (p.a_boxes + 2) * kHalfBytes, b_off = p.a_boxes * kHalfBytes;
  const uint32_t bar0 = base + kSt * stage_bytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStrStages + s); };
  auto slot_full = [&](int s) { return bar0 + 8u * (2 * kStrStages + s); };
  auto slot_free = [&](int s) { return bar0 + 8u * (2 * kStrStages + kStrSlots + s); };
  const uint32_t scratch = bar0 + 8u * (2 * kStrStages + 2 * kStrSlots);  // TMEM base
  const uint32_t extra = scratch + 16;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  // Up to 64 rows: an MMA 64 rows high, which leaves rows [16 w, +16) in lanes [0, 16) of warp w.
  const bool low = p.a_boxes == 1 && !p.a_mn;
  const int rows = p.a_boxes * kBoxN, warp_rows = low ? 16 : 32;  // output rows of one tile, one warp
  const int epi_warps = rows / warp_rows, warp_row = warp * warp_rows;
  const int row = lane < warp_rows ? warp_row + lane : kNoRow;
  grid_launch_dependents();
  if (tid == 0) {
    for (int s = 0; s < kStrStages; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 1);
    }
    for (int s = 0; s < kStrSlots; ++s) {
      mbar_init(slot_full(s), 1);
      mbar_init(slot_free(s), epi_warps);
    }
    fence_barrier_init();
  }
  if constexpr (Epi::kSmem > 0) epi.setup(extra, tid, 32 * kStrWarps);
  if (warp == 6) tmem_alloc<1>(scratch, kTmemCols);
  __syncthreads();
  const uint32_t tm0 = ld_shared_b32(scratch);
  // Warps 4-5 may load the first round of B before they wait (below); warp 6 only follows them.
  if (warp < 4 || !p.early) grid_wait();

  const int runs = p.chunk > 0 ? (p.total_work + p.chunk - 1) / p.chunk : p.stride;
  const int halves = (p.n_live + p.n_mid - 1) / p.n_mid;
  // Stage ring position: stage index and barrier phase, advanced without divisions.
  struct Ring {
    int s, phase;
    __device__ __forceinline__ void next(int by, int size) {
      s += by;
      if (s >= size) {
        s -= size;
        phase ^= 1;
      }
    }
  };

  if (warp == 4 || warp == 5) {
    {
      const int me = warp - 4;  // even / odd stages
      const uint32_t one = elect_one();
      if (one) prefetch_tmap(&maps.a), prefetch_tmap(&maps.b);
      const int bytes = p.a_boxes * p.a_bytes + p.b_boxes * kHalfBytes;
      // Calls f(A map, B map, A MN-major, B MN-major, row, column, k) for the stages of this warp in
      // order until it returns false.
      auto stages = [&](auto &&f) {
        int turn = 0;
        for (int run = blockIdx.x; run < runs; run += p.stride) {
          const int w1 = run_begin(p, run + 1);
          int w = run_begin(p, run), t = w / p.cnt, z = w % p.cnt;
          for (; w < w1; ++w) {
            const int m0 = t / halves * rows, n = tree_col(p, t % halves), k0 = z * p.seg_tiles * kBK;
            for (int j = turn ^ me; j < p.seg_tiles; j += 2) {
              if (!f(&maps.a, &maps.b, p.a_mn, p.b_mn, m0, n, k0 + j * kBK)) return;
            }
            turn = (turn + p.seg_tiles) & 1;
            if (++z == p.cnt) {
              if (p.lora) {
                if (turn == me &&
                    !f(&maps.la[min(n / p.lora_ns, 1)], &maps.lb, false, p.lb_mn, m0, n, 0))
                  return;
                turn ^= 1;
              }
              z = 0;
              ++t;
            }
          }
        }
      };
      auto load_a = [&](int s, const CUtensorMap *a, bool a_mn, int m0, int k) {
        const uint32_t sa = base + s * stage_bytes, bar = full_bar(s);
        tma_box<1>(sa, a, k, m0, a_mn, bar, one);
        if (p.a_boxes == 2) tma_box<1>(sa + kHalfBytes, a, k, m0 + kBoxN, a_mn, bar, one);
      };
      auto load_b = [&](int s, const CUtensorMap *b, bool b_mn, int n, int k) {
        const uint32_t sb = base + s * stage_bytes + b_off, bar = full_bar(s);
        if (one) mbar_arrive_expect_tx(bar, bytes);  // of the whole stage, before its first byte
        tma_box<1>(sb, b, k, n, b_mn, bar, one);
        if (p.b_boxes == 2) tma_box<1>(sb + kHalfBytes, b, k, n + p.n_half, b_mn, bar, one);
      };
      if (p.early) {  // no kernel in flight writes B (constant_weights)
        int s = me;  // sequence number = stage in the first round
        stages([&](const CUtensorMap *, const CUtensorMap *b, bool, bool b_mn, int, int n, int k) {
          load_b(s, b, b_mn, n, k);
          s += 2;
          return s < kSt;
        });
        grid_wait();
      }
      Ring r{me, 0};
      int seq = me;
      stages([&](const CUtensorMap *a, const CUtensorMap *b, bool a_mn, bool b_mn, int m0, int n, int k) {
        if (seq >= kSt) mbar_wait(empty_bar(r.s), r.phase ^ 1);
        if (seq >= kSt || !p.early) load_b(r.s, b, b_mn, n, k);
        load_a(r.s, a, a_mn, m0, k);
        r.next(2, kSt);
        seq += 2;
        return true;
      });
    }
  } else if (warp == 6) {
    {
      const uint32_t one = elect_one();
      Ring r{0, 0};
      int step = 0;
      auto chain = [&](int k_tiles, bool a_mn, bool b_mn) {
        const uint32_t full = make_idesc<1>(a_mn, b_mn, p.mma_n), id = low ? idesc_m64(full) : full;
        const int slot = step % kStrSlots;
        if (step >= kStrSlots) mbar_wait(slot_free(slot), (step / kStrSlots - 1) & 1);
        for (int j = 0; j < k_tiles; ++j) {
          mbar_wait(full_bar(r.s), r.phase);
          tc_after_sync();
          const uint32_t sa = base + r.s * stage_bytes;
          const uint64_t da = make_desc(sa, a_mn), db = make_desc(sa + b_off, b_mn);
#pragma unroll
          for (int kk = 0; kk < kBK / kInstrK; ++kk)
            umma<1>(tm0 + slot * kLaneN, da + kk * desc_step(a_mn), db + kk * desc_step(b_mn), id,
                    j > 0 || kk > 0, one);
          umma_commit<1>(empty_bar(r.s), one);
          r.next(1, kSt);
        }
        umma_commit<1>(slot_full(slot), one);
        ++step;
      };
      for (int run = blockIdx.x; run < runs; run += p.stride) {
        const int w1 = run_begin(p, run + 1);
        int w = run_begin(p, run), z = w % p.cnt;
        for (; w < w1; ++w) {
          chain(p.seg_tiles, p.a_mn, p.b_mn);
          if (++z == p.cnt) {
            if (p.lora) chain(1, false, p.lb_mn);
            z = 0;
          }
        }
      }
    }
  } else if (warp < epi_warps) {
    const uint32_t tm = tm0 | (static_cast<uint32_t>(warp * 32) << 16);
    auto wait_step = [&](int e) { mbar_wait(slot_full(e % kStrSlots), (e / kStrSlots) & 1); };
    auto free_step = [&](int e) {
      if (lane == 0) mbar_arrive(slot_free(e % kStrSlots));
    };
    int step = 0;
    if constexpr (Epi::kLane) {
      // Single-segment trees: the epilogue runs here, on the 128 columns of a lane.
      float v[kLaneN];
      for (int run = blockIdx.x; run < runs; run += p.stride)
      for (int t = run_begin(p, run), w1 = run_begin(p, run + 1); t < w1; ++t) {
        wait_step(step);
        tc_after_sync();
#pragma unroll
        for (int c = 0; c < kLaneN; c += 32) tmem_ld32(tm + (step % kStrSlots) * kLaneN + c, v + c);
        tc_wait_ld();
        tc_before_sync();
        free_step(step++);
        const int m0 = t / halves * rows;
        if (m0 + warp_row < p.M)
          epi.run(Item{p, v, m0, row, lane, t % halves / 2, t % halves % 2, 0, false, extra, warp_row});
      }
    } else {
      for (int run = blockIdx.x; run < runs; run += p.stride)
      for (int w0 = run_begin(p, run), w1 = run_begin(p, run + 1), t = w0 / p.cnt; t * p.cnt < w1; ++t) {
        const int a = max(w0 - t * p.cnt, 0), b = min(w1 - t * p.cnt, p.cnt);
        const bool whole = b - a == p.cnt, row_ok = t / halves * rows + row < p.M;
        const int slot = whole ? t : p.chunk > 0 ? t : run_owner(p, t * p.cnt);
        float *const to = whole ? p.whole : p.part;
        for (int z = a; z < b + (p.lora && b == p.cnt);) {
          const int n = z == p.cnt ? 1 : run_node(p.cnt, z, b);
          const int at = z == p.cnt ? 8 : z, index = whole ? slot * 3 + at / 4 : slot * kStrParts + at;
          float *const dst = to + (static_cast<int64_t>(index) * min(rows, p.M) + row) * kLaneN;
#pragma unroll
          for (int i = 0; i < kStrSlots; ++i)
            if (i < n) wait_step(step + i);
          tc_after_sync();
          for (int c = 0; c < kLaneN; c += 16) {
            float x[4][16];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              if (i < n) tmem_ld16(tm + ((step + i) % kStrSlots) * kLaneN + c, x[i]);
            tc_wait_ld();
            if (n >= 2)
#pragma unroll
              for (int i = 0; i < 16; ++i) x[0][i] = __fadd_rn(x[0][i], x[1][i]);
            if (n == 4)
#pragma unroll
              for (int i = 0; i < 16; ++i) x[0][i] = __fadd_rn(x[0][i], __fadd_rn(x[2][i], x[3][i]));
            if (row_ok)
#pragma unroll
              for (int i = 0; i < 16; i += 4)
                st_global_v4_f32(dst + c + i, make_float4(x[0][i], x[0][i + 1], x[0][i + 2], x[0][i + 3]));
          }
          tc_before_sync();
#pragma unroll
          for (int i = 0; i < kStrSlots; ++i)
            if (i < n) free_step(step + i);
          step += n;
          z += n;
        }
      }
    }
  }
  __syncthreads();
  if (warp == 6) tmem_free<1>(tm0, kTmemCols);
}

// ---------------------------------------------------------------------------------------------
// 9 to 64 rows of a split w, when its output columns divide evenly over the SMs in multiples of 8:
// CTA c computes columns [c * width, +width) of both halves of N and folds their trees itself. No
// partial sum goes through global memory, which costs the runs above a sixth of their time and power.
// The MMA is 64 rows high. It leaves rows [16 w, +16) in lanes [0, 16) of warp w, or in lanes [16, 32)
// if D starts at lane 16 (PTX ISA, tcgen05 data-path layout F): half h of N goes to lanes 16 h.
// ---------------------------------------------------------------------------------------------
constexpr int kColWidth = 136;                 // columns of an accumulator, at most
constexpr int kColGroups = kColWidth / 8;
constexpr int kColSpill = 2 * kColWidth;       // tensor-memory column of the first half tree
constexpr int kColFixed = 1024 + 8 * (2 * kStrStages + 4) + 16;
static_assert(3 * kColWidth <= kTmemCols);

template <class Epi>
__global__ void __launch_bounds__(32 * kStrWarps, 1)
    seg8_sm100_column_kernel(const __grid_constant__ Maps maps, const __grid_constant__ Epi epi,
                             const Params p) {
  using namespace seg8;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int kSt = p.stages, tiles = p.cnt * p.seg_tiles;
  const uint32_t b_bytes = p.width * kBK * 2, stage_bytes = kHalfBytes + 2 * b_bytes;
  const uint32_t bar0 = base + kSt * stage_bytes;
  auto full_bar = [&](int s) { return bar0 + 8u * s; };
  auto empty_bar = [&](int s) { return bar0 + 8u * (kStrStages + s); };
  auto slot_full = [&](int s) { return bar0 + 8u * (2 * kStrStages + s); };
  auto slot_free = [&](int s) { return bar0 + 8u * (2 * kStrStages + 2 + s); };
  const uint32_t scratch = bar0 + 8u * (2 * kStrStages + 4);  // TMEM base
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, n0 = blockIdx.x * p.width;
  grid_launch_dependents();
  if (tid == 0) {
    for (int s = 0; s < 2 * kStrStages + 2; ++s) mbar_init(bar0 + 8u * s, 1);
    for (int s = 0; s < 2; ++s) mbar_init(slot_free(s), 4);
    fence_barrier_init();
  }
  if (warp == 6) tmem_alloc<1>(scratch, kTmemCols);
  __syncthreads();
  const uint32_t tm0 = ld_shared_b32(scratch);

  if (warp == 4 || warp == 5) {  // even / odd stages
    const int me = warp - 4;
    const uint32_t one = elect_one();
    if (one) prefetch_tmap(&maps.a), prefetch_tmap(&maps.b);
    auto load_b = [&](int s, int j) {
      const uint32_t sb = base + s * stage_bytes + kHalfBytes, bar = full_bar(s);
      if (one) mbar_arrive_expect_tx(bar, p.a_bytes + 2 * b_bytes);  // before the first byte
      tma_box<1>(sb, &maps.b, j * kBK, n0, false, bar, one);
      tma_box<1>(sb + b_bytes, &maps.b, j * kBK, n0 + p.n_half, false, bar, one);
    };
    if (p.early)  // no kernel in flight writes B (constant_weights)
      for (int j = me; j < min(kSt, tiles); j += 2) load_b(j, j);
    grid_wait();
    for (int j = me; j < tiles; j += 2) {
      const int s = j % kSt, round = j / kSt;
      if (round > 0) mbar_wait(empty_bar(s), (round - 1) & 1);
      if (round > 0 || !p.early) load_b(s, j);
      tma_box<1>(base + s * stage_bytes, &maps.a, j * kBK, 0, false, full_bar(s), one);
    }
  } else if (warp == 6) {
    const uint32_t one = elect_one();
    const uint32_t id = idesc_m64(make_idesc<1>(false, false, p.width));
    for (int z = 0, j = 0; z < p.cnt; ++z) {
      const int slot = z % 2;
      if (z >= 2) mbar_wait(slot_free(slot), (z / 2 - 1) & 1);
      for (int t = 0; t < p.seg_tiles; ++t, ++j) {
        const int s = j % kSt;
        mbar_wait(full_bar(s), (j / kSt) & 1);
        tc_after_sync();
        const uint32_t sa = base + s * stage_bytes, sb = sa + kHalfBytes;
        const uint64_t da = make_desc(sa, false), db[2] = {make_desc(sb, false), make_desc(sb + b_bytes, false)};
#pragma unroll
        for (int kk = 0; kk < kBK / kInstrK; ++kk)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            umma<1>((tm0 + slot * kColWidth) | (16u * h) << 16, da + kk * desc_step(false),
                    db[h] + kk * desc_step(false), id, t > 0 || kk > 0, one);
        umma_commit<1>(empty_bar(s), one);
      }
      umma_commit<1>(slot_full(slot), one);
    }
  } else {
    grid_wait();
    const uint32_t tm = tm0 | static_cast<uint32_t>(warp * 32) << 16;
    const int half = lane / 16, row = warp * 16 + lane % 16;
    auto ready = [&](int z) {
      mbar_wait(slot_full(z % 2), (z / 2) & 1);
      tc_after_sync();
    };
    auto release = [&](int z) {
      tc_before_sync();
      if (lane == 0) mbar_arrive(slot_free(z % 2));
    };
    float v[kColWidth];
    // v = or += the accumulator at column `at`.
    auto add = [&](uint32_t at, bool first) {
      for (int c = 0; c < kColWidth - 8; c += 32) {
        float x[32];
        tmem_ld32(tm + at + c, x);
        tc_wait_ld();
#pragma unroll
        for (int i = 0; i < 32; ++i) v[c + i] = first ? x[i] : __fadd_rn(v[c + i], x[i]);
      }
      float x[8];
      tmem_ld8(tm + at + kColWidth - 8, x);
      tc_wait_ld();
#pragma unroll
      for (int i = 0; i < 8; ++i)
        v[kColWidth - 8 + i] = first ? x[i] : __fadd_rn(v[kColWidth - 8 + i], x[i]);
    };
    auto spill = [&]() {
#pragma unroll
      for (int c = 0; c < kColWidth; c += 8) tmem_st8(tm + kColSpill + c, v + c);
      tc_wait_st();
    };
    // v = s0 + s1 of the segments z, z + 1, each read as soon as it is done: the MMA never waits.
    auto two = [&](int z) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        ready(z + i);
        add(i * kColWidth, i == 0);
        release(z + i);
      }
    };
    two(0);
    spill();
    two(2);
    add(kColSpill, false);
    spill();
    two(4);
    ready(6);  // no segment follows these two
    ready(7);
#pragma unroll
    for (int c = 0; c < kColWidth; c += 8) {
      float x[8], y[8];
      tmem_ld8(tm + c, x);
      tmem_ld8(tm + kColWidth + c, y);
      tc_wait_ld();
#pragma unroll
      for (int i = 0; i < 8; ++i) v[c + i] = __fadd_rn(v[c + i], __fadd_rn(x[i], y[i]));
    }
    add(kColSpill, false);
    // Lanes l and l + 16 hold the two halves of one row: each takes every other group of 8 columns.
#pragma unroll
    for (int g = 0; g < kColGroups; g += 2) {
      const int g1 = min(g + 1, kColGroups - 1), mine = half == 0 ? g : g1, n = n0 + 8 * mine;
      float y[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = v[8 * g + i], b = v[8 * g1 + i];
        const float got = __shfl_xor_sync(0xffffffffu, half == 0 ? b : a, 16);
        y[i] = half == 0 ? Epi::pair(a, got) : Epi::pair(got, b);
      }
      if (row < p.M && n < p.n_live && 8 * mine < p.width && (half == 0 || g1 > g))
        st_global_v4_f32(reinterpret_cast<float *>(epi.s.ptr + row * epi.s.pitch + 2 * n),
                         make_float4(__uint_as_float(pack_bf16x2(y[0], y[1])),
                                     __uint_as_float(pack_bf16x2(y[2], y[3])),
                                     __uint_as_float(pack_bf16x2(y[4], y[5])),
                                     __uint_as_float(pack_bf16x2(y[6], y[7]))));
    }
  }
  __syncthreads();
  if (warp == 6) tmem_free<1>(tm0, kTmemCols);
}

// Subtrees of the cut trees of a stream launch, bit z = the one that starts at segment z, bit 8 = the
// LoRA term: have[slot], or have[0] for every tree (chunk > 0).
constexpr int kMaxCuts = 256;
struct Cuts {
  uint16_t have[kMaxCuts];
};

// Roots and epilogue. Lane = (row of a tile, tree), R = min(rows of a tile, M) lanes per tree; a CTA
// takes fold_lanes consecutive lanes, 16 threads each.
constexpr int kFoldLanes = 16;
constexpr int kFoldThreads = 16 * kFoldLanes;
template <class Epi>
__global__ void __launch_bounds__(kFoldThreads)
    seg8_sm100_fold_kernel(const __grid_constant__ Epi epi, const __grid_constant__ Cuts cuts,
                           const Params p) {
  using namespace seg8;
  grid_launch_dependents();
  const int rows = p.a_boxes * kBoxN, R = min(rows, p.M), trees = p.total_work / p.cnt;
  const int halves = (p.n_live + p.n_mid - 1) / p.n_mid;
  const int local = threadIdx.x / 16, c = threadIdx.x % 16 * 4;
  int n = blockIdx.x * p.fold_lanes + local;
  const bool live = local < p.fold_lanes && n < trees * R;
  if (!live) n = 0;
  const int t = n / R, r = n % R, m = t / halves * rows + r;
  const int slot = p.chunk > 0 ? t : run_owner(p, t * p.cnt);
  const bool whole = run_begin(p, run_owner(p, t * p.cnt) + 1) >= (t + 1) * p.cnt;
  const bool ok = live && m < p.M;
  grid_wait();

  const int64_t elems = static_cast<int64_t>(R) * kLaneN;
  const float *const src = (whole ? p.whole + t * elems * 3 : p.part + slot * elems * kStrParts) +
                           r * kLaneN + c;
  uint32_t have = 0;
  if (ok) have = whole ? (p.cnt == 8 ? 0x11 : 1) | (p.lora ? 0x100 : 0) : cuts.have[p.chunk > 0 ? 0 : slot];
  float4 y[2][kStrParts];  // an absent subtree sum is -0: x + (-0) = x
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int z = 0; z < kStrParts; ++z)
      y[j][z] = ld_global_cg_v4_f32_or_negz(src + j * kBoxN + (whole ? z / 4 : z) * elems, have >> z & 1);
  float x[8];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float4 q = add4(add4(add4(y[j][0], y[j][1]), add4(y[j][2], y[j][3])),
                          add4(add4(y[j][4], y[j][5]), add4(y[j][6], y[j][7])));
    x[4 * j] = q.x; x[4 * j + 1] = q.y; x[4 * j + 2] = q.z; x[4 * j + 3] = q.w;
    if (p.lora) {
      x[4 * j] = __fadd_rn(q.x, __fmul_rn(p.scale, y[j][8].x));
      x[4 * j + 1] = __fadd_rn(q.y, __fmul_rn(p.scale, y[j][8].y));
      x[4 * j + 2] = __fadd_rn(q.z, __fmul_rn(p.scale, y[j][8].z));
      x[4 * j + 3] = __fadd_rn(q.w, __fmul_rn(p.scale, y[j][8].w));
    }
  }
  epi.fold(Unit{p, x, m, t % halves / 2, t % halves % 2, c, ok});
}

}  // namespace seg8s
