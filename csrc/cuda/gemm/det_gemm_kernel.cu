// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
// csrc/cuda/gemm/det_gemm_kernel.cu
//
// WS1 Batch-invariant deterministic GEMM (hand-written, no CUTLASS).
//
//   SM90 path : TMA load + mma.sync (m16n8k16), FP32 accum, fixed K tree. With few
//               output tiles the top of the tree is spread over CTAs (same nodes).
//   Fallback  : naive FP32 scalar kernel (also the correctness ground truth), or for
//               few rows the same tree with one leaf per thread.
//
// All: BF16 in / FP32 accum / BF16 store / no TF32. Every kernel evaluates the same K tree,
// whatever the batch size, so the kernel choice never changes the bits.
// K is reduced with a mid-split tree. A contiguous half-K GEMM is one child,
// so simulated TP=2 (a+b) matches TP=1. TP=8 left-fold does not.
// Leaves stay FP32 (naive: 32-wide MAC; SM90: one BK).
//   fwd: C = A @ B   |   dA = dC @ B^T   |   dB = A^T @ dC
// Backward reuses the forward kernel on transposed operands.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if defined(RL_KERNEL_ENABLE_SM90)
#include "det_gemm_tma.cuh"
#endif

namespace {

using nv_bf16 = __nv_bfloat16;

template <typename output_t>
__device__ __forceinline__ output_t cast_output(float value);

template <>
__device__ __forceinline__ nv_bf16 cast_output<nv_bf16>(float value) {
  return __float2bfloat16(value);
}

template <>
__device__ __forceinline__ float cast_output<float>(float value) {
  return value;
}

__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

enum class RhsLayout {
  // Physical RHS is the logical [K,N] matrix.
  kKN,
  // Physical RHS is [N,K] and represents the transpose of the logical RHS.
  kNK,
};

enum class OutputLayout {
  // Store the logical [M,N] result in its usual contiguous layout.
  kMN,
  // Store logical (m,n) at contiguous [N,M](n,m).
  kNM,
};

template <bool TRANSPOSE_OUTPUT>
__device__ __forceinline__ int64_t output_offset(int row, int col, int M, int N) {
  if constexpr (TRANSPOSE_OUTPUT)
    return static_cast<int64_t>(col) * M + row;
  return static_cast<int64_t>(row) * N + col;
}

// Leaf width of the K tree; the SM90 path reuses it as its BK tile width.
// Midpoint splitting keeps leaves in [16, 32], so the naive tree only matches
// SM90's 32-wide tiles bit-for-bit when K / 2^n stays a multiple of 32
// (K=4096 does, K=14336 leaves 28-wide). The two paths are not required to
// agree exactly; each stays batch-invariant on its own.
constexpr int K_TREE_LEAF = 32;
// The tree only splits while a range is wider than one leaf, so a path has at
// most ceil(log2(K / K_TREE_LEAF)) + 1 nodes. K is an int, which bounds any
// K at 27 levels; the stack below holds one pending right sibling per level,
// so 28 slots cover every reachable K. At 12 bytes per frame this stays far
// below the 1 KB default device stack that the previous recursion overflowed.
constexpr int K_TREE_MAX_DEPTH = 28;

__device__ __forceinline__ nv_bf16 bf16_add(nv_bf16 a, nv_bf16 b) {
  return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}

struct KTreePending {
  int mid;
  int hi;
  uint8_t stage;  // 0: left child running, 1: right child running
  nv_bf16 left;   // completed left subtree, read once the right one returns
};

// Same midpoint tree, leaf ranges and rounding points as the recursive form,
// but with a fixed-size explicit stack: deep K (e.g. the vocab-sized K of an
// lm_head backward) would otherwise overflow the default device stack. The
// current [lo, hi) range stays in registers; the stack only holds pending
// right siblings, so the leaf loop and the descent stay off local memory.
__device__ nv_bf16 k_tree_naive(const nv_bf16* __restrict__ a_row,
                                const nv_bf16* __restrict__ b_col, int N, int K) {
  const nv_bf16 zero = __float2bfloat16(0.0f);
  KTreePending stack[K_TREE_MAX_DEPTH];
  int sp = 0;
  int lo = 0;
  int hi = K;
  nv_bf16 value = zero;

  while (true) {
    if (hi - lo > K_TREE_LEAF) {
      const int mid = lo + (hi - lo) / 2;
      stack[sp] = KTreePending{mid, hi, 0, zero};
      ++sp;
      hi = mid;
      continue;
    }

    float acc = 0.0f;
    const nv_bf16* a = a_row + lo;
    const nv_bf16* b = b_col + static_cast<int64_t>(lo) * N;
    for (int k = lo; k < hi; ++k, ++a, b += N)
      acc += __bfloat162float(*a) * __bfloat162float(*b);
    value = __float2bfloat16(acc);

    while (true) {
      if (sp == 0) return value;
      KTreePending& pending = stack[sp - 1];
      if (pending.stage == 0) {
        pending.stage = 1;
        pending.left = value;
        lo = pending.mid;
        hi = pending.hi;
        break;
      }
      value = bf16_add(pending.left, value);
      --sp;
    }
  }
}

// Naive FP32 scalar kernel (fallback + ground truth). Batch-invariant by
// construction: one thread = one output element, mid-split K tree.
constexpr int NAIVE_TILE = 16;

template <typename output_t, bool TRANSPOSE_OUTPUT>
__global__ void det_gemm_naive(const nv_bf16* __restrict__ A,
                               const nv_bf16* __restrict__ B,
                               output_t* __restrict__ C,
                               int M, int N, int K) {
  const int row = blockIdx.y * NAIVE_TILE + threadIdx.y;
  const int col = blockIdx.x * NAIVE_TILE + threadIdx.x;
  if (row >= M || col >= N) return;
  // 64-bit row/column bases: an operand with M*K (or K*N) above INT_MAX would
  // otherwise wrap the linear index and read out of bounds.
  const nv_bf16* a_row = A + static_cast<int64_t>(row) * K;
  const nv_bf16* b_col = B + col;
  C[output_offset<TRANSPOSE_OUTPUT>(row, col, M, N)] = cast_output<output_t>(
      __bfloat162float(k_tree_naive(a_row, b_col, N, K)));
}

#if !defined(USE_ROCM)  // this file is hipified for ROCm, which keeps det_gemm_naive only
// Grouped form of det_gemm_naive: row r of A multiplies group row_group[r]'s logical [K,N]
// slice of B ([G,K,N]).  Same k_tree_naive per output element, so each row's bits equal a
// det_gemm_naive launch of that row against its own group's B.
__global__ void det_gemm_naive_grouped(const nv_bf16* __restrict__ A,
                                       const nv_bf16* __restrict__ B,
                                       const int* __restrict__ row_group,
                                       nv_bf16* __restrict__ C,
                                       int M, int N, int K) {
  const int row = blockIdx.y * NAIVE_TILE + threadIdx.y;
  const int col = blockIdx.x * NAIVE_TILE + threadIdx.x;
  if (row >= M || col >= N) return;
  const nv_bf16* a_row = A + static_cast<int64_t>(row) * K;
  const nv_bf16* b_col =
      B + static_cast<int64_t>(row_group[row]) * K * N + col;
  C[static_cast<int64_t>(row) * N + col] =
      __float2bfloat16(__bfloat162float(k_tree_naive(a_row, b_col, N, K)));
}

// The same sums as det_gemm_naive with the K tree spread over threads, for a physical Bt[N,K].
//
// det_gemm_naive walks all of K in one thread per output element, so a call costs K dependent
// loads however few rows it has.  When every midpoint split is even, the tree is 2^d leaves of
// one width w (16..32) under an adjacent-pair tree: here each lane sums one leaf (the same FP32
// FMA chain, rounded to BF16) and the pairs are added with the same BF16-rounded node.  Same
// leaves, same nodes, same roundings: the bits of det_gemm_naive.
//
// One CTA owns one row and TREE_COLS columns; ``row_group`` (optional) picks the row's
// Bt[g] of a stacked Bt[G,N,K], so rows of any number of groups need no padding.
constexpr int TREE_THREADS = 256;
constexpr int TREE_WARPS = TREE_THREADS / 32;
constexpr int TREE_COLS = 32;
// Used for few rows and long K only: a CTA per row rereads B for every row, so on many rows
// det_gemm_naive, whose 16-row tiles share the B columns, is 2-6x faster (measured on B200).
constexpr int TREE_MAX_ROWS = 32;
constexpr int TREE_MIN_K = 256;
constexpr int TREE_MAX_SUBTREES = 32;  // 32 warps' worth of 32 leaves: K <= 32768

__device__ __forceinline__ float tree_node(float a, float b) {
  return __bfloat162float(__float2bfloat16(a + b));
}

template <typename output_t>
__global__ void det_gemm_leaf_tree(const nv_bf16* __restrict__ A, const nv_bf16* __restrict__ Bt,
                                   const int* __restrict__ row_group, output_t* __restrict__ C,
                                   int N, int K, int leaves, int width) {
  __shared__ float roots[TREE_COLS][TREE_MAX_SUBTREES];
  const int col_tiles = cdiv(N, TREE_COLS);
  const int64_t row = blockIdx.x / col_tiles;
  const int col0 = (blockIdx.x % col_tiles) * TREE_COLS;
  const nv_bf16* a_row = A + row * K;
  const nv_bf16* b0 =
      Bt + (row_group ? static_cast<int64_t>(row_group[row]) * N * K : 0);

  const int lane = threadIdx.x % 32;
  const int per_warp = min(leaves, 32);          // leaves of one column in this warp
  const int cols_per_item = 32 / per_warp;       // short K: several columns per warp
  const int subtrees = cdiv(leaves, 32);         // long K: several warps per column
  const int items = TREE_COLS / cols_per_item * subtrees;
  for (int item = threadIdx.x / 32; item < items; item += TREE_WARPS) {
    const int sub = item % subtrees;
    const int c = item / subtrees * cols_per_item + lane / per_warp;
    const int lo = (sub * 32 + lane % per_warp) * width;
    float acc = 0.0f;
    if (col0 + c < N) {
      const nv_bf16* a = a_row + lo;
      const nv_bf16* b = b0 + static_cast<int64_t>(col0 + c) * K + lo;
      for (int k = 0; k < width; ++k)
        acc += __bfloat162float(a[k]) * __bfloat162float(b[k]);
      acc = __bfloat162float(__float2bfloat16(acc));
    }
    for (int s = 1; s < per_warp; s <<= 1) {
      const float right = __shfl_down_sync(0xffffffffu, acc, s);
      if ((lane & (2 * s - 1)) == 0) acc = tree_node(acc, right);
    }
    if (lane % per_warp == 0) roots[c][sub] = acc;
  }
  __syncthreads();
  const int c = threadIdx.x;
  if (c >= TREE_COLS || col0 + c >= N) return;
  for (int m = subtrees; m > 1; m /= 2)
    for (int i = 0; i < m / 2; ++i) roots[c][i] = tree_node(roots[c][2 * i], roots[c][2 * i + 1]);
  C[row * N + col0 + c] = cast_output<output_t>(roots[c][0]);
}

// False when K has no even split down to one leaf width, or the launch grid would overflow: the
// caller then runs det_gemm_naive (same bits).
template <typename output_t>
bool launch_leaf_tree(const nv_bf16* A, const nv_bf16* Bt, const int* row_group, output_t* C,
                      int M, int N, int K, cudaStream_t stream) {
  int leaves = 1, width = K;
  while (width > K_TREE_LEAF) {
    if (width % 2) return false;
    width /= 2;
    leaves *= 2;
  }
  const int64_t ctas = static_cast<int64_t>(M) * cdiv(N, TREE_COLS);
  if (leaves > 32 * TREE_MAX_SUBTREES || ctas > INT32_MAX) return false;
  det_gemm_leaf_tree<output_t>
      <<<static_cast<unsigned int>(ctas), TREE_THREADS, 0, stream>>>(
          A, Bt, row_group, C, N, K, leaves, width);
  return true;
}
#endif  // !USE_ROCM

// Weight gradients in the FFN are an outer-product GEMM when the token batch
// is small: dW = dY^T @ X.  The regular scalar fallback assigns one 16x16
// block to each output tile.  For Qwen3's [out,in] projections that creates
// roughly 200k blocks at M=1/8 and repeatedly reloads the same token rows.
// This path keeps the exact scalar accumulation order (tokens are visited in
// ascending order and the result is rounded once to BF16), but stages one
// token tile and computes a 128x128 output tile with 256 threads.  It also
// consumes X in its native [tokens,in] layout, so no X.T.contiguous() helper
// allocation is needed.
constexpr int SMALL_K_TILE = K_TREE_LEAF;
constexpr int SMALL_M_TILE = 128;
constexpr int SMALL_N_TILE = 128;
constexpr int SMALL_THREADS = 256;

template <typename output_t>
__global__ void det_gemm_db_small_k(const nv_bf16* __restrict__ X,
                                    const nv_bf16* __restrict__ dY,
                                    output_t* __restrict__ dW,
                                    int tokens,
                                    int in_features,
                                    int out_features) {
  // Give this dynamic shared-memory symbol a kernel-specific name.  CUDA
  // 12.4 diagnoses same-TU extern __shared__ declarations with different
  // element types as incompatible, even though they belong to different
  // kernels.
  extern __shared__ __align__(1024) nv_bf16 small_k_smem[];
  nv_bf16* sX = small_k_smem;
  nv_bf16* sY = sX + SMALL_K_TILE * SMALL_N_TILE;

  const int tid = threadIdx.x;
  const int in_base = blockIdx.x * SMALL_N_TILE;
  const int out_base = blockIdx.y * SMALL_M_TILE;

  // The shared tile is padded to 32 tokens. Zero padding makes the launch
  // shape independent of the token count while the loop below still visits
  // exactly the original [0,tokens) reduction range.
  for (int index = tid; index < SMALL_K_TILE * SMALL_N_TILE; index += blockDim.x) {
    const int token = index / SMALL_N_TILE;
    const int feature = index % SMALL_N_TILE;
    const int global_feature = in_base + feature;
    sX[index] = (token < tokens && global_feature < in_features)
                    ? X[static_cast<int64_t>(token) * in_features + global_feature]
                    : __float2bfloat16(0.0f);
  }
  for (int index = tid; index < SMALL_K_TILE * SMALL_M_TILE; index += blockDim.x) {
    const int token = index / SMALL_M_TILE;
    const int output = index % SMALL_M_TILE;
    const int global_output = out_base + output;
    sY[index] = (token < tokens && global_output < out_features)
                    ? dY[static_cast<int64_t>(token) * out_features + global_output]
                    : __float2bfloat16(0.0f);
  }
  __syncthreads();

  // dW is physically [out_features,in_features]. Each thread computes eight
  // elements; neighboring threads therefore issue contiguous stores.
  for (int index = tid; index < SMALL_M_TILE * SMALL_N_TILE; index += blockDim.x) {
    const int output = index / SMALL_N_TILE;
    const int feature = index % SMALL_N_TILE;
    const int global_output = out_base + output;
    const int global_feature = in_base + feature;
    if (global_output >= out_features || global_feature >= in_features) continue;

    float acc = 0.0f;
    for (int token = 0; token < tokens; ++token)
      acc += __bfloat162float(sX[token * SMALL_N_TILE + feature]) *
             __bfloat162float(sY[token * SMALL_M_TILE + output]);
    dW[static_cast<int64_t>(global_output) * in_features + global_feature] = cast_output<output_t>(acc);
  }
}

template <typename output_t>
void launch_db_small_k(const nv_bf16* X,
                       const nv_bf16* dY,
                       output_t* dW,
                       int tokens,
                       int in_features,
                       int out_features,
                       cudaStream_t stream) {
  dim3 block(SMALL_THREADS);
  dim3 grid(cdiv(in_features, SMALL_N_TILE), cdiv(out_features, SMALL_M_TILE));
  constexpr int smem_elements = SMALL_K_TILE * (SMALL_N_TILE + SMALL_M_TILE);
  det_gemm_db_small_k<output_t><<<grid, block, smem_elements * sizeof(nv_bf16), stream>>>(
      X, dY, dW, tokens, in_features, out_features);
}

template <typename output_t, bool TRANSPOSE_OUTPUT>
void launch_naive(const nv_bf16* A, const nv_bf16* B, output_t* C,
                  int M, int N, int K, cudaStream_t stream) {
  dim3 block(NAIVE_TILE, NAIVE_TILE);
  dim3 grid(cdiv(N, NAIVE_TILE), cdiv(M, NAIVE_TILE));
  det_gemm_naive<output_t, TRANSPOSE_OUTPUT><<<grid, block, 0, stream>>>(
      A, B, C, M, N, K);
}

#if defined(RL_KERNEL_ENABLE_SM90)
// SM90 path: TMA load + mma.sync. C[M,N] = A[M,K] @ B[K,N].
// Each CTA owns one [BM,BN] output tile and walks K (or one subtree of it, see
// KSplit) in fixed order. A tile [BM,BK] row-major; B operand col-major [n,k] supplied by
// passing B^T ([N,K] row-major) so the B smem tile is [BN,BK] (row=n,col=k),
// matching the validated logp ldmatrix addressing.
constexpr int BM = 128, BN = 64, BK = 32;
static_assert(BK == K_TREE_LEAF, "SM90 tile width must match the naive K-tree leaf");
constexpr int WARPS = 4;
constexpr int WG_THREADS = WARPS * 32;  // 128
constexpr int STAGES = 2;

constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 16;
constexpr int WARP_M = BM / WARPS;        // 32
constexpr int M_TILES = WARP_M / MMA_M;   // 2
constexpr int N_TILES = BN / MMA_N;       // 8
constexpr int K_TILES = BK / MMA_K;       // 2
constexpr int KK_GROUPS = BK / 32;        // 1
// Online mid-tree reduction needs ceil(log2(K / BK)) live levels.  The
// training contract caps a rank's GEMM K at 32768, so ten levels cover every
// configured shape while avoiding six never-addressed per-thread stack slots.
constexpr int TREE_DEPTH = 10;

__device__ __forceinline__ int mid_tree_merge_count(int leaf, int n) {
  int lo = 0, hi = n, count = 0;
  while (hi - lo > 1) {
    const int mid = lo + (hi - lo) / 2;
    if (leaf < mid) {
      hi = mid;
      count = 0;
    } else {
      lo = mid;
      ++count;
    }
  }
  return count;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t regs[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma_m16n8k16(const uint32_t A[4], const uint32_t B[2], float D[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
               : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]),
                 "f"(D[0]), "f"(D[1]), "f"(D[2]), "f"(D[3]));
}

// Tree-aligned split-K. The K tree is a mid-split tree over the K/BK leaf tiles, so the subtree
// over tiles [lo, lo + n) is exactly the tree this kernel builds for n tiles starting at lo.
// Splitting the top `levels` of the tree across blockIdx.z and merging the 2^levels subtree
// results with the same BF16 adds in the same pairing reproduces the serial result bit for bit,
// whatever `levels` is. It only adds parallelism when there are too few output tiles.
constexpr int MAX_K_SPLITS = 16;
struct KSplit {
  int count;
  int lo[MAX_K_SPLITS];
  int n[MAX_K_SPLITS];
};

// GROUPED: B is [G*N, K] (G stacked [N,K] slices) and M-tile y multiplies slice
// tile_group[y].  Only the B row coordinate changes: the tile's arithmetic is the same, so a
// grouped tile's bits equal the plain launch of that tile's rows against its own slice.
template <typename output_t, bool TRANSPOSE_OUTPUT, bool GROUPED = false>
__global__ void det_gemm_sm90_kernel(const __grid_constant__ CUtensorMap a_tmap,
                                     const __grid_constant__ CUtensorMap bt_tmap,
                                     output_t* __restrict__ C,
                                     int M, int N, int K, const KSplit split,
                                     const int* __restrict__ tile_group = nullptr) {
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int row_base = blockIdx.y * BM;
  const int col_base = blockIdx.x * BN;
  // Subtree of this z slice; with count == 1 it is the whole tree [0, K / BK).
  const int k_tile0 = split.lo[blockIdx.z];
  const int kd = split.n[blockIdx.z];
  C += static_cast<int64_t>(blockIdx.z) * M * N;
  int b_row_base = col_base;
  if constexpr (GROUPED) b_row_base += tile_group[blockIdx.y] * N;

  extern __shared__ __align__(1024) char sm90_smem[];
  nv_bf16* sA = reinterpret_cast<nv_bf16*>(sm90_smem);
  nv_bf16* sB = reinterpret_cast<nv_bf16*>(sA + STAGES * BM * BK);
  int* mbar_base = reinterpret_cast<int*>(sB + STAGES * BN * BK);

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
  uint32_t mbar[STAGES];
#pragma unroll
  for (int s = 0; s < STAGES; ++s)
    mbar[s] = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_base + 2 * s));

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) det_gemm::mbar_init(mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tile_bytes = (BM * BK + BN * BK) * sizeof(nv_bf16);

  auto issue_load = [&](int k) {
    const int buf = k % STAGES;
    const int koff = (k_tile0 + k) * BK;
    det_gemm::tma_2d_g2s(sA_base + buf * BM * BK * sizeof(nv_bf16), &a_tmap, koff, row_base, mbar[buf]);
    det_gemm::tma_2d_g2s(sB_base + buf * BN * BK * sizeof(nv_bf16), &bt_tmap, koff, b_row_base, mbar[buf]);
    det_gemm::mbar_arrive_expect_tx(mbar[buf], tile_bytes);
  };

  int phase[STAGES];
#pragma unroll
  for (int s = 0; s < STAGES; ++s) phase[s] = 0;

  float tile_acc[M_TILES][N_TILES][4];
  __nv_bfloat162 tree_v[M_TILES][N_TILES][2];
  __nv_bfloat162 tree_stk[TREE_DEPTH][M_TILES][N_TILES][2];
  int sp = 0;

  if (tid == 0)
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
      if (s < kd) issue_load(s);

  for (int k = 0; k < kd; ++k) {       // fixed ascending tile order, NO split-K
    const int buf = k % STAGES;
    if (tid == 0 && k + (STAGES - 1) < kd) issue_load(k + (STAGES - 1));
    if (tid == 0) det_gemm::mbar_wait(mbar[buf], phase[buf]);
    phase[buf] ^= 1;
    __syncthreads();

    const uint32_t sA_buf = sA_base + buf * BM * BK * sizeof(nv_bf16);
    const uint32_t sB_buf = sB_base + buf * BN * BK * sizeof(nv_bf16);

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
      for (int n = 0; n < N_TILES; ++n)
        tile_acc[mi][n][0] = tile_acc[mi][n][1] = tile_acc[mi][n][2] = tile_acc[mi][n][3] = 0.0f;

    uint32_t A[M_TILES][K_TILES][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int row0 = warp * WARP_M + mi * MMA_M + (lane % 16);
#pragma unroll
      for (int kt = 0; kt < K_TILES; ++kt) {
        const uint32_t a_addr =
            sA_buf + (row0 * BK + (lane / 16) * 8 + kt * MMA_K) * sizeof(nv_bf16);
        ldmatrix_x4(A[mi][kt], a_addr);
      }
    }

#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
#pragma unroll
      for (int kk = 0; kk < KK_GROUPS; ++kk) {
        uint32_t b4[4];
        const uint32_t b_addr =
            sB_buf + ((n * MMA_N + (lane % 8)) * BK + (lane / 8) * 8 + kk * 32) * sizeof(nv_bf16);
        ldmatrix_x4(b4, b_addr);
        const uint32_t B0[2] = {b4[0], b4[1]};
        const uint32_t B1[2] = {b4[2], b4[3]};
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          mma_m16n8k16(A[mi][2 * kk + 0], B0, tile_acc[mi][n]);
          mma_m16n8k16(A[mi][2 * kk + 1], B1, tile_acc[mi][n]);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
      for (int n = 0; n < N_TILES; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          tree_v[mi][n][i] = __floats2bfloat162_rn(tile_acc[mi][n][2 * i + 0],
                                                    tile_acc[mi][n][2 * i + 1]);

    const int merge_count = mid_tree_merge_count(k, kd);
    for (int merge = 0; merge < merge_count; ++merge) {
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int n = 0; n < N_TILES; ++n)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            tree_v[mi][n][i] = __hadd2(tree_stk[sp - 1][mi][n][i], tree_v[mi][n][i]);
      --sp;
    }
    if (k + 1 < kd) {
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int n = 0; n < N_TILES; ++n)
#pragma unroll
          for (int i = 0; i < 2; ++i) tree_stk[sp][mi][n][i] = tree_v[mi][n][i];
      ++sp;
    }
  }

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int row = row_base + warp * WARP_M + mi * MMA_M + lane / 4;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
      const int col = col_base + n * MMA_N + (lane % 4) * 2;
      if (row < M && col + 1 < N) {
        C[output_offset<TRANSPOSE_OUTPUT>(row, col + 0, M, N)] =
            cast_output<output_t>(__low2float(tree_v[mi][n][0]));
        C[output_offset<TRANSPOSE_OUTPUT>(row, col + 1, M, N)] =
            cast_output<output_t>(__high2float(tree_v[mi][n][0]));
      }
      if (row + 8 < M && col + 1 < N) {
        C[output_offset<TRANSPOSE_OUTPUT>(row + 8, col + 0, M, N)] =
            cast_output<output_t>(__low2float(tree_v[mi][n][1]));
        C[output_offset<TRANSPOSE_OUTPUT>(row + 8, col + 1, M, N)] =
            cast_output<output_t>(__high2float(tree_v[mi][n][1]));
      }
    }
  }
}

// Top-of-tree merge of the 2^levels subtree results, in tree order (adjacent pairs, level by
// level), with the kernel's BF16 add. parts: [count, elems] BF16.
template <typename output_t>
__global__ void det_gemm_tree_merge(const nv_bf16* __restrict__ parts, output_t* __restrict__ C,
                                    int64_t elems, int count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  nv_bf16 v[MAX_K_SPLITS];
#pragma unroll
  for (int s = 0; s < MAX_K_SPLITS; ++s)
    if (s < count) v[s] = parts[static_cast<int64_t>(s) * elems + i];
  for (int width = count; width > 1; width >>= 1)
    for (int j = 0; j < width / 2; ++j) v[j] = __hadd(v[2 * j], v[2 * j + 1]);
  C[i] = cast_output<output_t>(__bfloat162float(v[0]));
}

void tree_split_ranges(int lo, int hi, int levels, KSplit& out) {
  if (levels == 0) {
    out.lo[out.count] = lo;
    out.n[out.count] = hi - lo;
    ++out.count;
    return;
  }
  const int mid = lo + (hi - lo) / 2;
  tree_split_ranges(lo, mid, levels - 1, out);
  tree_split_ranges(mid, hi, levels - 1, out);
}

// `levels` > 0 needs !TRANSPOSE_OUTPUT and a [2^levels, M, N] BF16 workspace.
template <typename output_t, bool TRANSPOSE_OUTPUT>
bool launch_sm90(const nv_bf16* A, const nv_bf16* Bt, output_t* C,
                 int M, int N, int K, cudaStream_t stream, int levels = 0,
                 nv_bf16* workspace = nullptr) {
  if (M % BM != 0 || N % BN != 0 || K % BK != 0) return false;  // fall back
  if (K / BK > (1 << TREE_DEPTH)) return false;
  KSplit split{};
  tree_split_ranges(0, K / BK, levels, split);

  CUtensorMap a_tmap, bt_tmap;
  det_gemm::init_tmap_noswizzle(&a_tmap, A, M, K, BM, BK);
  det_gemm::init_tmap_noswizzle(&bt_tmap, Bt, N, K, BN, BK);

  const int smem = STAGES * (BM * BK + BN * BK) * sizeof(nv_bf16) + STAGES * 8;
  if (smem > 48 * 1024)
    cudaFuncSetAttribute(det_gemm_sm90_kernel<output_t, TRANSPOSE_OUTPUT>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);

  if (split.count == 1) {
    dim3 grid(cdiv(N, BN), cdiv(M, BM));
    det_gemm_sm90_kernel<output_t, TRANSPOSE_OUTPUT>
        <<<grid, WG_THREADS, smem, stream>>>(a_tmap, bt_tmap, C, M, N, K, split);
    return true;
  }
  TORCH_CHECK(!TRANSPOSE_OUTPUT && workspace != nullptr, "det_gemm: invalid tree split");
  if (smem > 48 * 1024)
    cudaFuncSetAttribute(det_gemm_sm90_kernel<nv_bf16, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  dim3 grid(cdiv(N, BN), cdiv(M, BM), split.count);
  det_gemm_sm90_kernel<nv_bf16, false>
      <<<grid, WG_THREADS, smem, stream>>>(a_tmap, bt_tmap, workspace, M, N, K, split);
  const int64_t elems = static_cast<int64_t>(M) * N;
  const unsigned merge_blocks = static_cast<unsigned>((elems + 255) / 256);
  det_gemm_tree_merge<output_t><<<merge_blocks, 256, 0, stream>>>(workspace, C, elems, split.count);
  return true;
}

// Same acceptance rules as launch_sm90 (M is a multiple of BM by construction).
bool launch_sm90_grouped(const nv_bf16* A, const nv_bf16* Bt, const int* tile_group,
                         nv_bf16* C, int M, int N, int K, int G, cudaStream_t stream) {
  if (M % BM != 0 || N % BN != 0 || K % BK != 0) return false;
  if (K / BK > (1 << TREE_DEPTH)) return false;

  CUtensorMap a_tmap, bt_tmap;
  det_gemm::init_tmap_noswizzle(&a_tmap, A, M, K, BM, BK);
  det_gemm::init_tmap_noswizzle(&bt_tmap, Bt, static_cast<uint64_t>(G) * N, K, BN, BK);

  const int smem = STAGES * (BM * BK + BN * BK) * sizeof(nv_bf16) + STAGES * 8;
  if (smem > 48 * 1024)
    cudaFuncSetAttribute(det_gemm_sm90_kernel<nv_bf16, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);

  KSplit split{};  // one part: the whole K tree
  tree_split_ranges(0, K / BK, 0, split);
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  det_gemm_sm90_kernel<nv_bf16, false, true>
      <<<grid, WG_THREADS, smem, stream>>>(a_tmap, bt_tmap, C, M, N, K, split, tile_group);
  return true;
}
// Called on every GEMM. cudaGetDeviceProperties queries every property and costs about a
// millisecond of host time, which the GPU spends idle at decode sizes; a single attribute query
// is cheap. The value only selects the kernel, so the bytes are unchanged.
int sm_major() {
  int dev = 0;
  cudaGetDevice(&dev);
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  return major;
}

int sm_count() {
  int dev = 0;
  cudaGetDevice(&dev);
  int count = 0;
  cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
  return count;
}

// Number of tree levels to split across CTAs: enough to give every SM a CTA, at most
// RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT levels (default 4, i.e. 16 subtrees; 0 disables). Every part
// must keep enough K tiles to pay for the merge, and more of them when there are more parts than
// SMs, because some parts then wait for a second round. Both limits were measured on B200. Any
// value gives the same bytes; it only changes the parallelism.
constexpr int MIN_SPLIT_K_TILES = 8;
constexpr int MIN_SPLIT_K_TILES_CROWDED = 24;
int tree_split_levels(int out_tiles, int k_tiles) {
  int max_levels = 4;
  if (const char* env = std::getenv("RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT"))
    max_levels = std::max(0, std::min(4, std::atoi(env)));
  const int sms = sm_count();
  int levels = 0;
  while (levels < max_levels && (out_tiles << levels) < sms) {
    const bool crowded = (out_tiles << (levels + 1)) > sms;
    if ((k_tiles >> (levels + 1)) < (crowded ? MIN_SPLIT_K_TILES_CROWDED : MIN_SPLIT_K_TILES)) break;
    ++levels;
  }
  return levels;
}
#endif  // RL_KERNEL_ENABLE_SM90

inline const nv_bf16* bf16(const torch::Tensor& t) {
  return reinterpret_cast<const nv_bf16*>(t.data_ptr<at::BFloat16>());
}
inline nv_bf16* bf16o(torch::Tensor& t) {
  return reinterpret_cast<nv_bf16*>(t.data_ptr<at::BFloat16>());
}
void check_in(const torch::Tensor& t, const char* n) {
  TORCH_CHECK(t.is_cuda(), n, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, n, " must be bf16");
}
// Every entry point runs on A's device (CUDAGuard): the SM queries and the stream belong to it.
void check_device(const torch::Tensor& t, const char* n, const torch::Tensor& a) {
  TORCH_CHECK(t.device() == a.device(), n, " must be on the device of the left operand, got ",
              t.device(), " and ", a.device());
}

torch::Tensor gemm_dispatch(const torch::Tensor& a, const torch::Tensor& rhs,
                            RhsLayout rhs_layout = RhsLayout::kKN,
                            OutputLayout output_layout = OutputLayout::kMN,
                            bool output_fp32 = false) {
  check_device(rhs, "the right operand", a);
  const c10::cuda::CUDAGuard device_guard(a.device());
  const int M = a.size(0), K = a.size(1);
  const int N = rhs_layout == RhsLayout::kKN ? rhs.size(1) : rhs.size(0);
  const bool transpose_output = output_layout == OutputLayout::kNM;
  auto options = a.options().dtype(output_fp32 ? torch::kFloat32 : torch::kBFloat16);
  auto c = transpose_output ? torch::empty({N, M}, options) : torch::empty({M, N}, options);
  // Empty shapes never reach a launch: a zero grid dimension is an invalid
  // configuration whose error stays pending until an unrelated later call
  // checks it. An empty K reduces nothing, so its output is exactly zero
  // (this is the det_gemm_db / db_transposed case with zero tokens).
  if (M == 0 || N == 0) return c;
  if (K == 0) return c.zero_();
  auto stream = at::cuda::getCurrentCUDAStream();

#if defined(RL_KERNEL_ENABLE_SM90)
  // Tensor-core path requires N,K tile-aligned. M is padded up to a multiple of
  // BM so that EVERY M (including M=1 and non-aligned M) takes the SAME kernel.
  // Selecting a different kernel based on M would itself break batch-invariance
  // because M is the batch dimension.
  if (sm_major() >= 9 && K % BK == 0 && N % BN == 0) {
    const int Mp = cdiv(M, BM) * BM;
    torch::Tensor a_use = a;
    if (Mp != M) {
      a_use = torch::zeros({Mp, K}, a.options());
      a_use.narrow(0, 0, M).copy_(a);
    } else if (reinterpret_cast<std::uintptr_t>(a_use.data_ptr()) % 16 != 0) {
      // cuTensorMapEncodeTiled requires a 16-byte-aligned global base. A
      // contiguous offset view is not guaranteed to satisfy that contract.
      a_use = a.clone();
    }
    torch::Tensor c_use = c;
    if (Mp != M)
      c_use = transpose_output ? torch::empty({N, Mp}, options)
                               : torch::empty({Mp, N}, options);

    // TMA consumes the physical [N,K] representation.  The explicit kNK
    // contract lets callers provide that layout directly without a round-trip
    // transpose through logical [K,N].
    torch::Tensor bt = rhs_layout == RhsLayout::kNK ? rhs : rhs.t().contiguous();
    if (reinterpret_cast<std::uintptr_t>(bt.data_ptr()) % 16 != 0)
      bt = bt.clone();
    // Tree-aligned split-K for the row-major output (forward and dx); bytes are unchanged.
    // No split (and no workspace) when launch_sm90 will decline the shape anyway.
    const bool sm90_tree_fits = K / BK <= (1 << TREE_DEPTH);
    const int levels = (transpose_output || !sm90_tree_fits)
        ? 0
        : tree_split_levels(cdiv(N, BN) * (Mp / BM), K / BK);
    torch::Tensor workspace;
    if (levels > 0)
      workspace = torch::empty({1 << levels, Mp, N}, a.options().dtype(torch::kBFloat16));
    nv_bf16* ws = levels > 0 ? bf16o(workspace) : nullptr;
    bool launched = false;
    if (output_fp32) {
      launched = transpose_output
          ? launch_sm90<float, true>(
                bf16(a_use), bf16(bt), c_use.data_ptr<float>(), Mp, N, K, stream)
          : launch_sm90<float, false>(
                bf16(a_use), bf16(bt), c_use.data_ptr<float>(), Mp, N, K, stream, levels, ws);
    } else {
      launched = transpose_output
          ? launch_sm90<nv_bf16, true>(bf16(a_use), bf16(bt), bf16o(c_use), Mp, N, K, stream)
          : launch_sm90<nv_bf16, false>(
                bf16(a_use), bf16(bt), bf16o(c_use), Mp, N, K, stream, levels, ws);
    }
    if (launched) {
      if (Mp != M)
        c.copy_(c_use.narrow(transpose_output ? 1 : 0, 0, M));
      return c;
    }
  }
#endif

#if !defined(USE_ROCM)
  // The two scalar-tree kernels have the same bits, so the row count may pick between them.
  if (rhs_layout == RhsLayout::kNK && !transpose_output && M <= TREE_MAX_ROWS && K >= TREE_MIN_K) {
    const torch::Tensor bt = rhs.contiguous();
    const bool done =
        output_fp32
            ? launch_leaf_tree<float>(bf16(a), bf16(bt), nullptr, c.data_ptr<float>(), M, N, K, stream)
            : launch_leaf_tree<nv_bf16>(bf16(a), bf16(bt), nullptr, bf16o(c), M, N, K, stream);
    if (done) return c;
  }
#endif

  // The scalar fallback keeps its original logical [K,N] operand traversal.
  // Materialize only for the new physical-[N,K] contract.
  torch::Tensor b = rhs_layout == RhsLayout::kKN ? rhs : rhs.t().contiguous();
  if (output_fp32) {
    if (transpose_output)
      launch_naive<float, true>(bf16(a), bf16(b), c.data_ptr<float>(), M, N, K, stream);
    else
      launch_naive<float, false>(bf16(a), bf16(b), c.data_ptr<float>(), M, N, K, stream);
  } else {
    if (transpose_output)
      launch_naive<nv_bf16, true>(bf16(a), bf16(b), bf16o(c), M, N, K, stream);
    else
      launch_naive<nv_bf16, false>(bf16(a), bf16(b), bf16o(c), M, N, K, stream);
  }
  return c;
}

}  // anonymous namespace

bool det_gemm_sm90_compiled() {
#if defined(RL_KERNEL_ENABLE_SM90)
  return true;
#else
  return false;
#endif
}

torch::Tensor det_gemm_fwd(torch::Tensor a, torch::Tensor b) {
  check_in(a, "A"); check_in(b, "B");
  a = a.contiguous(); b = b.contiguous();
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "det_gemm_fwd: expect 2D [M,K]@[K,N]");
  TORCH_CHECK(b.size(0) == a.size(1), "det_gemm_fwd: K mismatch");
  return gemm_dispatch(a, b);
}

torch::Tensor det_gemm_fwd_rhs_transposed(torch::Tensor a, torch::Tensor bt) {
  check_in(a, "A"); check_in(bt, "Bt");
  a = a.contiguous(); bt = bt.contiguous();
  TORCH_CHECK(a.dim() == 2 && bt.dim() == 2,
              "det_gemm_fwd_rhs_transposed: expect A[M,K] and Bt[N,K]");
  TORCH_CHECK(bt.size(1) == a.size(1), "det_gemm_fwd_rhs_transposed: K mismatch");
  return gemm_dispatch(a, bt, RhsLayout::kNK);
}

#if !defined(USE_ROCM)
// C[R,N] = per-row A[r] @ Bt[row_group[r]]^T for stacked Bt[G,N,K] (BF16 out).
// R is a multiple of det_gemm_group_row_tile() and every tile of that many rows belongs to one
// group (the caller pads each group): 128 on the SM90 tile kernel, 1 (no padding) elsewhere.
// The kernel choice mirrors gemm_dispatch for an [M,K] x [N,K] call, so each row's bits equal
// det_gemm_fwd_rhs_transposed(rows of its group, Bt[g]). The values of row_group are the
// caller's contract: checking 0 <= g < G here would need a device-to-host copy.
int64_t det_gemm_group_row_tile() {
#if defined(RL_KERNEL_ENABLE_SM90)
  if (sm_major() >= 9) return BM;
#endif
  return 1;
}

// det_gemm_naive on a physical Bt[N,K]: the reference the tree kernels are tested against.
torch::Tensor det_gemm_naive_rhs_transposed(torch::Tensor a, torch::Tensor bt) {
  check_in(a, "A"); check_in(bt, "Bt");
  TORCH_CHECK(a.dim() == 2 && bt.dim() == 2 && bt.size(1) == a.size(1),
              "det_gemm_naive_rhs_transposed: expect A[M,K] and Bt[N,K]");
  check_device(bt, "Bt", a);
  const c10::cuda::CUDAGuard device_guard(a.device());
  a = a.contiguous();
  torch::Tensor b = bt.t().contiguous();
  const int M = a.size(0), K = a.size(1), N = bt.size(0);
  auto c = torch::empty({M, N}, a.options());
  if (M == 0 || N == 0) return c;
  if (K == 0) return c.zero_();
  launch_naive<nv_bf16, false>(bf16(a), bf16(b), bf16o(c), M, N, K,
                               at::cuda::getCurrentCUDAStream());
  return c;
}

torch::Tensor det_gemm_grouped_rhs_transposed(torch::Tensor a, torch::Tensor bt,
                                              torch::Tensor row_group) {
  check_in(a, "A"); check_in(bt, "Bt");
  TORCH_CHECK(row_group.is_cuda() && row_group.scalar_type() == torch::kInt32,
              "det_gemm_grouped_rhs_transposed: row_group must be CUDA int32");
  check_device(bt, "Bt", a); check_device(row_group, "row_group", a);
  const c10::cuda::CUDAGuard device_guard(a.device());
  a = a.contiguous(); bt = bt.contiguous(); row_group = row_group.contiguous();
  TORCH_CHECK(a.dim() == 2 && bt.dim() == 3,
              "det_gemm_grouped_rhs_transposed: expect A[R,K] and Bt[G,N,K]");
  TORCH_CHECK(bt.size(2) == a.size(1), "det_gemm_grouped_rhs_transposed: K mismatch");
  TORCH_CHECK(row_group.dim() == 1 && row_group.size(0) == a.size(0),
              "det_gemm_grouped_rhs_transposed: one group per row");
  const int R = a.size(0), K = a.size(1), G = bt.size(0), N = bt.size(1);
  TORCH_CHECK(R % det_gemm_group_row_tile() == 0,
              "det_gemm_grouped_rhs_transposed: rows must be padded to whole group tiles");
  TORCH_CHECK(R == 0 || G > 0, "det_gemm_grouped_rhs_transposed: Bt has no group");
  auto c = torch::empty({R, N}, a.options());
  if (R == 0 || N == 0) return c;
  if (K == 0) return c.zero_();
  auto stream = at::cuda::getCurrentCUDAStream();

#if defined(RL_KERNEL_ENABLE_SM90)
  if (sm_major() >= 9 && K % BK == 0 && N % BN == 0) {
    static_assert(BM == 128, "grouped rows are padded to the SM90 M tile");
    if (reinterpret_cast<std::uintptr_t>(a.data_ptr()) % 16 != 0) a = a.clone();
    if (reinterpret_cast<std::uintptr_t>(bt.data_ptr()) % 16 != 0) bt = bt.clone();
    torch::Tensor tile_group =
        row_group.view({R / BM, BM}).select(1, 0).contiguous();
    if (launch_sm90_grouped(bf16(a), bf16(bt), tile_group.data_ptr<int>(), bf16o(c),
                            R, N, K, G, stream))
      return c;
  }
#endif

  if (launch_leaf_tree<nv_bf16>(bf16(a), bf16(bt), row_group.data_ptr<int>(), bf16o(c), R, N, K,
                                stream))
    return c;

  torch::Tensor b = bt.transpose(1, 2).contiguous();  // [G,K,N]: the naive traversal
  dim3 block(NAIVE_TILE, NAIVE_TILE);
  dim3 grid(cdiv(N, NAIVE_TILE), cdiv(R, NAIVE_TILE));
  det_gemm_naive_grouped<<<grid, block, 0, stream>>>(
      bf16(a), bf16(b), row_group.data_ptr<int>(), bf16o(c), R, N, K);
  return c;
}
#endif  // !USE_ROCM

torch::Tensor det_gemm_fwd_fp32(torch::Tensor a, torch::Tensor b) {
  check_in(a, "A"); check_in(b, "B");
  a = a.contiguous(); b = b.contiguous();
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "det_gemm_fwd_fp32: expect 2D [M,K]@[K,N]");
  TORCH_CHECK(b.size(0) == a.size(1), "det_gemm_fwd_fp32: K mismatch");
  // Keep the FP32 running sum; only the final store is BF16.
  return gemm_dispatch(a, b);
}

torch::Tensor det_gemm_da(torch::Tensor dc, torch::Tensor b) {
  check_in(dc, "dC"); check_in(b, "B");
  dc = dc.contiguous(); b = b.contiguous();
  TORCH_CHECK(dc.dim() == 2 && b.dim() == 2,
              "det_gemm_da: expect dC[M,N] and B[K,N]");
  TORCH_CHECK(b.size(1) == dc.size(1), "det_gemm_da: N mismatch");
  // dA = dC @ B^T.  B already is the physical [K,N] transpose of that
  // logical RHS, which is exactly the SM90 TMA layout.
  return gemm_dispatch(dc, b, RhsLayout::kNK);
}

torch::Tensor det_gemm_db(torch::Tensor a, torch::Tensor dc) {
  check_in(a, "A"); check_in(dc, "dC");
  dc = dc.contiguous();
  TORCH_CHECK(a.dim() == 2 && dc.dim() == 2,
              "det_gemm_db: expect A[M,K] and dC[M,N]");
  auto at = a.t().contiguous();
  TORCH_CHECK(dc.size(0) == at.size(1), "det_gemm_db: M mismatch");
  return gemm_dispatch(at, dc);
}

torch::Tensor det_gemm_db_transposed(torch::Tensor a, torch::Tensor dc) {
  check_in(a, "A"); check_in(dc, "dC");
  TORCH_CHECK(a.dim() == 2 && dc.dim() == 2,
              "det_gemm_db_transposed: expect A[M,K] and dC[M,N]");
  const int tokens = a.size(0);
  const int in_features = a.size(1);
  const int out_features = dc.size(1);
  TORCH_CHECK(dc.size(0) == tokens, "det_gemm_db_transposed: M mismatch");
  check_device(dc, "dC", a);
  const c10::cuda::CUDAGuard device_guard(a.device());

  // The normal SM90 path expects A^T to be physically contiguous. For short
  // token batches, materializing that transpose and launching the 16x16
  // scalar fallback dominates the actual outer-product work. The tiled path
  // reads A directly and preserves the same ascending-token reduction order.
  if (tokens > 0 && tokens < SMALL_K_TILE && in_features > 0 && out_features > 0) {
    a = a.contiguous();
    dc = dc.contiguous();
    auto output = torch::empty({out_features, in_features}, a.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_db_small_k<nv_bf16>(
        bf16(a), bf16(dc), bf16o(output), tokens, in_features, out_features, stream);
    return output;
  }

  dc = dc.contiguous();
  auto at = a.t().contiguous();
  // Preserve the exact A^T @ dC MMA/tree evaluation and change only the final
  // address mapping so the canonical [N,K] weight-gradient is born contiguous.
  return gemm_dispatch(at, dc, RhsLayout::kKN, OutputLayout::kNM);
}
