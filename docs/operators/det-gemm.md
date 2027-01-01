# Batch-Invariant Deterministic GEMM (`det_gemm`)

WS1 #146. A matrix multiply whose output for a given row is **bitwise invariant**
to batch size, chunked-prefill splitting, and padding — the property cuBLAS does
not provide, and the root fix for matmul-driven KL drift between rollout and
training.

## Why

Matmul is the most frequent op in a transformer (QKV, MLP, LM head), so
batch-dependent drift here dominates everything downstream. cuBLAS selects
kernels by problem shape and may use split-K, both of which change the
K-reduction order when batch size or sequence length shifts the chosen kernel.
`det_gemm` pins the accumulation order so a row's result never depends on the
rows around it.

## Guarantees

- Forward `C = A @ B`, backward `dA = dC·Bᵀ`, `dB = Aᵀ·dC`.
- BF16 inputs, FP32 accumulation, no TF32, one fixed K-reduction tree for every batch size.
- Bitwise-identical output for a fixed row across batch=1/N, chunked-prefill
  on/off, and padding layouts.

## Backends

| Backend | Deterministic | Notes |
|---|---|---|
| CUDA (`DetGemmOp`) | yes | Hand-written kernel. First milestone is a naive FP32 implementation (correctness first); a tensor-core (`mma.sync`) pass matching `prefix_shared_attention.cu` follows. NVIDIA SM80+. |
| Triton (`TritonDetGemmOp`) | yes | Autotune/split-K disabled. CUDA fuses canonical leaf groups; SM12x uses an FP32 IEEE dot leaf, other CUDA keeps the established schedule. ROCm keeps the swept gfx942 leaf table. |
| Ascend (`DetGemmAscendOp`) | yes | Ascend C (CANN) forward + backward. Mirrors the CUDA kernel's mid-split K tree: 32-element FP32 leaves rounded to BF16, merged with BF16 adds in fixed ascending leaf order; every output row-tile is reduced end-to-end by one AI-core block with a `MAX_BLOCKS`-capped strided launch, so no split-K merge exists. |
| PyTorch (`NativeGemmOp`) | **no** | Plain `torch.matmul`. Reference & benchmark target ONLY — cuBLAS is not batch-invariant. Excluded from registry dispatch. |

Registry dispatch for `det_gemm` includes only the deterministic backends
(CUDA → Triton on CUDA/ROCm, Ascend on NPU). The PyTorch op must be called
explicitly.

### Ascend NPU backend

`DetGemmAscendOp` implements the same strict contract on the NPU through
`_C_npu.det_gemm_ascend_*` (Ascend C, built with `KERNEL_ALIGN_FORCE_ASCEND=1`):

- **Entry points mirror the CUDA surface 1:1**: `det_gemm_ascend_fwd`,
  `fwd_rhs_transposed`, `fwd_fp32`, `da`, `db`, `db_transposed`. Backward
  reuses the forward kernel on transposed operands (`dA = dC @ Bᵀ`,
  `dB = Aᵀ @ dC`; `db_transposed` stores the weight gradient born contiguous
  in the canonical `[N,K]` layout).
- **Reduction tree**: 32-element leaves accumulate in FP32 in ascending order
  and round once to BF16 (round-to-nearest-even); leaves merge through the
  CUDA `mid_tree_merge_count` mid-split tree of BF16 adds. A contiguous
  half-K GEMM is one child of the tree, so simulated TP=2 (a+b) matches
  TP=1 bitwise — the same TP contract as CUDA/Triton.
- **Batch-invariance**: each `(row, 128-column tile)` is processed end-to-end
  by one AI-core block in fixed leaf order; tiles are strided across at most
  128 blocks, so per-element numerics depend only on `R`, never on `M` or
  block assignment.
- The Ascend vector unit's fixed 32-lane MAC order inside a leaf differs from
  CUDA's sequential leaf accumulation, so cross-platform bitwise parity with
  the CUDA kernel is not claimed — the guarantee is batch-invariant
  determinism and the contiguous-half-K TP property (the same platform-level
  contract every other Ascend kernel in this repo provides).

Dtypes: BF16 in, FP32 accumulation, BF16 out (`forward_fp32` returns FP32).
The reduction dimension is capped at 32768 (the training contract), matching
the CUDA tree-depth budget.

## Usage

```python
from rl_engine.runtime.registry import kernel_registry
gemm = kernel_registry.get_op("det_gemm")     # CUDA if built, else Triton
c = gemm(a, b)                                 # a:[M,K] bf16, b:[K,N] bf16
```

## Scope

In: single-rank forward + backward, BF16 / FP32-accum, SM80+.
Out: tensor-parallel GEMM (WS2), FP8, ROCm-native kernel (Triton covers ROCm).

## Parallel evaluation of the K tree (CUDA)

Every kernel evaluates the same K tree: leaves of up to 32 values in FP32, rounded to BF16,
then added pairwise with one BF16 rounding per node. With few output tiles (decode, narrow
projections) one thread or block per output leaves most of the GPU idle, so the work inside
the tree is spread out. Neither case changes a bit:

- **SM90 tile kernel.** The top levels of the tree are computed by separate blocks and merged
  with the same BF16 additions in the same pairing. `RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT`
  limits the number of levels (default 4, which is 16 subtrees; 0 turns the split off). Each
  part keeps at least 256 of K, or 768 when there are more parts than SMs, because the merge
  of shorter parts costs more than it saves.
- **Other GPUs.** `det_gemm_fwd_rhs_transposed` with at most 32 rows and K >= 256 runs one leaf
  per thread. A K without an even split down to one leaf width uses the scalar kernel.

ROCm builds keep the scalar kernel.

`rl_engine._C.det_gemm_grouped_rhs_transposed(a, bt, row_group)` multiplies row `r` of
`a [R, K]` by `bt[row_group[r]]`, with `bt [G, N, K]`. Each row has the bits of
`det_gemm_fwd_rhs_transposed(rows of its group, bt[g])`. On the SM90 tile kernel every group
must fill whole tiles of `det_gemm_group_row_tile()` rows (128), so the caller pads; elsewhere
that value is 1. It is the value of the current device. Group ids are not range-checked.

## Performance

`det_gemm` trades speed for determinism. The native CUDA kernel is slow by
design on paths without the SM90 TMA schedule; see
`benchmarks/operators/gemm/benchmark_det_gemm.py`. Overhead is reported vs cuBLAS
with TF32 disabled (the fair, same-FP32-path baseline), not as a speedup. A
slower deterministic baseline is the accepted first milestone (#146).

### Fused canonical-leaf groups (CUDA)

The baseline Triton tree materializes every leaf and every internal node of the
K-reduction tree. The CUDA fused schedule evaluates `GROUP` consecutive
canonical leaves and their shared subtree in one program, so only the subtree
root reaches global memory; the remaining tree uses the existing reduction
kernels. The arithmetic is unchanged: FP32 leaves in ascending K order, one
BF16 rounding per leaf, and BF16 tree nodes added in FP32 and rounded once.

The schedule is selected automatically when all of these hold:

- CUDA, BF16 inputs, contiguous operands, no caller `out` buffer, no transposed
  output, and no `preserve_a_strides` view;
- the canonical K tree has a power-of-two leaf count of at least 8;
- on SM12x, where the FP32 `tl.dot` leaf has been checked bit-for-bit against
  the scalar leaf. Other CUDA architectures keep the established schedule
  until their dot lowering is validated; forcing `fused_dot=True` there raises
  a `RuntimeError` instead of running an unvalidated leaf.

Validated on one RTX 6000D (85 GB, SM120), torch 2.11.0+cu128 / Triton 3.6.0,
median of 5 iterations after 3 warmups:

| shape | M | K | N | legacy Triton | fused Triton | speedup |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 16 | 2048 | 4096 | 0.136 ms | 0.095 ms | 1.4x |
| gate/up | 700 | 2048 | 12288 | 4.229 ms | 1.395 ms | 3.0x |
| lm_head | 16 | 2048 | 151936 | 4.636 ms | 0.915 ms | 5.1x |
| lm_head | 700 | 2048 | 151936 | 179.9 ms | 21.2 ms | 8.5x |
| qkv | 4096 | 4096 | 12288 | 51.5 ms | 16.6 ms | 3.1x |
| o_proj | 4096 | 4096 | 4096 | 14.4 ms | 5.1 ms | 2.8x |
| mlp_up | 4096 | 4096 | 14336 | 62.6 ms | 19.5 ms | 3.2x |
| lm_head | 4096 | 4096 | 32000 | 221.1 ms | 49.6 ms | 4.5x |
| lm_head | 1024 | 4096 | 151936 | 934.4 ms | 68.9 ms | 13.6x |
| mlp_dn | 4096 | 12288 | 4096 | 72.0 ms | 20.8 ms | 3.5x |
| mlp_dn | 4096 | 14336 | 4096 | 74.7 ms | 21.1 ms | 3.6x |

The fused path also reduces the temporary footprint from
`node_count(K) * M * N` BF16 elements to the subtree-root tree
(`node_count(n_leaves / GROUP) * M * N`) and chunks the row dimension at the
same workspace cap as the baseline. `python -m pytest
tests/ops/gemm/test_det_gemm.py -q -k triton` checks the fused and legacy
schedules against the sequential FP32/BF16 oracle bit-for-bit, including
backward and chunked shapes.
