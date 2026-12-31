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
- BF16 inputs with a fixed reduction order, no TF32 and no split-K.
- Bitwise-identical output for a fixed row across batch=1/N, chunked-prefill
  on/off, and padding layouts.

## Backends

| Backend | Deterministic | Notes |
|---|---|---|
| CUDA (`DetGemmOp`) | yes | Fixed reduction tree with a scalar path and optional SM90 tensor-core tiles. See the FP32 profiles below. |
| Triton (`TritonDetGemmOp`) | yes | Autotune/split-K disabled. CUDA fuses canonical leaf groups; SM12x uses an FP32 IEEE dot leaf, other CUDA keeps the established schedule. ROCm keeps the swept gfx942 leaf table. |
| Ascend (`DetGemmAscendOp`) | yes | Ascend C (CANN) Cube + Vector forward and backward. Mirrors the CUDA kernel's mid-split K tree: 32-element leaves are accumulated in FP32 on the Cube unit and rounded once to BF16, then merged by BF16 adds in fixed ascending leaf order; every output (row, 128-column tile) is produced by the Cube 64x128x32 leaf passes and merged by one Vector block in fixed mid-split order, so no split-K merge exists. Reductions up to `32 × 2^20 = 33,554,432` elements. |
| PyTorch (`NativeGemmOp`) | **no** | Plain `torch.matmul`. Reference & benchmark target ONLY — cuBLAS is not batch-invariant. Excluded from registry dispatch. |

Registry dispatch for `det_gemm` includes only the deterministic backends
(CUDA → Triton on CUDA/ROCm, Ascend on NPU). The PyTorch op must be called
explicitly.

### Native CUDA FP32 profiles

- `forward_fp32(a, b)` returns the same bits as `op(a, b).float()`. Each leaf
  accumulates in FP32, then the leaves and tree merges round to BF16. Only the
  final store widens the result. Triton and MUSA have their own accumulation
  rules, so this equivalence applies only to the native CUDA tree.
- `forward_accum_fp32(a, b)` uses a fixed 256-thread rowwise reduction in FP32
  on Hopper. Each call materializes a contiguous transpose of `b` and converts
  both inputs to FP32 as needed. Build with `KERNEL_ALIGN_FORCE_SM90=1` for
  this binding and `KERNEL_ALIGN_DET_GEMM_SM90=1` for the tiled tree.

Both operands must be on the same CUDA device. Kernels run on that device's
current stream, and an empty reduction returns zeros.

### Ascend NPU backend

`DetGemmAscendOp` implements the same strict contract on the NPU through
`_C_npu.det_gemm_ascend_*` (Ascend C, built with `KERNEL_ALIGN_FORCE_ASCEND=1`):

- **Entry points mirror the CUDA surface 1:1**: `det_gemm_ascend_fwd`,
  `fwd_rhs_transposed`, `fwd_fp32`, `da`, `db`, `db_transposed`. Backward
  reuses the forward kernel on transposed operands (`dA = dC @ Bᵀ`,
  `dB = Aᵀ @ dC`; `db_transposed` stores the weight gradient born contiguous
  in the canonical `[N,K]` layout).
- **Reduction tree**: 32-element leaves accumulate in FP32 in ascending order
  on the Cube unit (`Mmad`) and round once to BF16 (Fixpipe `F322BF16`,
  round-to-nearest-even); leaves merge through the CUDA `mid_tree_merge_count`
  mid-split tree of BF16 adds on the Vector unit. When the two halves are
  leaf-aligned (i.e. `K % 64 == 0`), a contiguous half-K GEMM is one child of
  the tree, so simulated TP=2 (a+b) matches TP=1 bitwise — the same TP contract
  as CUDA/Triton. A split that lands inside a 32-element leaf pads each half
  separately and is not bitwise.
- **Reduction length**: `TREE_DEPTH = 20` supports `R <= 32 × 2^20 =
  33,554,432`, lifting the previous 32,768 cap. This covers long-context
  weight gradients (`R = tokens`) and the vocab-sized LM-head input gradient
  (`R = 151936`, issue #761) without a split path.
- **Batch-invariance**: each `(row, 128-column tile)` goes through the same
  Cube leaf passes and one Vector mid-split merge in fixed leaf order; row
  chunks are strided across a fixed number of blocks, so per-element numerics
  depend only on `R`, never on `M` or block assignment.
- **Weight gradient**: `DetGemmAscendOp.linear` computes `dA = dC @ W` and
  `dW = dCᵀ @ A`. The direct `fwd(dCᵀ, A)` layout is used when `N >= K` and
  the transposed `dC` copy fits a 128 MiB budget (1.03-1.81x on 910B3);
  otherwise it uses the canonical `db_transposed` layout. The two are
  bitwise identical.
- The Cube unit's FP32 leaf accumulation order differs from CUDA's sequential
  leaf accumulation, so cross-platform bitwise parity with the CUDA kernel is
  not claimed — the guarantee is batch-invariant
  determinism and the contiguous-half-K TP property (the same platform-level
  contract every other Ascend kernel in this repo provides). Within Ascend,
  the Cube leaf order and torch_npu's FP32 matmul can round one 32-product
  sum to adjacent BF16 leaves; the forward test allows a bounded envelope for a
  rare boundary element. The envelope scales with each reduction node's own
  magnitude (one BF16 ULP per add along the affected leaf's path), not with
  `ULP(max leaf)` — a naive `depth × ULP(max leaf)` bound is not a valid worst
  case because large partial sums that cancel can round by a much larger ULP,
  so it would reject a valid single-ULP leaf rounding.

Dtypes: BF16 in, FP32 accumulation, BF16 out (`forward_fp32` returns FP32).

## Usage

```python
from rl_engine.runtime.registry import kernel_registry
gemm = kernel_registry.get_op("det_gemm")     # CUDA if built, else Triton
c = gemm(a, b)                                 # a:[M,K] bf16, b:[K,N] bf16
```

## Scope

In: single-rank forward + backward, BF16 / FP32-accum, SM80+.
Out: tensor-parallel GEMM (WS2), FP8, ROCm-native kernel (Triton covers ROCm).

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
