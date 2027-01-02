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
- BF16 inputs, FP32 accumulation, no TF32, no split-K, fixed K-loop order.
- Bitwise-identical output for a fixed row across batch=1/N, chunked-prefill
  on/off, and padding layouts.

## Backends

| Backend | Deterministic | Notes |
|---|---|---|
| CUDA (`DetGemmOp`) | yes | Naive FP32 scalar kernel by default (SM80+, the correctness ground truth). An opt-in tensor-core path (TMA + `mma.sync.m16n8k16`, same mid-split K tree) builds for SM90/SM100/SM120 and is enabled with `KERNEL_ALIGN_DET_GEMM_TC=1`. |
| Triton (`TritonDetGemmOp`) | yes | Autotune/split-K disabled. CUDA fuses canonical leaf groups; SM12x uses an FP32 IEEE dot leaf, other CUDA keeps the established schedule. ROCm keeps the swept gfx942 leaf table. Portable / ROCm fallback and cross-backend reference. |
| Ascend (`DetGemmAscendOp`) | yes | Ascend C (CANN) Cube + Vector forward and backward. Mirrors the CUDA kernel's mid-split K tree: 32-element leaves are accumulated in FP32 on the Cube unit and rounded once to BF16, then merged by BF16 adds in fixed ascending leaf order; every output (row, 128-column tile) is produced by the Cube 64x128x32 leaf passes and merged by one Vector block in fixed mid-split order, so no split-K merge exists. Reductions up to `32 × 2^20 = 33,554,432` elements. |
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

### Tensor-core path (opt-in, SM90 / SM100 / SM120)

Hardware validation for this path is on SM120 (RTX 5090); SM90/SM100 are build-
supported but not run on hardware in this PR.

`csrc/cuda/gemm/det_gemm_kernel.cu` also carries a tensor-core path: TMA
(`cp.async.bulk.tensor`) + warp-level `mma.sync.m16n8k16` (BF16 in, FP32
accum), the same mid-split K tree, no split-K. It builds for SM90, SM100 and
SM120. It is **opt-in** because it is a different (not bitwise-equal) numerical
path from the naive kernel:

- Build: `RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_DET_GEMM_TC=1 python -m pip install --no-build-isolation -e .`
  (install a matching CUDA-enabled PyTorch first; the alias is
  `KERNEL_ALIGN_DET_GEMM_SM90=1`). `--no-build-isolation` lets the build use the
  installed PyTorch, and `RL_KERNEL_REQUIRE_EXT=1` fails if `_C` cannot be built.
  It uses a det_gemm-specific macro (`RL_KERNEL_ENABLE_DET_GEMM_TC`) so enabling it
  does not also compile the SM90 code paths in the MoE sources.
- Requires `N % 64 == 0` and `K % 32 == 0`. M need not be aligned: it is padded to
  the next multiple of 128 (e.g. M=129 → 256). **Every M uses the same kernel**,
  because M is the batch dimension and switching kernels by M would itself break
  batch-invariance.
- **Prefill (large M)** is ~12–13× faster than the naive kernel on RTX 5090.
  **Decode (M=1/8)** is slower than naive because M is padded to 128 — opt in
  only for prefill-heavy workloads.
- Only the forward GEMM uses the tensor-core kernel. The backward helpers
  (`da`, `db`, `db_transposed`) stay on the naive deterministic path, so the
  autograd worker does not depend on TMA descriptor encoding.
- Numerical: both paths are batch-invariant and deterministic but **not bitwise
  equal** (the intra-leaf accumulation order differs; the BF16 tree rounds every
  node, so under cancellation a one-ULP leaf flip can grow). The det_gemm contract
  is **per-path bitwise batch-invariance**, not cross-path equality. When the
  tensor-core path is built, the generic forward reference-equality tests skip
  the CUDA backend; the forward path is covered by the bitwise batch-invariance
  suite plus a non-negative (no-cancellation) accuracy check against the
  fp32-leaf reference, and the backward paths keep reference-equality coverage.
  The default naive build keeps every reference-equality test exact.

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

### Opt-in tensor-core path (CUDA, SM90/SM100/SM120)

RTX 5090 (SM120), BF16, `KERNEL_ALIGN_DET_GEMM_TC=1` (tensor-core) vs the
default naive kernel and cuBLAS (TF32 off):

| shape | naive | tensor-core | cuBLAS | tc vs naive |
|---|---|---|---|---|
| qkv 4096×4096×12288 | 79.49 ms | 6.03 ms | 1.80 ms | 13.2× |
| o_proj 4096×4096×4096 | 25.21 ms | 2.11 ms | 0.66 ms | 12.0× |
| mlp_up 4096×4096×14336 | 97.29 ms | 7.21 ms | 2.23 ms | 13.5× |
| decode M=1 1×4096×4096 | 0.151 ms | 0.358 ms | 0.027 ms | 0.42× |

The tensor-core path is ~3.3× slower than cuBLAS on prefill (the determinism
tax) but ~12–13× faster than naive; on decode it is slower than naive because M
is padded to 128.
