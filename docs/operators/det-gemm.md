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

## GLM-5.4 projection GEMM qualification (RFC #1388 work item 13)

The `det_gemm` kernel and backend code are reused without modification (the
reference gold module gains `ElementSplitTreeReferenceOp`) to qualify the six
GLM-5.4 projection GEMMs
at pinned dimensions: **Q-A** `6144→2048`, **Q-B** `2048→16384`
(`64×(192+64)`), **KV-A** `6144→576` (`512+64`), **KV-B** `512→28672`
(`64×(192+256)`), **O** `16384→6144`, and **LM** `6144→154880` (padded
`155648`). Weights use the native `[N, K]` layout with no bias; every
projection qualifies its forward output and input gradient `dX`.

- Design and acceptance matrix:
  [`glm54-projection-gemm-design.md`](../architecture/glm54-projection-gemm-design.md)
  and the one-pager
  [`glm54-projection-gemm-onepager.md`](../architecture/glm54-projection-gemm-onepager.md).
- Frozen constants, input construction, path/backend recording, and same-path
  gold selection live in
  `rl_engine/validation/operators/glm54_projection.py`.
  `ElementSplitTreeReferenceOp` (in `rl_engine/reference/gemm/det_gemm.py`)
  supplies the element-midpoint K-tree gold for the Triton tree and CUDA naive
  paths; `DetGemmTreeReferenceOp` remains the leaf-space 32-wide SM90 gold.
- The reusable qualification harness lives in
  `rl_engine/validation/operators/glm54_projection_qualification.py`; the CLI
  entry point `tools/validation/operators/check_glm54_projection_gemm.py` is a
  thin wrapper around it. On a 1× H20 96GB SM90 host run:

  ```bash
  RL_KERNEL_DET_GEMM_BACKEND=sm90 python \
    tools/validation/operators/check_glm54_projection_gemm.py \
    --device cuda --candidate both \
    --output reports/experiments/glm54-projection-gemm/h20_qualification.json
  ```

  It emits structured JSON evidence (environment, accuracy/diagnostics,
  row-wise raw-bit invariance, tiling/split policy, LM real/padded special
  cases, fail-closed negative controls, path assertions, pending items) and
  exits non-zero on any enforced failure. Non-enforced C-CUBLASLT rows
  (`enforced=false`, with a `limitation` note) may record `passed=false`
  without failing the run and must be checked separately in the JSON.
  Thresholds are resolved only through `rl_engine/contracts/numerical.py` and
  `ws1.json` (no private thresholds).
- CPU contract, reference, comparator, and harness tests:

  ```bash
  python -m pytest tests/ops/gemm/test_glm54_projection_gemm.py \
    tests/validation/operators/test_glm54_projection_harness.py -q
  ```

Known limitations / pending qualifications:

- **LM `dX` naive fallback**: the LM input gradient reduces over
  `K=154880` (padded `155648`), above the SM90 K-tree budget
  (`K/32 > 1024`); `_C.det_gemm_fwd` selects the deterministic scalar naive
  element-midpoint kernel. It is qualified on its own gold and is not claimed
  as an SM90 fast path. The SM90 `TREE_DEPTH` extension is a separate kernel
  decision.
- **Cross-backend topology**: `DetGemmTreeReferenceOp` (SM90 leaf-space 32-wide)
  and `ElementSplitTreeReferenceOp` (Triton / CUDA naive element-midpoint)
  differ bitwise on non-power-of-two K; CUDA and Triton are qualified against
  their own topology gold and raw-bit invariance, not against each other.
- **Padded vocab 155648**: real vocab 154880 and projection shapes are pinned
  from RFC #1388 §2 / the Miles snapshot; a read-only check of the row 04
  design document matched the real shapes, but no row 04 fixture artifact was
  available and padded width 155648 remains pending row 04/28 confirmation
  (design §5 R5). Real columns are gated; padding columns are isolated and
  excluded from accuracy.
- **Optional backends/next stages**: `cublaslt_nosplitk` is an optional
  non-tree second strict backend run in its own subprocess with its startup
  environment contract; ROCm gfx942/gfx950 qualification is a separate stage.
  H20 GPU evidence is produced only by running the command above on the target
  host and is not claimed from CPU tests.
- **Evidence assumptions**: the JSON evidence records the synthetic input
  distribution (`input_distribution`), lists the frozen design §5 R1–R12
  assumptions as `pending_confirmation` (`confirmations`, with key items also in
  `pending`), and records the read-only row 04 design check in
  `dimension_reconciliation`. CPU tests are not GPU evidence.
