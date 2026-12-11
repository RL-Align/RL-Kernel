# Qwen4-35B-A3B reuse qualification on Hopper

QW4-08 exercises ten existing CUDA operator families on one NVIDIA H100 NVL (SM90, 132 SMs).
The run used kernel base `93384d0f`, driver 580.105.08, PyTorch 2.14.0+cu130 and CUDA 13.0.
The geometry follows model revision `849378c8db0d4537b7c6731738147378729d8920`, Transformers
`qwen4_exp` (`modeling_qwen4_exp.py`), and TP1 QSA/PLE projection layout
`90d317c06a31765c1ab8326ac1afe60533be01a4`. The artifact contains the extension SHA-256,
exact profiler event names, errors, `gating_properties`, `release_gate`, and timings for each case.
[Hopper qualification JSON](../validation/qwen4-qw4-08-reuse-qualification-hopper.json)

Across 1,250 operator/profile/shape/direction checks against the unmodified upstream `93384d0f`
operators, **1,106 passed, 138 qualified with a gap, 4 failed closed as unsupported and 2 had
a missing binding**. The passes include the embedding bounds check and all 12 4-stream HC/PLE
grouped RMSNorm cases (`T ∈ {1, 16, 256, 2048}`). The four `fail_closed_unsupported` cases
reject MoE `top_k=8`, dense attention `D=72` and `D=256`, and fused linear logprob label `−100`.
Both `missing_binding` cases require the unbound `det_gemm_rowwise_fwd_fp32` symbol. The JSON
reports all four counts in `status_counts` and separates report collection
(`release_gate.collection_complete = true`) from per-entry release approval (`45` releasable
entries, `19` blocked entries across `64` `(family, operator, profile, direction)` entries,
blocking `missing_binding` canonical entries, `fail_closed_unsupported` / `qualified_with_gap`
scopes, and `pending_model_semantics` for QSA top-k awaiting `QW4-23`, while reporting
independent per-projection `releasable_shapes` / `blocked_shapes` on dense GEMM).

## RFC §5.1 coverage

| Row | Capability | Disposition and owner |
|---:|---|---|
| 1 | Token embedding | Direct CUDA qualification, QW4-08 |
| 2 | Untied LM head | Direct CUDA qualification, QW4-08 |
| 3 | Selected-token logprob | Direct CUDA qualification, QW4-08 |
| 4 | RMSNorm | Direct CUDA qualification, QW4-08 |
| 5 | Dense deterministic GEMM | Direct CUDA qualification, QW4-08 |
| 6 | SiLU and SwiGLU | Direct CUDA qualification, QW4-08 |
| 7 | Shared-expert MLP and sigmoid gate | Direct CUDA qualification, QW4-08 |
| 8 | MoE route plan, dispatch and combine | Direct CUDA qualification, QW4-08 |
| 9 | Stable per-row top-k | Direct CUDA qualification, QW4-08 |
| 10 | Collectives and canonical CP algorithms | Multi-GPU TP/EP/CP integration, outside single-GPU scope |
| 11 | Dense deterministic attention | Direct CUDA qualification, QW4-08 |
| 12 | GDN golden and numerics | Reference only on this base. Device work belongs to QW4-14–19. |
| 13 | GRPO, ratio/KL, packing and sampling | Local reference smoke in QW4-08. Full recipe belongs to QW4-49/55. |
| 14 | vLLM rollout adapter | Integration binding, QW4-48 |
| 15 | verl engine and vLLM plugin pattern | Integration template, QW4-07/48/50 |
| 16 | Provenance and ablation | QW4-08 emits per-case provenance. QW4-02 owns the 40-layer trace. |

The row 13 CPU fixture packs two sequences with cumulative lengths `[0,2,3]` and restores
their padding. Equal policy, reference and old logprobs yield ratio 1 and KL 0. With rewards
`[1,-1]` and two versus one active tokens, GRPO loss is −1/3. Four sampled IDs all belong to
the `top_k=20, top_p=0.95` support over the real vocabulary.

## Direct CUDA results

| Row | Verdict on the specified profile | Observed launches and result |
|---:|---|---|
| 1 | `qualified_with_gap` | `embedding_sm90_forward_kernel` matches `F.embedding` exactly. Sorted-segment backward repeats exactly and preserves fixed contributions. Reordering duplicate IDs changes the direct BF16 sum. The canonical embedding gives the FP64 sum in both orders. |
| 2 | Direct `dW` qualifies with a gap, canonical backward has a `missing_binding` | `lm_head_sm90_forward_kernel` and scalar `det_gemm_naive` for `dX` preserve token rows. At T=64 the repeated `dW` is identical, but adding a zero-gradient row changes it. |
| 3 | Mixed | `batch_invariant_logp_sm90_kernel` and Triton `_batch_invariant_logp_bwd_kernel` pass, including ignored rows. FP32 `DeterministicLogpCUDAOp` passes forward and backward. WS2 tile stats and backward pass. Both linear-logprob profiles exhibit backward layout gaps. The fast entry rejects −100. |
| 4 | BF16 pre-folding qualifies with a gap for forward and `dX`. Its trainable `dW`, standard weights, FP32 effective weights, and 4-stream HC/PLE grouped RMSNorm pass. | `rmsnorm_fwd_kernel`, `rmsnorm_bwd_dx_kernel` and `reduce_rows_fp32_left_fold_kernel` preserve raw-bytes batch layouts at `D=128,256,2048` and on `[T, 4, 2048]` (`T ∈ {1,16,256,2048}`) per-stream independent weights. |
| 5 | SM90 `dW` qualifies with a gap (96 cases across all 24 shapes); cuBLASLt no-split-K passes 503/504 (`23/24` projections releasable in `dW`, HC `8192→4` blocked); canonical CUDA linear has a `missing_binding` | All 24 Qwen4 logical + TP1 vLLM fused projections (with `2048→64` also serving as SM90 TMA control) at `M=1,7,16,64,128,512,2048` exercise forward, `dX` and `dW`. SM90 launches include `det_gemm_sm90_kernel`, `det_gemm_naive` (`N=32`, HC `8192→4`, HC fused `8192→272`) and `det_gemm_db_small_k`. |
| 6 | `passed` | `silu_forward_kernel`, `silu_backward_kernel`, `swiglu_forward_kernel` and `swiglu_backward_kernel` pass at widths 256 and 512. |
| 7 | `qualified_with_gap` | BF16 P5 `fused_shared_expert_sm90` matches the unfused epilogue byte-for-byte. Full forward and both terms of `dX` pass. Appending a masked contributor changes the composed parameter VJPs at T=128 and 1024. |
| 8 | `fail_closed_unsupported` at top-k 8 | The six-slot control launches `count_kernel`, `scan_kernel`, `scatter_kernel` and `slot_sum_kernel`. Dispatch gathers, combine and backward fan-in pass with E=256 and H=2048. |
| 9 | `passed` for baseline ordering, `qualified_with_gap` for MoE ties | `stable_topk_per_row_kernel` matches the PyTorch golden across row ranges, NaN/Inf and short-row padding. The router requires ascending expert IDs on ties. QW4-23 owns confirmation of QSA tie semantics. |
| 11 | `fail_closed_unsupported` at D=72 and 256 | The causal 16-query/2-KV-head D=128 control passes forward and `dQ/dK/dV`, with `qk_kernel`, `masked_softmax_lse_kernel`, `pv_kernel` and the deterministic backward kernels. |

### Reproducing numerical and semantic gaps

* **Embedding.** Use ID 0 three times with upstream BF16 values `[256,1,-256]` at each hidden
  coordinate. Direct `SM90EmbeddingOp` returns 0 in that order and 1 for `[256,-256,1]`.
  With `canonical_embedding`, the second ordering carries logical positions `[0,2,1]`.
  Its keyed FP32 reduction returns 1 at every coordinate of `dW[0]` in both orders, matching
  the FP64 sum. Appending the same ID with zero gradient preserves each entry's result.
* **SM90 & cuBLASLt dense GEMM gaps.** For each projection compare `dY.T @ X` with the result
  after appending `X[:1]` and an all-zero upstream row. The contraction length changes while all
  contributors keep their relative order. SM90 GEMM exposes discrepancies in 96 weight-gradient
  cases across all 24 projections at M=64, 128, 512, 2048. On the `cublaslt_nosplitk` backend,
  503 of 504 cases pass (`24/24` projections releasable in forward and `dX`, `23/24` releasable
  in `dW`); the 4-stream HC `block_inject_weight` shape (`8192→4`) exhibits a CUTLASS `dW`
  zero-grad-row gap at `M=2048` (max `0.03125`, and independent reproducers also trigger at
  `M=512`), so `release_gate` blocks `8192→4` `dW` while allowing the remaining 23 projections to
  release independently. For the LM head the same test changes the reduction length from 64 to 65
  and gives a maximum absolute difference of `0.0009765625`. Arbitrary reversal is a separate
  informational measurement in `permutation_invariance`.
* **Shared expert.** Multiply BF16 hidden rows by packed FC1 weights (2048→1024), split
  gate/up, evaluate `(g * sigmoid(g)) * u` in FP32 and round once to BF16. The fused result
  feeds FC2 (512→2048). Multiply the output by an independent sigmoid projection (2048→1).
  The composed backward rematerializes FC1 and uses the SwiGLU VJP, deterministic linear
  input/weight gradients and the sigmoid derivative. The JSON compares the MLP and gate
  contributions to `dX` separately. At T=128, appending a zero-gradient row changes
  `dW_fc1/dW_fc2/dW_gate` by maxima of 0.25/0.125/1.0. At T=1024 the maxima are 1.0/0.25/4.0. The DSv4
  DeepGEMM shared-expert provider uses FP8 and clamp=10, outside this BF16 profile.
* **Logprob.** The single-device WS2 simulation scans each logical TP2/4/8 shard on the Hopper GPU,
  gathers the owning target logit, concatenates 64 tile partials (3880 columns each) in global
  order and checks exact selected logprob and LSE equality against TP1. For the fused linear
  operator at T>1, prepend one row and reverse the original rows, then restore their order after the
  VJP, and also run row 1 alone as a singleton. The fast backward trace contains
  `fused_linear_logp_backward_dlogits_bf16_row_kernel` and library GEMM launches, including
  split-K reductions whose kernel heuristic varies across Hopper SKUs (e.g., H100 NVL vs. H200).
  On H100 NVL, isolated row 1 differs at `T=8` (`1/2048`, max `2.38e-7`), `T=32` (`3/2048`,
  max `9.54e-7`; H200 observed `20/2048`, max `1.22e-4`), and `T=128` (`1/2048`, max `2.44e-4`,
  plus row-reversal diff `2.44e-4`). For `T=1`, repeating the `target_id=0, dLP=1` singleton to
  batches of 16, 32 and 128 changes `2/2048` fused `dX` elements (max `4.77e-7`) at all three
  batch sizes, while `sm90_deterministic_linear_logp` changes `2/2048` elements at batch 128
  (max `1.22e-4`). Cross-device tests assert bitwise non-equality (`dx_bi = False`,
  `differing > 0`) without hardcoding single-SKU mismatch counts. Filter padding labels before
  calling the fused linear entry.
* **Router.** With 513 equal scores, choosing 512 returns `[512,511,…,1]`. The golden ranks by
  descending `ordered_bits(score)` and descending local index. With 256 tied experts and
  top-k 8 it returns `[255,254,…,248]`. The maintainer contract requires `[0,1,…,7]`.

| Rejected input | Exact exception | Passing control |
|---|---|---|
| Embedding ID 248320 | `RuntimeError: embedding_sm90 token ids must be in [0, 248319], got [248320, 248320]` | In-range IDs at V=248320. This invalid-input check passes. |
| Linear logprob label −100 | `ValueError: target_ids out of range: expected [0, 248319], got [-100, -100]. Mask or filter padding / ignore-index values (e.g. -100) before this op.` | Valid labels at the same geometry |
| Route plan top-k 8 | `ValueError: ids must be [T, 6]` | E=256, top-k 6 |
| Noncausal ViT D=72 | `ValueError: head dim D must be 128, got 72` | Causal GQA D=128 |
| Causal MTP D=256 | `ValueError: head dim D must be 128, got 256` | Causal GQA D=128 |

## Measurement method

Each family resets the seed to 92308. Executable cases record relative L2 and maximum absolute
error over every output element. The predeclared relative L2 limits are 0 for exact goldens,
0.012 for ordinary BF16 operators, 0.025/0.03 for the composed expert forward/backward, and
0.002 or 1e−6 for the selected BF16/FP32 logprob and slot-sum profiles. The JSON identifies the
golden, dtype and threshold for each output. Norm weights use epsilon 1e−6. Bitwise checks compare dtype, shape, and raw storage bytes
(`view(torch.uint8)`, distinguishing `+0.0` from `−0.0`). Each rejected case records the exception
and a passing control, with null latency and launch evidence. An unexpected exception aborts the run.

Latency is the median of three CUDA-event samples following one warmup, including work issued
by the Python operator entry point. Profiling takes place in a separate invocation. Canonical backward
samples time a fresh forward and backward for both the strict and native entries. Other backward
samples use a forward tape prepared before timing. The shared-expert measurement includes backward
rematerialization. Both GEMM ratios use the matching native PyTorch timing from the SM90
process with default BLAS settings. Single-GPU TP simulations measure arithmetic and ownership
only. The JSON retains full kernel event names with template arguments and helper launches.

Each case explicitly records `gating_properties`, `informational_properties` (e.g., arbitrary
contributor `permutation_invariance` on non-canonical `dW` profiles), and `pending_properties`
(e.g., `model_semantics_match` awaiting `QW4-23` on QSA top-k), so downstream consumers can
distinguish gating verdicts from observational or pending fields. Top-level `release_gate` separates completed collection (`collection_complete: true`) from
formal per-entry release approval: an entry (or GEMM `(K, N)` projection) is `releasable: true`
iff all required cases have `status == "passed"`, every gating property holds, and
`pending_properties` is empty (`releasable: false` for `missing_binding`,
`fail_closed_unsupported`, `qualified_with_gap`, and `pending_model_semantics`).

### Canonical CUDA entries

The canonical embedding and RMSNorm fixtures check forward and backward against FP64,
including a keyed row permutation and an inactive row with zero upstream gradient. At
T=3, canonical embedding returns 1 in both duplicate-ID orders. At T=16 and D=2048,
canonical RMSNorm uses the FP32 effective weight.

| Canonical entry and direction | Qwen4 geometry | Qualification evidence |
|---|---|---|
| `canonical_embedding`, forward and backward | T=3, V=248320, H=2048 | SM90 embedding lookup, keyed sort and indexed reduction |
| `canonical_cuda_rmsnorm`, forward and backward | T=16, D=2048 | RMSNorm forward, input gradient and FP32 left-fold weight reduction |
| `canonical_cuda_lm_head_fp32`, forward | T=16, H=2048, V=248320 | `lm_head_sm90_forward_kernel<float, float>` |
| `canonical_cuda_lm_head_fp32`, backward | Same untied LM head | Missing rowwise GEMM binding. The direct `SM90LMHeadOp` `dX` is the passing control. |
| `canonical_linear_fp32(..., family="cuda")`, forward | M=16, 2048→9216 QSA projection | Missing rowwise GEMM binding. The control calls `DetGemmOp.linear` at the same shape. Forward rejection prevents a backward measurement. |

On `93384d0f`, `csrc/cuda/embedding/embedding_lm_head_sm90.cu:317` defines
`det_gemm_rowwise_fwd_fp32`. The Python bindings in `csrc/bindings/ops.cpp` omit it.
The two affected calls raise `AttributeError: module 'rl_engine._C' has no attribute 'det_gemm_rowwise_fwd_fp32'`.
The harness requires that exact diagnostic and a measured passing control for each
`missing_binding` verdict, and `release_gate` marks both canonical entries `releasable: false`
with `blocking_reasons: ["missing_binding"]` so report collection completes without approving
unbound entries. It reserves `fail_closed_unsupported` for an operator's intentional
`ValueError` or `RuntimeError` rejection of a Qwen4 shape or input.

### Effective RMSNorm weights and 4-stream HC/PLE grouping

At T=2048, the same CUDA op processed identical BF16 inputs twice. One call received
`bf16(1 + w.float())`, the other received the FP32 effective weight. The largest forward change was one
BF16 ULP at each width. Standard weights and FP32 effective weights passed the independent FP64
reference and fixed-contribution forward/backward checks across T=1,16,256,2048.

| Width | Differing forward outputs / elements | Fraction | Max absolute difference |
|---:|---:|---:|---:|
| 2048 | 1,101,882 / 4,194,304 | 26.27% | 0.03125 |
| 256 | 147,701 / 524,288 | 28.17% | 0.03125 |
| 128 | 65,014 / 262,144 | 24.80% | 0.03125 |

All 12 pre-folded shapes qualify with a gap in forward and `dX`. At T=16, D=2048,
pre-folding changes 8,926 of 32,768 `dX` elements (maximum 0.03125) with identical
inputs and upstream gradients. Both effective weights derive from the same trainable BF16
offset. Differentiating through each expression gives bit-identical BF16 gradients for
that parameter at all 12 shapes, so all 12 `dW` verdicts pass.

The JSON retains the intermediate weight-gradient comparison under
`fp32_1_plus_w.effective_weight_gradient`. At T=16, D=2048, all 2,048 intermediate
gradients differ between BF16 and FP32 (maximum 0.031219482421875). Casting the FP32
intermediate to BF16 gives exact equality at every shape.

For 4-stream HC/PLE (`Qwen4ExpTextRMSNorm(8192, group_size=2048)` with 4 independent 2048-wide
weights), the `[T, 4, 2048]` fixtures across `T ∈ {1, 16, 256, 2048}` with distinct per-stream
input scales and distinct per-stream weights call `RMSNormCudaOp` per stream. All 12 forward,
`dX`, and per-stream `dW` checks pass against the independent FP64 reference (max rel L2
`0.00171`) with raw-bytes batch invariance. At `T=16` against the BF16 model reference (`131,072`
elements), per-stream calls have `0` differing elements, whereas sharing stream-0 weights
corrupts `98,206 / 131,072` (74.93%, max `3.96875`) and normalizing across flat width `8192`
corrupts all `131,072 / 131,072` (100%, max `5.4375`).

### GEMM projection map and dispatch

All 24 dense linear projection shapes from `modeling_qwen4_exp.py` and vLLM PR #71659 TP1
`packed_modules_mapping` fused paths are listed in `report["projection_map"]` and qualified
across `M ∈ {1, 7, 16, 64, 128, 512, 2048}` on both backends: QSA
(`2048→8192/512/640/9216/9856`, `4096→2048`), GDN (`2048→12288/8192/4096/64/32`, `4096→2048`),
4-stream HC (`8192→256`, `256→8192`, `8192→4`, `8192→272`), PLE (`2048→8192/2048/10240`), MoE
router/down (`2048→256`, `512→2048`), and Vision ViT-27 / Merger (`1152→1152/3456/4304`,
`4304→1152`, `4608→4608/2048`). Packed `2048→1024` and gate `2048→1` are qualified in row 7;
`2048→248320` is qualified in rows 2–3.

The main forward dispatcher pads positive M to a multiple of 128. The SM90 TMA kernel checks
`M_padded % 128 == 0`, `N % 64 == 0`, `K % 32 == 0` and `K <= 32768`. At `K=2048, N=64` (GDN
fused `in_proj_ba`, also serving as the SM90 TMA control), raw `M=1,7,128` all launched
`det_gemm_sm90_kernel`. `N=32`, HC `8192→4`, and HC fused `8192→272` (`272 % 64 ≠ 0`) launched
`det_gemm_naive`. LM-head `dX` contracts over `K=248320` and also launched the internal scalar
K-tree kernel. The scalar launch has its own measured accuracy and latency.

For the TP1 2048→9216 projection at M=128, SM90 forward and `dX` launched
`det_gemm_sm90_kernel<__nv_bfloat16, false>`, and `dW` launched its transposed-output
`true` instantiation. The cuBLASLt worker recorded `nvjet_sm90_tst_144x64_64x8_1x2_h_bz_TNN`,
`nvjet_sm90_tst_64x32_64x16_1x2_h_bz_NNT` and `nvjet_sm90_tst_192x192_64x3_1x2_h_bz_coopB_NTN`
respectively. Across 504 cuBLASLt cases, 503 passed with no split-K launch (`24/24` projections
releasable in forward and `dX`, `23/24` in `dW`), and HC `8192→4` `dW` at `M=2048` qualified with
a batch-invariance gap.

### Representative H100 NVL timings

| Operator and workload | Strict ms | Native ms | Strict/native |
|---|---:|---:|---:|
| Embedding forward, T=128 | 0.133 | 0.046 | 2.92× |
| Untied LM head forward, T=16 | 17.824 | 0.328 | 54.38× |
| Untied LM head `dX`, T=16 | 46.887 | 0.349 | 134.42× |
| Untied LM head `dW`, T=16 | 4.505 | 0.373 | 12.09× |
| Batch-invariant selected logprob forward, T=32 | 0.198 | 0.147 | 1.35× |
| WS2 selected logprob and LSE, T=32 | 0.814 | 0.253 | 3.21× |
| Fused linear logprob forward, T=32 | 4.675 | 0.478 | 9.79× |
| RMSNorm BF16 pre-folded forward, T=D=2048 | 0.082 | 0.090 | 0.91× |
| RMSNorm 4-stream HC/PLE forward, T=16 | 0.060 | 0.184 | 0.32× |
| TP1 Q+gate+KV, 2048→9216, M=128, SM90 | 0.188 | 0.061 | 3.08× |
| TP1 Q+gate+KV, 2048→9216, M=128, cuBLASLt | 0.061 | 0.061 | 1.01× |
| TP1 Q+gate+KV+indexer, 2048→9856, M=128, SM90 | 0.193 | 0.060 | 3.20× |
| TP1 Q+gate+KV+indexer, 2048→9856, M=128, cuBLASLt | 0.064 | 0.060 | 1.05× |
| TP1 PLE fused KV, 2048→10240, M=128, SM90 | 0.191 | 0.062 | 3.08× |
| TP1 PLE fused KV, 2048→10240, M=128, cuBLASLt | 0.065 | 0.062 | 1.06× |
| TP1 GDN fused QKVZ, 2048→12288, M=128, SM90 | 0.191 | 0.059 | 3.25× |
| TP1 GDN fused QKVZ, 2048→12288, M=128, cuBLASLt | 0.067 | 0.059 | 1.13× |
| TP1 HC fused down+inject+pad, 8192→272, M=128, SM90 | 0.561 | 0.062 | 9.07× |
| TP1 HC fused down+inject+pad, 8192→272, M=128, cuBLASLt | 0.069 | 0.062 | 1.12× |
| 4-stream HC down, 8192→256, M=128, SM90 | 0.418 | 0.059 | 7.07× |
| 4-stream HC down, 8192→256, M=128, cuBLASLt | 0.078 | 0.059 | 1.33× |
| SwiGLU forward, T=256, I=512 | 0.048 | 0.041 | 1.16× |
| Shared-expert BF16 chain forward, T=128 | 0.236 | 0.195 | 1.21× |
| Shared-expert composed backward, T=128 | 0.826 | 0.553 | 1.49× |
| Six-slot combine, T=16 | 0.044 | 0.327 | 0.13× |
| Stable top-512, 3 rows × 4096 columns | 0.050 | 0.788 | 0.06× |
| Causal GQA D=128 control forward, B=2, S=8 | 0.067 | 0.080 | 0.84× |

## Reproduce on Hopper (H100/H200)

Run from the repository root on one CUDA Hopper (SM90) GPU with the compiled `rl_engine._C` extension:

```bash
export TMPDIR="${TMPDIR:-/tmp}/qwen4_qw4_08_tmp"
export TRITON_CACHE_DIR="${TMPDIR}/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"

python -m pytest -v -rs --basetemp="${TMPDIR}/pytest" \
  tests/models/qwen4/test_reuse_shape_qualification.py

python -m benchmarks.models.qwen4.benchmark_reuse_qualification --out docs/validation/qwen4-qw4-08-reuse-qualification-hopper.json
```

The benchmark starts a fresh process per GEMM backend. The cuBLASLt worker sets
`RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk`, `CUBLAS_WORKSPACE_CONFIG=:16:8` and
`CUBLASLT_WORKSPACE_SIZE=1` before importing PyTorch.
