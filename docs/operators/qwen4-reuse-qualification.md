# Qwen4-35B-A3B reuse qualification on Hopper

QW4-08 checks ten existing CUDA operator families against the geometry of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json).
The projection set includes the TP1 fused layouts from vLLM revision
`90d317c06a31765c1ab8326ac1afe60533be01a4`.

**The run collected 1,250 cases. The gate approves 46 of 64 entries and blocks 18.**
An entry groups one family, operator, profile and direction. The JSON also gives
independent verdicts for each dense GEMM projection.

| Outcome | Cases | Interpretation |
| --- | ---: | --- |
| `passed` | 1,106 | Includes the expected rejection of an out-of-range embedding ID and six QW4-23 producer-order checks. |
| `qualified_with_gap` | 138 | At least one numerical or model requirement failed after execution. |
| `fail_closed_unsupported` | 4 | Eight-way routing, attention head dimensions 72 and 256, and the fused linear logprob label −100 were rejected. |
| `missing_binding` | 2 | The canonical linear forward and LM-head backward require the missing `det_gemm_rowwise_fwd_fp32` symbol. |

The full report lives at `reports/experiments/qwen4/qw4-08-h200.json.gz` in the repository.
It records the execution revision, working tree state, declared kernel base, extension
SHA-256, profiler event names and per-case measurements. The run used one NVIDIA H200
(SM90, 132 SMs), driver 580.105.08, PyTorch 2.14.0+cu130 and CUDA 13.0.
The benchmark ran at `e9f7c138` with a clean source tree. The native build combined
the changed SM90a sources from `ae642c06` with unchanged objects from `93384d0f`.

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
| 9 | QSA passes, MoE ties qualify with a gap | The [QW4-23 producer](../contracts/qsa_block_select.md) matches the stable selector at all six widths, including 513 ties. MoE requires ascending expert IDs on ties. |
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
  in `dW`). At `M=2048` the 4-stream HC `block_inject_weight` projection (`8192→4`) shows a
  maximum `dW` difference of `0.03125`. The gate blocks that projection's `dW` and allows
  the other 23 projections to release independently. For the LM head the same test
  changes the reduction length from 64 to 65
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
  On H200, running row 1 alone changed 2, 20 and 6 of the 2,048 fused `dX` elements at
  T=8, 32 and 128 respectively. For `T=1`, repeating the `target_id=0, dLP=1` singleton
  at batch sizes 16, 32 and 128 changed 8, 18 and 8 elements. The corresponding
  `sm90_deterministic_linear_logp` checks changed two elements at batch size 128.
  Counts can vary by device. The tests compare raw bytes on the fixed fixtures.
  Filter padding labels before calling the fused linear entry.

* **Router.** With 513 equal scores, choosing 512 returns `[512,511,…,1]`. The golden ranks by
  descending `ordered_bits(score)` and descending local index. With 256 tied experts and
  top-k 8 it returns `[255,254,…,248]`. The router requires `[0,1,…,7]`.
  The report retains the actual IDs in `moe_tie_ids` and `qsa_producer.ordered_ids`.
  QW4-23 verifies the local producer order. Cross-engine export and replay remain separate work.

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

All 1,243 executed cases include `peak_extra_bytes`. For each implementation the
benchmark synchronizes after warm-up, resets the PyTorch peak counter and subtracts
the live allocation at that point from the peak over the three calls. This includes
outputs and temporary PyTorch tensors. Reserved memory and allocations outside the
PyTorch allocator are excluded. Both GEMM backends share the same native baseline.
For case 190, four-stream RMSNorm at T=16, the strict path used an extra 544 KiB
and the PyTorch reference used 1,792 KiB.

Each case declares `gating_properties`, `informational_properties` and `pending_properties`.
A non-canonical weight gradient can report contributor permutation results as observations.
A pending property prevents release. The gate independently checks the expected output types,
finite error metrics, per-profile thresholds, byte comparisons, required controls and backend
information. Every rejection needs the expected error and a unique, successful control with
the prescribed shape. Invalid entries are listed in `release_gate.invalid_cases` by case index.

Each family checks its observations against the expected operator, profile, direction
and shape for that worker. A different shape cannot replace a missing case even when the
total count matches. The SM90 worker also runs the direct and canonical GEMM controls.

A successful benchmark exit means collection is complete. Before using a particular entry,
check `releasable` and, for multi-shape GEMM, `releasable_shapes` and `blocked_shapes`.
Use `all_entries_releasable` only when every profile must pass.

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

The source file `csrc/cuda/embedding/embedding_lm_head_sm90.cu` defines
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
elements), per-stream calls match exactly. Sharing stream-0 weights changes
`98,224 / 131,072` outputs (74.94%, maximum `3.765625`).
Normalizing all 8,192 channels together changes `131,072 / 131,072`
outputs (maximum `5.1875`).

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

### Representative H200 timings

Case numbers index the zero-based `cases` array in the compressed report.
Timings are medians in milliseconds from three calls after one warm-up.
Ratios use unrounded times. A ratio below one means lower strict latency.

| Case | Operator and workload | Strict ms | Native ms | Strict/native |
|---:|---|---:|---:|---:|
| 6 | Embedding forward, T=128 | 0.088 | 0.027 | 3.26× |
| 20 | Untied LM head forward, T=16 | 14.769 | 0.272 | 54.27× |
| 21 | Untied LM head `dX`, T=16 | 37.175 | 0.283 | 131.18× |
| 22 | Untied LM head `dW`, T=16 | 3.988 | 0.328 | 12.16× |
| 53 | Batch-invariant selected logprob forward, T=32 | 0.163 | 0.130 | 1.26× |
| 57 | WS2 selected logprob and LSE, T=32 | 0.648 | 0.212 | 3.05× |
| 59 | Fused linear logprob forward, T=32 | 4.190 | 0.408 | 10.26× |
| 109 | RMSNorm BF16 pre-folded forward, T=D=2048 | 0.048 | 0.062 | 0.76× |
| 190 | RMSNorm 4-stream HC/PLE forward, T=16 | 0.253 | 0.119 | 2.13× |
| 381 | TP1 Q+gate+KV, 2048→9216, M=128, SM90 | 0.159 | 0.033 | 4.85× |
| 926 | TP1 Q+gate+KV, 2048→9216, M=128, cuBLASLt | 0.040 | 0.033 | 1.21× |
| 402 | TP1 Q+gate+KV+indexer, 2048→9856, M=128, SM90 | 0.161 | 0.035 | 4.53× |
| 947 | TP1 Q+gate+KV+indexer, 2048→9856, M=128, cuBLASLt | 0.041 | 0.035 | 1.15× |
| 423 | TP1 PLE fused KV, 2048→10240, M=128, SM90 | 0.163 | 0.031 | 5.32× |
| 968 | TP1 PLE fused KV, 2048→10240, M=128, cuBLASLt | 0.041 | 0.031 | 1.34× |
| 444 | TP1 GDN fused QKVZ, 2048→12288, M=128, SM90 | 0.159 | 0.038 | 4.22× |
| 989 | TP1 GDN fused QKVZ, 2048→12288, M=128, cuBLASLt | 0.045 | 0.038 | 1.18× |
| 570 | TP1 HC fused down+inject+pad, 8192→272, M=128, SM90 | 0.512 | 0.036 | 14.36× |
| 1115 | TP1 HC fused down+inject+pad, 8192→272, M=128, cuBLASLt | 0.042 | 0.036 | 1.16× |
| 507 | 4-stream HC down, 8192→256, M=128, SM90 | 0.361 | 0.035 | 10.24× |
| 1052 | 4-stream HC down, 8192→256, M=128, cuBLASLt | 0.041 | 0.035 | 1.18× |
| 715 | SwiGLU forward, T=256, I=512 | 0.029 | 0.028 | 1.02× |
| 725 | Shared-expert BF16 chain forward, T=128 | 0.209 | 0.107 | 1.96× |
| 726 | Shared-expert composed backward, T=128 | 0.551 | 0.366 | 1.50× |
| 733 | Six-slot combine, T=16 | 0.027 | 0.246 | 0.11× |
| 739 | Stable top-512, 3 rows × 4096 columns | 0.040 | 0.546 | 0.07× |
| 744 | Causal GQA D=128 control forward, B=2, S=8 | 0.050 | 0.054 | 0.94× |

## Reproduce on Hopper (H100/H200)

Start in the repository root with the SM90 extension installed. The following commands
write a new report to a temporary directory and leave the checked-in data intact.

```bash
work_dir=$(mktemp -d)
export TRITON_CACHE_DIR="$work_dir/triton"
python -m pytest -q -ra --basetemp="$work_dir/pytest" \
  tests/models/qwen4/test_reuse_shape_qualification.py
python -m benchmarks.models.qwen4.benchmark_reuse_qualification \
  --out "$work_dir/qw4-08.json.gz"
```

The `.gz` suffix selects gzip. Use `.json` for plain JSON. Supply `--kernel-base` with
the full 40-character Git SHA recorded when building the extension, if known.
When omitted, `kernel_base` is null. The benchmark records `source_revision` and
`source_dirty` separately, leaving both null when Git metadata is unavailable.

The benchmark starts a fresh process per GEMM backend. Each worker reads the name,
compute capability and SM count from its current CUDA device. The parent checks that
both workers used matching device properties, driver, runtime and extension.
The cuBLASLt worker sets
`RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk`, `CUBLAS_WORKSPACE_CONFIG=:16:8` and
`CUBLASLT_WORKSPACE_SIZE=1` before importing PyTorch.
