# Qwen4-35B-A3B reuse qualification on Hopper

QW4-08 exercises ten existing CUDA operator families on one NVIDIA H200 (SM90, 132 SMs).
The run used kernel base `93384d0f`, driver 580.105.08, PyTorch 2.14.0+cu130 and CUDA 13.0.
The geometry follows model revision `849378c8db0d4537b7c6731738147378729d8920` and TP1 QSA
projection layout `90d317c06a31765c1ab8326ac1afe60533be01a4`. The artifact contains the
extension SHA-256, exact profiler event names, errors and timings for each case.
[H200 qualification JSON](../validation/qwen4-qw4-08-reuse-qualification-hopper.json)

Across 870 operator/profile/shape/direction checks, **779 passed, 87 qualified with a gap and
4 failed closed as unsupported**. The 779 includes the successful embedding bounds check.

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
| 1 | `qualified_with_gap` | `embedding_sm90_forward_kernel` matches `F.embedding` exactly. Sorted-segment backward repeats exactly and preserves fixed contributions. Reordering duplicate IDs changes the BF16 sum. |
| 2 | `qualified_with_gap` | `lm_head_sm90_forward_kernel` and scalar `det_gemm_naive` for `dX` preserve token rows. At T=64 the repeated `dW` is identical, but adding a zero-gradient row changes it. |
| 3 | Mixed | `batch_invariant_logp_sm90_kernel` and Triton `_batch_invariant_logp_bwd_kernel` pass, including ignored rows. FP32 `DeterministicLogpCUDAOp` passes forward and backward. WS2 tile stats and backward pass. Both linear-logprob profiles exhibit backward layout gaps. The fast entry rejects −100. |
| 4 | `passed` for standard and FP32 effective weights, `qualified_with_gap` for BF16 pre-folding | `rmsnorm_fwd_kernel`, `rmsnorm_bwd_dx_kernel` and `reduce_rows_fp32_left_fold_kernel` preserve the specified batch layouts at all three widths. |
| 5 | `qualified_with_gap` on SM90 `dW`, `passed` on cuBLASLt no-split-K | All 15 projections at M=1,7,16,64,128,512,2048 exercise forward, `dX` and `dW`. Row-position and singleton checks pass. Actual SM90 launches include `det_gemm_sm90_kernel`, `det_gemm_naive` and `det_gemm_db_small_k`. |
| 6 | `passed` | `silu_forward_kernel`, `silu_backward_kernel`, `swiglu_forward_kernel` and `swiglu_backward_kernel` pass at widths 256 and 512. |
| 7 | `qualified_with_gap` | BF16 P5 `fused_shared_expert_sm90` matches the unfused epilogue byte-for-byte. Full forward and both terms of `dX` pass. Appending a masked contributor changes the composed parameter VJPs at T=128 and 1024. |
| 8 | `fail_closed_unsupported` at top-k 8 | The six-slot control launches `count_kernel`, `scan_kernel`, `scatter_kernel` and `slot_sum_kernel`. Dispatch gathers, combine and backward fan-in pass with E=256 and H=2048. |
| 9 | `passed` for baseline ordering, `qualified_with_gap` for MoE ties | `stable_topk_per_row_kernel` matches the PyTorch golden across row ranges, NaN/Inf and short-row padding. The router requires ascending expert IDs on ties. QW4-23 owns confirmation of QSA tie semantics. |
| 11 | `fail_closed_unsupported` at D=72 and 256 | The causal 16-query/2-KV-head D=128 control passes forward and `dQ/dK/dV`, with `qk_kernel`, `masked_softmax_lse_kernel`, `pv_kernel` and the deterministic backward kernels. |

### Reproducing numerical and semantic gaps

* **Embedding.** Use ID 0 three times with upstream BF16 values `[256,1,-256]` at each hidden
  coordinate. The observed `dW[0]` is 0. Reordering to `[256,-256,1]` gives 1, the FP64 sum.
  Appending the same ID with zero gradient preserves the original result.
* **SM90 weight gradients.** For each projection compare `dY.T @ X` with the result after
  appending `X[:1]` and an all-zero upstream row. The contraction length changes while all
  contributors keep their relative order. SM90 GEMM exposes discrepancies in 61 weight-gradient cases at M=64,128,512,2048.
  For the LM head the same test changes the reduction length from 64 to 65 and gives a maximum absolute difference of 0.0009765625. Arbitrary reversal
  is a separate measurement in `permutation_invariance`.
* **Shared expert.** Multiply BF16 hidden rows by packed FC1 weights (2048→1024), split
  gate/up, evaluate `(g * sigmoid(g)) * u` in FP32 and round once to BF16. The fused result
  feeds FC2 (512→2048). Multiply the output by an independent sigmoid projection (2048→1).
  The composed backward rematerializes FC1 and uses the SwiGLU VJP, deterministic linear
  input/weight gradients and the sigmoid derivative. The JSON compares the MLP and gate
  contributions to `dX` separately. At T=128, appending a zero-gradient row changes
  `dW_fc1/dW_fc2/dW_gate` by maxima of 0.25/0.125/1.0. At T=1024 the maxima are 1.0/0.25/4.0. The DSv4
  DeepGEMM shared-expert provider uses FP8 and clamp=10, outside this BF16 profile.
* **Logprob.** The single-device WS2 simulation scans each logical TP2/4/8 shard on the H200,
  gathers the owning target logit, concatenates 64 tile partials (3880 columns each) in global
  order and checks exact selected logprob and LSE equality against TP1. For the fused linear
  operator, prepend one row and reverse the original rows, then restore their order after the
  VJP. The fast backward trace contains `fused_linear_logp_backward_dlogits_bf16_row_kernel`
  and library GEMM launches, including split-K reductions on this fast path. At T=8 and T=128,
  the maximum `dX` differences are 0.00048828125 and 0.0009765625. The comparison entry `sm90_deterministic_linear_logp` also shows
  layout-sensitive gradients. Filter padding labels before calling the fused linear entry.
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
golden, dtype and threshold for each output. Norm weights use epsilon 1e−6. Bitwise checks use
`torch.equal`. Each rejected case records the exception and a passing control, with null
latency and launch evidence. An unexpected exception aborts the run.

Latency is the median of three CUDA-event samples following one warmup, including work issued
by the Python operator entry point. Profiling takes place in a separate invocation. For backward,
the forward tape is prepared before timing. The shared-expert measurement includes backward
rematerialization. Both GEMM ratios use the matching native PyTorch timing from the SM90
process with default BLAS settings. Single-GPU TP simulations measure arithmetic and ownership
only. The JSON retains full kernel event names with template arguments and helper launches.

### Effective RMSNorm weights

At T=2048, the same CUDA op processed identical BF16 inputs twice. One call received
`bf16(1 + w.float())`, the other received the FP32 effective weight. The largest change was one
BF16 ULP at each width. Standard weights and FP32 effective weights passed the independent FP64
reference and fixed-contribution forward/backward checks across T=1,16,256,2048.

| Width | Differing outputs / elements | Fraction | Max absolute difference |
|---:|---:|---:|---:|
| 2048 | 1,101,882 / 4,194,304 | 26.27% | 0.03125 |
| 256 | 147,701 / 524,288 | 28.17% | 0.03125 |
| 128 | 65,014 / 262,144 | 24.80% | 0.03125 |

### GEMM dispatch

The main forward dispatcher pads positive M to a multiple of 128. The SM90 TMA kernel checks
`M_padded % 128 == 0`, `N % 64 == 0`, `K % 32 == 0` and `K <= 32768`. At K=2048 and
N=64, raw M=1,7,128 all launched `det_gemm_sm90_kernel`. N=32 launched `det_gemm_naive`.
LM-head `dX` contracts over K=248320 and also launched the internal scalar K-tree kernel.
The scalar launch has its own measured accuracy and latency.

For the TP1 2048→9216 projection at M=128, SM90 forward and `dX` launched
`det_gemm_sm90_kernel<__nv_bfloat16, false>`, and `dW` launched its transposed-output
`true` instantiation. The cuBLASLt worker recorded `nvjet_sm90_tst_144x64_64x8_1x2_h_bz_TNN`,
`nvjet_sm90_tst_64x32_64x16_1x2_h_bz_NNT` and `nvjet_sm90_tst_192x192_64x3_1x2_h_bz_coopB_NTN`
respectively. All 324 cuBLASLt cases passed and their profiler traces contained no split-K launch.

### Representative H200 timings

| Operator and workload | Strict ms | Native ms | Strict/native |
|---|---:|---:|---:|
| Embedding forward, T=128 | 0.266 | 0.091 | 2.91× |
| Untied LM head forward, T=16 | 14.832 | 0.330 | 45.01× |
| Untied LM head `dX`, T=16 | 37.185 | 0.372 | 100.03× |
| Untied LM head `dW`, T=16 | 4.121 | 0.427 | 9.66× |
| Batch-invariant selected logprob forward, T=32 | 0.253 | 0.301 | 0.84× |
| WS2 selected logprob and LSE, T=32 | 2.223 | 0.594 | 3.74× |
| Fused linear logprob forward, T=32 | 4.495 | 0.483 | 9.31× |
| RMSNorm BF16 pre-folded forward, T=D=2048 | 0.155 | 0.197 | 0.79× |
| TP1 Q+gate+KV, 2048→9216, M=128, SM90 | 0.230 | 0.115 | 2.01× |
| TP1 Q+gate+KV, 2048→9216, M=128, cuBLASLt | 0.138 | 0.115 | 1.20× |
| TP1 Q+gate+KV+indexer, 2048→9856, M=128, SM90 | 0.221 | 0.114 | 1.94× |
| TP1 Q+gate+KV+indexer, 2048→9856, M=128, cuBLASLt | 0.138 | 0.114 | 1.21× |
| SwiGLU forward, T=256, I=512 | 0.104 | 0.096 | 1.08× |
| Shared-expert BF16 chain forward, T=128 | 0.465 | 0.390 | 1.19× |
| Shared-expert composed backward, T=128 | 1.909 | 1.227 | 1.56× |
| Six-slot combine, T=16 | 0.088 | 0.843 | 0.10× |
| Stable top-512, 3 rows × 4096 columns | 0.097 | 1.809 | 0.05× |
| Causal GQA D=128 control forward, B=2, S=8 | 0.173 | 0.231 | 0.75× |

## Reproduce on Hopper (H100/H200)

Run from the repository root on one CUDA Hopper (SM90) GPU with the compiled `rl_engine._C` extension:

```bash
export TMPDIR="${TMPDIR:-/tmp}/qwen4_qw4_08_tmp"
export TRITON_CACHE_DIR="${TMPDIR}/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"

python -m pytest -v -rs --basetemp="${TMPDIR}/pytest" \
  tests/models/qwen4/test_reuse_shape_qualification.py

python benchmarks/models/qwen4/benchmark_reuse_qualification.py \
  --out docs/validation/qwen4-qw4-08-reuse-qualification-hopper.json
```

The benchmark starts a fresh process per GEMM backend. The cuBLASLt worker sets
`RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk`, `CUBLAS_WORKSPACE_CONFIG=:16:8` and
`CUBLASLT_WORKSPACE_SIZE=1` before importing PyTorch.
