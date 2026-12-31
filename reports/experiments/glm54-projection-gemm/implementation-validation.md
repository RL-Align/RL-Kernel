# GLM-5.4 `projection_gemm` (RFC #1388 work item 13) implementation validation

| Item | Value |
| --- | --- |
| Branch | `feat/rfc1388-13-projection-gemm` |
| Base | `origin/main` @ `8d2aaa3d` |
| Design commit | `aa734b0d` (frozen design + round 1-3 design review records) |
| Implementation commits | `bb2884cc` (initial), `8ce51e51` (code-review round 1 fixes), `01a3db69` (round 2 fixes; final frozen code head) |
| Code review | 3 rounds, 0 blockers in round 3 (`passed`, frozen); records in [`reviews/code-round-01.md`](reviews/code-round-01.md), [`code-round-02.md`](reviews/code-round-02.md), [`code-round-03.md`](reviews/code-round-03.md); summary in [`../../../docs/architecture/glm54-projection-gemm-implementation-review-log.md`](../../../docs/architecture/glm54-projection-gemm-implementation-review-log.md) |
| Scope | Six GLM-5.4 projections: Q-A/Q-B/KV-A/KV-B/O/LM (real 154,880 / padded 155,648) qualification harness, same-path golds, positive/negative matrices, CLI and docs |
| Record commit | Review records, this report, and the implementation review log are committed in the documentation commit following `01a3db69`; no code changed after round 3 passed |

## CPU checks run in this environment

Environment: `torch 2.15.0+cpu`, CUDA unavailable, Triton unavailable, nvcc/nvidia-smi
unavailable (no GPU/CUDA evidence can be produced here).

| Command | Result |
| --- | --- |
| `PYTHONPATH=. python3 -m pytest tests/ops/gemm/test_glm54_projection_gemm.py tests/validation/operators/test_glm54_projection_harness.py -q -p no:cacheprovider` | 71 passed, 24 skipped (GPU smoke tests skipped without CUDA/SM90) |
| `PYTHONPATH=. python3 -m pytest tests/validation/common/test_batch_invariance.py tests/ops/embedding/test_lm_head.py tests/validation/operators/test_op_checks.py tests/validation/operators/test_operator_inputs.py -q -p no:cacheprovider` | 93 passed, 2 skipped |
| `PYTHONPATH=. python3 -m pytest tests/validation/operators/test_operator_inputs.py tests/validation/operators/test_op_checks.py tests/validation/operators/test_forward_invariance.py tests/validation/operators/test_gradient_invariance.py tests/validation/operators/test_four_judgment_matrix.py tests/backends/cuda/test_sm90_linear_wrappers.py tests/ops/gemm/test_det_gemm.py tests/distributed/tp/test_det_gemm_simulated_tp.py -q -p no:cacheprovider` | 126 passed, 97 skipped |
| `PYTHONPATH=. python3 ci/run.py layout -q -p no:cacheprovider` | 40 passed, 1 skipped |
| `python3 -m ruff check rl_engine/reference/gemm/det_gemm.py rl_engine/validation/operators/glm54_projection.py tools/validation/operators/check_glm54_projection_gemm.py tests/ops/gemm/test_glm54_projection_gemm.py tests/validation/operators/test_glm54_projection_harness.py` | All checks passed |
| `pre-commit run --files <all changed files>` | black / isort / flake8 / whitespace / EOF / large-file hooks passed |
| CLI CPU fail-closed smoke (`--device cuda --candidate both --output /tmp/...`) | exit 1, JSON written with failures and pending items, `overall_passed=false` |

## H20 GPU qualification status

**Not run in this environment.** The required H20 command from the design is:

```bash
RL_KERNEL_DET_GEMM_BACKEND=sm90 python \
  tools/validation/operators/check_glm54_projection_gemm.py \
  --device cuda --candidate both \
  --output reports/experiments/glm54-projection-gemm/h20_qualification.json
```

No `h20_qualification.json` or other GPU/SM90/Triton/CUBLASLT/ROCm evidence is produced from
CPU or fake-runtime runs. GPU/H20 qualification remains pending host availability (design §5
R8). The 24 skipped tests in the GLM suite are the GPU smoke tests that require CUDA/SM90/Triton.

## Pending confirmations and blockers (design §5 R1–R12)

All R1–R12 entries are emitted in the harness evidence as `pending_confirmation` assumptions
and are not claimed as confirmed or passed.

| Item | Status / assumption | Remaining confirmation or blocker |
| --- | --- | --- |
| R1 | Per-path same-topology gold (SM90 leaf-space vs Triton/CUDA-naive element-midpoint); cross-backend bitwise equality is not claimed | Owner confirmation of path-gold policy |
| R2 | LM `dX` reduction K=154,880 / 155,648 uses the CUDA naive scalar fallback; correctness/topology follows element-midpoint gold | Owner confirmation and H20 cost/runtime validation (R8) |
| R3 | WS1 contract tolerances + same-topology tree gold + FP32 diagnostics + raw-bit `bits_equal`; standard/contract unchanged | Owner confirmation of acceptance rule |
| R4 | All three LM paths are covered (`SM90LMHeadOp`, `TritonLMHeadOp`, `det_gemm_linear` LM) | Owner confirmation of LM path scope |
| R5 | Real vocab 154,880 and projection shapes reconciled read-only against row 04 design snapshot `0192520484a2f3cd93f08b8aad48fbe6c1dd00ce`; padded 155,648 was not found in that snapshot | **Blocking confirmation**: row 04 / row 28 fixture reconciliation and padded-vocab acceptance |
| R6 | LoRA rank 16 / alpha 32 adapter arithmetic and `dA/dB` gradients stay out of scope (row 27) | Owner confirmation of scope boundary |
| R7 | `cublaslt_nosplitk` optional T7 path is wired in the CLI (own subprocess/startup env) and reported pending unless run | Run on H20/appropriate env if T7 evidence is required |
| R8 | H20 environment/extension availability; GPU evidence pending | **Blocking for GPU qualification**: run the H20 command above and produce evidence JSON |
| R9 | LM small-M accuracy subsets, row-chunked gold, workspace-chunked row invariance | Owner confirmation of subset assumptions |
| R10 | SM90 tile size has no runtime knob; tiling coverage uses Triton leaf configs/fused, M chunking, N column splits, K/N split policies, naive fallback, optional CUBLASLT | Owner confirmation that coverage satisfies the design intent |
| R11 | Synthetic input distribution `x~N(0,1)`, `W~N(0,0.02)`, `dY~N(0,1)` BF16 | Reconcile with row 04 fixture distribution if required |
| R12 | Local commit only; no push/PR/GitHub actions | None for this local task |

## Known limitations / risks

- No GPU, H20, CUDA, Triton, CUBLASLT, or ROCm execution occurred here; the qualification
  harness is CPU-testable via fake runtimes, and its real GPU adapters are untested in this
  environment.
- Round 3 passed with 0 blockers; its 10 non-blocking suggestions were intentionally left
  unapplied to honor the freeze-on-pass rule (see the implementation review log for the list).
