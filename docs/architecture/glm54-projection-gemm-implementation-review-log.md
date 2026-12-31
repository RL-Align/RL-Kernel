# GLM-5.4 `projection_gemm` (RFC #1388 work item 13) implementation code-review log

| Item | Value |
| --- | --- |
| Branch | `feat/rfc1388-13-projection-gemm` |
| Base | `origin/main` @ `8d2aaa3d` |
| Design commit | `aa734b0d` (frozen design, accepted by 3-round design review) |
| Implementation commits | `bb2884cc` (initial), `8ce51e51` (round-1 fixes), `01a3db69` (round-2 fixes; final reviewed code head) |
| Reviewer | independent zero-context worker, `deepseek,deepseek-flash`, effort `max` |
| Inputs per round | task requirement + frozen design (`glm54-projection-gemm-design.md`, `-onepager.md`) + code diff / changed files only; no history or prior review records |
| Output format | `## Blocking issues` / `## Non-blocking suggestions` / `## Conclusion` |
| Max rounds | 5 |
| Final result | Round 3: 0 blockers, `passed`; code frozen at `01a3db69`, no further code changes |

## Round summary

| Round | Reviewed commit | Diff baseline | Dispatch / task | Blockers | Conclusion | Raw record |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `bb2884cc` | `aa734b0d` | `ctx_e8943885566e` / `task_26880f9bb60f` | 4 | Changes required | [`code-round-01.md`](../../reports/experiments/glm54-projection-gemm/reviews/code-round-01.md) |
| 2 | `8ce51e51` | `aa734b0d` | `ctx_3924aa6f359b` / `task_9cedd0e50317` | 2 | Changes required | [`code-round-02.md`](../../reports/experiments/glm54-projection-gemm/reviews/code-round-02.md) |
| 3 | `01a3db69` | `aa734b0d` | `ctx_e712113a276a` / `task_d667882aaa18` | 0 | Passed (frozen) | [`code-round-03.md`](../../reports/experiments/glm54-projection-gemm/reviews/code-round-03.md) |

Round-2/3 helper workers ended their turn without sending `worker_done`; their complete final
review outputs were taken verbatim from their own Claude transcripts and saved as the raw
records above. This did not affect the review inputs or conclusions.

## Round 1 (`bb2884cc`, 4 blockers -> fixed in `8ce51e51`)

1. **T4/T5 cross-path raw-bit comparison after a path switch.** `_check_path_same` recorded a
   mismatch but T4/T5 still compared outputs raw-bit and let that comparison decide `passed`.
   Fixed by checking paths before shard/partial execution, skipping the cross-path raw-bit
   comparison on any path switch, recording `path_switch` / `skipped_raw_bit_compare`, forcing
   the row `passed=false`, and adding a fake test where outputs are equal despite a path switch.
2. **T1 LM-head entry note and fused-positive gate.** The `_triton_tree_gemm` entry note was
   dropped and the `fused_scalar` positive case did not assert `fused_eligible`. Fixed by
   emitting `entry_note` / `direct_tree_gemm_entry` / `effective_schedule`, requiring
   `fused_scalar` eligibility, documenting the `fused_auto -> legacy` fallback in the row, and
   making T1 negative-control names unique.
3. **A7 negative-control matrix incomplete.** Added the missing `fp16` and `fp32` rejections,
   `TritonDetGemmOp`, `dY` shape rejection, CPU/CUDA mixed-device rejection for CUDA
   `det_gemm` / `SM90LMHeadOp`, non-contiguous-weight raw-bit equivalence, empty/zero gradient
   contracts, prepared `weight_t` contracts, and near-threshold / single-ULP tolerance
   controls in the CLI and CPU tests.
4. **R1–R12 / R5 / R11 evidence missing and an unsupported "reconciled" claim.** Replaced the
   overstated row-04 wording with pinned design/snapshot provenance plus an explicit
   `GLM54_ROW04_RECONCILIATION` (`pending_confirmation`), added `DESIGN_CONFIRMATIONS` for all
   R1–R12 as `pending_confirmation`, recorded `GLM54_INPUT_DISTRIBUTION` in the evidence, and
   listed the pending confirmations in the report `pending` / `confirmations` fields and docs.

Also corrected in the same fix commit: T5 Triton LM-head malformed `TilingCase`, T2 report
seed, LM-head path-assertion `k_red`/`n_out`, gold-chunk metadata, logical mismatch row
mapping, naive CUDA kernel id, cublas limitation fields, runtime setup inside the fail-closed
`try`, duplicate C-CUBLASLT records, and docs wording.

## Round 2 (`8ce51e51`, 2 blockers -> fixed in `01a3db69`)

1. **Preflight-failure CPU test not isolated from GPU hosts.**
   `test_preflight_failure_writes_json_before_exit_on_cpu` would pass preflight on an H20 and
   trigger the full qualification plan. Fixed by monkeypatching the device probe, extension,
   Triton and backend collectors to unavailable fakes in that test.
2. **Non-Hopper rejection test short-circuited on CPU tensors.** The test used CPU tensors, so
   `_is_hopper` was never consulted. Fixed by using `FakeCudaTensor` objects with
   `is_cuda=True`, `device=cuda:0`, `dtype=bf16`, asserting `_is_hopper` is called, and also
   covering the true branch.

Also corrected in the same fix commit: T2 `legacy_equal` gate, hardcoded LM-head expected paths
and padded LM-forward path assertions, T6 non-16B assertion, prepared `weight_t.requires_grad`,
CUBLASLT preflight symbols, duplicate negative-control name, evidence `git_commit` /
extension-build fields / `lm_head_grid_limits` / highest-precision note, GPU smoke skip guards
and strict FP32 context, `observed_shapes` naming, and docs M-subset wording.

## Round 3 (`01a3db69`, 0 blockers -> passed and frozen)

Round 3 found no blockers and returned `passed`. It listed 10 non-blocking suggestions (T1
broad exception handling, C-CUBLASLT `enforced=false` row semantics, LM dX small-M coverage
wording, Triton LM T5 dX M set, C-CUBLASLT N/A record, per-stage memory/time measurement,
non-standard JSON `Infinity`/`NaN` cleanup, T2 legacy mismatch detail, fixed `hw_role` label,
module docstring wording). Per the task rule ("pass with 0 blockers freezes and stops; do not
expand or repeatedly modify for non-blocking suggestions"), none of these were applied; the
code remains frozen at `01a3db69`. Round-3 verification:
`python3 -m pytest tests/ops/gemm/test_glm54_projection_gemm.py tests/validation/operators/test_glm54_projection_harness.py -q -p no:cacheprovider` -> `71 passed, 24 skipped`.

## Scope and remaining status

- No kernel/backend changes and no Qwen3 WS1 manifest/model changes were made; the only
  reference-module addition is `ElementSplitTreeReferenceOp` for element-midpoint paths.
- No GPU/H20/CUDA/ROCm evidence was produced in this CPU environment. The H20 qualification
  command and evidence JSON remain pending host availability (R8); see
  [`implementation-validation.md`](../../reports/experiments/glm54-projection-gemm/implementation-validation.md).
- R1–R12 remain implementation assumptions marked `pending_confirmation`; R5 padded-vocab
  fixture reconciliation is still pending.
- No push, PR, or GitHub comment was performed.
