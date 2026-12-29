# Zero-context code review · Round 3

Review target: fix commit `01a3db69` (diff baseline `aa734b0d` -> `01a3db69`), changed files:
`rl_engine/reference/gemm/det_gemm.py`, `rl_engine/validation/operators/glm54_projection.py`,
`tools/validation/operators/check_glm54_projection_gemm.py`,
`tests/ops/gemm/test_glm54_projection_gemm.py`,
`tests/validation/operators/test_glm54_projection_harness.py`,
`docs/operators/det-gemm.md`, `docs/operators/lm_head.md`.

Review basis: task requirements + `docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md` + code diff and the changed files
above (independent worker `deepseek,deepseek-flash` / effort `max`, dispatch `ctx_e712113a276a` /
task `task_d667882aaa18`, started `2026-12-24 13:17:51 UTC`; that worker did not send
worker_done on its last turn, so review results were taken from its complete final output,
completed around `2026-12-24 13:33:54 UTC`; did not read prior review records and did not
modify files). Conclusion: `passed` (0 blockers); per the task rule "pass freezes and
stops", this round's non-blocking suggestions did not lead to further code changes.

## Blocking issues
None

## Non-blocking suggestions
1. `tools/validation/operators/check_glm54_projection_gemm.py:2929-2934` (`_execute_t1` `fused_dot=True` negative control): current `except Exception: rejected = True` treats any non-`RuntimeError` exception (including OOM/compilation errors) as "rejected". Suggest accepting only `RuntimeError` whose message contains `SM12x` (recording other exceptions separately), to avoid a negative control passing due to an accidental exception.
2. `tools/validation/operators/check_glm54_projection_gemm.py:2584-2613`, `:3204-3233` (C-CUBLASLT `lm_real_vs_padded`/T4 paths): rows can currently have `enforced: false`, `passed: false`, `limitation: ...` while `overall_passed` remains `true`. The design permits recording C-CUBLASLT differences as limitations, but suggest explicitly marking such rows skipped/limited (instead of sharing `passed: false` with failing gates), or clearly stating in the summary that non-enforced rows do not participate in `overall_passed`, to avoid contradictory evidence JSON.
3. `tools/validation/operators/check_glm54_projection_gemm.py:1109-1139` (T4 dX hidden-column split) and `:820-863` (LM real-vs-padded/padding perturbation): LM-related raw-bit equality currently covers only `M ∈ (1, 8)`, and CUDA C-NAIVE-TREE LM dX hidden-column splitting only covers real vocab with M=(1,8); design §4.3.4/§4.4's M-set wording for dX is ambiguous (forward explicitly says `det_gemm projection M ∈ {1,8,64}`). Suggest adding M=64 (and padded T4 dX hidden-column split), or explicitly recording in JSON the rationale for "LM small-M subset (1,8)".
4. `tools/validation/operators/check_glm54_projection_gemm.py:1307-1335` (Triton LM T5 dX): `t5_m_dx_other=(1,8,64)` is used for T-TREE LM dX. This matches design §4.3.4 T5's literal "others {1,8,64}", but §3.2/`GLM54` small-M cost notes are closer to LM naive's `(1,8,32)`; if the owner interprets "LM small-M subset" broadly, suggest unifying to 32 to reduce repeated full-batch cost for T-TREE LM dX on H20, and stating the contract in docs.
5. `tools/validation/operators/check_glm54_projection_gemm.py:4528-4577` (`static_not_applicable`): for the main SM90 runtime, C-CUBLASLT is not in the `not_applicable` list; its non-tree exclusion reason is only in `notes`/`pending`. Suggest always emitting a C-CUBLASLT N/A record (status=not_run/pending or a separate field), so A5's "non-tree paths explicitly excluded with recorded reason" is directly searchable in JSON.
6. `tools/validation/operators/check_glm54_projection_gemm.py:4735`, `:2357/:2526/:2818`: `max_memory_allocated` is reset only once at the start, so peaks in `invariance`/`tiling` stages include earlier stages' peaks; also `wall_seconds` is recorded only on accuracy rows, while invariance/tiling batches have no timing. Design §4.6 wants "wall time per test batch and optional max_memory_allocated, clearing cache before measurement"; suggest resetting peak per stage and adding timing fields to invariance/tiling rows (non-gating).
7. `rl_engine/validation/operators/glm54_projection.py:1100-1103`, `:1179-1194`, `:1333-1339`: failure paths such as shape mismatch use `float("inf")`, and derived fields in `compare_accuracy` may become NaN when encountering NaN; `json.dump` writes non-standard JSON `Infinity`/`NaN`. Suggest normalizing (e.g. `None` or string) before `_write_report`, so evidence can be read by strict JSON parsers.
8. `tools/validation/operators/check_glm54_projection_gemm.py:2974-3015` (T2 row): if only `legacy_equal` fails, `mismatch_count` remains 0, `first_mismatch_row_col` stays `None`, and the T2 row lacks `backend_profile`; suggest counting legacy differences into mismatch/first-difference location and adding `backend_profile` for consistency with other invariance rows (design §4.3.2 failure location, §4.2 schema consistency).
9. `tools/validation/operators/check_glm54_projection_gemm.py:1818` (`collect_environment`): `hw_role` is hardcoded as "1x NVIDIA H20 96GB SM90", while preflight only checks capability major==9; on other SM90 machines such as H100, the report would mislabel H20. Suggest deriving the field from `gpu_name`/memory validation; also `extension_module_path` records `rl_engine.__file__` and `extension_build_flags` is only a runtime environment snapshot; if the repository has real extension build metadata, it could be added (design §4.6).
10. `rl_engine/validation/operators/glm54_projection.py:5-13` module docstring says "shapes were reconciled against RFC #1388 row 04", while `GLM54_ROW04_RECONCILIATION` and docs mark it `pending_confirmation` with no fixture artifact; suggest tightening wording to "read-only check against the row 04 design document, fixture reconciliation pending" to avoid conflict with pending status.

Review notes (non-blocking): ran `python3 -m pytest tests/ops/gemm/test_glm54_projection_gemm.py tests/validation/operators/test_glm54_projection_harness.py -q -p no:cacheprovider`, result `71 passed, 24 skipped` (GPU/Vulkan-like cases skipped on CPU). To check existing interface signatures called by changed code, only minimal read-only snippets were inspected from `rl_engine/reference/gemm/det_gemm.py`, `rl_engine/reference/embedding/lm_head.py`, `rl_engine/backends/cuda/gemm/det_gemm.py`, `rl_engine/backends/cuda/embedding/lm_head.py`, `rl_engine/backends/shared/triton/{gemm,embedding}`, `rl_engine/contracts/numerical.py`, `rl_engine/validation/common/batch_invariance.py`, and related CUDA kernels; no prior review records, git history or GitHub content were read.

## Conclusion
Passed
