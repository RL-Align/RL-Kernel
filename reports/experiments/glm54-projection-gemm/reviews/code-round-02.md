# Zero-context code review · Round 2

Review target: fix commit `8ce51e51` (diff baseline `aa734b0d`), changed files as in the previous round:
`rl_engine/reference/gemm/det_gemm.py`, `rl_engine/validation/operators/glm54_projection.py`,
`tools/validation/operators/check_glm54_projection_gemm.py`,
`tests/ops/gemm/test_glm54_projection_gemm.py`,
`tests/validation/operators/test_glm54_projection_harness.py`,
`docs/operators/det-gemm.md`, `docs/operators/lm_head.md`.

Review basis: task requirements + `docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md` + code diff and the changed files
above (independent worker `deepseek,deepseek-flash` / effort `max`, dispatch `ctx_3924aa6f359b` /
task `task_9cedd0e50317`; that worker did not send worker_done on its last turn, so review
results were taken from its complete final output; did not read prior review records and
did not modify files).

## Blocking issues

1. **`tests/validation/operators/test_glm54_projection_harness.py:1941-1964` `test_preflight_failure_writes_json_before_exit_on_cpu` is not isolated from real GPU hosts and would fail on a target H20 while unexpectedly triggering the full GPU qualification**
   - Design basis: §4.6 required command 1 explicitly defines the command as "CPU contract / reference / negative tests (runnable on any host)"; §4.2 requires `test_glm54_projection_harness.py` to "load no real kernel and test CLI/harness logic with fake/CPU operators"; A8 requires running command 1 on the target H20 host.
   - Issue and consequence: the test directly calls `harness.main(["--device", "cuda", "--candidate", "both", ...])` without monkeypatching `collect_device_probe` / `glm.det_gemm_backend_record` / `collect_extension_info` / `collect_triton_info` (or `torch.cuda.is_available`). On any GPU host (including a target H20 with the SM90 extension and Triton built, and ROCm hosts), `device_probe.available=True` and capability major is 9 (or the ROCm branch), so `validate_preflight` would **not** produce `"CUDA is unavailable"`:
     - if the H20 extension/Triton are ready, preflight passes directly and `harness.main` really constructs CUDA/Triton runtimes and executes the full plan (262 accuracy + 553 invariance + 344 tiling, including M=4096 full-vocab and LM dX naive heavy items), then fails at `assert exit_code == 1` / `assert loaded["accuracy"] == []` / `assert any("CUDA is unavailable" ...)`;
     - even if the extension or Triton is missing, the failure text does not include `"CUDA is unavailable"`, so `line 1960` assertion still fails;
     - only on hosts without GPU does the test pass as expected.
   - Minimal fix direction: in that test monkeypatch `harness.collect_device_probe` to return `DeviceProbe("cuda", False, False, None, None, 0)` (and isolate backend/extension/triton collectors or `torch.cuda.is_available` equivalently), making the preflight-failure path host-independent.

2. **`tests/ops/gemm/test_glm54_projection_gemm.py:842-866` `test_sm90_lm_head_rejects_missing_symbol_and_non_hopper` non-Hopper negative control is ineffective (does not truly verify `_is_hopper`)**
   - Design basis: §4.2 `tests/ops/gemm/test_glm54_projection_gemm.py` explicitly requires "`SM90LMHeadOp` non-Hopper rejection under fake extension"; §4.3.5 negative-control table requires "calling `SM90LMHeadOp` on non-Hopper -> raises RuntimeError"; the review requires explicitly checking "tests tautological or negative control ineffective".
   - Issue and consequence: `SM90LMHeadOp._can_use_sm90` (`rl_engine/backends/cuda/embedding/lm_head.py:142-170`, checking only called interfaces) short-circuits on `hidden.is_cuda and weight.is_cuda and hidden.device == weight.device and _is_hopper(hidden.device) and ...`. In the test `hidden`/`weight` are CPU tensors (lines 861-862 default `device=cpu`), so `hidden.is_cuda` is False; the line-859 monkeypatch `_is_hopper=lambda device: False` is **never called**. Even if the `_is_hopper` check were removed from `_can_use_sm90`, the test would still pass because CPU tensors raise the same `RuntimeError("... fallback is forbidden")`. Thus the design-acceptance negative control "non-Hopper rejection" is not actually verified.
   - Minimal fix direction: drive `_can_use_sm90` with fake tensor-like objects having `is_cuda=True`, matching `device`, and satisfying `dim()/size()/dtype` (or a spy/assertion that `_is_hopper` is called and returns False), ensuring the exception can only be triggered by the Hopper gate; or use real CUDA tensors only on CUDA hosts with monkeypatched `_is_hopper`.

## Non-blocking suggestions

1. **Triton GPU smoke skip/gating inconsistency** (`tests/ops/gemm/test_glm54_projection_gemm.py:1186-1189`, `1300-1304`):
   - `test_glm54_det_gemm_triton_smoke_matches_element_gold` lacks `@pytest.mark.skipif(not _triton_cuda_ready(), ...)` (the LM head Triton smoke has it at line 1302); on hosts with the SM90 extension compiled but Triton unavailable, it errors instead of skipping (`triton` is not in `pyproject.toml` dependencies; existing `tests/ops/gemm/test_det_gemm.py` uniformly uses `skipif(not _HAS_TRITON)`).
   - The two pure-Triton smoke cases are gated by `@cuda_smoke` (which requires the SM90 extension/LM head symbols), so they are wrongly skipped on hosts with CUDA/Triton but no SM90 extension. Suggest replacing that gate with `@pytest.mark.skipif(not _triton_cuda_ready(), ...)`.

2. **GPU smoke provenance and reference precision environment protection** (`tests/ops/gemm/test_glm54_projection_gemm.py:1115-1237, 1300-1370`):
   - `test_glm54_det_gemm_cuda_smoke_matches_tree_gold` directly asserts `det_gemm_backend_id() == SM90_BACKEND_ID` but does not explicitly set `RL_KERNEL_DET_GEMM_BACKEND=sm90`; it will fail under `auto` with leftover cublaslt startup env in the shell.
   - `_chunked_gold` in GPU smoke (`DetGemmTreeReferenceOp` / `ElementSplitTreeReferenceOp`) is not wrapped in `glm.strict_fp32_context("cuda")`; if the host enables TF32 or lowers `float32_matmul_precision`, the reference no longer satisfies design §2.4 "reference path disables TF32 and autocast". Suggest explicitly disabling TF32/autocast and fixing backend env in test fixtures (or skipping by backend).

3. **T2 `legacy_equal` recorded but not included in pass criteria** (`tools/validation/operators/check_glm54_projection_gemm.py:2951-3012`, `passed` at line 2978, `legacy_equal` at line 2995): if the harness's hand-assembled default config reduce differs from `_triton_tree_gemm(..., fused=False)`, T2 still passes, giving false confidence. Suggest including `legacy_equal` in `passed`/failure.

4. **LM head path assertions are self-certifying, and padded LM forward lacks path assertions** (`tools/validation/operators/check_glm54_projection_gemm.py:3709-3826`):
   - The `lm_head_op` row's `expected` and runtime `lm_head_path` use the same `glm.lm_head_op_path_id` helper (lines 3786-3792), unlike det_gemm which uses hardcoded `_design_expected_det_gemm_path`; if the mapping is wrong, expected/actual shift together.
   - `padded_values = (False, True)` applies only to LM `dx` (lines 3721-3723); padded LM forward (actually executed in accuracy/T4) is not included in path assertions. Suggest hardcoding expected LM head paths per the design path table, and including padded LM forward.

5. **CLI LM head backward dX drives underlying kernels directly rather than op.backward** (`tools/validation/operators/check_glm54_projection_gemm.py:182-189`, `269-280`, `2250-2273`): numerically consistent with design §2.4 "same underlying `_C.det_gemm_fwd` / `_triton_gemm(output_dtype=float32)` then cast", and GPU smoke covers `SM90LMHeadOp.backward`/`TritonLMHeadOp.backward` via autograd, but CLI evidence itself does not go through the wrapper; suggest either driving the autograd path in CLI or explicitly recording an equivalence check in the report.

6. **Several gaps between evidence JSON fields and design §4.6/§4.3.3** (`tools/validation/operators/check_glm54_projection_gemm.py:1748-1815`, `2277-2279`, `2350/2519/2811`):
   - `git_commit` exists only at report top level, not inside `environment` (§4.6 requires both environment and PR body); extension build/commit identity has only `extension_module_path`, no actual build identity.
   - `float32_matmul_precision` is sampled before entering `strict_fp32_context` (which forces `highest`), so the recorded value may not be the effective one.
   - Only accuracy rows have `wall_seconds`; invariance/tiling rows have no wall time; `memory_peaks` is only cumulative peak across stages, without per-batch peak reset or cache clearing (§4.6 "wall time per test batch and optional `torch.cuda.max_memory_allocated` ... clear cache before measurement").
   - The `SM90LMHeadOp` grid limit (`M*V <= INT_MAX`, M≤13865 / M≤13797) appears only in `docs/operators/lm_head.md:165-166`, not in JSON or tests (§4.3.3 "record ... and annotate in tests/CLI docs").

7. **cublaslt preflight symbol set inconsistent with negative controls; duplicate negative-control names** (`tools/validation/operators/check_glm54_projection_gemm.py:1583-1594` vs `4266-4290`): preflight only requires `det_gemm_fwd`, `lm_head_sm90_forward`, but the cublaslt branch constructs `DetGemmOp()`, and `DetGemmOp` (`rl_engine/backends/cuda/gemm/det_gemm.py:304-318`, checking only called interfaces) also requires `det_gemm_fwd_rhs_transposed`, `det_gemm_db_transposed`; with incomplete symbols, preflight passes but negative controls fail. Also `det_gemm_dtype_rejected` is recorded twice with the same name at lines 4122 and 4161.

8. **Documentation M-subset description inconsistent with implementation/design** (`docs/operators/lm_head.md:176-180`): the doc says `TritonLMHeadOp` / Triton tree accuracy and invariance use `M ≤ 64`, but `forward_fp32`/prepared and dX accuracy use `M ∈ {1,8,64,256}` per `glm54_projection.py:192-193` (and design §4.3.1/§4.4); `M ≤ 64` applies only to Triton tree BF16 and row-invariance. Suggest fixing the doc wording.

9. **Several negative-control/test details**:
   - `_execute_t6` (`check_glm54_projection_gemm.py:3648-3661`) does not assert `unaligned_data_ptr_mod16 != 0` (tests assert it on CPU, but if CLI constructs a 16B-aligned view it silently degrades to the aligned path).
   - The prepared `requires_grad` negative control covers only `hidden.requires_grad` (`check_glm54_projection_gemm.py:4438-4446`), not `weight_t.requires_grad`; the code itself checks both, so suggest adding it (design §4.3.5 says prepared "weight ... with gradient").
   - `test_element_split_reference_differs_from_leaf_space_on_non_power_of_two_k` (`tests/ops/gemm/test_glm54_projection_gemm.py:206-224`) fixed samples assert unequal output only for K=576, affected by BF16 rounding under different CPUs/BLAS; suggest using multiple fixed samples for 576/6144 or metadata-only assertions.
   - Minor: global `torch.backends.cuda.matmul.allow_tf32=False`/cudnn set at the top of `run_qualification` is not restored (`check_glm54_projection_gemm.py:4591-4593`); `ruff format --check` (0.17.6) would reformat one assertion at `test_glm54_projection_harness.py:1811` (whether blocking depends on pre-commit's pinned black 24.4.2).
   - `glm54_projection.py:261` names the row 04 read-only design check result `confirmed_shapes` while overall status is `pending_confirmation` (R5/fixture still missing); suggest renaming to `observed_shapes` to avoid misreading it as confirmed.

**Review notes (not change requests)**: read-only CPU test runs of `tests/ops/gemm/test_glm54_projection_gemm.py` and `tests/validation/operators/test_glm54_projection_harness.py` (`-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`, worktree left clean) produced 71 passed / 24 skipped; `ruff check` passed. To check called interface signatures, only minimal snippets were read from: `rl_engine/reference/gemm/det_gemm.py`, `rl_engine/backends/cuda/gemm/det_gemm.py` and `csrc/cuda/gemm/det_gemm_kernel.cu` (dispatch/naive tree/SM90 selection conditions), `rl_engine/backends/shared/triton/gemm/{det_gemm,det_gemm_fused}.py` (plan/kernel signatures, fused eligibility), `rl_engine/backends/{cuda,shared/triton}/embedding/lm_head.py` and `rl_engine/reference/embedding/lm_head.py`, `csrc/cuda/embedding/embedding_lm_head_sm90.cu` bindings, `rl_engine/validation/common/batch_invariance.py`, `rl_engine/contracts/numerical.py` and `rl_engine/contracts/profiles/precision/ws1.json`, `tests/conftest.py`; no review records, git history or GitHub content were read.

## Conclusion

Changes required
