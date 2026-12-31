# GLM-5.4 row 12 `embedding_norm_residual` — implementation review summary

| Field | Value |
| --- | --- |
| Issue / work item | [RL-Kernel #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) · row 12 `embedding_norm_residual` |
| Workspace / branch | `/root/orca/workspaces/RL-Kernel/rlk-1388-12-embedding-norm-residual` · `feat/rfc1388-12-embedding-norm-residual` (base `origin/main` @ `8d2aaa3d`) |
| Design | `docs/architecture/glm54-embedding-norm-residual-design.md` (design reviews frozen at round 3) + onepager |
| Code commits | `afab17c2` (implementation/tests/operator doc) · `8341d73a` (round-1 blocker fixes) |
| Review method | Each round used a fresh zero-context general-purpose subagent inheriting `deepseek-flash` / effort `max`; inputs limited to task requirements + frozen design docs + code diff/changed files; reviewer did not modify files, commit/push, or access GitHub |
| Closure rule | Any blocker = fail; fix blockers/important only; 0 blockers = pass and freeze immediately; max 5 rounds |
| Final state | **Round 2 passed (0 blockers); code frozen and stopped** |
| Local validation | CPU only: new suite `41 passed, 12 skipped`; regressions `98 passed, 116 skipped`; `ci/run.py layout` `40 passed, 1 skipped`; ruff check/format clean; CPU `check_operator` smoke for rms_norm/embedding passed. H20/SM90/CUDA/ROCm not run (no GPU / extension) |

## Round summary

| Round | Record | Conclusion | Blockers | Handling |
| --- | --- | --- | --- | --- |
| 1 | [`implementation-round-01.md`](implementation-round-01.md) | **不通过** | 5: A5 H20 real-shape LoRA chains missing; A5 padding gating test used active row not padding; A1 SM90 direct backward determinism/FP32 golden/slice missing; A2 FP64 golden + mask `_native_dw`/fill-mask + FP32 dw tolerance missing; frozen norm canonical session dangling use breaks `validate_complete()` | Implemented all 5 fixes: real-shape GPU dense/shared & attention LoRA chains (frozen/unfrozen, T=32, TF32 off, reference + determinism), reduced attention `q_rank=32`; real `keys=-1` padding gating for both chains; SM90 backward determinism/FP32 accuracy + forward batch slice; FP64 RMSNorm gold test, FP32 dw tolerance, `_native_dw`/fill-mask layout tests; frozen-weight canonical RMSNorm row-wise path + frozen/mixed shell session tests; absorbed selected non-blocking cleanups (docs R1–R11, ROCm fail-closed, dead-code removal, `_accuracy` FP64 comparison, unused params) |
| 2 | [`implementation-round-02.md`](implementation-round-02.md) | **通过（0 阻断）** | 无 | **Frozen per closure rule**; round-2 non-blocking suggestions were not applied to avoid further churn |

## Round 2 non-blocking suggestions (not applied; frozen)

- Add CUDA H=6144 canonical layout matrix / multi-use keys / NaN padding coverage beyond CPU canonical path.
- Add CPU frozen-mode reference comparisons (existing CPU frozen tests assert finite/nonzero; GPU frozen branches compare reference).
- Treat `_Glm54CpuCanonicalRMSNorm` as documented CPU gold path / consider test-side placement or explicit design registration.
- Reject `uint16/32/64` in `_validate_token_ids` before negation/range comparison (currently `torch.uint* < 0` raises `NotImplementedError`; signed ints/floats/bool handled cleanly).
- `test_lora_padding_gating_dense_and_attention` compares T=6 padded vs T=5 active-only embedding/norm grads bitwise; on non-CPU BLAS cross-M results may vary though canonical row-wise grads are logically layout-invariant.
- Add small-amplitude shell (`1e-3`) and FP32 norm weight shell cases; direct `glm54_residual_add` layout case.
- Add random ids to real-vocab GPU boundary list; validate rms_norm adapter source files like embedding; check ROCm before explicit `forward_op` in `glm54_canonical_embedding`.

## Deliverables

- Implementation: `rl_engine/models/glm_loop/embedding_norm_residual.py`, `rl_engine/models/glm_loop/__init__.py`
- Tests: `tests/models/glm_loop/test_embedding_norm_residual.py`, `tests/models/glm_loop/__init__.py`
- Operator documentation: `docs/operators/glm54-embedding-norm-residual.md`
- Validation evidence (CPU executed, H20/SM90 blocked): `reports/experiments/glm54-embedding-norm-residual/h20-2026-12-24.md`
- Review records: `reviews/implementation-round-01.md`, `reviews/implementation-round-02.md`, this summary
- Design assets (prior phase): `reviews/round-01.md`–`round-03.md`, `reviews/summary.md`

## Open items / pending confirmations

All design §6 R1–R11 assumptions remain pending owner confirmation (row 04 constants/fixture, R2 cast semantics, R3 SM90 BF16 accumulation choice, R4 row-12/27/DeepGEMM mapping, R5–R7 padding/T=0/ROCm, R8 H20 availability, R9 constant overlap, R10 cross-engine scope, R11 LoRA target coverage). H20/SM90/CUDA results are **not run** and must not be reported as passed; ROCm is unvalidated. No push, PR, or GitHub actions were performed.
