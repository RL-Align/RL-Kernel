# GLM-5.4 Embedding / RMSNorm / Residual Boundary (row 12)

RFC #1388 work item 12 (`embedding_norm_residual`) qualifies the GLM-5.4 text-decoder
entry point and per-layer skeleton on the existing deterministic operators:

- `rl_engine/models/glm_loop/embedding_norm_residual.py`
- `tests/models/glm_loop/test_embedding_norm_residual.py`

The module is an orchestration wrapper only. It does not add or modify kernels,
contracts, or dispatch registries. Design rationale and acceptance points live in
`docs/architecture/glm54-embedding-norm-residual-design.md`.

## Frozen GLM-5.4 constants

| Constant | Value | Notes |
| --- | --- | --- |
| `GLM54_HIDDEN_SIZE` | `6144` | Hidden width |
| `GLM54_VOCAB_SIZE` | `154880` | Embedding rows; LM-head padding `[154880, 155648)` is not a legal id |
| `GLM54_RMS_NORM_EPS` | `1e-5` | Distinct from Qwen3 `1e-6`, DSv4 `rmsnorm_residual` `1e-6`, and row 22 damp-gate `finfo(dtype).eps` |
| `GLM54_LORA_RANK` / `GLM54_LORA_ALPHA` | `16` / `32` | LoRA scale = `alpha / rank` |
| `Glm54NormResidualSpec` | `(hidden_size, vocab_size, rms_norm_eps)` | Reduced-size tests pass an explicit spec; `GLM54_SPEC` holds the real values |

These constants are local until the row 04 config/fixture lands and becomes the
single source of truth. Official `config.json` values used by tests include
`pad_token_id = 154820` and `eos_token_id = [154820, 154827, 154829]`.

## Cast contract

| Stage | Arithmetic | Single rounding point |
| --- | --- | --- |
| Embedding | `E[token_ids]` BF16/FP32 row gather | None (lossless row copy) |
| RMSNorm | `BF16((FP32(x) * rsqrt(mean(x^2) + 1e-5)) * FP32(weight))` | Output write-back; order `(x * r) * w` |
| Residual add | `BF16(FP32(hidden) + FP32(delta))` | Output; inputs must already be BF16 |
| LoRA epilogue | `h = BF16(x A^T)`, `delta = FP32(h B^T) * (alpha/rank)`, `y = BF16(FP32(y_base) + delta)` | `h`, `y_base` (owner GEMM), final `y`; backward keeps `dh` FP32 |
| Layer shell | norm -> attention (BF16) -> residual, norm -> MLP (BF16) -> residual | Callbacks must return BF16 contiguous tensors |

The LoRA forward/backward used by the composite-chain tests
(`_StagedLoraFunction` / `_staged_lora`, `_ref_lora64`) is a **test-only helper,
not production code**. Its backward keeps `dh` in FP32 (Option A), matching the
existing `dsv4-lora-v1` CUDA contract in `rl_engine/models/deepseek_v4/lora.py`;
only `h`'s `_bf16_ste` uses `round_grad=False`, while `y_base` and the final
`y` keep the default `round_grad=True`, and the candidate/`dsv4-lora-v1` full
backward never rounds `dh` through BF16. The reference also models BF16
per-edge gradient boundaries at the input entries of `_ref_lora64` and
`_ref_norm64` via `_bf16_ste` (forward values unchanged; each consumer edge's
FP32 input gradient is cast to BF16 as PyTorch does for BF16 tensors), without
changing the internal FP32/FP64 `dh` contract. Row 12 settles this row only,
and row 27 owns the final GLM LoRA gradient contract. Native Miles appears to
round `dh` through BF16 autograd; that difference is recorded in the design
document. The reference uses plain FP32/FP64 reductions and does not mirror
the implementation's chunk-32 order. Composite-chain `embedding` gradient
assertions use the `reduction` class because they pass through LoRA GEMMs;
standalone embedding tests stay `elementwise`.

For the real-shape dense/attention chains, the reference additionally uses
**stage anchoring**: candidate BF16 outputs are recorded at every forward stage
(`hidden_bias`, both RMSNorms, each LoRA/linear output, SwiGLU, residual and
final `x2`). Each reference stage is computed with its own plain FP32/FP64
reductions and the candidate stage must pass the existing `forward_accuracy`
tolerance (`reduction` for RMSNorm stages, `elementwise` for the other chain
stages; no threshold or seed changes) before the reference forward value is
replaced by the candidate BF16 value through an identity-backward STE
`candidate.to(ref_dtype) + (ref - ref.detach())`. The gradient therefore stays
the reference's own, and the per-edge `_bf16_ste` and Option A `dh` semantics are
unchanged. Despite the helper name, `_bf16_ste` with the default
`round_grad=True` models that BF16 cast VJP (not a generic STE); only the
stage-anchoring identity-backward replacement
`candidate + (ref - ref.detach())` is an identity STE. The per-stage assertion
runs before anchoring, so a real forward defect cannot be masked. Negative tests
cover a missing LoRA scale (caught at `gate`), a 5% rstd error (caught at `x`),
and a 5% `dB` error (caught at the `gate_b` gradient assertion). This keeps the
local 1-ULP RMSNorm `rstd` difference at its own stage instead of amplifying it
through downstream BF16 storage boundaries. H20 full-file evidence at
`40a089d4` (PR #1438) reports 74 passed / 0 failed / 0 skipped; the H20 rerun
after the review fixes (grad-disabled canonical fallback, narrow-integer
token-id widening, and the new CUDA canonical padding/multi-use tests) is
pending.

`attn_fn`/`mlp_fn` returning FP32, wrong shape/device, or non-contiguous output are
rejected (`TypeError`/`ValueError`), so an implicit FP32 residual stream cannot form.

## API

- `glm54_embedding(token_ids, weight, *, spec=GLM54_SPEC, op=None)` — validates exact
  `[vocab, hidden]` shape, BF16/FP32 weight, contiguity, integer ids and
  `[0, vocab)` range; gathers rows. `T=0` returns the empty `[*ids.shape, hidden]`
  output. Default selectors: CPU native gold, CUDA SM90 (`SM90EmbeddingOp`); CUDA
  fails closed when the extension/SM90 symbols are unavailable.
- `glm54_canonical_embedding(token_ids, weight, logical_keys, *, spec=GLM54_SPEC,
  forward_op=None, family="cuda", parameter_id="embed_tokens.weight")` — canonical
  logical-key wrapper over `canonical_embedding`. Requires an active
  `canonical_backward_session`; validation rejects misaligned/duplicate active
  keys, all-padding calls, and malformed padding rows. Under `torch.no_grad()`
  or `torch.inference_mode()` it falls back to `glm54_embedding` and registers
  no canonical session use (such calls do not count toward `expect_uses`).
  Empty token batches (`T=0`) take the same row-wise fallback and register no
  session use, matching `glm54_embedding`/`NativeEmbeddingOp` empty outputs.
- `glm54_rms_norm(x, weight, *, eps=GLM54_RMS_NORM_EPS, spec=GLM54_SPEC, op=None)` —
  accepts any `[..., H]` BF16 tensor, BF16/FP32 weight, enforces `eps == spec`
  (`1e-5`) and `T > 0`, flattens/copies non-contiguous input, and restores shape.
  Default selectors: CPU native gold, CUDA `RMSNormCudaOp`; missing CUDA extension
  fails closed.
- `glm54_canonical_rms_norm(x, weight, logical_keys, *, eps=GLM54_RMS_NORM_EPS,
  spec=GLM54_SPEC, parameter_id)` — 2D canonical wrapper over
  `canonical_cuda_rmsnorm` on CUDA. On CPU it uses the native-gold counterpart with
  the same session row-submission/folding contract. A frozen `weight`
  (`requires_grad=False`, e.g. GLM LoRA norms) or a grad-disabled call
  (`torch.no_grad()` / `torch.inference_mode()`) takes the row-wise
  forward/per-token dx path so no dangling session use is registered (grad-disabled
  calls do not count toward `expect_uses`); `validate_complete()` succeeds.
  Active keys must be unique per use; padding rows are all `-1`; cross-use
  partitions (chunks/visits) must not overlap.
- `glm54_residual_add(hidden, delta, *, spec=GLM54_SPEC)` — BF16-only single-round
  residual add; supports empty tensors; gradients are `dx = ddelta = dy`.
- `glm54_layer_shell(hidden, *, input_norm_weight, post_norm_weight, attn_fn,
  mlp_fn, logical_keys=None, norm_parameter_ids=(...), spec=GLM54_SPEC)` — pre-norm
  decoder shell. Without `logical_keys` it uses the row-wise norm path (forward and
  per-token gradients); with `logical_keys` it requires an active canonical session
  and uses `glm54_canonical_rms_norm` for both norms. Frozen norm weights or
  grad-disabled calls take the row-wise forward/per-token-dx path inside that
  wrapper so they register no dangling canonical session uses. `norm_parameter_ids`
  must be distinct and globally scoped when layers are stacked.
- `validate_logical_keys(logical_keys, *, expected_rows, device=None,
  require_active=True)` — shared key validator. Rows are either all non-negative
  (active, unique within a use) or all `-1` (padding); all-padding is rejected.

## Logical keys and layouts

`packed`, `padded_left`, `padded_right`, `permuted`, and `chunked` layouts of the
same logical token set must produce bitwise-identical active rows (`atol=0,
rtol=0`) and bitwise-identical canonical parameter gradients. Padding rows are
excluded by `keys[:, 0] = -1` with every column `-1`, which also excludes NaN/Inf
padding upstream values from the canonical reduction. Direct operators without a
logical-key mask (for example `RMSNormCuda` `mask=` or native embedding) retain
their pre-existing IEEE/upstream-zero semantics; see the tests for documented
non-finite padding behavior.

## Validation

```bash
# CPU (no GPU/extension required)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/models/glm_loop/test_embedding_norm_residual.py -ra
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/ops/norm/test_rms_norm.py tests/ops/embedding \
  tests/validation/operators/test_gradient_invariance.py -ra
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 ci/run.py layout

# CPU operator CLI smoke (substitute GPU candidates on H20)
python3 tools/validation/operators/check_operator.py --op rms_norm \
  --candidate pytorch --device cpu --dtype bf16 --batch 2 --seq 4 \
  --normalized-dim 6144 --eps 1e-5 --check-grad --grad-mode random --seed 123
python3 tools/validation/operators/check_operator.py --op embedding \
  --candidate pytorch --device cpu --dtype bf16 --batch 2 --seq 4 \
  --vocab 128 --normalized-dim 64 --check-grad --grad-mode random --seed 123
```

H20/SM90 commands (must be run with `KERNEL_ALIGN_FORCE_SM90=1` and a built `_C`
extension) are listed in the design document §4.3.6 and §4.6. The H20 evidence
file for this work item is `reports/experiments/glm54-embedding-norm-residual/`
(see the current `h20-*.md` status file); ROCm qualification, the full 106-slot
chain, and cross-engine parity remain out of scope for row 12.

## Pending owner confirmations (design §6 R1–R11)

The implementation follows the frozen design assumptions; each open item remains
pending owner confirmation:

- **R1** row 04 fixture/config not landed: local `Glm54NormResidualSpec` constants and
  test-local layouts; align to row 04 single source and `pad_token_id` later.
- **R2** residual/projection/LoRA cast semantics and norm weight dtype frozen from
  WS1/Qwen3; `torch.add` equality verified in tests (CUDA test included).
- **R3** `SM90EmbeddingOp` direct backward accumulates repeated-id rows in BF16;
  canonical embedding uses FP32 row folding. Tests assert the difference and use
  canonical for layout-invariant dweight.
- **R4 (resolved for row 12, 2026-12-26)** the test LoRA is a test-only
  pure-PyTorch helper rather than production code, and Option A keeps `dh` FP32
  in the backward (matching `dsv4-lora-v1`). Row 12 only settles its own
  boundary; row 27 owns the final GLM LoRA gradient contract, with Native Miles
  rounding `dh` through BF16 autograd recorded as a difference. LoRA
  `dA/dB/dx` and composite-chain `embedding` gradients use the `reduction`
  gradient tolerance; standalone embedding tests remain `elementwise`; `dA/dB`
  layout bitwise is not claimed.
- **R5** non-finite padding: canonical `keys=-1` excludes it; direct `RMSNormCuda`
  mask preserves `NaN * 0 = NaN` IEEE behavior (documented in tests).
- **R6** `T=0`: embedding/residual add support empty outputs; RMSNorm/shell
  fail-closed with clear errors.
- **R7** ROCm not validated (explicit fail-closed for CUDA-only paths); tracked for
  row 50 / follow-up.
- **R8** H20 environment/extension unavailable in this workspace; GPU tests skip and
  H20 evidence is marked blocked/pending.
- **R9** shared constants/file overlap: `glm_loop/__init__.py` is minimal; dedupe
  constants with row 04/28 when they land.
- **R10** row 12 qualifies RL-Kernel internal CUDA vs reference paths and internal
  bitwise invariance only; no cross-engine parity claim.
- **R11** LoRA target dimensions use confirmed GLM-5.4 shapes; remaining targets
  (`q_b_proj`, `kv_a_proj_with_mqa` full qualification) remain row 13/27 scope.
