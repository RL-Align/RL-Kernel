# Fixed-Input Ablation Harness

Status: V0, stage 4 of 4

Related work:

- [Cross-Configuration Logprob Drift Contract](../contracts/cross_config_logprob_drift_contract.md)

## Goal and boundary

The harness answers one question: for the same weights and the same tokens, how
much of the training-side versus rollout-side selected-token logp difference
does each operator-group configuration contribute, and can the measurement be
reproduced?

It is a measurement device, not a conclusion:

| In scope | Out of scope |
| --- | --- |
| Freeze one scoring identity and seal it | Choosing a relaxed preset |
| Score the frozen input per configuration on both sides and record `ablation.cost.v1` wall-clock rollout/training ms | GPU profiling and peak-memory measurement (deferred to GPU PR2/PR3) |
| Report mismatch counts, logp error percentiles, FP64 ratio statistics, and honest readback flags, plus the deterministic cost-quality Pareto frontier | Online ratio decomposition in async runs |
| Prove reruns are bitwise and readback reproducible | Any kernel, runtime or training change |

### Known harness boundaries

- **`TP > 1` is rejected in preflight.** Both engine workers fail fast, before
  loading any model, when `manifest.parallel.tp > 1`:
  `validate_vllm_request()` (`vllm_worker.py`) raises because the
  prompt-logprobs hook is a driver-process-only patch — with
  `tensor_parallel_size > 1`, vLLM V1 runs model forward in separate TP
  worker processes that the driver-side patch never wraps, so strict
  `rl_kernel` logp evidence cannot be collected for the whole batch.
  `validate_megatron_request()` (`megatron_worker.py`) raises because Megatron
  pads the embedding to `make_vocab_size_divisible_by * tp_size` per TP rank,
  and the harness cannot yet align and verify that per-rank boundary against
  the sealed `vocab_contract`. Fixed-input ablation runs must therefore use
  `tp=1` (`cp > 1` and `sequence_parallel=True` are likewise rejected).

## Stages

| Stage | Delivers | State |
| --- | --- | --- |
| 1. Fixed input | Sealed identity: checkpoint, tokens, masks, positions, probability definition, parallel layout | `rl_engine/validation/ablation/fixed_input.py`, `dumper.py` |
| 2. Group selection | Dual-granularity G1-G5 / 3-unit configuration vector, coupling validation, env bridge, default matrices | `rl_engine/validation/ablation/selection.py` |
| 3. Scoring and matrix runner | Isolated subprocess execution, readback aggregation/validation, sealed case attempts, `matrix.json`, `ablation.cost.v1` runner wall-clock cost | `rl_engine/validation/ablation/{readback,scoring,runner}.py`, `engines/` |
| 4. Report, Pareto, and CLI | One row per configuration, 9 honest flags, FP64/log-domain metrics, strict `ReproducibilityReport`, deterministic `ablation.pareto.v1` frontier, matrix-config scaffold, unified CLI, smoke | `rl_engine/validation/ablation/{report,pareto,matrix_config,smoke,__main__}.py`, `configs/ablations/` |

## Operator-group configuration (`G1`–`G5`) and coupling rules

`GroupSelection` in `rl_engine/validation/ablation/selection.py` treats the
five dense operator groups (`G1`, `G2`, `G3`, `G4`, `G5`) as a first-class
symmetric configuration axis (`granularity="group"`), while retaining legacy
3-unit compatibility (`granularity="unit"` with `attention`, `ffn`, `logp`)
through the polymorphic `Granularity` ABC (`GroupGranularity` and
`UnitGranularity`, retrieved via `get_granularity()`).

- **Symmetric per-group selection.** Every key is either `rl_kernel` or
  `native` on both training and rollout sides. One-sided `R/P` and `P/R` cases
  remain available via raw `RL_KERNEL_*_CASE` variables for engine-level
  debugging and are outside this harness.
- **Coupling invariant (`G5 => G2`).** Group `G5` depends on `G2` (`GROUP_DEPENDENCIES`).
  Any selection enabling `G5` without `G2` (8 of the 32 dense subsets) raises
  `GroupSelectionError("G5 requires G2")`, leaving 24 valid dense configurations.
- **Single-GPU `G5` boundary.** When running on a single GPU (`TP=1`, `CP=1`),
  communication reductions in `G5` are explicit no-ops; `GroupGranularity.is_no_op_unit("G5", entry)`
  returns `True` only when `entry` explicitly reports `actual_backend == "none"`,
  `call_count == 0`, `not fallback`, `tp_world == 1`, and `cp_world == 1`.
  `build_default_matrix(granularity="group", include_g5=False)` provides a
  10-case single-GPU matrix centered on the `dense-no-g5` preset (`{G1, G2, G3, G4}`).
- **Upstream runtime adapters.** `selection.py` does not require runtime group
  modules at import time:
  - `GroupSelection.from_group_switch_plan()` reads `enabled_groups`, `preset`,
    and `model_family` from a `GroupSwitchPlan`-like object.
  - `GroupSelection.from_consistency_selection()` reads `ConsistencySelection`
    attributes, explicitly translates backend states (`"production"` -> `"native"`,
    `"rl_kernel"` -> `"rl_kernel"`, `"native"` -> `"native"`, supporting both
    `Enum` and `str`), and validates `mode` (`off`, `observe`, `strict`, `relaxed`).
  - `GroupSelection.to_group_switch_plan(plan_cls=None)` resolves against
    `rl_engine.runtime.groups.GroupSwitchPlan` (or an injected `plan_cls`) via
    `GroupSwitchPlan.resolve(mode, model_family=..., ...)`, passing `preset=...`
    when set and `groups_override=self.enabled_groups()` only when
    `mode == "relaxed"` and `preset is None`.

## The default matrices

### Default Dense `G1`–`G5` matrix (`build_default_matrix()`, 11 cases)

| case_id | category | enabled groups | preset |
| --- | --- | --- | --- |
| `native` | native-baseline | `none` | - |
| `strict` | strict | `G1, G2, G3, G4, G5` | - |
| `only-G1` | single-group | `G1` | - |
| `only-G2` | single-group | `G2` | - |
| `only-G3` | single-group | `G3` | - |
| `only-G4` | single-group | `G4` | - |
| `strict-no-G1` | leave-one-out | `G2, G3, G4, G5` | - |
| `strict-no-G3` | leave-one-out | `G1, G2, G4, G5` | - |
| `strict-no-G4` | leave-one-out | `G1, G2, G3, G5` | - |
| `strict-no-G5` | leave-one-out | `G1, G2, G3, G4` | `dense-no-g5` |
| `no-G5-no-G2` | leave-one-out | `G1, G3, G4` | - |

Because `only-G5` and `strict-no-G2` violate `G5 => G2`, `no-G5-no-G2` isolates
`G2`'s contribution against `dense-no-g5` (`strict-no-G5`).

### Single-GPU matrix (`build_default_matrix(include_g5=False)`, 10 cases)

For single-GPU (`TP=1, CP=1`) validation, `include_g5=False` emits `native`,
`dense-no-g5` (`category="custom"`, `preset="dense-no-g5"`), `only-G1..G4`, and
`no-G5-no-G1..G4`.

### Legacy 3-unit matrix (`build_default_matrix(granularity="unit")`, 8 cases)

`native`, `strict`, `only-{attention,ffn,logp}`, and `strict-no-{attention,ffn,logp}`.

### Runtime environment bridge

`selection_runtime_env(selection)` exports `RL_KERNEL_MODE`, `VIME_RL_KERNEL_STRICT`,
and the three summary `RL_KERNEL_{ATTENTION,FFN,LOGP}_CASE` variables (projected
from `G3`, `G2`, `G4` when `granularity="group"`). For `group` granularity it also
exports the full group environment (`RL_KERNEL_GROUPS`,
`RL_KERNEL_GROUP_MODE`, `RL_KERNEL_MODEL_FAMILY`, `RL_KERNEL_GROUPS_VALIDATED`,
and `RL_KERNEL_PRESET` when set). `selection_from_environment()` prioritizes the
group environment variables (normalizing empty `RL_KERNEL_PRESET=""` to `None`)
and falls back to `RL_KERNEL_*_CASE` when absent.

## Matrix config scaffold (`configs/ablations/`)

`rl_engine/validation/ablation/matrix_config.py` provides
`load_ablation_matrix_config(path)` for declarative JSON matrix files
(`MATRIX_CONFIG_SCHEMA_VERSION = "ablation.matrix_config.v1"`). It validates the
non-empty `cases` array by delegating each row to
`selection.ablation_case_from_dict` (same group/unit vocabulary and coupling
rules, `GroupSelectionError` on failure) and rejects duplicate or empty
`case_id`s. Optional plan metadata (`experiment_id`, `model`, `dump_spec`,
`samples`, `parallel`, `include_g5`, `description`, `g5_note`) is type-checked
only; loading never touches GPUs, checkpoints, or the referenced sample file.
When `include_g5` is explicitly `false`, any case whose selection enables `G5`
(`"G5" in case.selection.enabled_groups()`) is rejected with
`GroupSelectionError`, keeping the metadata and the case rows consistent.

The shipped scaffold is:

- `configs/ablations/qwen3_8b_dense_matrix.json`: 10-case single-GPU Qwen3-8B
  dense ablation matrix (`include_g5: false`), matching
  `build_default_matrix(include_g5=False)` (enforced by the drift test in
  `test_matrix_config.py`). It pins `Qwen/Qwen3-8B` at
  `/data/share/Qwen3-8B`, `tp=1, cp=1`, `max_seq_len=2048`,
  `score_dtype=float32`, and `vocab_divisible_by=128`, with relative samples
  path `qwen3_8b_samples.jsonl` (`configs/ablations/qwen3_8b_samples.jsonl`,
  six text-mode samples).
- G5 (tensor-parallel collectives) rows are deferred to the multi-GPU
  collaborator follow-up (PR3): on the single-GPU `tp=1, cp=1` slice G5 is an
  explicit no-op and the runner rejects `tp>1`/`cp>1` preflight.
- `run --matrix-config <path>` loads these exact cases via
  `load_ablation_matrix_config` and consumes `cases` only; the other metadata
  keys (`experiment_id`, `model`, `samples`, `dump_spec`, `parallel`,
  `include_g5`, `description`, `g5_note`) are type-checked plan data for
  follow-up runs, not passed as CLI overrides. The flag is mutually exclusive
  with `--granularity`, `--no-g5`, and `--cases`.

## Scoring, Readback Evidence, and the Matrix Runner

`BaseCaseScorer` (`rl_engine/validation/ablation/scoring.py`) defines the
scoring seam `score(batch, selection, *, context=None) -> SideScore`, along
with `apply_runtime_env()` and `execution_identity()` template hooks.
`SideScore` deterministically canonicalizes inactive (`~active_mask`) logp
slots to `+0.0` while preserving active slots (including `NaN`/`Inf`) so the
comparator reports numerical failures honestly.

- **`ReferenceTorchScorer`**: in-memory deterministic teacher-forced reference
  scorer supporting both `group` and `unit` selections (via
  `selection.summary_unit_selection()`), scoping `os.environ` through
  `apply_runtime_env()` and reporting `observed_selection` in `SideScore.metadata`.
- **`SubprocessEngineScorer`** (`rl_engine/validation/ablation/engines/subprocess_scorer.py`):
  template-method base class executing each side of a case in a fresh session
  subprocess (`start_new_session=True`, unique `RL_KERNEL_ABLATION_RUN_TOKEN`)
  built from an explicit host environment whitelist (stripping stale
  `RL_KERNEL_*`, `VIME_RL_KERNEL_*`, `VLLM_ATTENTION_BACKEND`, `VLLM_USE_V1`),
  forbidding `extra_env` overrides of harness-managed keys, normalizing legacy
  `RL_KERNEL_MODE` with provenance disclosure (`runtime_mode_bridged`), killing
  the full process group plus token-matched descendants on timeout, and
  running `ReadbackCollector.collect(..., enforce=self.require_strict_readback)`.
- **`worker_io`** (`rl_engine/validation/ablation/engines/worker_io.py`):
  pure worker-side I/O and preflight module providing `WorkerInputs`,
  `load_worker_inputs()`, `validate_worker_batch_contract()` (active/attention
  subset, contiguous `0..L-1` positions, causal next-token shift),
  `reverify_checkpoint_weights()`, `persist_integration_readback()`, and
  `observe_worker_environment()`.
- **`VllmRolloutScorer`** (`rl_engine/validation/ablation/engines/vllm_scorer.py`, `vllm_worker.py`):
  isolated vLLM rollout adapter enforcing pre-launch and worker-side `cp == 1`,
  `sequence_parallel=False`, `vocab_contract` compatibility, and
  `max_model_len >= max_recovered_prompt_len + 1` (default
  `max(2048, max_recovered_prompt_len + 1)`). The worker verifies checkpoint
  SHA-256 digests before and after model loading, validates physical `lm_head`
  (and tied `embed_tokens`) row counts against `vocab_contract`, and wraps
  `GPUModelRunner._get_prompt_logprobs_dict` so `rl_kernel` `logp` scores every
  prompt target token through `integration.execute("logp", ...)` (and `native`
  scales logits by `temperature`) while emitting `prompt_logp_evidence`.
  In strict rollout `rl_kernel` `logp` mode, checkpoints with tied
  `embed_tokens`/`lm_head` where loaded `lm_head` rows do not exceed
  `real_vocab_size` (e.g., unpadded tied Qwen3 weights) fail closed explicitly
  rather than falling back or mis-indexing vocabulary shards.
- **`MegatronTrainingScorer`** (`rl_engine/validation/ablation/engines/megatron_scorer.py`, `megatron_worker.py`):
  isolated Megatron-Core training adapter enforcing pre-launch and worker-side
  `cp == 1`, `sequence_parallel=False`, `vocab_contract` divisibility, and
  pre/post-load `verify_checkpoint_weights(manifest)`. The worker resolves
  `make_vocab_size_divisible_by` to match `vocab_contract`, verifies loaded
  `output_layer` shard dimensions, consumes `GPTModel` logits directly sliced to
  `real_vocab_size` on `native` `logp`, and routes `rl_kernel` `logp` through
  `LinearLogpWrapper`.
- **`ReadbackCollector`, `ReadbackPolicy`, & `ReadbackEvidence`** (`rl_engine/validation/ablation/readback.py`):
  single source of truth for readback validation within the fixed-input
  ablation harness only (it does **not** govern the legacy `rocm.py` harness).
  Aggregates every PID's `groups` and `operators` entries independently, restricts
  Triton detection to operator/backend fields, distinguishes init-only
  (`call_count == 0`, `actual_backend in ("unobserved", "")`) records from
  active violations, rejects legacy `operators`-only readbacks for strict
  `group` cases (`group_readback_degraded=True`), enforces
  `REQUIRED_GROUP_SUBPATHS` (`G1`–`G4`), verifies `prompt_logp_evidence`
  (`prompt_logp_route == "rlkernel.prompt_selected_logp"`,
  `prompt_tokens_scored >= expected_active_tokens`) for rollout `rl_kernel`
  logp, and always computes truthful `valid`, `errors`, and `unverified_strict`
  even when `enforce=False`.

`run_ablation_case` and `run_matrix` (`rl_engine/validation/ablation/runner.py`)
validate `manifest.model.vocab_contract.is_strict_rollout_compatible(tp_size)`
for rollout `rl_kernel` logp without silent overrides, verify sealed fixed-input
manifests and all 5 batch tensors on every run, manage append-only attempts via
`CaseAttempt` gated by strict `execution_fingerprint` and real worker
`observed_selection` (`selection_match`), and persist `matrix.json`
(`MatrixManifest`, loaded via `load_matrix_manifest()`).

## Known harness boundaries and limitations

- **Cost is wall-clock only (`ablation.cost.v1`).** `run_ablation_case` records
  `cost` in `actual.json` before `COMPLETE` sealing:
  `{"schema_version": "ablation.cost.v1", "measurement": "runner_wall_clock",
  "rollout_ms": ..., "training_ms": ...}`, measured with `time.perf_counter()`
  around each side's scorer invocation (non-finite/negative durations clamp to
  `0.0`). `cost` is excluded from `environment_fingerprint`, resumed attempts
  keep their original sealed cost, and
  `ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT` is
  `ablation.fixed_input_runner.v4`. `CaseReportRow.cost` preserves the optional
  mapping; GPU profiler timings and peak-memory producers remain deferred to
  GPU PR2/PR3.
- **Canonical `checkpoint_path` sealing.** `CheckpointInputDumper` seals
  `manifest.model.checkpoint_path` as an absolute canonical path. Cross-machine
  reproduction requires placing the checkpoint at the identical canonical path
  or re-dumping on the target host.
- **Parallelism scope.** Both `VllmRolloutScorer` and `MegatronTrainingScorer`
  explicitly reject `CP > 1` and `sequence_parallel=True` preflight and
  worker-side.
- **Tied `lm_head` in Qwen3 strict rollout.** Strict rollout `rl_kernel` `logp`
  requires padded `lm_head` row counts strictly greater than `real_vocab_size`;
  tied `lm_head` models without padded `lm_head` rows fail closed with an
  explicit error.
- **Readback scope.** `ReadbackCollector` is the single source of truth for the
  fixed-input ablation harness and does not govern `rocm.py`.

## The fixed input

A fixed input is everything a train/rollout logp comparison depends on, frozen:

- `identity`: the cross-config `SemanticIdentitySpec` (checkpoint id, model
  version, tokenizer policy, pre-update state, and the exact `token_ids`,
  `selected_token_ids`, `active_mask`, `attention_mask`, and optional
  `position_ids` matrices).
- `model`: `model_id`, `checkpoint_digest`, optional `checkpoint_path` and
  `revision`, and optional `VocabContract` (`real_vocab_size`, `padded_vocab_size`).
- `probability`: `definition` (`"log_softmax_selected_token"`), `temperature`,
  `score_dtype` (`"float32"`, `"bfloat16"`, or `"float16"`).
- `parallel`: `tp`, `cp`, and `sequence_parallel`.

All of that goes into `FixedInputManifest`, whose SHA-256 (`fixed_input_fingerprint`)
lives alongside the tensor bundle (`batch.pt`) under the single reserved case id
`input` in the `ArtifactStore`.

### Guarantees

- **Append-only.** Attempts are never overwritten; a re-dump of an identical
  input creates a new attempt, and a different input under the same experiment
  id is rejected (`resume metadata differs`).
- **Fail closed.** `load_fixed_input` re-validates the `COMPLETE` hashes, so
  any byte mutated after sealing makes the load fail instead of returning
  silently wrong data. A batch that disagrees with the manifest identity is
  refused even when the hashes are internally consistent.
- **Identity before numerics.** The batch tensors must match the identity
  matrices exactly, enforced by `CanonicalScoringBatch` at load time.

## Usage

```python
from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest, FixedInputModel, dump_fixed_input, load_fixed_input,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore

store = ArtifactStore("runs/qwen25-05b-ablation")
dump_fixed_input(store, manifest, batch)
record = load_fixed_input(store, manifest.experiment_id)
```

## Why this must exist before any ablation number

Without a sealed input, "rerun with a different configuration" means rerunning
generation or training: the tokens change, the weights move, and async runs mix
numerical deviation with policy lag. None of those differences can be
attributed to an operator group. With the input frozen, the only remaining
variable is the operator configuration itself, and repeated runs are expected
to agree bit-for-bit — which is exactly what the reproducibility gate checks.

## Materializing from a checkpoint (`dumper`)

`rl_engine/validation/ablation/dumper.py` provides `DumpSpec`,
`CheckpointInputDumper`, and `verify_checkpoint_weights` to build and verify a
sealed `CanonicalScoringBatch` and `FixedInputManifest` directly from a local
Hugging Face checkpoint and a JSONL sample file (`prompt` +
`response`/`answer`/`completion`, or pre-tokenized `prompt_token_ids` +
`response_token_ids`):

```python
from rl_engine.validation.ablation.dumper import (
    CheckpointInputDumper,
    DumpSpec,
    load_samples_jsonl,
    verify_checkpoint_weights,
)
from rl_engine.validation.ablation.fixed_input import FixedInputParallelLayout

samples = load_samples_jsonl("data/samples.jsonl")
dumper = CheckpointInputDumper(DumpSpec(max_seq_len=2048, digest_mode="full_sha256"))
result = dumper.dump(
    root="runs/qwen3-8b-ablation",
    experiment_id="qwen3-8b-v1",
    checkpoint_dir="/data/share/Qwen3-8B",
    samples=samples,
    parallel=FixedInputParallelLayout(tp=4, cp=1),
)
verify_checkpoint_weights(result.manifest)
```

### Checkpoint binding and verification

- `CheckpointInputDumper` resolves `checkpoint_dir` to an absolute canonical path
  before sealing (`manifest.model.checkpoint_path`).
- `DumpSpec.digest_mode` defaults to `"full_sha256"`, recording the full SHA-256
  of every checkpoint config and weight file in
  `manifest.extra["checkpoint_verification"]` (`digest_mode`,
  `resolved_checkpoint_path`, `files`). `"fast_manifest"` is retained only as an
  explicit diagnostic option.
- Workers call `verify_checkpoint_weights(manifest)` prior to loading model
  weights so mid-file weight mutations, missing shards, or directory drift fail
  closed.

### Causal next-token alignment contract

For each sample with `full_ids = prompt_ids + response_ids` (truncated at the
tail if `len(full_ids) > max_seq_len` while keeping the full prompt prefix and at
least one response token):

- `input_ids = full_ids[:-1]` and `selected_token_ids = full_ids[1:]` (length `L`).
- `active_mask[i] = (i >= len(prompt_ids) - 1)`, so loss/logp masks cover only
  the response token predictions.
- Shorter sequences in a batch are right-padded with `pad_token_id` (falling
  back to `eos_token_id`, then `0`) on `input_ids`, `0` on `selected_token_ids`
  and `position_ids`, and `False` on `active_mask` and `attention_mask` (with
  sequence length rounded up to `DumpSpec.pad_multiple`).

### Vocabulary contract

`VocabContract.resolve` (used by `CheckpointInputDumper.read_vocab_contract`)
reads `vocab_size` from `config.json` as `real_vocab_size` and computes
`padded_vocab_size` aligned to `lcm(tp_size * vocab_divisible_by, 2)` (default
`vocab_divisible_by=128`, `require_strict_vocab_padding=True`, ensuring
`padded_vocab_size > real_vocab_size`, evenness, and TP divisibility — e.g.
Qwen3 `151936` resolves to `152064` for `tp=1, 2, 4`). Explicit
`padded_vocab_size` overrides are checked against `VocabContract` and `tp_size`
divisibility.

## The report and the reproducibility gate

`build_matrix_report` (`rl_engine/validation/ablation/report.py`) reads only
sealed evidence — `matrix.json` (when present), `actual.json`,
`comparison.json`, `token_diffs.pt`, `score_rollout.pt`, `score_training.pt`,
`requested.json`, and `COMPLETE` — and never re-runs a model. Each
`CaseReportRow` (a frozen `SerializableModel`) reports **two verdicts side by
side, on purpose**:

- `mismatch_bits` (`mismatch_rate = mismatch_bits / active_token_count`) —
  bitwise inequality of the two logp tensors on active tokens. The strict
  verdict; a clean strict row must read zero with no degraded flags.
- `mismatch_count` — tokens beyond the fixed contract threshold, as computed by
  the cross-config comparison. A weaker statement that must never be reported as
  bitwise consistency.

Each row computes metrics in **`torch.float64`** with log-domain clipping and
truncation rates:

- Signed log-ratio (`delta = active_training - active_rollout`:
  `log_ratio_{mean,p50,p99,min,max}`) and absolute logp difference
  (`logp_abs_{mean,p50,p99,max}`).
- `importance_ratio = exp(delta)` (`importance_ratio_{mean,p50,p99,min,max}`,
  plus `importance_ratio_abs_{p50,p99,max}`), with `ratio_overflow_count`
  counting non-finite FP64 ratios; finite FP64 ratios (e.g., `exp(100)`) are
  computed accurately, and ratio summary stats return `None` only when all active
  tokens overflow.
- `clip_rate` (`delta < log(1 - clip_epsilon)` or `delta > log(1 + clip_epsilon)`)
  and `tis_trunc_rate` (`delta > log(tis_cap)`) computed directly in the log
  domain. Both `clip_epsilon` (finite, `0 < clip_epsilon < 1`, default `0.2`)
  and `tis_cap` (finite, `tis_cap > 1`, default `2.0`) are validated at API and
  CLI boundaries and stored in `AblationReport` metadata.
- Active `NaN`/`Inf` values or zero active tokens preserve `active_token_count`,
  set `invalid_metrics=True` and `failure_reason`, and never silently drop `NaN`s.

`render_markdown` produces byte-for-byte deterministic Markdown (no timestamps,
no host names), adapting the switch column to `G1..G5` or `attention/ffn/logp`
using `matrix.json` first (falling back safely on historical directories), and
appending a **Backend & Readback Evidence** table. Rows report all 9 honest
flags whenever applicable:

1. `[MISSING]` — no valid completed attempt for the case.
2. `[INVALID-METRICS]` — active `NaN`/`Inf`, zero active tokens, or invalid comparison state.
3. `[UNVERIFIED-STRICT]` — strict (`rl_kernel`) case ran with unverified or missing readback (`--allow-unverified-strict` or non-readback scorer).
4. `[READBACK-INVALID]` — readback collector reported `valid=False` on either side.
5. `[SELECTION-MISMATCH]` — worker observed selection differed from the requested case selection.
6. `[FALLBACK]` — either side fell back (`fallback_detected=True`).
7. `[UNIT-RUNTIME]` — `granularity="group"` row backed by unit-level readback (`runtime_granularity="unit"` or `group_readback_degraded=True`).
8. `[SYNTHETIC]` — scored by a synthetic model/smoke scorer rather than real dual engines.
9. `degraded-zero-diff` — `mismatch_bits == 0` while any degraded flag above is present (never labeled `bitwise-consistent`).

`verify_matrix_reproducibility` returns a frozen `ReproducibilityReport`
containing `CaseReproducibilityResult` entries and enforces:

- Non-empty case set (empty sets fail closed with `reproducible=False`).
- Identical, valid sealed fixed inputs (`load_fixed_input` + `fixed_input_fingerprint` match on both roots).
- Identical `matrix.json` (`case_ids`, `granularity`, `include_g5`, `matrix_fingerprint`) when `cases` is omitted (falling back to non-empty identical `discover_recorded_cases` only when neither root has `matrix.json`), and non-missing completion for every case in an explicit `cases` subset.
- Matching `requested.json` (`fixed_input_fingerprint`, `ablation_case` selection) and `execution_fingerprint`, plus valid comparable `comparison.json` statuses (`pass`/`fail` with `comparable=True`; `invalid_identity`, `invalid_artifact`, `zero_active_tokens`, and `failed` are always rejected even when identical across both runs).
- Bit-pattern equality on active tokens via integer views (`float32 -> int32`, `float16/bfloat16 -> int16`, `float64 -> int64`) after asserting identical `dtype`, `shape`, `active_mask`, and finiteness inside `active_mask` (catching `-0.0` vs `+0.0` and `fp16` vs `fp32`).
- When `check_readback=True` (default), identical per-side readback signatures covering `valid`, `fallback_detected`, `fallback_owner`, `runtime_granularity`, `group_readback_degraded`, `prompt_logp_route`, `backends`, and `unverified_strict`.

## Cost boundary and the Pareto frontier

`run_ablation_case` seals a per-attempt `cost` block in `actual.json` before
`COMPLETE`:

```json
{
  "schema_version": "ablation.cost.v1",
  "measurement": "runner_wall_clock",
  "rollout_ms": 12.5,
  "training_ms": 18.0
}
```

- `measurement` is always `"runner_wall_clock"`: rollout and training ms are
  wall-clock durations wrapping the full `_invoke_scorer(...)` call
  (`apply_runtime_env` plus `score()`), not GPU kernel profiling or marginal
  kernel time. For subprocess engines this includes Python startup, imports,
  checkpoint load, forward, and teardown, and the first `native` case absorbs
  cold-start effects. In-process `--engine reference` timings are therefore not
  comparable to subprocess `--engine vllm-megatron` timings. Both values are
  finite and non-negative (negative/non-finite clock observations are clamped
  to `0.0`).
- `cost` is not part of `environment_fingerprint` (reproducibility compares
  numerical artifacts, not timing), and resumed attempts never rewrite a sealed
  `actual.json`. `ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT` is
  `ablation.fixed_input_runner.v4`; bumping it from `v3` to `v4` invalidates
  resume against older `v3` cost-less sealed attempts, so those attempts must
  be re-run to obtain `cost` (the old attempt directories remain on disk).
- GPU profiler timing and peak-memory producers are still out of scope and
  deferred to GPU PR2/PR3.

`rl_engine/validation/ablation/pareto.py` derives a byte-deterministic
cost-quality view from the sealed `AblationReport` (no timestamps, hostnames, or
model re-execution), writing `pareto_report.json` and `pareto_report.md`
(schema `ablation.pareto.v1`):

- Every matrix row is kept in matrix order; rows lacking usable evidence or
  failing validity/provenance checks keep an honest `excluded_reason` and
  `pareto_eligible=False` with `pareto_optimal=None` instead of being dropped.
  Exclusion reasons are `row_missing`, `invalid_metrics`, `failed_status`,
  `failure_reason`, `selection_mismatch`, `readback_invalid`,
  `unverified_strict`, `fallback_detected`, `synthetic_model`, `cost_missing`,
  and `quality_missing` (comma-joined when several apply). `ParetoRow` carries
  the corresponding `CaseReportRow` fields (`invalid_metrics`,
  `selection_match`, `readback_valid`, `unverified_strict`,
  `fallback_detected`, `synthetic_model`, `group_readback_degraded`,
  `failure_reason`, `status`) for auditability. Synthetic-model rows are
  excluded from the measured frontier and flagged `[SYNTHETIC]`;
  `group_readback_degraded` is an audit-only flag (`[READBACK-DEGRADED]`)
  that does not exclude a row by itself.
- Cost is `total_ms = rollout_ms + training_ms` (requiring both finite
  non-negative numbers). Quality values must be finite and non-negative; a
  negative quality value is treated as missing (`quality_missing`, excluded
  with `pareto_optimal=None`). The quality axis is selected by
  `--quality-metric` from `QUALITY_METRICS = ("mismatch_rate", "logp_abs_p99",
  "clip_rate", "tis_trunc_rate")`, defaulting to
  `DEFAULT_QUALITY_METRIC = "mismatch_rate"`.
- A participating row (present, valid/verified provenance, with cost and finite
  non-negative quality) is Pareto-optimal when no other participant weakly
  beats it on both minimized axes with at least one strict improvement; exact
  ties are both optimal. Invalid/unverified rows are excluded before dominance
  and cannot dominate valid rows. `cost_vs_native` and `quality_vs_native` are
  ratios to the `native` row only when the native baseline itself passes the
  same eligibility checks (present, valid/verified provenance, finite cost and
  quality) and its cost and quality references are positive; otherwise every
  row's ratio is `None`.
- `build_pareto_report`, `render_pareto_markdown`, and `write_pareto_report`
  are re-exported from `rl_engine.validation.ablation`.

## CLI

The unified CLI entrypoint is `python -m rl_engine.validation.ablation` with
six subcommands:

```bash
# 1. Dump and seal fixed inputs from a checkpoint and JSONL samples
python -m rl_engine.validation.ablation dump \
  --root runs/a --experiment-id qwen3-0.6b \
  --checkpoint /data/share/Qwen3-0.6B --samples data/samples.jsonl \
  --tp 1 --max-seq-len 2048 --digest-mode full_sha256 \
  --vocab-divisible-by 128 --score-dtype float32

# 2. Score sealed fixed inputs with real vLLM rollout + Megatron training
python -m rl_engine.validation.ablation run \
  --root runs/a --experiment-id qwen3-0.6b \
  --engine vllm-megatron --granularity group \
  --dtype bfloat16 --gpu-memory-utilization 0.35

# 2b. Or run the exact cases from a declarative matrix config
python -m rl_engine.validation.ablation run \
  --root runs/qwen3-8b --experiment-id qwen3-8b-dense \
  --engine vllm-megatron \
  --matrix-config configs/ablations/qwen3_8b_dense_matrix.json

# 3. Render deterministic JSON + Markdown reports from sealed attempts
python -m rl_engine.validation.ablation report runs/a qwen3-0.6b \
  --output-dir runs/a/report --clip-epsilon 0.2 --tis-cap 2.0

# 4. Derive the deterministic cost-quality Pareto frontier from sealed attempts
python -m rl_engine.validation.ablation pareto runs/a qwen3-0.6b \
  --output-dir runs/a/pareto --clip-epsilon 0.2 --tis-cap 2.0 \
  --quality-metric mismatch_rate

# 5. Gate bitwise + readback reproducibility across two independent runs
python -m rl_engine.validation.ablation reproducibility runs/a runs/b qwen3-0.6b

# 6. Synthetic quick self-check (tagged "kind": "synthetic_smoke")
python -m rl_engine.validation.ablation smoke --root runs/smoke --device cpu
```

Notes on CLI behavior:

- `run --max-model-len` defaults to `None`, allowing `VllmRolloutScorer` to
  auto-derive `max(2048, max_recovered_prompt_len + 1)`.
- `run --engine reference` requires `--checkpoint` and loads the real HF
  checkpoint (`AutoModelForCausalLM`); it never falls back to a synthetic toy model.
- `run --matrix-config` loads cases with `load_ablation_matrix_config` and runs
  exactly those cases; combining it with `--granularity`, `--no-g5`, or
  `--cases` is rejected via `parser.error`.
- `pareto` reads sealed evidence through `build_matrix_report` (never re-runs a
  model), prints the `ablation.pareto.v1` markdown table to stdout, and writes
  `pareto_report.json` + `pareto_report.md` when `--output-dir` is supplied.
  `--quality-metric` accepts `QUALITY_METRICS` (`mismatch_rate`,
  `logp_abs_p99`, `clip_rate`, `tis_trunc_rate`; default `mismatch_rate`). It
  exits `1` when zero rows participate (no row with a present attempt,
  valid/verified provenance, sealed cost, and finite quality), and `0` otherwise.
- `--no-g5` with `--granularity unit` is rejected; `--score-dtype` accepts only
  `float32`, `bfloat16`, and `float16`.
- `reproducibility`, `pareto`, and `smoke` exit non-zero on failure so they can
  gate CI or automated acceptance runs.

## What synthetic smoke proves vs. real dual-engine runs

`smoke` uses `ReferenceTorchScorer` on both sides with a forward causal slice
(`input_ids = full_ids[:, :-1]`, `selected_token_ids = full_ids[:, 1:]`), cleans
prior smoke state under the target experiment so `--simulate-divergence` never
reuses stale attempts, marks rows `[SYNTHETIC]` in Markdown, and emits
`"kind": "synthetic_smoke"` in its summary: it validates sealing, case
selection, report rendering, and the reproducibility gate, not cross-engine
divergence (`--simulate-divergence` only exercises the mismatch path with a
labeled perturbation). Real cross-engine measurement requires
`run --engine vllm-megatron` with readback verification enabled.

`smoke` uses the stable experiment id `SMOKE_EXPERIMENT_ID =
"fixed-input-smoke"` and writes both `run-a` and `run-b` under `--root`;
readers can therefore run
`python -m rl_engine.validation.ablation pareto <root>/run-a fixed-input-smoke`
directly after `smoke`, without extra discovery flags.
