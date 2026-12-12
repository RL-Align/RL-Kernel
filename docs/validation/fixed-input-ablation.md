# Fixed-Input Ablation Harness

Status: V0, stage 2 of 4 (roadmap [RL-Align/RL-Kernel#872](https://github.com/RL-Align/RL-Kernel/issues/872), task 11)

Related work:

- [Cross-Configuration Logprob Drift Contract](../contracts/cross_config_logprob_drift_contract.md)

## Goal and boundary

The harness answers one question: for the same weights and the same tokens, how
much of the training-side versus rollout-side selected-token logp difference
does each operator-group configuration contribute, and can the measurement be
reproduced?

It is a measurement device, not a conclusion:

| In scope (task 11) | Out of scope |
| --- | --- |
| Freeze one scoring identity and seal it | Choosing a relaxed preset (task 14) |
| Score the frozen input per configuration on both sides | Cost, latency and memory profiling (task 12) |
| Report mismatch counts, logp error percentiles, ratio statistics | Online ratio decomposition in async runs (task 13) |
| Prove reruns are reproducible | Any kernel, runtime or training change |

## Stages

| Stage | Delivers | State |
| --- | --- | --- |
| 1. Fixed input | Sealed identity: checkpoint, tokens, masks, positions, probability definition, parallel layout | `rl_engine/validation/ablation/fixed_input.py`, `dumper.py` |
| 2. Group selection | Dual-granularity G1-G5 / 3-unit configuration vector, coupling validation, env bridge, default matrices | `rl_engine/validation/ablation/selection.py` |
| 3. Scoring and matrix runner | Both sides scored per configuration into sealed case attempts | follow-up PR |
| 4. Report and CLI | One row per configuration, reproducibility check, `--fail-on-mismatch` gate | follow-up PR |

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

## The fixed input

A fixed input is everything a train/rollout logp comparison depends on, frozen:

| Frozen | Carried by |
| --- | --- |
| Checkpoint, model version, tokenizer policy, pre-update state | `SemanticIdentitySpec` |
| Token ids, selected-token ids, active/attention masks, position ids | `SemanticIdentitySpec` + `CanonicalScoringBatch` |
| Probability definition (temperature, score dtype, formula name) | `FixedInputProbability` |
| Parallel layout (TP, CP, sequence parallel) | `FixedInputParallelLayout` |
| Model identity, resolved path, and checkpoint digest | `FixedInputModel` + `manifest.extra["checkpoint_verification"]` |

The envelope is `FixedInputManifest` in
`rl_engine/validation/ablation/fixed_input.py`. Its content digest,
`fixed_input_fingerprint()`, is stable across attempts: the same frozen input
produces the same fingerprint no matter which attempt directory holds it.

### Probability contract and legacy compatibility

- `FixedInputProbability` restricts `score_dtype` to the WS1-supported dtypes
  (`"float32"`, `"bfloat16"`, `"float16"`) and `definition` to
  `"log_softmax_selected_token"`, with finite `temperature > 0`. Unsupported
  dtypes such as `"float64"` are rejected rather than silently downgraded.
- `FixedInputModel` carries optional `real_vocab_size` and `padded_vocab_size`
  fields (exposed together via `model.vocab_contract`). When both are `None`
  (legacy sealed manifests) and `manifest.extra` is empty, `to_dict()` omits
  those keys so `load_fixed_input` reproduces the exact legacy
  `fixed_input_fingerprint`.

## Sealing semantics

The layout reuses the cross-config `ArtifactStore`:

```text
runs/<experiment_id>/
├── experiment.json          # the manifest; a second dump must be identical
├── plan.jsonl               # one line: the fixed input fingerprint
└── cases/input/
    └── attempt-0001/
        ├── manifest.json    # the full manifest
        ├── batch.pt         # tensors: input_ids, selected_token_ids, masks, positions
        └── COMPLETE         # atomic marker with per-artifact sha256
```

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
