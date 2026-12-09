# Fixed-Input Ablation Harness

Status: V0, stage 1 of 4 (roadmap [RL-Align/RL-Kernel#872](https://github.com/RL-Align/RL-Kernel/issues/872), task 11)

Related work:

- [Cross-Configuration Logprob Drift Contract](../contracts/cross_config_logprob_drift_contract.md)
- [Consistency modes and operator groups](../integrations/orchestrators/areal/consistency-modes.md) (task 1, #893)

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
| 1. Fixed input | Sealed identity: checkpoint, tokens, masks, positions, probability definition, parallel layout | This page |
| 2. Group selection | The per-unit configuration vector and the default matrix | follow-up PR |
| 3. Scoring and matrix runner | Both sides scored per configuration into sealed case attempts | follow-up PR |
| 4. Report and CLI | One row per configuration, reproducibility check, `--fail-on-mismatch` gate | follow-up PR |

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
