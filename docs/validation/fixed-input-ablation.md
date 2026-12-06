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
| Model identity and checkpoint digest | `FixedInputModel` |

The envelope is `FixedInputManifest` in
`rl_engine/validation/ablation/fixed_input.py`. Its content digest,
`fixed_input_fingerprint()`, is stable across attempts: the same frozen input
produces the same fingerprint no matter which attempt directory holds it.

## Sealing semantics

The layout reuses the cross-configuration `ArtifactStore`:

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
- **Fail closed.** `load_fixed_input` re- validates the `COMPLETE` hashes, so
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
