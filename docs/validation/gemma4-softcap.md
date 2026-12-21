# Gemma 4 softcap ablation

[Gemma 4 overlay](gemma4-ablation.md) · [Final-logit softcap](../operators/final-logit-softcap.md)

Use `run_logit_softcap_ablation` for a local replay, a comparison with your
implementation, or a bitwise check of saved runs. The examples run in order
on small synthetic inputs.

## Replay a batch

```python
import torch
from rl_engine.validation.ablation.gemma4_softcap import run_logit_softcap_ablation as run

logits = torch.tensor([[45.0, -13.0, 0.25], [-35.0, 12.0, 3.0]])
target_ids = torch.tensor([1, 0])
quick = run(logits, target_ids)
assert quick["repeat_control"]["first_drift"] is None
assert quick["arms"]["softcap_batch_composition"]["control_passed"]
before_scoring = run(logits)  # Omit IDs for logits only, skipping the after-logprob probe.
```

Pass raw LM-head `logits` (FP16, BF16 or FP32, `[*rows, vocab]`) before
`30 * tanh(logits.float() / 30)`. Optional `target_ids` (int32/int64) and
`active_mask` (bool) have shape `[*rows]` on the same device.

`repeat_control` repeats the original batch. Local C1 also runs each active
row alone. **Local C1 requires at least two active rows after masking.**
With one row, the default call raises `ValueError`. Select a non-C1 check below.

| Probe in `arms` | Experiment | What changes |
| --- | --- | --- |
| `softcap_batch_composition` | C1 | Compare each row alone with its original batch result. |
| `softcap_disabled` | A6 | Normalize raw FP32 logits. |
| `softcap_bf16_arithmetic` | A6 | Compare FP32 and BF16 arithmetic on the same BF16 inputs using PyTorch softcap. |
| `softcap_after_logprob` | A6 | Cap the selected score after normalization. This score is unnormalized. |

## Check your implementation

Provide one or both FP32 outputs on the same device in the original row order.
`capped_logits` matches the shape of `logits`. `logprob` requires and matches
`target_ids`. The example uses reference operators as stand-ins for your code.
Captured outputs always use native PyTorch references. In a mixed call,
`use_registry=True` selects the operators for the local experiments only.
Check `runtime_outputs["reference_implementations"]` for the comparison and
`provenance["actual_backend"]` for the replay. A runtime-only check skips
registry dispatch entirely.

```python
from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp

cap, score = NativeFinalLogitSoftcapOp(), NativeBatchInvariantLogpOp()
capped_logits = cap(logits)
logprob = score(capped_logits, target_ids)
runtime = {"capped_logits": capped_logits, "logprob": logprob}
actual = run(logits, target_ids, runtime_outputs=runtime)
assert actual["runtime_outputs"]["first_drift"] is None

# Check only the pre-LSE boundary. Simulate a runtime that skipped softcap.
bad = run(logits, runtime_outputs={"capped_logits": logits}, checks=["runtime_outputs"])
assert bad["runtime_outputs"]["first_drift"] == "pre_lse_logits"

# A single score can be checked without local C1.
single = run(logits[:1], target_ids[:1], runtime_outputs={"logprob": logprob[:1]},
             checks=["runtime_outputs"])
assert list(single["runtime_outputs"]["mismatches"]) == ["selected_score"]
```

## Compare saved runs

Local C1 can split the input batch. C0 and C2 need separate executions by
the caller. Save **one matching token** on each side. Clone outputs when you
capture them, before buffers are reused. Matching fields with overlapping
byte spans are rejected, including views with different start offsets.
Use separate copies for interleaved views. Each pair is checked independently
of the local batch. The caller verifies execution paths and logical ownership.

| ID | Pair keys | What must change |
| --- | --- | --- |
| C0 | `baseline`, `repartitioned` | Use distinct `partition_id` strings after trimming whitespace, with the same `ownership_id`. Gather the full vocabulary in global order and use global scores. |
| C1 | `alone`, `batch` | Capture the token alone and in a batch. Integer `batch_size` is 1 then greater than 1. |
| C2 | `prefill`, `decode` | Compare the last query of prefill with single-query decode at the same history and position. At zero-based position `p`, require `2 <= query_count <= p + 1` for prefill and `query_count == 1` for decode. |

Match `replay_id` (checkpoint, history, masks, cache semantics and pre-update
state), `sample_id` and `position` within each pair. Use nonempty string IDs
and a nonnegative integer position. A sample ID may also be a nonnegative
integer. Supply the same nonempty subset of `raw_logits`, `capped_logits`
(both `[1, vocab]`) and `logprob` (`[1]`). Scores require matching `target_ids`
of shape `[1]`. Match dtypes and devices on both sides, including the ID dtype.
Only `raw_logits` can be FP16 or BF16. Supply FP32 for the other outputs.
For score-only pairs, verify the vocabulary limit yourself.

These snapshots illustrate the format. For actual head-shard and KV-cache
calculations, see `tests/validation/ablation/test_gemma4_softcap.py`.

```python
def snapshot(x, ids, **context):
    z = cap(x)
    scores = score(z, ids)
    return dict(replay_id="weights-and-history", sample_id=4, position=1,
                raw_logits=x[-1:].clone(), capped_logits=z[-1:].clone(),
                target_ids=ids[-1:].clone(), logprob=scores[-1:].clone(), **context)

tail = logits[-1:], target_ids[-1:]
c0 = {
    "baseline": snapshot(logits, target_ids, ownership_id="heads-A", partition_id="p1"),
    "repartitioned": snapshot(logits, target_ids, ownership_id="heads-A", partition_id="p2"),
}
c1 = {"alone": snapshot(*tail, batch_size=1), "batch": snapshot(logits, target_ids, batch_size=2)}
c2 = {"prefill": snapshot(logits, target_ids, query_count=2), "decode": snapshot(*tail, query_count=1)}

# Extend a basic replay with either pair.
with_c0 = run(logits, target_ids, control_pairs={"C0": c0})
with_c2 = run(logits, target_ids, control_pairs={"C2": c2})

# Omit local inputs to compare any saved pair(s) without running operators.
saved = run(control_pairs={"C1": c1})
assert saved["control_pairs"]["C1"]["bitwise_equal"]
```

## Get a full report or select specific checks

```python
pairs = {"C0": c0, "C2": c2}
full = run(logits, target_ids, runtime_outputs=runtime, control_pairs=pairs)
both = run(logits, target_ids, runtime_outputs=runtime, control_pairs={**pairs, "C1": c1})
assert both["arms"]["softcap_batch_composition"]["control_passed"]  # local C1
assert both["control_pairs"]["C1"]["bitwise_equal"]  # captured C1

# Require all three controls. A missing C0 or C2 pair now raises ValueError.
controls = run(logits, target_ids, control_pairs=pairs, checks=["C0", "C1", "C2"])
local_c1 = run(logits, target_ids, checks=["C1"])
repeat = run(logits, target_ids, checks=["repeat_control"])
mask = torch.tensor([True, False])
one_probe = run(logits, target_ids, active_mask=mask, use_registry=True,
                checks=["softcap_disabled"])
```

- Omit `checks` for all applicable checks. Otherwise list overlay names,
  control IDs, `repeat_control` or `runtime_outputs`. An empty list, unknown
  or duplicate names and missing required inputs raise `ValueError`.
  `C1` includes both forms when available. Use `softcap_batch_composition`
  alone for local C1. Do not request both names together.
- `active_mask` filters local comparisons and preserves original coordinates.
  The batch stays intact. At least one row must be active. Active values
  must be finite and target IDs within the vocabulary.
- `use_registry=True` selects local operators
  through the registry. See `provenance` for preferred and actual classes and
  `fallback`. The registry's `get_preferred_backend` reads the first configured
  choice without loading it. Missing entries and implementations outside
  the requested operator's validation spec raise an error.
  The default is PyTorch. The BF16 probe always uses PyTorch
  for both softcaps and the selected logprob operator for both scores.

Read `first_drift` and `mismatches` in the fixed order of available boundaries, from
`raw_logits` through `pre_lse_logits` (capped logits) to `selected_score`.
`None` means all compared bits matched. At a differing boundary,
`signed_zero_only=True` means the only changes were between +0 and -0.
These still count as bit mismatches. A matching score alone cannot exclude earlier drift. Check each boundary's
`first_mismatch_index` for the original row and optional vocabulary column.
Scores also report p95 and p99 absolute drift. Unrequested checks give no
verdict. A6 measures sensitivity. These checks cannot certify train/rollout parity.

For v1 callers, import from `gemma4_softcap` in place of `gemma_softcap`.
The v2 report uses the overlay names above, `repeat_control` in place of
`arms["control"]`, and `first_drift` in place of `first_drift_stage`.

```bash
python -m pytest tests/validation/ablation/test_gemma4_softcap.py -q -rs
```
