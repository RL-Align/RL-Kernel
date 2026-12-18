# Gemma 4 softcap ablation

[Gemma 4 overlay](gemma4-ablation.md) · [Final-logit softcap](../operators/final-logit-softcap.md)

Use `run_logit_softcap_ablation` to locate the first changed value on the path
from raw LM-head logits to a target token's logprob. The examples below run in
order. They use small synthetic tensors.

| Question | What to pass | Where to look in the report |
| --- | --- | --- |
| Is the local calculation repeatable and batch invariant? What if I change softcap? | `logits, target_ids` | `repeat_control` and `arms` |
| Does my implementation agree with a local reference? | Add `runtime_outputs` from that run | `runtime_outputs` |
| Does the same token agree across two runs? | Add `control_pairs` keyed by control ID | `control_pairs` |
| Can I run a subset? | Set `checks`, optionally `active_mask` and `use_registry` | Only selected results are populated |

## 1. Start with the batch you already have

```python
import torch
from rl_engine.validation.ablation.gemma4_softcap import run_logit_softcap_ablation as run

logits = torch.tensor([[45.0, -13.0, 0.25], [-35.0, 12.0, 3.0]])
target_ids = torch.tensor([1, 0])
quick = run(logits, target_ids)
assert quick["repeat_control"]["first_drift"] is None
assert quick["arms"]["softcap_batch_composition"]["control_passed"]
assert quick["arms"]["softcap_disabled"]["first_drift"] == "pre_lse_logits"
assert quick["runtime_outputs"] is None and quick["control_pairs"] == {}
```

Pass the **raw** FP16, BF16 or FP32 logits of shape `[*rows, vocab]`, before
softcap. Optional int32/int64 `target_ids` and boolean `active_mask` match
`[*rows]` on the same device. The reference applies
`30 * tanh(logits.float() / 30)` before vocabulary normalization. Omit IDs
to compare only the pre-LSE logits and skip the after-logprob arm.

`repeat_control` reruns the same batch. A reproducible batch-dependent error
can pass this check. The four probes below use the names in the Gemma 4 overlay.

| Probe in `arms` | Row | What changes |
| --- | --- | --- |
| `softcap_batch_composition` | C1 | Recompute each active row alone and compare it with the same row in the original batch. |
| `softcap_disabled` | A6 | Feed raw FP32 logits to normalization. |
| `softcap_bf16_arithmetic` | A6 | Use identical BF16 inputs on both sides and change the arithmetic precision of PyTorch softcap. |
| `softcap_after_logprob` | A6 | Cap the selected score after normalization. The result is unnormalized. |

**Local C1 requires at least two active rows after masking.** The default
call and explicit C1 both raise `ValueError` with one active row. No synthetic
row is added. Local C1 costs one extra replay per active row. A6 measures
sensitivity to an intervention and may legitimately show zero drift.

## 2. Compare one implementation with the reference

The raw logits and target IDs describe the inputs. To check your implementation,
also capture its FP32 `capped_logits` immediately before log-sum-exp, its FP32
`logprob` for the selected token, or both. Keep the same row order, shapes and
device. Save a copy before any in-place changes. Scores require target IDs.

```python
from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp

# Stand-ins for outputs saved by your application.
cap = NativeFinalLogitSoftcapOp()
score = NativeBatchInvariantLogpOp()
capped_logits = cap(logits)
logprob = score(capped_logits, target_ids)
runtime = {"capped_logits": capped_logits, "logprob": logprob}
actual = run(logits, target_ids, runtime_outputs=runtime)
assert actual["runtime_outputs"]["first_drift"] is None

# Simulate a runtime that forwarded the raw logits. Compare just that boundary.
bad = run(logits, runtime_outputs={"capped_logits": logits.float()},
          checks=["runtime_outputs"])
assert bad["runtime_outputs"]["first_drift"] == "pre_lse_logits"
assert bad["arms"] == {}
```

The report contains statistics for the supplied boundaries. A matching final
score alone cannot rule out earlier drift.

## 3. Add C0 and C2 to the same call

C1 can change the batch locally because the raw rows are already available.
A logits tensor does not contain a second partition plan or a KV-cache history.
For C0 and C2, run both workloads in the caller and capture **one aligned
logical token** on each side. This function does not launch distributed workers
or a serving engine.

| Control | Two captures | What the caller must establish |
| --- | --- | --- |
| C0 | `baseline`, `repartitioned` | Change physical partitioning. Preserve logical ownership, gather full vocabulary rows in global order and compute global scores. Use distinct `partition_id` strings and a shared `ownership_id` string. |
| C1 (optional external check) | `alone`, `batch` | Run the same token alone and in a batch. Set integer `batch_size` to 1 and greater than 1, respectively. |
| C2 | `prefill`, `decode` | Compare the last query of multi-query prefill with single-query decode at the same position and history. Set integer `query_count` to greater than 1 and 1, respectively. |

Each pair shares a nonempty `replay_id` identifying checkpoint, history, masks,
cache semantics and pre-update state, a `sample_id` (nonempty string or
nonnegative integer) and a nonnegative integer `position`. Metadata is checked
within each pair. The caller is responsible for the actual execution paths.

Both records must contain the same nonempty subset of `raw_logits`,
`capped_logits` and `logprob`, checked in that order. Use full rows of shape
`[1, vocab]` for logits. Scores and matching integer `target_ids` have shape
`[1]`. IDs are required for scores. Use matching devices and dtypes. Only raw
logits may be FP16 or BF16.

The next example illustrates the record format with synthetic snapshots. It
simulates a changed partition output. For independent head-shard and cache
calculations, see `tests/validation/ablation/test_gemma4_softcap.py`.

```python
def snapshot(raw, ids, **context):
    # In a real run, save these three tensors at their respective boundaries.
    capped = cap(raw)
    scores = score(capped, ids)
    return dict(
        replay_id="checkpoint-A-prefix-7", sample_id=4, position=1,
        target_ids=ids[-1:].clone(), raw_logits=raw[-1:].clone(),
        capped_logits=capped[-1:].clone(), logprob=scores[-1:].clone(),
        **context,
    )

changed = logits.clone()
changed[-1, 2] += 1
c0 = {
    "baseline": snapshot(logits, target_ids, ownership_id="heads-A", partition_id="p1"),
    "repartitioned": snapshot(changed, target_ids, ownership_id="heads-A", partition_id="p2"),
}
c2 = {
    "prefill": snapshot(logits, target_ids, query_count=2),
    "decode": snapshot(logits[-1:], target_ids[-1:], query_count=1),
}
with_c0 = run(logits, target_ids, control_pairs={"C0": c0})
with_c2 = run(logits, target_ids, control_pairs={"C2": c2})
assert with_c0["control_pairs"]["C0"]["raw_logits"]["first_mismatch_index"] == [0, 2]
assert with_c2["control_pairs"]["C2"]["bitwise_equal"]
```

### Get one report with all three controls

Omit `checks` to retain the repeat, all three A6 probes, local C1, the runtime
comparison and both added pairs. Omit `runtime_outputs` if you only have the
pairs and local inputs. The two pairs are independent of the local batch.

```python
pairs = {"C0": c0, "C2": c2}
full = run(logits, target_ids, runtime_outputs=runtime, control_pairs=pairs)
assert full["arms"] == quick["arms"]
assert full["repeat_control"] == quick["repeat_control"]
assert full["runtime_outputs"]["first_drift"] is None
assert full["control_pairs"]["C0"]["first_drift"] == "raw_logits"
assert full["arms"]["softcap_batch_composition"]["control_passed"]
assert full["control_pairs"]["C2"]["bitwise_equal"]
```

An optional `"C1": {"alone": ..., "batch": ...}` entry in `control_pairs`
adds an independent runtime comparison under `control_pairs["C1"]`. It does
not replace the local C1 in `arms`. Only the latter replays the operators.
Equality of a captured pair applies only to the supplied values.

## 4. Select checks, rows and implementation

```python
# Require all three controls. Omitting either pair now raises ValueError.
controls = run(logits, target_ids, control_pairs=pairs, checks=["C0", "C1", "C2"])
assert controls["control_pairs"] == full["control_pairs"]
assert set(controls["arms"]) == {"softcap_batch_composition"}
assert controls["repeat_control"] is None

# A single active row is fine when local C1 is not requested.
one = run(logits[-1:], target_ids[-1:], runtime_outputs={"logprob": logprob[-1:]},
          checks=["runtime_outputs"])
assert one["runtime_outputs"]["first_drift"] is None and one["arms"] == {}

# No local inputs or operators are needed to compare saved pairs.
saved = run(control_pairs={"C2": c2})
assert saved["control_pairs"]["C2"] == full["control_pairs"]["C2"]
```

- `checks` accepts the four overlay names above, `repeat_control`,
  `runtime_outputs` and control IDs. `C1` selects the local probe when logits
  are present and an external C1 pair if supplied. Select
  `softcap_batch_composition` for the local probe alone. Missing inputs for a
  requested check, unknown names, duplicate names and empty lists raise
  `ValueError`. Unrequested checks contribute no verdict.
- `active_mask` selects rows for local statistics and single-row replays.
  The batch retains its original shape. At least one active row is always
  required for local work. Local C1 requires two.
- PyTorch is the default. With `use_registry=True`, see `provenance` for
  preferred and actual classes. `fallback` indicates that they differ.
  The BF16 arithmetic pair uses PyTorch for both softcaps and the chosen
  logprob operator for both scores.

Read `first_drift` and `mismatches` in order of the supplied boundaries.
`raw_logits` precedes `pre_lse_logits` (capped logits) and `selected_score`
(the selected logprob, except for the unnormalized after-logprob arm).
Each boundary reports active elements, maximum and mean absolute differences,
and the first mismatch in original coordinates. Scores include p95 and p99.
A change in the sign of zero counts even if the absolute difference is zero.

The v2 report uses overlay probe names and `first_drift` in place of v1's short
arm names and `first_drift_stage`. The old `control` is now `repeat_control`.
These diagnostics do not certify end-to-end train/rollout parity.

```bash
python -m pytest tests/validation/ablation/test_gemma4_softcap.py -q -rs
```
