# Gemma 4 softcap ablation

[Gemma 4 overlay](gemma4-ablation.md) · [Final-logit softcap](../operators/final-logit-softcap.md)

Use `run_logit_softcap_ablation` on a few **raw LM-head rows**. It applies
`30 * tanh(logits.float() / 30)` before vocabulary normalization. The two
boundaries are the FP32 logits entering log-sum-exp (`pre_lse_logits`) and
the score for each target (`selected_score`).

## Replay a small batch

```python
import torch

from rl_engine.validation.ablation.gemma4_softcap import run_logit_softcap_ablation

x = torch.tensor([[45.0, -13.0, 0.25], [-35.0, 12.0, 3.0]])
ids = torch.tensor([1, 0])
report = run_logit_softcap_ablation(x, ids)
assert report["repeat_control"]["first_drift"] is None
assert report["arms"]["softcap_batch_composition"]["control_passed"]
assert report["arms"]["softcap_disabled"]["first_drift"] == "pre_lse_logits"
```

Pass FP16, BF16 or FP32 `logits` of shape `[*rows, vocab]`. Optional int32/int64
`target_ids` and boolean `active_mask` match `[*rows]` on the same device.
At least one row must be active. Only active rows contribute to the statistics.
Omit IDs to check just pre-LSE logits and skip the after-logprob arm.

| Overlay probe in `arms` | Row | What changes |
| --- | --- | --- |
| `softcap_batch_composition` | C1 | Run each active row alone and in the batch through the same operators. |
| `softcap_disabled` | A6 | Feed raw FP32 logits to normalization. |
| `softcap_bf16_arithmetic` | A6 | Use identical BF16 inputs on both sides and change only the arithmetic precision of PyTorch softcap. |
| `softcap_after_logprob` | A6 | Cap the selected score after normalization. The result is unnormalized. |

Check `repeat_control` and C1 first. A repeat uses the identical input again.
C1 costs one extra operator replay per active row. With one active row it
also places that row after a synthetic zero peer and sets `synthetic_peer`.
Any changed bit, including the sign of zero, fails C1. A6 measures sensitivity
and may legitimately show zero drift.

PyTorch is the default. With `use_registry=True`, check `provenance` for the
preferred and actual classes. `fallback` means that a selected class differed
from the platform's first choice. The BF16 pair always uses PyTorch for both
softcaps and the selected logprob operator for both scores.

## Check a runtime output

```python
# Simulate an implementation that accidentally forwarded the raw values.
check = run_logit_softcap_ablation(
    x, observed={"capped_logits": x.float()}, only=["observed"]
)
assert check["observed"]["first_drift"] == "pre_lse_logits"
assert check["arms"] == {}
```

Pass actual FP32 `capped_logits` shaped like `logits`, FP32 `logprob` shaped
like `target_ids` (requires IDs), or both. Align the device, logical row order
and selected tokens. Save a copy before any in-place update. `observed` checks
only the supplied boundaries against the chosen local reference. A score
mismatch alone cannot locate the cause.

## Compare two captures without running operators

The caller runs both workloads and aligns **one logical token** per pair.
This synthetic example changes just the decode score to exercise the comparator.

```python
token = dict(replay_id="checkpoint-and-history-1", sample_id=4, position=7,
             target_ids=torch.tensor([1]))
prefill = dict(token, query_count=8, logprob=torch.tensor([-2.0]))
decode = dict(token, query_count=1, logprob=torch.tensor([-2.5]))
pairs = {"C2": {"prefill": prefill, "decode": decode}}
result = run_logit_softcap_ablation(comparisons=pairs)
assert result["comparisons"]["C2"]["mismatches"] == {"selected_score": 1}
assert not result["comparisons"]["C2"]["bitwise_equal"]
```

Each capture declares a shared `replay_id` (a nonempty identifier for the
checkpoint, history, masks, cache semantics and pre-update state), `sample_id`
(string or nonnegative integer) and `position` (nonnegative integer).

| Pair key | Capture names | Additional declarations |
| --- | --- | --- |
| `C0` | `baseline`, `repartitioned` | Distinct `partition_id` strings, same `ownership_id` string for preserved logical ownership. |
| `C1` | `alone`, `batch` | Integer `batch_size` of one and greater than one, respectively. |
| `C2` | `prefill`, `decode` | Integer `query_count` greater than one and one, respectively. Capture the prefill tail and the decode step with the same history. |

Both sides must supply the same nonempty subset of `raw_logits`,
`capped_logits` and `logprob`, checked in that order. Use aligned full-vocabulary
rows of shape `[1, vocab]` in logical vocabulary order. Scores and matching
integer `target_ids` have shape `[1]`. IDs are required for scores. Use matching
devices and dtypes. Only raw logits may be FP16 or BF16. Gather shards and
compute global logprobs in the caller.

`comparisons` reports bitwise equality of the supplied tensors. The caller
must verify actual ownership, model state and execution paths. These results
carry no overlay probe or whole-run control verdict.

## Select checks and read the report

Combine `logits`, `observed` and `comparisons` to run all applicable checks.
Use `only=["softcap_batch_composition"]` for local C1. Other selectors are the
remaining overlay names, `repeat_control`, `observed` and the supplied pair
keys such as `"C2"`. Requesting a check with missing inputs raises an error.
Pair-only calls need no logits or registry.

Read `mismatches` and `first_drift` in capture order. Each boundary gives
the active element count, maximum and mean absolute differences, and the
first mismatch index in the original tensor. Scores also include p95 and p99.
The v2 report uses overlay probe names and `first_drift` in place of v1's
short arm names and `first_drift_stage`. The old `control` is now the separate
`repeat_control` field.

```bash
python -m pytest tests/validation/ablation/test_gemma4_softcap.py -q -rs
```

Check which CUDA or ROCm cases ran. The diagnostic does not load a model,
launch distributed workers or certify train/rollout parity.
