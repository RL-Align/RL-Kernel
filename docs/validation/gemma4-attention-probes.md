# Gemma 4 RoPE and attention masks

These [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415) probes use
the [Gemma 4 overlay](gemma4-ablation.md) to compare a single unpadded
sequence. Each report gives the first changed boundary and counts bitwise
differences per element. See [comparing captures](gemma4-captures.md) for
shared options and capture metadata.

## Positions and visibility

Use zero-based layer indices. The pinned [model implementation](https://github.com/huggingface/transformers/blob/4626421dc6b741a329300682a6408246ee465490/src/transformers/models/gemma4/modeling_gemma4.py)
and the repository manifest define a five-sliding, one-full schedule.

```python
import torch

from rl_engine.validation.ablation.gemma4_attention_probes import (
    run_attention_window_mask_ablation,
    run_rope_family_ablation,
)

q = torch.ones(2, 32, 512)
k = torch.ones(2, 4, 512)
pos = torch.tensor([0, 1])
report = run_rope_family_ablation(q, k, pos, layer_index=5)
assert report["first_drift"] == "rope_q"

scores = torch.zeros(1, 1026)
types = torch.zeros(1026, dtype=torch.long)
types[1024:] = 1
report = run_attention_window_mask_ablation(
    scores, torch.tensor([1024]), layer_index=4, mm_token_type_ids=types
)
assert report["arms"]["sliding_window_boundary"]["newly_visible"] == 1
assert report["arms"]["vision_bidirectional_mask"]["newly_hidden"] == 1
```

- RoPE takes post-norm Q/K tensors in token, head, channel order. Sliding uses
  32/16 heads at D256 and full uses 32/4 at D512. Swap only the frequency
  family while keeping the original head geometry. Proportional rotation
  uses the [full width in the exponent](https://github.com/huggingface/transformers/blob/4626421dc6b741a329300682a6408246ee465490/src/transformers/modeling_rope_utils.py)
  and rotates one quarter of the channel pairs.
- For masks, supply finite pre-mask scores for sampled queries over one
  unpadded key prefix starting at zero. Window visibility requires
  `key > query - 1024`. Sliding layers permit future positions within the
  same contiguous vision group. Full layers remain causal. Passing the
  modality IDs enables a separate toggle of vision visibility. Counts include
  allowed pairs, FP32 log-sum-exp values and probabilities. Packing, padding,
  and cache eviction are outside this probe.

## Check your implementation

Pass post-RoPE `rope_q` or `rope_k` with the original shape and dtype.
The pinned `default` and `proportional` policies support absent or unit
`factor`. Unsupported policies or scaling parameters raise `ValueError`.
A bit mismatch can be **only the sign of zero**, even when both tensors
compare equal numerically. Check `signed_zero_only` on the A1 arm or
on the capture comparison. Each changed field has its own flag. These
differences still count as bit mismatches.

```python
# At position zero, this positive input is unchanged by RoPE.
rotated = run_rope_family_ablation(
    q[:1], k[:1], pos[:1], layer_index=5,
    runtime_outputs={"rope_k": k[:1].clone()}, checks=["runtime_outputs"],
)
assert rotated["runtime_outputs"]["bitwise_equal"]
```

For the mask probe, pass one or more of `allowed` (boolean, True means
visible), `lse` (FP32 per query) and `probabilities` (FP32, same shape as
scores). A mask mismatch identifies a query/key pair. It does not tell
you which rule caused it.

```python
s = torch.zeros(3, 3)
positions = torch.arange(3)
actual = torch.ones(3, 3, dtype=torch.bool).tril()
actual[1, 2] = True  # A future text key leaked into the second query.
result = run_attention_window_mask_ablation(
    s, positions, layer_index=4, runtime_outputs={"allowed": actual},
    active_mask=torch.tensor([False, True, True]),
)
assert result["runtime_outputs"]["first_mismatch_index"] == {"allowed": [1, 2]}
```

`active_mask` selects rows to score **after** rotation or attention.
The reference and each intervention keep all query rows and the full key
prefix during computation. Slicing first can change FP32 LSE rounding.
Keep the original rows in `runtime_outputs`. Indices refer to the original
input. The unpadded inputs must still be valid. To run one intervention,
set `checks` to a list containing `sliding_vs_proportional_rope` (A1),
`sliding_window_boundary` or `vision_bidirectional_mask` (A3). The vision
check requires `mm_token_type_ids`. The original top-level RoPE comparison
remains available alongside `arms`.

## Saved captures and combined reports

Include `layer_index` and keep a single leading row for each captured
field. For masks the key columns must refer to the same ordered prefix.
This example computes the last causal row once in a multi-query mask and
once from the tail position alone.

```python
def snapshot(queries):
    visible = positions <= queries[:, None]
    return dict(replay_id="text-prefix", sample_id=1, layer_index=4, position=2,
                query_count=len(queries), allowed=visible[-1:].clone())

c2 = {"prefill": snapshot(positions), "decode": snapshot(positions[-1:])}
saved = run_attention_window_mask_ablation(control_pairs={"C2": c2})
assert saved["control_pairs"]["C2"]["bitwise_equal"]
full = run_attention_window_mask_ablation(
    s, positions, layer_index=4, runtime_outputs={"allowed": actual}, control_pairs={"C2": c2},
)
assert full["runtime_outputs"]["first_drift"] == "allowed"
```

This C2 checks visibility for the supplied row only. It makes no claim about
the KV cache or the final attention output.

## Tests

```bash
python -m pytest -q -rs tests/validation/ablation/test_gemma4_attention_probes.py tests/validation/ablation/test_gemma4_replay.py
```
