# Gemma 4 RoPE and attention masks

These [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415) probes use
the [Gemma 4 overlay](gemma4-ablation.md) to compare a single unpadded
sequence. Each report gives the first changed boundary and counts bitwise
differences per element, including signed zero.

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
report = run_rope_family_ablation(q, k, torch.tensor([0, 1]), layer_index=5)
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

## Tests

```bash
python -m pytest -v -rs tests/validation/ablation/test_gemma4_attention_probes.py
```

Check the parameter IDs to confirm execution on the intended accelerator.
