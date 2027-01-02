# Canonical selected log probabilities

[Task 18 of RFC #642](https://github.com/RL-Align/RL-Kernel/issues/642)
adds two explicit PyTorch entry points for packed rows. Both expect
replicated global target IDs and a [canonical TP plan](canonical-tp.md).
A TP group partitions vocabulary columns only. CP groups remain separate.

```python
from rl_engine.reference.logprob.canonical_selected import linear_selected_logp, selected_logp

from_logits = selected_logp(local_logits, targets, tp=plan, active_mask=keep)
from_hidden = linear_selected_logp(
    hidden, local_weight, targets, tp=plan, active_mask=keep, chunk_size=16,
)
```

- `local_logits` is [tokens, local_vocab]. The direct path differentiates the
  supplied logits.
- `hidden` is replicated [tokens, hidden]. Each rank holds [local_vocab, hidden]
  weights in the same dtype. The linear path uses FP32 operands and a bias-free
  projection. A caller that rounds precomputed logits before selection can
  obtain different last bits.
- `targets` is an integer vector and `keep` is a boolean vector, one entry per
  token. Without a mask all rows are active. Inactive IDs may be out of range.
  Only active real logits must be finite. Masked outputs and gradients are zero.

The owner supplies the selected logit. Every rank returns the replicated FP32
value `(selected - maximum) - log(sum_exp)`. The linear path retains the input
references, IDs, mask and two FP32 statistics per row. It projects at most
one token chunk at a time. Backward recomputes one vocabulary tile at a time
and forms `dLogits = (one_hot - probability) * dLogp`. The FP32 local weight
gradient accumulates over chunks. Hidden-gradient products are merged in
global tile order before the final cast.

All TP ranks must agree on targets, masks, token chunk size, layout, hidden
gradient requirements and replicated upstream gradients. Fix the chunk size,
tile width and matmul math mode for raw-bit comparisons. This is a first-order
reference with a single autograd boundary. It still allocates local FP32
weight gradients and a chunk of hidden-gradient tile partials. Kernel fusion,
transport tuning and production dispatch are pending.

```bash
python -m pytest -q tests/distributed/tp/test_canonical_selected.py tests/distributed/tp/test_canonical_tp.py
```
