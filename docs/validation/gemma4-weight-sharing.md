# Gemma 4 weight sharing

These two diagnostics use the [Gemma 4 overlay](gemma4-ablation.md) for
[RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415). Each compares
one intervention with a local baseline, using the same inputs on both sides.
The result records the first changed boundary and per-boundary element counts.
An unchanged result is possible. The count includes differences in signed zero.

## Parameter sharing

`run_global_k_eq_v_ablation` compares one raw projection with separate K and
V projections. Supply the gradients **before** the distinct K/V norms and
K-only RoPE. By default both projections start with the same weight values.
Pass `independent_v_weight` to replay a different V mapping.

`run_tied_weight_ablation` freezes hidden states and upstream gradients at
the scaled embedding and LM head. Both sites read the same parameter in the
baseline. Only the candidate head gets an independent copy.

```python
import torch

from rl_engine.validation.ablation.gemma4_weight_sharing import (
    run_global_k_eq_v_ablation,
    run_tied_weight_ablation,
)

x = torch.eye(2)
w = torch.ones(2, 2)
report = run_global_k_eq_v_ablation(x, w, x, w)
assert report["mismatches"]["v_proj"] == 0
assert report["first_drift"] == "k_weight_grad"

ids = torch.tensor([0, 0])
report = run_tied_weight_ablation(ids, w, x, w, x, prior_grad=torch.zeros_like(w))
assert report["first_drift"] == "embedding_grad"
assert report["gradient_order"]["first_drift"] is None
```

## Reading the gradients

Each role's weight gradient is compared with the gradient of the shared
parameter. A nonzero count at both roles can reflect one broken tie.
For the tied embedding, passing an FP32 `prior_grad` adds an independent
A7 probe for the order of adding the two contributions to that accumulator.
The contributions have already rounded to the weight dtype.

Use `use_triton=True` on BF16 GPU inputs to exercise the shared Triton scaled
embedding and LM head, including backward. The default uses the native
references. The K/V probe uses PyTorch linear projections. Both probes use
local autograd without updating parameters or writing to caller gradients.
Use a small vocabulary slice with locally remapped IDs for the tied probe.
Several full weight-sized buffers are needed during backward.

## Tests

```bash
python -m pytest -v -rs tests/validation/ablation/test_gemma4_weight_sharing.py
```

Check the parameter IDs to confirm execution on the intended accelerator.
