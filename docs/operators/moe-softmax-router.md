# MoE Softmax Top-k Router

## Summary

This PyTorch golden defines the arithmetic for deterministic softmax routing,
including the Qwen4-35B-A3B shape of 256 experts and top-8. It separates expert
selection from weight calculation so the latter can also accept supplied IDs.

## Entry Point

```python
from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.reference.moe import route_softmax_topk, route_weights

contract = MoERoutingContract(num_experts=256, top_k=8)
weights, ids = route_softmax_topk(logits, contract)
weights = route_weights(logits, ids, contract)
```

## Backends

Only the PyTorch golden is implemented. No CUDA or ROCm kernel or dispatch
registry entry is added.

## Tensor Contract

| Value | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| Logits | `[T, E]` | FP32 | Finite |
| Supplied IDs | `[T, k]` | int32 | Distinct experts per row in `[0, E)`, on the logits device |
| Weights and IDs | `[T, k]` | FP32 and int32 | Aligned in selected or supplied slot order |

`E` and `k` are positive, with `k <= E`.

## Dispatch Behavior

The entry points call the reference directly.

## Accuracy

1. Subtract the per-token maximum, exponentiate in FP32, then divide by the
   fixed pairwise sum. Adjacent pairs are added, carrying the last element
   unchanged at odd widths.
2. Select top-k by descending score bits, breaking ties by lower expert ID.
3. Gather the chosen probabilities and divide by their serial sum in ascending
   expert ID order. A zero denominator raises `ValueError`.

The first-order backward uses `d_logits[ids] = w * (d - G)`, where `d` is the
upstream weight gradient and `G = sum(d * w)` in ascending expert ID order.
Unselected logits get zero gradient. This is the selected-softmax derivative
evaluated with rounded forward weights, not step-by-step FP32 autograd
through both normalizations.

Tests check batch invariance, expert-ID tie breaks, fixed reduction order,
and agreement with an independent float64 softmax and autograd reference.
Byte equality across devices is not claimed.

## Performance Notes

This is a numerical golden, not a training-throughput path. Each route
computes the full softmax once.

## Tests

```bash
python -m pytest -q tests/contracts/operators/test_moe_routing_contract.py \
  tests/reference/test_moe_softmax_router.py
```

## Known Limitations

No higher-order gradients or native backend are provided. The reduction
order for the future CUDA router still needs to be aligned.
