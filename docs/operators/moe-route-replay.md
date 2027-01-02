# MoE Route Replay (R3)

## Summary

Different rollout and trainer routes for the same token can contribute to
selected-token logprob drift. R3 replays the rollout's expert IDs in training
while recomputing the weights from the trainer's logits. This standalone
reference supports softmax top-k routers, including Qwen4-35B-A3B (256 experts,
top-8).

## Entry Point

```python
from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import record_routes, route, route_hash

contract = MoERoutingContract(num_experts=256, top_k=8)
record = record_routes(
    dense_ids, rollout_mask, rollout_seq_ids, layer=layer_idx, contract=contract,
    token_positions=rollout_positions,
)

# Independently derive trainer metadata in the same packing order as router_logits.
weights, ids = route(
    router_logits, contract, record,
    seq_ids=trainer_seq_ids, cu_seqlens=trainer_cu_seqlens,
    token_positions=trainer_packed_positions,
)
weights, ids = route(router_logits, contract)  # Select the trainer's top-k instead.
digest = route_hash(record, contract)
```

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| PyTorch | `rl_engine.reference.moe.softmax_router` | — | Golden |
| CUDA | — | — | No native implementation in this change |
| ROCm | — | — | Not qualified |

## Tensor Contract

| Value | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `router_logits` | `[T, E]` | FP32 | Finite; one row per packed token |
| `dense_ids` | `[B, S, k]` | int32 | Distinct experts in `[0, E)` at active positions |
| `mask` | `[B, S]` | bool | `True` includes the token in packed order |
| `seq_ids` | `[B]` | int64 | Unique sequence identities |
| `token_positions` (record / replay) | `[B, S]` / `[T]` | int64 | Nonnegative logical token positions at active entries, increasing within each sequence |
| `cu_seqlens` | `[B + 1]` | int64 | Nondecreasing prefix sums, from `0` to `T` |
| `layer` | scalar | int | Nonnegative layer identity; caller supplies the corresponding record |
| returned `weights`, `ids` | `[T, k]` | FP32, int32 | Aligned in selected or recorded slot order |

`dense_ids`, `mask`, and the dense positions share a device; replay IDs and
logits also share a device. Inactive dense IDs and positions are ignored.
Padding can move a token's physical column without changing its logical
position. The caller must supply trainer sequence IDs, spans, and positions
independently of the record. Replay checks all three for exact agreement and
does not reorder records.

The per-layer hash compares expert **sets**. Its header includes the schema,
layer, expert geometry, sequence count `B`, and packed token count `T` so the
tensor field boundaries are unambiguous. Its payload contains sequence IDs,
spans, logical positions in packed order, and each token's IDs sorted ascending.
It does not compare expert slot order or replace the layout checks in `route`.

## Dispatch Behavior

`route()` invokes the PyTorch reference directly. With a record, only top-k
selection is replaced. There is no registry entry or silent fallback.

## Accuracy

Both paths use the arithmetic and first-order backward defined in the
[MoE softmax router](moe-softmax-router.md). Replay changes only the selected
IDs. On the same device, replaying the trainer's own ordered IDs preserves
weight and gradient bits; different recorded IDs are tested against an
independent float64 softmax and autograd reference (`rtol=1e-6` for weights
and `1e-5` for gradients).

## Performance Notes

This is a numerical golden, not a training-throughput path. Each route
computes the full softmax once. There is no performance claim.

## Tests

```bash
python -m pytest -q tests/contracts/operators/test_moe_routing_contract.py \
  tests/reference/test_moe_softmax_router.py tests/ops/moe/test_route_replay.py
```

## Known Limitations

- No native kernel, higher-order gradients, or expert-parallel route slicing.
- Replay rejects different packed sequence or token order rather than realigning it.
- For multimodal input, use token ordinals within each sequence as logical positions,
  not the model's RoPE coordinates (including mRoPE).
- CUDA router integration, vLLM route export, and verl wiring are follow-up work.
