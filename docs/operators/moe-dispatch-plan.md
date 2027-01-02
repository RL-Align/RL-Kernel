# MoE dispatch plan

`moe_dispatch_plan` groups router assignments by expert and records how to
recover every original token and slot. This is the local mapping step of
[#642, task 30](https://github.com/RL-Align/RL-Kernel/issues/642). For
Qwen3.6-35B-A3B the router chooses 8 of 256 experts per token.

## Example

Three tokens each select two of four experts. Expert 2 receives three rows
in token order. Expert 3 receives none.

```python
import torch

from rl_engine.runtime.registry import kernel_registry

expert_ids = torch.tensor([[2, 0], [1, 2], [0, 2]])
dispatch = kernel_registry.get_op("moe_dispatch_plan", device=expert_ids.device)
plan = dispatch(expert_ids, num_experts=4)

assert plan.expert_counts.tolist() == [2, 1, 3, 0]
assert plan.expert_offsets.tolist() == [0, 2, 3, 6, 6]
assert plan.slot_to_row.tolist() == [[3, 0], [2, 4], [1, 5]]

hidden = torch.tensor([[10, 11], [20, 21], [30, 31]])
packed = hidden.index_select(0, plan.row_to_token)
assert torch.equal(packed[plan.slot_to_row], hidden[:, None, :].expand(-1, 2, -1))
```

| Packed row | Expert | Source token | Original slot | Packed input |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 1 | `[10, 11]` |
| 1 | 0 | 2 | 0 | `[30, 31]` |
| 2 | 1 | 1 | 0 | `[20, 21]` |
| 3 | 2 | 0 | 0 | `[10, 11]` |
| 4 | 2 | 1 | 1 | `[20, 21]` |
| 5 | 2 | 2 | 1 | `[30, 31]` |

## Contract

`expert_ids` is an int32 or int64 tensor of shape `[T, K]`, including strided
layouts. Each entry is in `[0, E)`, where `E = num_experts` is supplied
explicitly. Both E and K must be positive. A rank with no tokens passes
`[0, K]` and gets all-zero counts and offsets. Invalid IDs on an accelerator
can trigger an asynchronous device assertion.

The result is a `MoEDispatchPlan` containing contiguous int64 tensors on the
input device. Each of the `R = T * K` assignments contributes one row, even
if multiple slots name the same expert. The router owns selection and ties.

| Field | Shape | Meaning |
| --- | --- | --- |
| `expert_counts` | `[E]` | Number of rows for each expert |
| `expert_offsets` | `[E + 1]` | Exclusive prefix offsets with final sentinel R |
| `row_to_expert` | `[R]` | Expert ID of each packed row |
| `row_to_token` | `[R]` | Token index to gather from the local input |
| `row_to_slot` | `[R]` | Original slot within that token |
| `slot_to_row` | `[T, K]` | Packed row for each original router slot |

The plan describes **local packed order**. If expert outputs retain that
order, combine can use `slot_to_row` directly. If transport reorders rows,
carry their token and slot identities and update the map on receipt. For
example, if `arrival[r]` gives the original packed index of received row
`r`, the new map is `arrival.argsort()[plan.slot_to_row]`. This assumes a
complete permutation within the same batch. Cross-rank ownership, transport,
gates, expert computation and gradients belong to the caller.

## Implementation and dispatch

Both implementations flatten in token-major order and use a stable integer
sort by expert ID. The insertion position of ID `e` equals the number of
routes assigned to IDs below `e`. These positions give the exclusive scan
directly. Adjacent offsets give the counts, including zero for empty experts.
Each inverse-map entry has one writer. The operator uses no floating-point
arithmetic or atomic accumulation.

The registry prefers `TritonMoEDispatchPlanOp` on CUDA and ROCm. Its first
kernel finds the boundaries by parallel binary search. Its second kernel
computes counts and both directions of the permutation. The PyTorch reference
uses `searchsorted` and `scatter_`. It is the fallback if Triton cannot load
and the default on CPU and MUSA. Accelerator qualification is pending.

## Tests and benchmark

```bash
python -m pytest -q -rs tests/ops/moe/test_dispatch_plan.py \
  tests/benchmarks/test_moe_dispatch_plan_benchmark.py

python -m benchmarks.operators.moe.benchmark_dispatch_plan \
  --device cuda:0 --tokens 1 32 512 4096 --experts 256 --top-k 8 --warmup 10 --repeat 50
```

The tests compare all six tensors to independent Python buckets using exact
integers. The GPU benchmark checks equality before timing. It compares
balanced routing with all tokens selecting the same K experts. Timings include
validation, sorting and map construction. They exclude hidden-state gathering
and communication. The report gives median and standard deviation in
microseconds, peak additional allocated bytes and the PyTorch median divided
by the Triton median. Use `--dry-run` to inspect the plan without a GPU.
