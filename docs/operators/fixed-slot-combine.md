# MoE fixed-slot combine

For each token, the Qwen3.6-35B-A3B router selects eight experts. Their results
can arrive in any order. The combine operator looks up each result by its
original router slot, multiplies it by the corresponding gate weight and
adds the eight contributions in a fixed order. It implements the routed
forward sum for [#642, task 34](https://github.com/RL-Align/RL-Kernel/issues/642).

## Example

The first two experts return in reverse order. Slot 0 still selects the
second row. Its gate applies to both columns of that row.

```python
import torch

from rl_engine.runtime.registry import kernel_registry

expert_outputs = torch.zeros(8, 2)
expert_outputs[0] = torch.tensor([20.0, 4.0])
expert_outputs[1] = torch.tensor([10.0, 8.0])
gate_weights = torch.tensor([[0.75, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
slot_to_row = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7]])

op = kernel_registry.get_op("fixed_slot_combine", device=expert_outputs.device)
result = op(expert_outputs, gate_weights, slot_to_row)
assert result.tolist() == [[12.5, 7.0]]
```

| Logical slot | Physical row | Gate | Weighted column 0 | Weighted column 1 |
| --- | --- | ---: | ---: | ---: |
| 0 | 1 | 0.75 | 7.5 | 6 |
| 1 | 0 | 0.25 | 5 | 1 |
| 2–7 | 2–7 | 0 | 0 | 0 |
| Output | | | **12.5** | **7** |

Each output column sums down the slot axis. For the next token, the router
supplies a separate set of eight slots and weights.

## Calling the operator

Both backends inherit `forward` and `forward_fp32` from `FixedSlotCombineOp`.
Use `op(...)` for the original expert dtype or `op.forward_fp32(...)` for the
FP32 sum. Both entry points check the input metadata and device, prepare a
contiguous int64 row map, then check its bounds. Checking the prepared map
keeps the comparison in int64 even when the original indices are int32.
Direct callers of `op.combine(...)` must follow the same sequence.

```python
from rl_engine.ops.moe.fixed_slot_combine import prepare_rows, validate_inputs, validate_row_bounds

validate_inputs(expert_outputs, gate_weights, slot_to_row)
op.validate_device(expert_outputs.device)
rows = prepare_rows(slot_to_row)
validate_row_bounds(rows, expert_outputs.size(0))
result = op.combine(expert_outputs, gate_weights, rows)
```

## Tensor contract

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `expert_outputs` | `[T * 8, H]` | BF16, FP16 or FP32 | Unweighted expert rows in physical return order |
| `gate_weights` | `[T, 8]` | FP32 | Final router weights in logical slot order |
| `slot_to_row` | `[T, 8]` | int32 or int64 | Global row index in this call for each token and slot |
| Result | `[T, H]` | Same as `expert_outputs` | One contiguous routed output per token |

All three inputs must share a device. Each backend must implement
`supported_device_types()`. PyTorch returns `None` to accept devices supported
by its underlying operations. Triton returns `("cuda", "musa")`, with `cuda`
covering both CUDA and ROCm.
An empty batch is valid and `H` must be positive. The target model uses `H = 2048`.
Strided inputs are supported. The operator prepares a contiguous int64 row map.
Triton also makes the gates contiguous and reads expert outputs using their
original strides. The caller must resolve any lazy negative views before the call.

The dispatcher must return exactly one row per slot and preserve its identity.
If physical row `r` belongs to token `t`, slot `s`, set `slot_to_row[t, s] = r`.
After removing padding and accounting for any reordering during transport, the
dispatcher must supply a permutation of `0..T*8-1` across the entire batch.
If rows stay in packed order, use the dispatch plan's `slot_to_row` directly.
If `arrival[r]` is the packed index of received row `r`, use
`arrival.argsort()[plan.slot_to_row]` for the reordered batch. Keep the
gates in router order in both cases.

Both forward paths check that every row index is in `[0, T * 8)` with
`torch._assert_async`. On CPU an invalid row raises immediately. On CUDA the
failure can surface later and requires restarting the process. Triton also
masks out-of-bounds reads in the kernel. The dispatcher remains responsible
for detecting missing, repeated or misassigned rows within the valid range.

## Arithmetic and scope

For each token and column, let `C[i]` be the FP32 product of the FP32 gate
and the selected expert value converted to FP32. Round every product before
addition. Use FP32 at every level and cast once after the final sum.

```text
left  = (C[0] + C[1]) + (C[2] + C[3])
right = (C[4] + C[5]) + (C[6] + C[7])
out   = cast_to_expert_dtype(left + right)
```

Both implementations explicitly select `ReductionOrdering.INNER_TREE` in the
[shared ordered sum](ordered-reduction.md). The eight slots already form a
power-of-two reduction width. PyTorch reduces axis 1 of `[T, 8, H]`. Each
Triton program owns one token and reduces axis 0 of `[8, BLOCK_H]`. A partial
last tile masks only hidden columns, so every valid column still has eight
products in router order. For `H = 2048` each token uses eight programs of
256 columns. Program 0 writes columns 0–255 of token 0, program 1 writes
256–511 of the same token, and program 8 starts token 1. The programs write
disjoint columns directly into the result. No later sum joins the tiles.
The launch sets `enable_fp_fusion=False` to
preserve the FP32 rounding between gate multiplication and the first addition.

The acceptance check compares output bytes for the same logical inputs under
different return orders and batch compositions. The separate accuracy check
compares against the FP32 sum before the final cast. Upstream routing, expert
GEMMs and transport must preserve the logical inputs for this guarantee to hold.

The caller supplies ready-to-use weights and adds shared experts and residuals
separately. Both backends run `forward`, `forward_fp32` and direct `combine` calls
under `torch.no_grad()`. Inputs may require gradients, but the output carries
no backward graph. Training requires a separate backward pass (task 35) to
propagate gradients to expert outputs and router weights.

## Backends

The registry selects `PyTorchFixedSlotCombineOp` on CPU and MUSA. On CUDA and
ROCm it prefers `TritonFixedSlotCombineOp` and falls back to PyTorch if the
implementation cannot be loaded. The Triton kernel directly reads the eight
physical rows for an output tile without materializing a full reordered
expert buffer. PyTorch uses the `cuda` device type for both CUDA and ROCm.
The GPU tests and benchmark select Triton explicitly so a registry fallback
cannot stand in for a kernel measurement. The checks below cover one device.
They do not exercise expert transport or end-to-end training.

## Verification

The benchmark counts tokens per combine call on one device. Multiple packed
sequences can contribute to that count. At 32,768 tokens and 2,048 columns,
the eight returned rows per token occupy 1 GiB in BF16 or FP16 and 2 GiB in
FP32 before allocating the output and temporary buffers. Use `--tokens` to
select a smaller sweep on devices with less free memory.

```bash
python -m pytest -q -rs tests/ops/moe/test_fixed_slot_combine.py \
  tests/benchmarks/test_fixed_slot_combine_benchmark.py \
  tests/runtime/test_kernel_registry.py::test_fixed_slot_combine_dispatch_and_fallback \
  tests/validation/operators/test_operator_inputs.py::test_fixed_slot_combine_preserves_router_precision_and_unrounded_gold
python -m pytest -q -rs tests/ops/reduction tests/benchmarks/test_ordered_reduction.py

for dtype in bf16 fp16 fp32; do
  python -m tools.validation.operators.check_operator --op fixed_slot_combine \
    --candidate triton --device cuda:0 --dtype "$dtype" --batch 1 --seq 32 --normalized-dim 2048
  python -m benchmarks.operators.moe.benchmark_fixed_slot_combine \
    --device cuda:0 --dtype "$dtype" --tokens 1 32 512 4096 8192 16384 32768 \
    --hidden 2048 --warmup 10 --repeat 50 --seed 642
done
```

For a CPU accuracy check, use `--candidate pytorch --device cpu`. For a
benchmark plan without a GPU, add `--dry-run`. The checker compares the
stored output to the FP32 reference before its final cast. BF16 and FP16
therefore include storage rounding in the reported error. Timing requires
bitwise agreement with the PyTorch output in the expert dtype first. GPU events
measure each forward call including the bounds check and row-map preparation.
The benchmark alternates execution order and reports median and standard deviation
in microseconds and peak additional allocated bytes. The ratio
`pytorch_over_triton` divides PyTorch median latency by Triton median latency.
Values above one favor Triton.
