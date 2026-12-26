# MoE fixed-slot combine

For each token, the Qwen3.6-35B-A3B router selects eight experts. Their results
can arrive in any order. The combine operator looks up each result by its
original router slot, multiplies it by the corresponding gate weight and
adds the eight contributions in a fixed order. It implements the routed
forward sum for [#642, task 34](https://github.com/RL-Align/RL-Kernel/issues/642).

## Example

The first two experts return in reverse order. Slot 0 has the larger weight
and still selects the row containing 10.

```python
import torch

from rl_engine.runtime.registry import kernel_registry

expert_outputs = torch.tensor([[20.0], [10.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
gate_weights = torch.tensor([[0.75, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
slot_to_row = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7]])

combine = kernel_registry.get_op("fixed_slot_combine", device=expert_outputs.device)
result = combine(expert_outputs, gate_weights, slot_to_row)
assert result.item() == 12.5  # 0.75 * 10 + 0.25 * 20
```

## Tensor contract

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `expert_outputs` | `[T * 8, H]` | BF16, FP16 or FP32 | Unweighted expert rows in physical return order |
| `gate_weights` | `[T, 8]` | FP32 | Final router weights in logical slot order |
| `slot_to_row` | `[T, 8]` | int32 or int64 | Global row index in this call for each token and slot |
| Result | `[T, H]` | Same as `expert_outputs` | One contiguous routed output per token |

All inputs must share a device. Strided inputs are supported. An empty batch
is valid and `H` must be positive. The target model uses `H = 2048`.

The dispatcher must return exactly one row per slot and preserve its identity.
If physical row `r` belongs to token `t`, slot `s`, set `slot_to_row[t, s] = r`.
This map must be a permutation of `0..T*8-1` across the entire batch. The
operator checks coverage on device. Invalid indices can trigger an asynchronous
device assertion. Only the dispatcher can verify that a valid permutation
belongs to the correct request, token and expert. Remove padding before the call.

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
products in router order. The outer launch sets `enable_fp_fusion=False` to
preserve the FP32 rounding between gate multiplication and the first addition.

The acceptance check compares output bytes for the same logical inputs under
different return orders and batch compositions. The separate accuracy check
compares against the FP32 sum before the final cast. Upstream routing, expert
GEMMs and transport must preserve the logical inputs for this guarantee to hold.

The caller supplies ready-to-use weights and adds shared experts and residuals
separately. Backward belongs to task 35. Inputs that require gradients are
rejected when grad mode is enabled. Use `torch.no_grad()` for inference.

## Backends

The registry selects `PyTorchFixedSlotCombineOp` on CPU and MUSA. On CUDA and
ROCm it prefers `TritonFixedSlotCombineOp` and falls back to PyTorch if the
implementation cannot be loaded. The Triton kernel directly reads the eight
physical rows for an output tile without materializing a full reordered
expert buffer. PyTorch uses the `cuda` device type for both CUDA and ROCm.
The GPU tests and benchmark select Triton explicitly. Hardware qualification
is pending.

## Verification

```bash
python -m pytest -q -rs tests/ops/moe/test_fixed_slot_combine.py \
  tests/benchmarks/test_fixed_slot_combine_benchmark.py

python -m tools.validation.operators.check_operator --op fixed_slot_combine \
  --candidate pytorch --device cpu --dtype bf16 --batch 1 --seq 32 --normalized-dim 2048

python -m benchmarks.operators.moe.benchmark_fixed_slot_combine \
  --device cuda:0 --dtype bf16 --tokens 1 32 512 4096 --hidden 2048 --warmup 10 --repeat 50
```

For a GPU accuracy check, use `--candidate triton --device cuda:0`. For a
benchmark plan without a GPU, add `--dry-run`. Timing requires bitwise agreement
with PyTorch first. GPU events measure each forward call including row validation.
The benchmark alternates execution order and reports median and standard deviation
in microseconds and peak additional allocated bytes. The ratio
`pytorch_over_triton` divides PyTorch median latency by Triton median latency.
Values above one favor Triton.
