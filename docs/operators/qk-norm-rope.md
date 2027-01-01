# Q/K RMSNorm and RoPE

`qk_norm_rope` normalizes each head of Q or K, multiplies it by the norm weight and applies the
4-axis rotation, all in FP32, and rounds to BF16 once. It follows `Flux3RMSNorm` and `apply_rope`
of [Miles `300da2ae78bf`](https://github.com/radixark/miles_diffusion/blob/300da2ae78bf/miles/backends/fsdp_utils/models/native/flux3_image/modeling.py)
(FLUX.3 Image Klein, RFC #1477 row 07).

```text
rstd = 1 / sqrt(mean(x^2 over D) + eps)
output = bfloat16(rotate(x * rstd * weight, cos, sin))
```

## Entry points

```python
import torch

from rl_engine.models.flux3_klein.rope_4axis import rope_table
from rl_engine.ops.rope.qk_norm_rope import qk_norm_rope

ids = torch.zeros(16, 4, dtype=torch.int64, device="cuda")
cos, sin = rope_table(ids)
q = torch.randn(1, 16, 24, 128, dtype=torch.bfloat16, device="cuda")
weight = torch.ones(128, dtype=torch.bfloat16, device="cuda")
out = qk_norm_rope(q, weight, cos, sin, eps=1e-6)
```

Call it once for Q and once for K, each with its own weight. `qk_norm_rope_fp32` takes the same
arguments and returns the value before the rounding.

## Inputs and outputs

| Argument | Shape | Dtype |
| --- | --- | --- |
| `x` | `[B, S, H, D]`, `H > 0`, `D` a power of two from 2 to 128 | BF16 |
| `weight` | `[D]` | BF16 |
| `cos`, `sin` | `[S, D/2]` or `[B, S, D/2]` | FP32, without gradient |
| output | as `x` | BF16 (`_fp32`: FP32) |

`D` is limited because at some other widths CUDA `torch.mean` changes its summation order with
the row count, so the bytes of a row would depend on the rows beside it. The limit rests on
measurements with PyTorch 2.13.0 and 2.14.0 on an RTX PRO 6000 Blackwell GPU, not on a PyTorch
guarantee.

All tensors are on one device, and `eps` is an `int` or `float` in the normal range of FP32.
Tensors and `eps` that break these rules raise an error that starts with `qk_norm_rope:`. Tensor
values, also NaN and Inf, are not checked. Inputs need not be contiguous, and their memory layout
does not change the bytes. Gradients flow to `x` and `weight`.

`torch.compile` keeps the FP32 arithmetic out of the trace, so `fullgraph=True` raises.

## Backends

`backend` is passed to `multi_axis_rope`, whose errors name that operator. The tests run `"triton"`
(default) on CUDA and `"reference"` on the CPU. `"cuda"` needs the built `rl_engine._C` and raises
without it; `"auto"` takes the registry's choice. Neither is tested with this operator. The norm is
PyTorch.

## Accuracy and limits

Tests compare output bytes and both gradients with a copy of the Miles formula, and grade them
against an FP64 reference under the WS1 reduction tiers. Not claimed: equal bytes across GPU models
or PyTorch versions, and weight gradients that are split over micro-batches.

Tests are in `tests/ops/rope/test_qk_norm_rope.py`.
