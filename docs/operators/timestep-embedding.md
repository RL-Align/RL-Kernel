# Timestep Embedding

Two shared operators turn a diffusion timestep into the vector that conditions the
transformer blocks:

- `timestep_features`: sinusoidal features in FP32, cosine first.
- `bf16_timestep_mlp`: linear, SiLU, linear in BF16 without bias, with a rounding after each
  of the three.

They keep the rounding points of the pinned Diffusers classes, so that rollout and training
compute the same condition. The model code applies the scale and the first roundings of the
timestep; for Qwen-Image 2.1 this is `rl_engine/models/qwen_image21/timestep_condition.py`.

## Entry Point

```python
import torch

from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp
from rl_engine.ops.embedding.timestep_features import timestep_features

timesteps = torch.tensor([769.53125, 0.0], device="cuda")
weight_in = torch.randn(4096, 256, dtype=torch.bfloat16, device="cuda") / 16
weight_out = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda") / 64

features = timestep_features(timesteps, table_device="cpu")  # FP32 [2, 256]
condition = bf16_timestep_mlp(features.bfloat16(), weight_in, weight_out)
print(condition.shape, condition.dtype)  # torch.Size([2, 4096]) torch.bfloat16
```

Both are plain functions and are not in the kernel registry. Under `torch.compile` the arithmetic
of `timestep_features` still runs eager and breaks the graph, which `fullgraph=True` refuses. A
caller that rounds a timestep to BF16 must keep that step out of `torch.compile` too, which drops
such roundings.

## Backends

| Function | Backend | Without CUDA |
| --- | --- | --- |
| `timestep_features` | PyTorch, any device | Runs |
| `bf16_timestep_mlp` | `wan_token_linear` (QUACK or Triton) and `torch.nn.functional.silu` | `ValueError`, no fallback |

## Tensor Contract

| Function | Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- | --- |
| `timestep_features` | `values` | `[N]` | FP32 | N >= 1; scale and roundings already applied |
| | `table_device` | - | - | `"cpu"` or the device of `values`: where the followed model computes its frequencies |
| | `dim`, `max_period` | - | - | Positive even integer (256); positive and finite (10,000) |
| | output | `[N, dim]` | FP32 | Cosines, then sines |
| `bf16_timestep_mlp` | `features` | `[N, K]` | BF16 | N >= 1; rounded by the caller |
| | `weight_in`, `weight_out` | `[H, K]`, `[O, H]` | BF16 | On the CUDA device of `features` |
| | output | `[N, O]` | BF16 | |

A wrong tensor dtype raises `TypeError`. A wrong shape or device, an invalid `dim`, a `max_period`
that is not positive and finite, or a valid `table_device` other than the two allowed raises
`ValueError`. The content of the tensors is not checked: NaN, infinite and
out-of-range values pass, and so does the wrong one of the two allowed table devices.

## Accuracy

- The reference is FP64 with the same BF16 rounding points. The limits are the WS1 tiers of
  the numerical contract.
- One row of `bf16_timestep_mlp` has the same bits alone and in a batch, forward and in the
  gradient of `features` (measured on SM100 and SM120). The weight gradients are sums
  over the rows and depend on how a batch is split.
- When samples with equal timesteps have output gradients that cancel, the gradient of
  `weight_in` is mostly rounding error and can miss its tier. The BF16 gradient between the
  layers causes this, in the followed models too.

## Tests

```bash
python -m pytest tests/ops/embedding/test_timestep_features.py \
  tests/ops/embedding/test_bf16_timestep_mlp.py tests/models/qwen_image21 -v
```

There is no benchmark: the operators run once per denoising step.
