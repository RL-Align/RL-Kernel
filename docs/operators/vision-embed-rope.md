# Vision Patch Embedding and 2D Rotation

The input side of a BF16 vision tower and the rotation of its attention, for images of one size:

- `patch_position_embed`: patch layer with bias, plus a learned position table interpolated to
  the patch grid. `patch_embed` and `grid_position_embed` are the two parts.
- `bf16_inverse_frequencies` and `grid_rotary_table`: BF16 cosine and sine of the row and column
  angles.
- `rotate_split_half`: rotation of queries or keys in FP32, rounded once.

Positions and rotation have the bits of the Qwen3-VL vision tower in Transformers 4.57.3 after a
cast of the whole model to BF16.

## Entry Point

```python
import torch

from rl_engine.ops.embedding.patch_position_embed import patch_position_embed
from rl_engine.ops.rope.grid_rotary import (
    bf16_inverse_frequencies,
    grid_rotary_table,
    rotate_split_half,
)

bf16 = {"dtype": torch.bfloat16, "device": "cuda"}
patches = torch.randn(3, 256, 1536, **bf16)  # three images of 16 x 16 patches, in merge order
weight = torch.randn(1024, 3, 2, 16, 16, **bf16) / 32
bias = torch.zeros(1024, **bf16)
table = torch.randn(48 * 48, 1024, **bf16)

hidden = patch_position_embed(patches, weight, bias, table, (16, 16))
cos, sin = grid_rotary_table(bf16_inverse_frequencies(32).cuda(), (16, 16))
query = rotate_split_half(hidden.unflatten(-1, (16, 64)), cos, sin)
print(hidden.shape, query.shape)  # torch.Size([3, 256, 1024]) torch.Size([3, 256, 16, 64])
```

All are plain functions and are not in the kernel registry. Their arithmetic runs eager under
`torch.compile` and breaks the graph, which `fullgraph=True` refuses.

## Backends

| Function | Backend | Without CUDA |
| --- | --- | --- |
| `patch_embed`, `patch_position_embed` | `token_linear` with `fixed_tile=True` (Triton) | `ValueError`, no fallback |
| The others | PyTorch (tested on CPU and CUDA) | Run |

## Tensor Contract

I images, S = h * w patches, K = C * T * P * P values in a patch. All tensors are BF16.

| Function | Argument | Shape | Requirements |
| --- | --- | --- | --- |
| `patch_position_embed` | `patches` | `[I, S, K]` | In merge order |
| | `weight`, `bias` | `[D, C, T, P, P]`, `[D]` | Of a `Conv3d` whose stride is its kernel |
| | `table` | `[N, D]` | N is a square number |
| | output | `[I, S, D]` | |
| `grid_rotary_table` | `inv_freq` | `[F]` | |
| | output | two `[S, 4 * F]` | Row angles, column angles, and both again |
| `rotate_split_half` | `x` | `[I, S, H, D]` | D is even; element `i` pairs with `i + D / 2` |
| | `cos`, `sin` | `[S, D]` | The same for every image |
| | output | `[I, S, H, D]` | |

`grid` is `(h, w)`, each at most 256 and a multiple of `merge_size` (2). In merge order the patches
of one `merge_size` square follow each other.

A wrong dtype raises `TypeError`. A wrong shape, device or grid, and an input that requires grad
while grad mode is on, raise `ValueError`.

Not detected, because the shapes are valid: patches in plain row order, another `grid` with the same
number of patches (its sides swapped, for example), a `weight` whose dimensions after the first are
in another order, a `table` of another square size, and wrong or non-finite values.

## Accuracy

- The patch layer is summed in FP32, bias included, and rounded once. A native CUDA `Conv3d`
  behaves almost as if it rounds before it adds the bias, so the bits differ. With the positions
  added, the two agree within the WS1 BF16 reduction tier (live test, CUDA).
- An image has the same bits alone and in a batch.

## Tests

```bash
python -m pytest tests/ops/embedding/test_patch_position_embed.py \
  tests/ops/rope/test_grid_rotary.py tests/ops/rope/test_vision_embed_and_rope_live.py -v
```

The live test needs the `modeling_qwen3_vl.py` of Transformers 4.57.3 (4.57.2 has the same file) and
skips otherwise.
