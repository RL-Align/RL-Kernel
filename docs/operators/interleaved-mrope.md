# Interleaved mRoPE

The position encoding that the prefix model and the action expert of LingBot-VLA 2.0 share:

- `mrope_prefix_positions`: positions of a prefix of images and text, with padding and missing
  images, and the position that follows it.
- `mrope_next_positions`: positions of the tokens after the prefix.
- `interleaved_mrope_table`: FP32 cosine and sine, from frequencies rounded to BF16.
- `rotate_interleaved_mrope`: rotation of queries or keys in FP32.

On one device, for FP32 queries and keys as the LingBot fork passes them, the rotation gives the
values and input gradient of `apply_rotary_pos_emb` in Transformers 4.57.3 with its rotary embedding
cast to BF16; the sign of a zero gradient can differ. A Qwen3-VL cast to BF16 as a whole rotates in
BF16 and gives other bits.

## Entry Point

```python
import torch

from rl_engine.ops.rope.interleaved_mrope import (
    interleaved_mrope_table,
    mrope_next_positions,
    mrope_prefix_positions,
    rotate_interleaved_mrope,
)

images = ((1, 8, 8), (67, 8, 8), (133, 8, 8))  # three cameras, 72 text and 16 query tokens
valid = torch.ones(2, 286, dtype=torch.bool, device="cuda")
valid[1, 66:132] = False  # the second sample misses a camera, with its two boundary tokens

prefix, next_position = mrope_prefix_positions(valid, images)
print(next_position.tolist())  # [118, 108]

table = {"theta": 5_000_000.0, "sections": (24, 20, 20)}
query = torch.randn(2, 286, 32, 128, device="cuda")  # as a norm gives it: [B, S, H, D]
query = rotate_interleaved_mrope(query.transpose(1, 2), *interleaved_mrope_table(prefix, **table))
cos, sin = interleaved_mrope_table(mrope_next_positions(next_position, 51), **table)
print(query.shape, cos.shape)  # torch.Size([2, 32, 286, 128]) torch.Size([2, 51, 128])
```

All are plain PyTorch functions, tested on CPU and CUDA, and are not in the kernel registry. The
table and the rotation run eager under `torch.compile`.

## Tensor Contract

B samples, P prefix tokens, S tokens, H heads, F the sum of `sections`.

| Function | Argument | Shape and dtype | Requirements |
| --- | --- | --- | --- |
| `mrope_prefix_positions` | `valid` | `[B, P]` bool | A valid token in every sample |
| | `images` | `(start, height, width)` for each | After the merge; inside P, no overlap, each valid as a whole or not at all |
| | output | `[3, B, P]`, `[B]` int64 | Position 1 where not valid, as upstream |
| `mrope_next_positions` | `next_position`, `tokens` | `[B]` int64, int | `tokens` is positive |
| | output | `[3, B, tokens]` int64 | A view that repeats one row |
| `interleaved_mrope_table` | `positions` | `[3, B, S]` int32 or int64 | Time, height, width |
| | `theta`, `sections` | float, three ints | `3 * height` and `3 * width` at most F |
| | output | two `[B, S, 2 * F]` FP32 | On the device of `positions` |
| `rotate_interleaved_mrope` | `x` | `[B, H, S, D]` FP32 | D is even; element `i` pairs with `i + D / 2` |
| | `cos`, `sin` | `[B, S, D]` FP32 | On the device of `x` |

- Channel `3 * i + 1` uses the height and `3 * i + 2` the width, for the first `sections[1]` and
  `sections[2]` values of `i`; all other channels use the time.
- `frequency_dtype=torch.float32` leaves the frequencies unrounded. It exists for the ablation A08
  of the RFC; the model uses the default.
- CPU and CUDA give other table bits, so form the table on the device that runs the model.
- A table that was made under `torch.inference_mode` cannot be used in training.
- Keys and queries of padded tokens are rotated by position 1; the attention must mask them. Values
  are not rotated.

## Not Checked

- That `images` names the places and grids of the image tokens, and that the boundary tokens of an
  image are valid exactly when the image is. The prefix layer must give both.
- That `theta`, `sections` and `frequency_dtype` are those of the model, on both sides of a run.
- That `x` was not rounded to BF16 before, and that heads and tokens are not swapped when H = S.
- The CPU cosine of torch 2.13.0+cpu, whose first call in a process can be inaccurate on several
  threads. The tests make a one-element call first.
