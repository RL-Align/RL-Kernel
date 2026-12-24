# Wan 3D RoPE Tables

Implements row 05 (`rope_3d`) of
[RFC #1352](https://github.com/RL-Align/RL-Kernel/issues/1352): the split 3D RoPE
tables of Wan 2.1/2.2, fed to the [multi-axis rotation](multi-axis-rope.md).

```python
from rl_engine.ops.rope.multi_axis_rope import get_multi_axis_rope_op
from rl_engine.ops.rope.wan_rope import build_wan_rope_cos_sin, wan_rope_positions

# wan13-short: 6 x 60 x 104 latents, patch (1, 2, 2) -> 6 x 30 x 52 = 9,360 tokens
cos, sin = build_wan_rope_cos_sin(wan_rope_positions(6, 30, 52), device="cuda")
q = get_multi_axis_rope_op("cuda", device="cuda")(q, cos, sin)  # q: [B, 9360, H, 128]
```

Semantics follow Diffusers
[`423ab905`](https://github.com/huggingface/diffusers/blob/423ab90580b2847998591669b8326f47b6d14d8b/src/diffusers/models/transformers/transformer_wan.py)
(v0.43.0): `WanRotaryPosEmbed` and the rotation in `WanAttnProcessor`.

| | Contract |
| --- | --- |
| Axes | Frame, height, width with widths `[44, 42, 42]`, so 22 + 21 + 21 table columns |
| Positions | Patch grid in frame-major order, each axis from zero, or the frame axis from `start_frame`. `build_wan_rope_cos_sin` takes any int32/int64 `[S, 3]` positions |
| Range | Every coordinate in `[0, 1024)`, the `rope_max_seq_len` of all eight pinned Wan checkpoints; other positions raise |
| Values | Each axis table is built over all 1,024 positions with FP64 frequencies and FP64 `cos`/`sin`, in Diffusers' shapes and op order, rounded once to FP32, then indexed on the CPU |
| Source record | `op.trace()` describes the rotation, and its `table_revision` names the Qwen-Image builder. Wan callers record `wan_rope.DIFFUSERS_REVISION` for the table |

The tables equal those of a `WanRotaryPosEmbed` built on the CPU without MPS; with MPS,
Diffusers uses FP32 frequencies instead. The rotated Q/K equal Diffusers bit for bit,
and so do the input gradients for FP32 inputs. For BF16 inputs, Diffusers' autograd
rounds each product's gradient to BF16 before the sum, so its gradient can differ by one
BF16 spacing; this operator returns the FP32 gradient rounded once.

## Chunks of a stream

Row 05 (`rope_chunk_offset`) of [RFC #1354](https://github.com/RL-Align/RL-Kernel/issues/1354).
A causal Wan model generates a clip chunk by chunk and reads the K/V of earlier frames from a
cache. `start_frame` gives a chunk its rows of the whole clip's table, for both cache rules:

| | Stored K | Chunk after `n` history frames |
| --- | --- | --- |
| Absolute, as in Self-Forcing | Rotated once, at its own frames | `start_frame=n` |
| Compacted, as in TempAct | Unrotated. The `m` frames that a chunk reads are rotated as frames `0` to `m - 1`, again at each use | `start_frame=m` |

TempAct reads 9 of 12 history frames, for example. They become frames 0 to 8 and the chunk 9 to 11.

Both projects compute the table and the rotation in FP64. Here both are FP32, as for a whole clip.

## Validation

```bash
python -m pytest tests/ops/rope/test_wan_rope.py -q
```

Without Diffusers, the tables are checked against SHA-256 digests recorded from the
pinned Diffusers. Install it to also compare against the live code and to run the
rotation and gradient checks (Diffusers 0.43.0 requires Python 3.11 or newer):

```bash
pip install "diffusers @ git+https://github.com/huggingface/diffusers@423ab90580b2847998591669b8326f47b6d14d8b"
```
