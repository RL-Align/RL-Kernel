# Qwen4 vision BF16 reference calls

Use the PyTorch backend to compare the vision tower against eager Transformers
5.26.0 with the same weights, dtype, pixels, grid order and call boundaries.
The option applies to one call. It does not change the checkpoint, freeze
policy, or backend.

```python
import torch
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_tower

tower = load_qwen4_vision_tower(
    checkpoint_dir, linear_backend="pytorch", dtype=torch.bfloat16, device=pixel_values.device
)
result = tower(pixel_values, grid_thw, hf_reference="packed")
```

| `hf_reference` | Projection and attention behavior |
| --- | --- |
| Omitted or `False` | Existing segmented path. The default backend remains `det_gemm`. |
| `True` | Per-item Conv3d patch embedding, reference positions and rotary frequencies, segmented blocks and merger, native attention. Useful for isolating input arithmetic. |
| `"packed"` | One Conv3d for all rows, joint projections and norms, eager attention within each frame, joint merger. Use for packed forward and gradient comparisons. |

Use `"packed"` even for a single image when comparing to eager Transformers.
The boolean `True` only selects reference input arithmetic. For example,
a two-image pack with 16 and 4 patches produces five merged rows. The
segmented merger processes four rows and one row separately. Either linear
layer can round differently from a five-row call even in FP32.

Both opt-ins require `linear_backend="pytorch"`. A strict backend rejects
the request. For staged ViT evaluation, pass the same option to
`embed_patches` and `forward_layers`. The tower returns the original grid
and cumulative frame boundaries before and after spatial merging.

## Numerical scope

Both reference modes sum interpolated positions in FP32 before casting
and temporarily round rotary frequencies to the embedding dtype. Packed
attention splits Q, K and V by frame after rotary embedding. It computes
softmax in FP32 and casts probabilities back for the value product.
This keeps FP32 probabilities available to softmax backward.

A frame cannot attend to another frame. Packing can still change GEMM shapes,
rounding and shared gradient reductions. Compare a packed call with a packed
reference. For separate calls, keep all frames of a video together and
concatenate the resulting outputs before applying the same upstream gradient.
Do not require equality between the two ways of batching.

The regression target is finite BF16 bitwise equality for the tested eager
calls. It does not extend to arbitrary hardware, library versions, autocast,
fused attention, distributed execution or optimizer updates. Eager attention
materializes per-frame attention scores and can use more memory on large grids.

## Local checks

Run from the repository root with PyTorch and the Transformers 5.26.0 test
environment available. The repository's `.venv_hf526` helper can supply the
reference separately from the preprocessing dependency pin. No checkpoint
download is needed. Check for skips when the optional environment is absent.

```sh
HF_HUB_OFFLINE=1 DEVICE=cpu python -m pytest -q -rs \
  tests/models/qwen4/test_vision_hf_reference.py \
  tests/models/qwen4/test_vision_packed_reference.py
```
