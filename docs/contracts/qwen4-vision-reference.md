# QW4-60 · Qwen4 vision reference

Use `Qwen4HfVisionViT` and `Qwen4HfVisionPatchMerger` to compare the vision
boundary with Transformers 5.26.0 eager. Load the same visual weights on
both sides and convert both modules to the target dtype before the call.

```python
# vit and merger are the loaded reference modules.
hidden = vit(pixel_values, grid_thw)
pooled = merger(hidden)
```

Compare `hidden` with `last_hidden_state` and `pooled` with `pooler_output`.
Production keeps its existing API, segmented execution and default
`det_gemm` backend. The reference shares grid geometry, rotary application
and the MLP with production. Tests against Transformers cover those helpers.

## Input arithmetic

1. Reshape each flattened patch into channels, time, height and width.
   Run a single biased Conv3d over the packed batch with stride equal to
   kernel size. Folding this operation into a linear projection preserves
   the algebra but can change rounding at the first projection.
2. Multiply the four learned position vectors by FP32 interpolation weights.
   Sum in FP32, then cast once to the patch dtype before addition.
3. Create the axial inverse frequencies in FP32 as a nonpersistent buffer.
   Converting the module to BF16 rounds that buffer. Promote the rounded
   values to FP32 for angles, sine and cosine. Recomputing the base in FP32
   after conversion would lose the BF16 rounding.

## Packing and gradients

QKV, output projections, MLPs and the merger operate on packed rows.
Attention is local to each frame. Softmax runs in FP32 and probabilities
return to the query dtype before the value product.

Match call boundaries on both sides. For a separate-call check, keep each
video intact, concatenate the results and apply the same upstream gradient.
Compare the pixel gradient and every mapped parameter gradient. A change
in matrix dimensions can change rounding across calls even when no frame
affects another. Test isolation by perturbing one frame in a fixed pack and
checking both outputs and gradients outside it.

Plan for eager attention memory on long sequences. In the
[B200 review](https://github.com/RL-Align/RL-Kernel/pull/1725#pullrequestreview-6564754753),
forward and backward at 7,168 patches used 57 GiB for Transformers eager
and the earlier packed prototype, versus 24 GiB for production PyTorch.
These measurements predate this reference revision.

## Local checks

With Transformers 5.26.0 and PyTorch installed, the reduced fixtures need
no checkpoint or downloads.

```sh
HF_HUB_OFFLINE=1 python -m pytest -q \
  tests/models/qwen4/test_vision_hf_reference.py \
  tests/models/qwen4/test_vision_packed_reference.py
```

The official HF tests also exercise the released visual weights when
`.tmp_qwen4_upstream` contains the visual shards and index. Pin
`Qwen/Qwen4-35B-A3B` at `849378c8db0d4537b7c6731738147378729d8920`.
Exact comparisons apply to matched inputs, dtype, grouping, backend and
device. They provide no guarantee for strict GEMM, fused attention or live
rollout engines.
