# Shared Index Select

`index_select` takes rows from a tensor along an explicit axis. The first integration targets
MiniMax-H3's video and audio output heads on CUDA. The shared API also describes BAGEL's packed
row selections. The rollout plan tracks ROCm validation after the H3 release and support for
repeated indices. [Issue #680](https://github.com/RL-Align/RL-Kernel/issues/680)

## API

```python
from rl_engine.runtime.registry import kernel_registry

select = kernel_registry.get_op("index_select", device=x.device)
y = select(x, index, dim=dim, unique_indices=True)
```

One implementation is kept, the PyTorch reference
`rl_engine.reference.embedding.index_select.NativeIndexSelectOp`, on every platform. It takes
the same keyword arguments on `__call__`, `forward` and `forward_fp32`.

| Argument | Contract |
| --- | --- |
| `x` | Rank of at least one, in FP32, FP16, or BF16. Strided and expanded views are supported. |
| `index` | One-dimensional int32 or int64 tensor on `x.device`. Every entry lies in `[0, x.shape[dim])`. Entries may be unsorted. |
| `dim` | Required keyword specifying the axis. Negative dimensions count from the end of `x`. |
| `unique_indices` | Pass `True` when every row number occurs at most once in this call. Omitting it or passing `False` raises `NotImplementedError` before tensor work, including in inference and on empty inputs. |
| Output | Contiguous tensor on `x.device` with `x.dtype`. It has the shape of `x` with `x.shape[dim]` replaced by `index.numel()`. |

**Every index must satisfy `0 <= index[j] < x.shape[dim]`.** The operator checks the
bounds on every call. On CPU an out-of-range index raises `IndexError`. On CUDA and ROCm the
check is queued on the device stream, so the error can surface at the next device
synchronization.

`unique_indices=True` is the caller's guarantee that positions are distinct. The operator
trusts that promise.
Passing repeated indices with `True` gives undefined gradients. The repeated-index
case proposed in #680 is future work.
The same index vector applies to every coordinate outside `dim`. For an empty
index the output is empty and the input gradient is zero. A selected axis of
length zero requires an empty index.

## Model calls

| Use case | Input | Selection axis | Output |
| --- | --- | --- | --- |
| H3 video/audio output after its projection | `[B, S, D_out]` | `dim=1` or `dim=-2` | `[B, K, D_out]` |
| BAGEL packed hidden states | `[S, D]` | `dim=0` | `[K, D]` |
| BAGEL packed query states | `[S, H, D_head]` | `dim=0` | `[K, H, D_head]` |

```python
# H3 selects sequence positions after projection. For [B, S, D_out], -2 is axis 1.
video = select(video_projected, video_positions, dim=-2, unique_indices=True)

# BAGEL selects packed token rows before routing them to the understanding branch.
understanding = select(packed_hidden, understanding_positions, dim=0, unique_indices=True)
```

In both examples, the indices are positions in the current tensor. Two tokens
with the same vocabulary ID still occupy distinct positions.

H3 constructs its video/audio indices from disjoint ranges of sequence positions.
The output heads consume them after each projection. The example in
`examples/models/minimax_h3/packed_index_select.py` demonstrates both calls.
[H3 index construction](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L359-L364)
and [output selection](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/transformers/transformer_minimax_h3.py#L622-L627).

BAGEL assigns each packed token its own sequence position. Concatenating text
and vision positions can change their order while preserving uniqueness. These
positions select the inputs to the understanding and generation branches.
[BAGEL packing](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/data/dataset_base.py#L324-L369)
and [branch selection](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/modeling/bagel/qwen2_navit.py#L419-L448).

## Computation and precision

For `index = [3, 1]`, forward copies rows 3 and 1 into output rows 0 and 1,
preserving their bits. Backward sends `grad_y[0]` to input row 3 and `grad_y[1]`
to input row 1. All other rows receive zero. The operator runs PyTorch's built-in
`Tensor.index_select` and its autograd backward, which adds each upstream row to a
zero-filled `grad_x`.

```text
y[j]               = x[index[j]]
grad_x[index[j]]   = +0 + grad_y[j]
grad_x[unselected] = +0
```

Row numbers in these formulas refer to the selected axis. The addition maps
an incoming negative zero to positive zero. On CUDA, PyTorch's default FP32 scatter is an
atomic add that flushes subnormals, so an FP32 `grad_y` value below 2^-126 in magnitude
gives `+0` there. FP16 and BF16 values keep their subnormals. Forward and backward support
independent batch slices, and autograd computes first-order gradients for `x`.

## Validation

The registry selects `NativeIndexSelectOp` on every platform (CPU, CUDA, ROCm, MUSA, XPU).
Pass `device=x.device` for dispatch. MiniMax-H3 binds it on every device.

A Triton backend for NVIDIA CUDA existed and was removed. On a B200, with inputs captured from
an H3 run, it gave the same forward and gradient bytes as the PyTorch reference and its backward
was slower. Unlike the reference on CUDA, it kept FP32 subnormal gradients. Median wall time of
30 calls (PyTorch 2.14.0, Triton 3.8.0):

| Input, FP32 | Pass | PyTorch reference (kept) | Triton (removed) |
| --- | --- | ---: | ---: |
| Video `[1, 3957, 96]`, K = 3584 | forward | 0.073 ms | 0.075 ms |
| | backward | 0.081 ms | 0.125 ms |
| Audio `[1, 3957, 32]`, K = 356 | forward | 0.137 ms | 0.129 ms |
| | backward | 0.401 ms | 0.451 ms |

`forward_fp32` casts the input to FP32 before calling the same PyTorch gather.
This lets native autograd scatter FP32 upstream gradients before rounding the
result to the input dtype.

```bash
export PYTHONPATH=.
python -m pytest -q tests/ops/embedding/test_index_select.py
python tools/validation/operators/check_operator.py --op index_select --candidate pytorch --device cpu --dtype bf16 --select-shape 129 4 128 --select-dim 0 --check-grad --grad-mode random
```
