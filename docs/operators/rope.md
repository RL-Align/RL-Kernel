# RoPE

RoPE applies rotary position embeddings to per-head query or key tensors. The
project provides the pure PyTorch ground truth plus CUDA, Triton, and Ascend C
candidate backends using the same GPT-NeoX/Hugging Face rotate-half convention.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry
from rl_engine.reference.rope import NativeRoPEOp

rope = kernel_registry.get_op("rope")
output = rope.forward(x, positions, theta=1_000_000.0)
reference = NativeRoPEOp().forward_fp32(x, positions, theta=1_000_000.0)
```

The operator can also be imported directly:

```python
from rl_engine.reference.rope import NativeRoPEOp

rope = NativeRoPEOp()
```

## Backend

| Backend | Wrapper | Native symbol | Notes |
| --- | --- | --- | --- |
| PyTorch native | `NativeRoPEOp` | None | Reference baseline for Qwen3-style RoPE. |
| Ascend C | `RoPEAscendOp` | `_C_npu.rope_apply_ascend` | FP16/BF16/FP32, FP32 rotation math, autograd through the inverse rotation. |
| CUDA SM90 | `RoPESM90Op` | `_C.rope_apply_sm90` | Hopper build only. |
| Triton | `TritonRoPEOp` | JIT kernel | CUDA/ROCm candidate; supports `angle_form="divide"`. |

`kernel_registry.get_op("rope")` prefers `RoPEAscendOp` on NPU, the SM90/Triton
candidates on CUDA, and the PyTorch implementation as the portable fallback.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[B, H, S, D]`, `[B, S, H, D]`, or flattened `[..., S, D]` | `float32`, `bfloat16`, or `float16` | Query or key tensor; Qwen3 uses `D=128`. |
| `positions` | `[S]` or `[B, S]` | Integer | Absolute token positions; padding tokens may repeat positions. |
| `theta` | scalar | float | Defaults to `1_000_000.0` for Qwen3. |
| Output | `[B, H, S, D]` | See below | Same shape as `x`. |

`forward(...)` returns the input dtype. `forward_fp32(...)` computes and returns
`float32` and is the gold-standard reference path.

## Layout and pi0.5 RoPE Options

`TritonRoPEOp` and `NativeRoPEOp` accept optional `angle_form` and `layout`
arguments:

| Option | Values | Notes |
| --- | --- | --- |
| `angle_form` | `"inverse"` (default), `"divide"` | `"divide"` uses pi0.5/RLinf `pos / theta ** (2*i/head_dim)` angles. |
| `layout` | `"auto"` (default), `"bhsd"`, `"bshd"` | `"divide"` requires an explicit layout (`"bhsd"` or `"bshd"`); `"auto"` is rejected to avoid `S == H` ambiguity. |

For pi0.5, use `theta=10_000`, `head_dim=256`, `layout="bshd"`, and positions
derived from the input mask (padding does not consume positions). Divide forward
uses exact IEEE division and no FMA contraction to match RLinf eager bytes;
divide backward computes the inverse rotation in FP32 and rounds once to the
input dtype (matching compiled RLinf). The historical inverse path keeps its
previous fusion and bit pattern. Flattened rows such as `[6*S, D]` with `[S]`
positions remain supported for 1D positions.

## Reference Semantics

The implementation uses the Hugging Face rotate-half convention, pairing dimensions
`(i, i + D/2)` rather than adjacent dimensions.

```python
half = x.shape[-1] // 2
inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
freqs = positions.float()[..., None] * inv_freq
cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)

a, b = x.float()[..., :half], x.float()[..., half:]
rotated = torch.cat([-b, a], dim=-1)
out = x.float() * cos + rotated * sin
```

For Qwen3-8B validation, RoPE is applied after QK-Norm and before attention:

```text
RMSNorm(q), RMSNorm(k) -> RoPE(theta=1e6) -> attention
```

## Accuracy

RoPE is categorized as an `elementwise` operator in the numerical contract.
Expected comparison behavior:

| Path | Expected dtype | Purpose |
| --- | --- | --- |
| `forward` | Same as `x.dtype` | Candidate dtype behavior. |
| `forward_fp32` | `torch.float32` | Deterministic reference output. |

Batch invariance is expected to be bitwise: applying RoPE to a full batch and then
slicing a row must match applying RoPE to that row alone.

## Tests

```bash
python -m pytest tests/ops/rope/test_rope.py -q
python -m pytest tests/ops/rope/test_pi05_rope.py -q
```

The test covers shape, dtype behavior, HF rotate-half equivalence, `positions`
as `[S]` and `[B, S]`, batch invariance, Qwen3 query/key head shapes, and the
pi0.5 divide-angle/layout contract. The pi0.5 benchmark is:

```bash
python benchmarks/operators/rope/benchmark_pi05_rope.py
```

## Implementation Files

- `rl_engine/reference/rope/rope.py`
- `rl_engine/backends/ascend/rope/rope.py`
- `csrc/ascend/rope_ascend.asc`
- `rl_engine/reference/rope/__init__.py`
- `rl_engine/runtime/registry.py`
- `tests/ops/rope/test_rope.py`
- `tests/ops/rope/test_pi05_rope.py`
- `benchmarks/operators/rope/benchmark_pi05_rope.py`
