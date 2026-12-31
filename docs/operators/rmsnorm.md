# RMSNorm

RMSNorm normalizes each row of activations by its root-mean-square statistic and
applies a per-hidden-dimension weight. It is used by Qwen-family transformer blocks
and by QK-Norm; the Ascend backend implements the batch-invariant forward and
backward contract on NPU.

## Summary

The Ascend C implementation moves the forward `rstd` reduction and the backward
`dgamma` fold onto the NPU while preserving the reference FP32 arithmetic order.
A row's `rstd` and `dx` depend only on the hidden dimension `H`, never on batch
size, row position, or block assignment. The backward `dgamma` fold assigns each
output column to one block and folds rows in ascending order into a private FP32
accumulator, so `dw` is invariant to batch size and chunking.

## Entry Point

```python
from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

op = RMSNormAscendOp()
y = op(x, weight, eps=1e-6)
reference = NativeRMSNormOp()(x, weight, eps=1e-6)
```

The registry exposes the operator as `rms_norm` (`kernel_registry.get_op("rms_norm")`).
Canonical chunked accumulation callers can use
`rl_engine.ops.norm.canonical_rmsnorm.canonical_ascend_rmsnorm`.

## Backends

| Backend | Wrapper | Native symbol | Notes |
| --- | --- | --- | --- |
| PyTorch native | `NativeRMSNormOp` | None | Portable reference; FP32 row reduction with adjacent-pair sum. |
| CUDA | `RMSNormCudaOp` | `_C.rmsnorm_forward` / `_C.rmsnorm_backward_dx` | FP32 row-contribution fold on CUDA. |
| Triton | `RMSNormTritonOp` | Triton JIT kernels | CUDA/ROCm candidate. |
| Ascend C | `RMSNormAscendOp` | `_C_npu.rmsnorm_ascend`, `_C_npu.rmsnorm_ascend_forward_fused`, `_C_npu.rmsnorm_ascend_backward_fused`, `_C_npu.rmsnorm_ascend_backward` | Batch-invariant forward and fused/row backward for FP32/BF16/FP16. |

On NPU the registry prefers `RMSNormAscendOp` and falls back to `NativeRMSNormOp`
when the extension or required symbols are unavailable.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[*lead, H]` | `float32`, `bfloat16`, `float16` | Non-empty last dimension (`H > 0`). Rows may be zero (`lead` may contain zero). |
| `weight` | `[H]` | Same as `x` | A contiguous copy is materialized by the Ascend entry points when needed. |
| `eps` | scalar | Python float | Defaults to `1e-6`; forwarded to the rstd computation. |
| Output | `[*lead, H]` | Same as `x` | `y = x * rstd * weight`, rounded once to the input dtype. |

`rmsnorm_ascend_forward_fused` returns both `y` and the FP32 per-row `rstd` in one
kernel pass for the supported power-of-two hidden sizes. Other widths use the
host-rstd forward path with the same FP32 reference reduction. Backward saves the
original input (for differentiable `create_graph=True` recomputation) and reuses
the saved FP32 `rstd` for ordinary first-order backward.

## Numerical Contract

Reference arithmetic in `rl_engine/reference/norm/rms_norm.py` is

```text
sq     = x.float().pow(2)
rstd   = rsqrt(sum_over_H(sq) / H + eps)
y      = (x.float() * rstd * weight.float()).to(x.dtype)
dx     = rstd * (dy * weight) - x * (rstd**3 / H) * sum_over_H(dy * weight * x)
dw     = sum_rows(dy * x * rstd)
```

The shape-invariant reduction splits the row sum into 32-wide chunks and folds them
in a fixed adjacent-pair FP32 tree. Forward and backward Ascend C kernels reproduce
that order (64-element FP32 groups for the backward row dot product, folded with the
same tree) so raw-bit parity with the portable reference is maintained for supported
hidden sizes.

## Wide Hidden Sizes and Empty Batches

The fused backward kernel folds `dgamma` inside a 144 KiB UB budget. `_fold_ub_fits`
mirrors the C++ fold-plan constants and routes over-budget non-empty rows to the
row-contribution path instead of raising. Empty batches (`N == 0`) are an explicit
early exit in the C++ entry points: they return an empty `dx` and zero `dw` before
fold-plan or UB-budget validation, so any hidden width is accepted at `N == 0`.
Zero-width hidden inputs (`H == 0`) are rejected with `ValueError`.

## Tests

```bash
python -m pytest tests/ops/norm/test_rms_norm.py -q
python -m pytest tests/backends/ascend/test_ascend_rmsnorm_backward_fused.py -q
python -m pytest tests/backends/ascend/test_ascend_rmsnorm_backward_partition.py -q
```

The Ascend suites cover forward/backward bitwise parity with the portable reference
(`H=128/256/2048` and unaligned widths), chunked/permuted batch invariance,
double-backward dependencies, keyword bindings, fold-budget boundaries, empty
batches, and the zero-row/wide-hidden early-exit contract.

## Implementation Files

- `rl_engine/backends/ascend/norm/rmsnorm.py` — Ascend wrapper and autograd bridge
- `csrc/ascend/rmsnorm_ascend.asc` — Ascend C kernels and host bindings
- `rl_engine/ops/norm/canonical_rmsnorm.py` — canonical chunked row-fold path
- `rl_engine/reference/norm/rms_norm.py` — portable reference and shape-invariant rstd
- `tests/backends/ascend/test_ascend_rmsnorm_backward_fused.py`
- `tests/backends/ascend/test_ascend_rmsnorm_backward_partition.py`
- `tests/ops/norm/test_rms_norm.py`
