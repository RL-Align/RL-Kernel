# Two-rounding Q/K RMSNorm

Per-head RMSNorm for Qwen-Image 2.1 Q and K projections. Each 128-wide head normalizes in
FP32, rounds once to BF16, multiplies by the BF16 weight, and rounds again. The arithmetic
matches the `RMSNorm` path of the pinned Diffusers transformer with BF16 weights.

## Entry Point

```python
import torch

from rl_engine.models.qwen_image21.qk_rmsnorm import qk_rmsnorm

q = torch.randn(2, 3, 32, 128, dtype=torch.bfloat16, device="cuda")
weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
q_norm = qk_rmsnorm(q, weight)
```

The shared implementation is `TwoRoundingsOp` in
`rl_engine/backends/shared/triton/norm/rmsnorm.py`; Q and K are separate calls.
The wrapper constructs it with `operator_name="qk_rmsnorm"`, so backward runtime telemetry is
recorded under `qk_rmsnorm` rather than the generic shared `rms_norm` key. A trained weight
records both the normalization input-gradient kernel and the fixed-order FP32 row reduction;
a detached input records only the reduction, and a frozen weight records only the input-gradient
kernel.

`qk_rmsnorm_readback(x, output=...)` and `QKRMSNormMetadata.trace/readback` expose stable
row-03 metadata: operator `qk_rmsnorm`, FP32 working dtype, BF16 input/output dtype,
logical shape `(128,)`, actual tensor architecture, forward/backward kernel IDs,
requested/actual backend, and fallback state. `fallback` is true when the requested backend
is not CUDA/Triton, the input is not a CUDA tensor, or Triton is unavailable; in that case
`actual_backend` is `None` and `fallback_reason` names the failed requirement. The actual
device type is reported rather than hard-coded as CUDA, so a non-CUDA or misplaced tensor is
visible to row 03.

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| CUDA / Triton | `TwoRoundingsOp` via `qk_rmsnorm` | Shared Triton RMSNorm kernels | Supported on CUDA with Triton installed. |
| PyTorch | Not used by the model wrapper | None | No silent fallback; CPU calls raise `RuntimeError`. |

`qk_rmsnorm` validates the final two dimensions `(H, 128)`, BF16 dtype, same CUDA device,
and positive epsilon before launching. Shared model-kernel fixes include 64-bit row offsets,
contiguous strided upstream gradients, and fixed-order FP32 weight-gradient reduction.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[..., H, 128]` | `bfloat16` | `H >= 1`; CUDA; same device as `weight`. |
| `weight` | `[128]` | `bfloat16` | CUDA; same device as `x`. |
| `eps` | scalar | float | Positive; defaults to `1e-6`. |
| Output | Same as `x` | `bfloat16` | Two BF16 roundings. |

Input and weight gradients are BF16; the weight gradient accumulates per-row contributions
in fixed FP32 order before the final cast. Frozen weights skip the weight-gradient reduction.
When the weight is trained, the fixed-order FP32 row reduction is sequential and dominates
training backward for many short rows (about 32 ms at 1,280 tokens and 129 ms at 4,608 tokens
for batch 2 on B200); frozen weights, including LoRA, avoid this cost, while fully trained Q/K
norms in 32 layers add about 8 s per backward at 4,608 tokens.

## Accuracy

The FP64 reference keeps the same two BF16 rounding points. Output, input gradient, and
weight gradient use the `reduction` WS1 tiers, and at most 1% of output elements may differ
from the rounded reference. A one-rounding variant differs on more than 20% of outputs in the
shared regression test. Batch size, token count, head-axis grouping, and padding do not
change a row's bits.

## Tests

```bash
python -m pytest tests/ops/norm/test_rmsnorm_forms.py tests/models/qwen_image21/test_qk_rmsnorm.py -q
```

The GPU tests skip without CUDA and Triton. CPU-only tests cover input validation, the
explicit no-CUDA error, and readback metadata for non-CUDA tensors.

## Known Limitations

- The model wrapper requires CUDA and Triton; it has no CPU fallback.
- Cost per Q/K call is measured in the shared RMSNorm tests; no separate benchmark is included
  in this row.
- Strict-profile row-03 integration uses the exported metadata provider and reports one
  `qk_rmsnorm` readback per Q or K call, with logical shape `(128,)`, FP32 working dtype,
  and one combined kernel ID joining the normalization and weight-multiply parts with `+`.
  Q and K remain two calls per layer; the combined kernel ID is not split into per-kernel
  readbacks.

Adapted from the shared two-rounding RMSNorm of `@abinzzz` (RFC #1476 row 08, PR #1521), with
Qwen-Image 2.1's 128-wide head shape and `1e-6` epsilon.
