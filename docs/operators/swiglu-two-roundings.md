# SwiGLU with Two BF16 Roundings

`swiglu_two_roundings` computes `SiLU(gate) * up` with two BF16 roundings. It rounds
the SiLU output before multiplication and rounds the product again.

The existing [SwiGLU](activation.md) rounds only the product. Both implementations
can pass the same numerical tolerance checks but produce different BF16 values.

The activation supports different intermediate widths. The Qwen-Image 2.1 FFN
combines it with three bias-free `token_linear` projections.

## Entry Point

```python
import torch

from rl_engine.backends.cuda.activation.swiglu_two_roundings import swiglu_two_roundings

gate = torch.randn(32, 12288, device="cuda", dtype=torch.bfloat16)
up = torch.randn_like(gate)

h = swiglu_two_roundings(gate, up, width=12288)
print(h.shape, h.dtype)  # torch.Size([32, 12288]) torch.bfloat16
```

The activation infers the width from the last dimension. If you specify `width`,
the operator checks it against that dimension.

The Qwen-Image 2.1 FFN uses separate gate, input, and output projections.

```python
from rl_engine.models.qwen_image21.swiglu_ffn import swiglu_ffn

y = swiglu_ffn(x, gate_weight, proj_weight, out_weight, backend="triton")
```

## Backends

| Function | Backend | Without CUDA |
| --- | --- | --- |
| `swiglu_two_roundings` | Triton | No fallback |
| `swiglu_ffn` | `token_linear` (Triton or Quack) and Triton SwiGLU | No fallback |

The FFN uses Triton by default. On SM90 and SM100, `backend="quack"` selects
Quack for all three linear projections. The activation still uses Triton.

## Tensor Contract

| Function | Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- | --- |
| `swiglu_two_roundings` | `gate`, `up` | `[..., width]` | BF16 | Same shape, nonempty |
| | output | `[..., width]` | BF16 | Same shape as `gate` |
| `swiglu_ffn` | `x` | `[..., 4096]` | BF16 | Nonempty, at least two dimensions |
| | `gate_weight`, `proj_weight` | `[12288, 4096]` | BF16 | |
| | `out_weight` | `[4096, 12288]` | BF16 | |
| | output | `[..., 4096]` | BF16 | Same shape as `x` |

All tensors in a call must reside on the same NVIDIA GPU. The activation copies
non-contiguous inputs into contiguous tensors.

An invalid dtype raises `TypeError`. An invalid shape or a mismatch between
`width` and the last dimension raises `ValueError`.

## Accuracy

The forward pass computes both operations in one Triton kernel.

```text
a = BF16(SiLU(gate))
h = BF16(a * up)
```

The backward pass recomputes `a` and preserves the BF16 rounding before the
SiLU derivative.

```text
da    = BF16(dh * up)
dgate = BF16(da * SiLU'(gate))
dup   = BF16(dh * a)
```

The FFN rounds the input gradient of each projection separately before
autograd adds the two gradients.

The tests use an FP64 reference with the same BF16 rounding points and apply
the WS1 numerical tolerances.

| Operator | Forward atol / rtol | Backward atol / rtol |
| --- | --- | --- |
| SwiGLU (elementwise) | 0.02 / 0.016 | 0.02 / 0.016 |
| FFN (reduction) | 0.05 / 0.02 | 0.1 / 0.02 |

- At most 1% of the elements may differ from the reference after conversion
  to BF16. Each comparison uses at least 10,000 elements. This check covers
  the activation output and both activation gradients.
- Omitting the rounding after SiLU or the rounding of `dh * up` must fail
  the corresponding mismatch check.
- The FFN tests check the output, the input gradient, and all three weight
  gradients.
- Within each backend, repeated runs must produce identical bits. A single
  row and a subset of rows must preserve the output and input gradient of
  the corresponding rows in the full batch.

## Tests

```bash
python -m pytest -q tests/ops/activation/test_swiglu_two_roundings.py \
  tests/models/qwen_image21/test_swiglu_ffn.py

python tools/validation/operators/check_operator.py \
  --op swiglu_two_roundings --candidate cuda --device cuda \
  --dtype bf16 --batch 1 --seq 1024 --check-grad
```

The CPU tests check the reference calculations, FFN assembly, and input
validation. The CUDA tests also check numerical accuracy, bitwise
reproducibility, non-contiguous inputs, and launcher reuse across CUDA streams.

The benchmark compares the activation and the full FFN with eager PyTorch
at 1,024 and 4,096 rows. It measures forward and forward with backward,
including peak memory allocation.

```bash
python -m benchmarks.operators.activation.benchmark_qwen_image21_swiglu_ffn
```

Each round includes five warmup calls and 20 timed calls. The benchmark
reports the median of three round medians for latency and the maximum
across rounds for peak memory. Add `--quack` to include the Quack backend.
