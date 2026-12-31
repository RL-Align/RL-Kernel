# GDN Gated RMSNorm

The Gated DeltaNet output norm of Qwen3.8-27B (RFC #954 row 22):

```text
y = ((x * rstd) * w) * silu(gate)        rstd = rsqrt(mean(x^2) + eps)
```

applied per value head: `x` and `gate` are `[rows, head_dim]` (`rows = tokens * 48`,
`head_dim = 128`), `w` is the plain `[head_dim]` weight shared by every head (not
`1 + w`). The next operator is the `6144 -> 5120` `out_proj`, which is the
`gdn_out_proj` shape of [Det GEMM](det-gemm.md).

## Arithmetic contract

- Inputs are widened to FP32 exactly. Every multiply, the row reduction and
  `silu(g) = g / (1 + exp(-g))` (IEEE `expf`, no fast math) run in FP32.
- One cast at the store. The gate is never rounded to the input dtype, and the
  normalized value is not rounded before the weight multiply. This is the arithmetic
  of vLLM's `RMSNormGated` (`norm_before_gate=True`, no group size). The
  HuggingFace module rounds the normalized value to the input dtype before the weight
  multiply; the test reports how often the two differ (`[gated-norm-vs-hf-cast]`).
- Rows are independent and use one fixed reduction tree: a row's output does not depend
  on the number of rows or on its position.
- Backward: `dx` and `dgate` are row-local; per-row FP32 `dweight` contributions are folded
  in ascending row order (`reduce_rows_fp32`). `dweight` is repeatable, ignores zero-gradient
  padding rows anywhere, and follows the row order of the caller.

## Entry points

```python
from rl_engine.backends.cuda.norm.gated_rmsnorm import gated_rmsnorm_cuda, GatedRMSNormCudaOp
from rl_engine.backends.shared.triton.norm.gated_rmsnorm import gated_rmsnorm_triton

y = gated_rmsnorm_cuda(x2d, weight, gate2d)          # strict CUDA path (rl_engine._C)
y = gated_rmsnorm_triton(x2d, weight, gate2d)        # Triton port
```

The CUDA kernels are `rmsnorm_gated_forward` and `rmsnorm_gated_backward` in
`csrc/cuda/norm/rmsnorm.cu`. The Triton port implements the same contract and is held to
the FP32 golden and to its own invariances; CUDA and Triton bits are not equal (reported).

## Validation

```bash
python -m pytest tests/ops/norm/test_gdn_gated_rmsnorm.py -q -s
```
