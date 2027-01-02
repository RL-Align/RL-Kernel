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
- Reduction tree, for `sum(x * x)` in the forward and `sum(((dy * silu(gate)) * w) * x)` in the
  backward: `N` lanes with `N` = 64, 128, 256 or 512 (the first one `>= head_dim`, at most 512).
  Lane `j` left-folds columns `j, j + N, j + 2N, ...` starting from zero, then the partial sums
  are combined by `s[i] += s[i + stride]` for `stride = N/2, N/4, ..., 1`. At `head_dim = 128`
  every lane holds one product, so only the halving steps `64, 32, ..., 1` remain.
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
`csrc/cuda/norm/rmsnorm.cu`. The Triton port implements the same contract, with the reduction
tree above as an explicit fold, and is held to the FP32 golden and to its own invariances. The
reductions equal an independent CPU fold bit for bit, and so does the forward when `silu(gate)`
is exact. For other gates the FP32 outputs differ from CUDA in the last bits (reported):
`silu` uses `tl.exp` and Triton's division instead of `expf` and the IEEE division, and the
backward also depends on FMA contraction (next section).

## Open item: FMA contraction in the backward

The CUDA backward uses plain `*`, `+` and `-`, so the compiler may contract them. This is
repeatable for one build, but the source does not pin it: `r * dyg * w - x * coeff` in `dx` and
`1 + g * (1 - s)` in `dgate` can each be compiled with or without a fused multiply-add. The
reductions at `head_dim = 128` are not affected, because every lane holds one product.

## Validation

```bash
python -m pytest tests/ops/norm/test_gdn_gated_rmsnorm.py -q -s
```
