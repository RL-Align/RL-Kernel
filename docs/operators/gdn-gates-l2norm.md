# GDN Gates and Q/K L2 Norm

The FP32 gates and the Q/K L2 norm of Qwen3.8-27B Gated DeltaNet (RFC #954 row 19): 16 q/k
heads, 48 value heads, head dim 128. Forward only; the backward is row 21.

```python
from rl_engine.backends.cuda.linear_attn.gates_l2norm import gdn_gates_l2norm_cuda

q, k, g, beta = gdn_gates_l2norm_cuda(
    mixed_qkv,            # [T, 10240] q|k|v after the conv
    a, b,                 # [T, 48] in the dtype of mixed_qkv
    A_log, dt_bias,       # [48], FP32 / BF16 / FP16 (widened exactly)
    num_k_heads=16, head_dim=128, scale=128 ** -0.5,
)
# q, k: FP32 [T, 16, 128] (q normalized and times scale, k normalized); g, beta: FP32 [T, 48]
```

## Pinned arithmetic (the executable specification of this row)

Every operation is an explicit IEEE round-to-nearest FP32 operation (no FMA contraction, no fast
math), and one warp owns one row, so a row's bits do not depend on the batch or on the call entry.

- **L2 norm** of a length-K row: lane `j` of 32 left-folds `x[j]^2, x[j+32]^2, ...`; the 32 partial
  sums combine by the xor butterfly 16, 8, 4, 2, 1; `y = x / sqrt(sum + 1e-6)`; `q` is then multiplied
  by `scale`. Outputs stay FP32.
- **softplus form:** `softplus20(x) = x` for `x > 20`, else `log1p(exp(x))`. This is the form of
  `docs/contracts/gdn.md`; the `log(1 + exp(x))` form gives `0` instead of `2.06e-9` at `x = -20`.
- `g = (-exp(A_log)) * softplus20(a + dt_bias)`, `beta = 1 / (1 + exp(-b))`.

The reduction tree differs from the CPU reference (`R32`, 32-wide chunks summed by PyTorch), so the
bits differ from it; the test reports how often. The Triton port
(`backends/shared/triton/linear_attn/gates_l2norm.py`) implements the same contract. Its L2 norm uses the
declared fold with explicit round-to-nearest operations, so `q` and `k` equal the specification bit for
bit; `exp` and `log1p` of the gates may differ in the last bit, so `g` and `beta` are held to the FP32
golden and their own invariances, not to CUDA bits. The Triton port needs a power-of-two `head_dim`;
the CUDA kernel takes any multiple of 32.

The difference from the native pinned-vLLM gate and L2 providers is not measured yet; the comparison above
is against the CPU reference.

## Validation

```bash
python -m pytest tests/ops/linear_attn/test_gdn_gates_l2norm.py -q -s
```
