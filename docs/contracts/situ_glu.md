# SiTU-GLU strict activation contract

This contract covers [RFC #924][rfc] work item 23 (`situ_glu_activation`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. The pinned
config sets:

- `hidden_act = "situ"`
- `activation_situ_beta = 4.0`
- `activation_situ_linear_beta = 25.0`
- `moe_intermediate_size = 3072`
- `intermediate_size = 33792`

The intermediate size is 4224 per rank at TP8. This contract qualifies single-GPU CUDA
kernels on H100 (sm_90). It does not cover ROCm, MXFP8 quantization of the output,
or the expert GEMMs.

## Definition

`x` is `[..., 2 * I]`, with the gate first: `g = x[..., :I]`, `u = x[..., I:]`.

```text
out = beta * tanh(g / beta) * sigmoid(g) * up(u) * w[row]
up(u) = linear_beta * tanh(u / linear_beta)     (u itself when linear_beta is None)
```

`w` is an optional FP32 per-row routing weight. It is used by the routed-expert
variant, which applies the router probability inside the activation. The
output has the dtype of `x`. The gradients `dx` are in the dtype of `x`, and `dw`
is FP32.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.ops.activation.situ_glu.situ_glu(x, *, beta, linear_beta, routing_weights=None, impl="cuda")` | Strict op with autograd |
| `situ_glu_reference(x, beta, linear_beta, routing_weights=None, dtype=torch.float64)` | PyTorch reference |
| `kimi_k31_situ_params(text_config)` | Reads `(beta, linear_beta)` from the pinned config; rejects `hidden_act != "situ"` |
| `SITU_PROFILES` | `{"cuda": "situ-glu-cuda-v1", "triton": "situ-glu-triton-v1"}` |

These inputs raise `ValueError` instead of falling back:

- a non-finite or non-positive `beta` or `linear_beta`
- an unknown impl
- an FP64 or other unsupported dtype
- an odd or zero last dimension
- a non-contiguous input
- a CPU tensor or a ROCm build
- routing weights that are not FP32 `[rows]` on the same device

## Frozen arithmetic

Both profiles compute in FP32, strictly left to right, with every division
round-to-nearest (`__fdiv_rn` / `tl.div_rn`). There is no FMA contraction: CUDA
uses explicit `__fmul_rn` / `__fadd_rn`, and Triton sets `enable_fp_fusion=False`.
`tanh` and `exp` are the accurate libm / libdevice routines. The CUDA file
refuses `--use_fast_math`.

```text
tg = tanh(g / beta);  a = beta * tg;  s = 1 / (1 + exp(-g));  p = a * s
tu = tanh(u / lb);    U = lb * tu            (U = u without linear beta)
out = (p * U) * w
backward (recomputed, no saved activations besides x):
  dpdg = (1 - tg*tg) * s + p * (1 - s)
  dg = ((dout * w) * U) * dpdg
  du = ((dout * w) * p) * (1 - tu*tu)
  dw = sum_c (dout * p) * U
```

The forward and backward of each element are pure functions of that element. The
only reduction is `dw`, one per row, and its order is fixed:

- **`situ-glu-cuda-v1`:** one block of 256 threads per row. With `VEC = 8` when
  `I % 8 == 0` and 1 otherwise:
  - Thread `t` sums its column groups `t, t+256, ...` in ascending order.
  - Within a group, it sums the `VEC` columns in ascending order.
  - A shared-memory tree with strides 128, 64, ..., 1 then combines the 256
    thread sums.

  The order depends only on `I`. Pointer alignment only selects 16-byte vector
  or scalar memory instructions, and a test checks that misaligned storage gives
  identical bits.
- **`situ-glu-triton-v1`:** one program per row. A `[1024]` FP32 accumulator adds
  column tiles in ascending order, then a single `tl.sum` finishes the row.

The two profiles agree bit for bit on `out` and `dx` in the benchmark. Their `dw`
differs in the last bits because the reduction trees differ. Each profile is
reported by name, and neither is claimed to equal the other.

## Guarantees and tests

`tests/ops/activation/test_situ_glu.py` has 200 GPU cases, both impls:

- **Forward accuracy vs FP64:**
  - FP32: rel L2 < 1e-6.
  - bf16: ≥ 99.9% of elements equal to the correctly rounded FP64 result, and
    the rest within 1 ulp.
- **Backward accuracy vs FP64 autograd:** `dx` rel < 1e-5 for FP32 and < 1e-2
  for bf16; `dw` rel < 1e-5.
- **Bitwise batch invariance:** `out`, `dx` and `dw` for a row alone, or for any
  sub-batch, are bitwise equal to the full batch.
- **Run-to-run determinism:** repeated runs give bitwise-identical `dw`.
- **Saturation:** with |x| up to 200, all outputs are finite and still match FP64.
- **Bitwise alignment independence:** a misaligned storage offset gives the same
  bits.
- **Shape coverage:** I = 3072, 4224 and 1001 (the scalar path); routing weights on
  and off; linear beta on and off; bf16 and FP32.

`tests/ops/activation/test_situ_glu_contract.py` has 14 CPU cases: the pinned
config, the rejections and the reference.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
