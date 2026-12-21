# Gemma RMSNorm

## Summary

Gemma-4-31B applies `Gemma4RMSNorm` to the input and the output of both attention and the
MLP in each of its 60 layers, and once more before the LM head: 241 norms over
`hidden = 5376` with `eps = 1e-6`. These are the block and final norms requested in
[WS1 issue #415](https://github.com/RL-Align/RL-Kernel/issues/415) (`gemma_rmsnorm`).

They run on the shared `rms_norm` operators. No Gemma-specific kernel exists, because the
shared kernels already use the Gemma cast order:

$$
r = \operatorname{rsqrt}\left(\frac{1}{H}\sum_{j} x_j^2 + \epsilon\right),
\qquad
y_j = \operatorname{round}_{\text{dtype}(x)}\big((x_j \cdot r) \cdot w_j\big)
$$

Everything inside the rounding is fp32: the weight multiplies in fp32 and the result is
rounded once, as in HF (`(normed * weight.float()).type_as(x)`). The
[WS1 precision standard](../contracts/ws1-numerical-precision-standard.md) calls this the
kernel order (§9.6); for Gemma 4 it is also the order of the training-side framework. The
weight is a plain scale, not the `1 + weight` of Gemma 1 to 3.

On CUDA, vLLM 0.30 reaches these norms through three implementations. `native`, the
default when the model is compiled with Inductor, rounds the normalized row to the weight
dtype **before** the weight multiply; with a non-unit weight that changes about a quarter
of the bf16 output elements by one ulp. `vllm_c` and the `VLLM_BATCH_INVARIANT` kernel
multiply in fp32 as HF does, and so does `F.rms_norm`, which the strict vLLM runtime in
this repository binds today. Those differ from HF and from the kernels here in a few
elements per million, through `rstd`. On CUDA no two of these paths are bitwise equal, so
training and rollout have to bind the same operator. ROCm adds a fourth vLLM
implementation, `aiter`, which has not been measured.

The per-head `q_norm` / `k_norm` / `v_norm` belong to `qk_rmsnorm_d256_d512` and are not
covered here.

## Entry Point

```python
import torch
from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp

hidden = torch.randn(2, 16, 5376, device="cuda", dtype=torch.bfloat16)
weight = torch.ones(5376, device="cuda", dtype=torch.bfloat16, requires_grad=True)
normed = RMSNormCudaOp()(hidden, weight, eps=1e-6)  # [2, 16, 5376], bf16
```

`RMSNormTritonOp` in `rl_engine.backends.shared.triton.norm.rmsnorm` and `NativeRMSNormOp`
in `rl_engine.reference.norm.rms_norm` take the same arguments. The native op also exposes
`forward_fp32`, the WS1 golden path. The Gemma operator trace gives every one of these
nodes the kind `rms_norm`, the name of the `operator_specs` entry.

## Backends and Dispatch

| Candidate | Implementation | Sum-of-squares order | Validation status |
| --- | --- | --- | --- |
| `cuda` | `csrc/cuda/norm/rmsnorm.cu`, one block per row | 512 lanes, lane `t` adds columns `t, t + 512, ...` in ascending order; then a pairwise tree over the lanes | A100 validated |
| `triton` | shared Triton kernel, one program per row | `tl.sum` over 8192 masked lanes | A100 validated, Triton 3.7.1 |
| `pytorch` | `NativeRMSNormOp` | 168 chunks of 32 columns, then the chunk sums | CPU and A100 |

Both GPU kernels add the squares in fp32 and compute `rstd = rsqrt(sum / hidden + eps)`
with a correctly rounded fp32 division. On NVIDIA both fuse each square into the running
sum, `fma(x, x, acc)`. For AMD targets Triton fuses with fp32 input and not with bf16
(compiled for gfx942, gfx950 and gfx90a, not run). The two kernels are bitwise equal on a
row where every partial sum of squares is exact. On other rows the two reduction trees can
round the sum differently, in about one random row in five at 4096 and at 5376 on the
A100.

The Triton forward kernel divides with `tl.div_rn`, because Triton compiles `/` on NVIDIA
to `div.full.f32`, which is not correctly rounded. The two divisions agree bit for bit when
`hidden` is a power of two, as in Qwen3-8B. At 5376 `div.full.f32` moves `rstd` by one fp32
ulp in about a quarter of random rows. The backward kernel keeps `/`: `grad_x` is held to the
gradient tolerance, not to a bitwise formula, and `tl.div_rn` on every element costs the
bf16 backward kernel about a third more at 5376.

`NativeRMSNormOp` divides by a Python scalar, which PyTorch on CUDA evaluates as a multiply
by `1 / hidden`. On CUDA that puts its `rstd` one ulp away from the kernels' in about one
row in ten at 5376, on rows with exact partial sums.

`rmsnorm.cu` is also compiled for ROCm, and the Triton kernel has no NVIDIA-only code.
Neither has been run on ROCm.

`kernel_registry.get_op("rms_norm")` returns the PyTorch reference on CUDA and ROCm (#747
changes the CUDA entry), so a strict caller constructs the operator directly.

## Tensor and Precision Contract

| Value | Shape | Dtype | Behavior |
| --- | --- | --- | --- |
| `x` | `[..., hidden]` | FP16 / BF16 / FP32 | Flattened to `[rows, hidden]`; copied if non-contiguous |
| `weight` | `[hidden]` | FP16 / BF16 / FP32 | Upcast to fp32 before the multiply |
| `eps` | scalar | Python float | Added in fp32 inside the square root |
| Output | `x.shape` | `x.dtype` | `cast((fp32(x) * rstd) * fp32(weight))` |
| `grad_x` | `x.shape` | `x.dtype` | Row-local: `cast(rstd * g * w - x * rstd^3 * sum(g * w * x) / hidden)` |
| `grad_weight` | `[hidden]` | weight dtype | `cast(sum_rows fp32(g * x * rstd))`, rows added in ascending order |

The two gradient rows give the value, not the association: the CUDA and Triton kernels
group the products differently, and each is compared with the fp32 golden.

Given the `rstd` a kernel computed, its output equals
`(x.float() * rstd.unsqueeze(-1) * weight.float()).to(x.dtype)` bit for bit for all three
dtypes, which is HF's weight multiply and final cast.

For `rstd` HF has no single value to match: `Gemma4RMSNorm` takes its mean with
`torch.mean`, whose addition order is private to PyTorch and differs between devices, and
on CUDA PyTorch multiplies by `1 / hidden` where the kernels divide. On random rows either
kernel's `rstd` is within two fp32 ulp of the CUDA eager value. After the final rounding
that moves a few bf16 elements per million, each by one ulp and each in a row whose `rstd`
differs. HF itself moves about as many between CPU and CUDA.

`torch.pow(v, -0.5)`, which HF uses, agrees bit for bit with `torch.rsqrt(v)` on CPU and
on CUDA.

One call takes at most `INT_MAX` elements, 399,457 rows at `hidden = 5376`, because both
GPU kernels compute row offsets in int32. A larger input is rejected before launch, in
forward and in backward.

## Accuracy and Invariance

`NativeRMSNormOp` is compared bit for bit with the literal HF expression on inputs where
every partial sum of squares is exact in fp32, so that neither the reduction order nor
fusing changes the sum. On the same inputs both GPU kernels are checked for the bitwise
epilogue above, and their `rstd` must equal `rsqrt(sum / hidden + eps)` exactly.

`check_operator --check-grad` compares each candidate with the fp32 golden at
`hidden = 5376` under the `reduction` rows of
`rl_engine/contracts/profiles/precision/ws1.json`.

Forward and `grad_x` pass `check_forward_invariance` and `check_gradient_invariance` at
`hidden = 5376` with zero tolerance for chunking, permutation and left or right padding,
for both GPU candidates: each row is reduced by one block or program, so its value does
not depend on the other rows. For `grad_weight` the gate does not use the autograd result:
it takes the per-row contributions from `parameter_vjp_contributions_fp32` and adds them in
logical-token order. The `weight.grad` that autograd returns is a left fold over the
physical rows and changes with their order.

## Tests

```bash
python -m pytest tests/ops/norm/test_gemma_rms_norm.py -v -rs
python -m pytest tests/validation/operators/test_ws1_gtest_gpu.py -k gemma_hidden -v
python tools/validation/operators/check_operator.py --op rms_norm --candidate cuda \
  --device cuda --dtype bf16 --batch 2 --seq 16 --normalized-dim 5376 --check-grad
python tools/validation/operators/check_gradient_invariance.py --op rms_norm \
  --candidate cuda --backend-profile cuda_bf16 --hidden 5376
```

## Benchmark

```bash
python benchmarks/operators/norm/benchmark_rmsnorm.py --T 2048 --H 5376 --forward-only
python benchmarks/operators/norm/benchmark_rmsnorm.py --T 2048 --H 5376
```

A100, PyTorch 2.13.0+cu130, bf16, `hidden = 5376`, milliseconds per call:

| Rows | Mode | PyTorch reference | Triton | CUDA |
| ---: | --- | ---: | ---: | ---: |
| 1 | forward | 0.169 | 0.069 | 0.050 |
| 2048 | forward | 0.508 | 0.069 | 0.081 |
| 32768 | forward | 6.608 | 0.516 | 0.858 |
| 1 | forward + backward | 0.734 | 0.415 | 0.393 |
| 2048 | forward + backward | 1.322 | 1.092 | 1.491 |
| 32768 | forward + backward | 19.134 | 17.300 | 22.990 |

The reference column is `NativeRMSNormOp.forward`, the fixed-order reference with bf16
input and output. `F.rms_norm`, whose order is not pinned, takes about 0.7 ms forward and
2.6 ms forward + backward at 32768 rows.

## Known Limitations

- `grad_weight` materializes the fp32 `[rows, hidden]` contributions and folds them
  serially. At 32768 rows the fold is 15 ms of the 23 ms CUDA forward + backward, with
  3.2 GB of transient memory. On ROCm the fold is a Python loop over rows.
- The Triton reduction tree is the one the Triton compiler generates. It is fixed for a
  Triton build, not written out by hand.
- The Triton kernels take the row count as a compile-time constant, so each new row count
  compiles once, about 0.2 s on the A100.
- Norms without a weight (`with_scale=False`, Gemma's `v_norm`) are not supported.
- ROCm hardware validation is pending.

## Implementation Files

- `rl_engine/reference/norm/rms_norm.py`
- `rl_engine/backends/cuda/norm/rmsnorm.py`, `csrc/cuda/norm/rmsnorm.cu`,
  `csrc/bindings/ops.cpp`
- `rl_engine/backends/shared/triton/norm/rmsnorm.py`
- `rl_engine/validation/operators/operator_specs.py` (`rms_norm`)
- `tests/ops/norm/test_gemma_rms_norm.py`
- `tests/validation/operators/test_ws1_gtest_gpu.py`
- `benchmarks/operators/norm/benchmark_rmsnorm.py`
