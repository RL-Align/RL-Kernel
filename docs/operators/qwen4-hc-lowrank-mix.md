# Qwen4 low-rank hyper-connection mixing

[QW4-13](https://github.com/RL-Align/RL-Kernel/issues/923) covers the rank-256
mix before a Qwen4-35B-A3B sublayer and its four-stream residual write-back.
The mix takes the grouped normalization output from QW4-12.

## Interface

- `qwen4_hc_lowrank_mix(normalized, down_weight, up_weight, *, launch_pdl=False)`
  in `rl_engine.ops.mhc.qwen4_hc` returns `(mixed_input, injection_logits)`.
- `qwen4_hc_write_back(residual, block_output, injection_logits=None, *, alpha=None, launch_pdl=False)`
  returns the updated residual. An absent injection applies unit gain.

Except for FP32 `alpha`, inputs are BF16 matrices on one CPU or NVIDIA CUDA device. The normalized
input and residual are `[T, 8192]`, the sublayer output is `[T, 2048]` and the
up weight is `[8192, 256]`. Down weight rows are the 256 projection rows,
optionally followed by 4 injection rows and 12 zero-filled padding rows. This
matches the plain, packed and padded Qwen4 layouts. The mix returns `[T, 2048]`
and, with injection rows present, raw `[T, 4]` logits.

## Arithmetic and dispatch

Each projection accumulates in FP32 and stores BF16. SiLU sees the rounded
down projection divided by four. The up logits are converted back to FP32 for
sigmoid and a fixed stream-order weighted sum, then averaged and cast to BF16.
Write-back uses `2 * sigmoid(injection_logits / 4)` as the gain and casts the
FP32 fused multiply-add result to BF16. The CPU reference uses software
`fma_f32` for round-to-nearest-even. For parity with QW4-12, compute
`alpha = injection_alpha(injection_logits)` once using
`rl_engine.reference.mhc.qwen4_hc`. Pass this FP32 `[T, 4]` tensor to
`hc_combine_norm` and to standalone write-back via `alpha=alpha`.
Supplying both logits and alpha is an error.

The PyTorch reference lives in `rl_engine.reference.mhc.qwen4_hc` and runs
on CPU. CUDA (SM80+) reuses RL-Kernel's fixed K-order
Triton GEMM and fuses the gate mix and write-back. CUDA supports first-order
gradients. The PDL flag enables programmatic dependent launch on the forward
gate and write-back kernels on NVIDIA SM90 and newer.

Standalone write-back receives a BF16 residual gradient through PyTorch autograd.
A fused combine and normalization can pass its accumulated FP32 residual gradient
of shape `[T, 8192]` directly to `write_back_vjp` in the reference module. The VJP
uses the saved forward gain, returns its gradient in FP32 and casts the
residual and block gradients to BF16 after reduction. Autograd propagates
through the gain computation when the caller supplies logits.

This profile uses the generic vLLM cast points. Transformers eager and
specialized inference kernels can have different intermediate rounding.

Sources [Transformers](https://github.com/huggingface/transformers/blob/08641c5b43aff7e606734299c606e3a62171bc5f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1491-L1519)
and [vLLM](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/ops/hc.py#L93-L198).

## Verification

```bash
python -m pytest -q tests/ops/mhc/test_qwen4_hc_lowrank_mix.py tests/benchmarks/test_benchmark_qwen4_hc.py
python -m benchmarks.operators.mhc.benchmark_qwen4_hc
```

The tests compare forward results and first-order gradients with PyTorch.
They also check exact batch-split and CUDA Graph PDL equality on NVIDIA.

## CUDA Graph latency

The split and fused paths share the same fixed-order CUDA projections and
the same Triton kernel for SiLU and injection extraction. Only the gate mix
differs. The split path uses PyTorch operations and the fused path uses a
Triton kernel. F/B measures the full mix forward and backward in microseconds
per call. Backward reuses a prepared autograd graph. Write-back measures
forward only, with the same precomputed FP32 alpha on both paths.

Each run warms up every graph with five untimed replays and synchronizes the
stream before timing. The starting variant rotates over 30 trials so each
variant occupies each position equally often. Each replay makes eight calls.
The table reports the median of five runs, each using the median per-call
latency across its trials, on a shared RTX 5080 (SM120, WSL2, PyTorch
2.9.1+cu128, Triton 3.5.1).

| Tokens | PyTorch mix F/B | Split gate F/B | Fused gate F/B | Write-back PyTorch / fused |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36.9 / 54.2 | 47.6 / 59.1 | 25.3 / 32.7 | 5.8 / 3.3 |
| 8 | 41.7 / 60.7 | 50.6 / 61.6 | 25.6 / 34.8 | 6.0 / 1.5 |
| 32 | 41.7 / 64.6 | 51.6 / 64.8 | 26.1 / 36.5 | 7.0 / 1.6 |
| 256 | 89.1 / 143.9 | 84.9 / 132.2 | 38.6 / 72.6 | 22.1 / 3.4 |
| 1024 | 308.0 / 566.4 | 291.8 / 539.7 | 127.7 / 314.7 | 151.2 / 13.6 |

On these synthetic inputs (seed 26), the two CUDA paths produced bitwise
identical injection logits. The largest absolute difference in the BF16
mixed output was about 0.00195 across the five token counts. The timing
comparison covers the full mix with each gate implementation.
