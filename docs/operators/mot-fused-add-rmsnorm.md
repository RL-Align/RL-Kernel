# BAGEL MoT fused add RMSNorm

## Summary

The BAGEL-7B-MoT decoder adds an attention or MLP update to the residual stream
and applies a separate RMSNorm scale to each modality. Text and image markers
use the understanding (`und`) weight. VAE latent rows use the generation (`gen`)
weight. The same operator handles the final norm and a norm without an update.
This is the packed BF16 profile for [issue #435](https://github.com/RL-Align/RL-Kernel/issues/435).

## Entry point

```python
import torch
from rl_engine.ops.norm import MotRMSNormRoutes, mot_fused_add_rmsnorm

kw = dict(device="cuda", dtype=torch.bfloat16)
x = torch.randn(5, 3584, **kw, requires_grad=True)
residual = torch.randn_like(x)
und_weight = torch.ones(3584, **kw)  # frozen in phase A
gen_weight = torch.ones(3584, **kw, requires_grad=True)
und = torch.tensor([0, 1, 4], device="cuda")
gen = torch.tensor([2, 3], device="cuda")
routes = MotRMSNormRoutes(und, gen)
y, updated = mot_fused_add_rmsnorm(x, residual, und_weight, gen_weight, routes=routes)
y.float().sum().backward()

# The final norm can reuse the same routes when row assignments are unchanged.
final, _ = mot_fused_add_rmsnorm(updated.detach(), None, und_weight, gen_weight, routes=routes)
```

## Tensor contract

| Argument | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `x` | `[T, 3584]` | BF16 | Update, or the input stream when residual is absent |
| `residual` | `[T, 3584]` or `None` | BF16 | Existing stream |
| `und_weight`, `gen_weight` | each `[3584]` | BF16 | Per-expert scales for this norm |
| `und_indices`, `gen_indices` | `[U]`, `[G]` | int32 or int64 | Ordered physical row IDs, `U + G = T` |
| `eps` | scalar | float | Fixed at `1e-6` |
| `y`, `updated` | each `[T, 3584]` | BF16 | Scaled norm and the updated stream, in input row order |

Use one device for all tensors. Strided tensors are accepted and made contiguous
for the kernels. The outputs use fresh storage. Either expert may be empty,
including an entirely empty pack. Index sets must be disjoint and cover
`[0, T)` exactly. Within each expert, keep the original logical order when
remapping row IDs after repacking.

The public operator, eager baseline and FP64 reference all accept either
`und_indices` and `gen_indices` or a `routes=` snapshot. Passing the two tensors
builds a snapshot on every call, copying and sorting the indices to validate
the partition and synchronizing with the host.

Build `MotRMSNormRoutes` once per pack before the decoder loop and outside
CUDA graph capture. Pass `routes=routes` to each layer and rebuild the snapshot
when row assignments change.

## Backends and dispatch

The registry selects `MotFusedAddRMSNormTritonOp` from the shared Triton backend
for CUDA SM80+ and ROCm gfx942. Unsupported profiles fail explicitly. The eager
implementation and FP64 oracle in `rl_engine.reference.norm.mot_fused_add_rmsnorm`
are explicit validation paths. Neither is a runtime fallback.

## Accuracy

The cast order follows the [BAGEL Qwen2 RMSNorm](https://github.com/ByteDance-Seed/Bagel/blob/main/modeling/qwen2/modeling_qwen2.py)
weight multiplication for BF16 activations and scales.

| Stage | Precision and order |
| --- | --- |
| Updated stream `u` | FP32 addition rounded to BF16, or an exact copy of `x` |
| Inverse RMS `s` | FP32 `1 / sqrt(sum(u²) / 3584 + eps)` with a fixed 4096-lane zero-padded reduction |
| Normalized value `v` | FP32 `u * s` |
| Output | Round `v` to BF16, multiply by the selected weight in FP32, round to BF16 |
| Input and residual gradients | For `g = dy * weight`, compute `du + s * (g - v * mean(v * g))` in FP32 and store BF16 |
| Scale gradients | Sum `dy * bf16(v)` in FP32 in 32-row expert-local tiles, merge tiles in increasing order and store BF16 |

The two output gradients are independent. A missing upstream contributes zero.
Frozen weights skip their reductions while their rows still receive input gradients.
Each activation row uses one program with four warps. No atomics or autotuning
participate in the reduction. Repacking preserves the bytes of corresponding rows
and their gradients within a fixed device and compiler profile. A scale gradient
is compared only when its ordered contributing rows and upstream values are unchanged.

The independent oracle selects per-row scales with a dense mask and evaluates
the formulas in FP64, preserving each BF16 forward rounding point with a
straight-through derivative. The dedicated tests use FP64 leaves for the VJP.
WS1 BF16 reduction tolerances are read from the shared numerical contract
(forward `atol=0.05`, gradient `atol=0.1`, both `rtol=0.02`). Invariance checks
compare the underlying BF16 bits, including signed zero.

## Tests and performance

Run from the repository root on the target GPU.

```bash
python -m pytest -q tests/ops/norm/test_mot_fused_add_rmsnorm.py
python scripts/check_operator.py --op mot_fused_add_rmsnorm --candidate triton --device cuda --dtype bf16 --check-grad
python -m benchmarks.operators.norm.benchmark_mot_fused_add_rmsnorm
python -m benchmarks.operators.norm.benchmark_mot_fused_add_rmsnorm --train-und
```

The default benchmark uses 128 prompt tokens, two image markers and 256, 1024
or 4096 latents with frozen understanding weights. Both implementations reuse
the same validated routes. The benchmark checks both forward paths and the
Triton VJP against FP64 before timing. It reports median GPU event time and
incremental peak allocated MiB for inference and training after warmup.
The eager baseline gathers each expert, runs the native RMSNorm expression,
and scatters back to the pack.

### Single-device measurements

#### NVIDIA L4

On 2026-12-18, all 36 focused tests and all six output and gradient comparisons
in the shared checker passed on an NVIDIA L4 with PyTorch 2.14.1+cu130, CUDA 13.0
and Triton 3.8.0. Both forward outputs matched the reference exactly in the
checker's 32-row case. The largest absolute gradient difference in that case
was 0.00390625. The dedicated tests also compare against FP64 gradient leaves.

The following medians use the default frozen-`und` benchmark, seed 435,
20 warmup iterations and 100 timed iterations. The first column counts latent
rows only. Every pack also contains 130 understanding rows. Route preparation
and JIT compilation are outside the timed region.

| Latents | Mode | Eager (µs) | Triton (µs) | Speedup | Eager peak (MiB) | Triton peak (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | Forward | 401.41 | 122.93 | 3.27× | 14.70 | 5.28 |
| 256 | Forward + backward | 1484.29 | 593.92 | 2.50× | 32.20 | 8.03 |
| 1024 | Forward | 430.08 | 149.54 | 2.88× | 50.78 | 15.78 |
| 1024 | Forward + backward | 1525.25 | 592.38 | 2.57× | 110.34 | 24.12 |
| 4096 | Forward | 2934.78 | 523.26 | 5.61× | 197.79 | 57.79 |
| 4096 | Forward + backward | 10316.29 | 1228.80 | 8.40× | 425.34 | 88.44 |

With both scales trainable (`--train-und --latents 1024 --warmup 10 --iters 50`),
forward plus backward took 1570.82 µs eager and 687.66 µs fused (2.28×).

#### NVIDIA GeForce RTX 5090

On 2026-12-18, all 36 focused tests passed on an RTX 5090 (SM120) with
PyTorch 2.8.0+cu128, CUDA 12.8 and Triton 3.4.0. In the shared checker's
32 × 3584 BF16 case, both Triton outputs and both scale gradients matched
the reference exactly. The input and residual gradients each had a maximum
absolute error of 0.00390625. All six comparisons passed with and without
the optional native extension.

Each row summarizes three separate runs of the benchmark above with seed 435
and 130 understanding rows. Each run used 20 warmups and 100 timed iterations.
The table reports the median of the three per-run median times, the ratio of
the eager and Triton times, and the median incremental peak allocation.
The generation scale was trainable in every run. The trainable understanding
scale rows use `--train-und`.

| Understanding scale | Latents | Mode | Eager (µs) | Triton (µs) | Speedup | Eager peak (MiB) | Triton peak (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 256 | Forward | 161.22 | 73.12 | 2.20× | 14.70 | 5.28 |
| Frozen | 256 | Forward + backward | 1872.72 | 904.27 | 2.07× | 32.20 | 8.03 |
| Frozen | 1024 | Forward | 435.52 | 140.02 | 3.11× | 50.78 | 15.78 |
| Frozen | 1024 | Forward + backward | 2033.12 | 889.52 | 2.29× | 110.34 | 24.12 |
| Frozen | 4096 | Forward | 341.87 | 139.10 | 2.46× | 197.79 | 57.79 |
| Frozen | 4096 | Forward + backward | 2052.19 | 898.86 | 2.28× | 425.34 | 88.44 |
| Trainable | 256 | Forward | 161.60 | 73.52 | 2.20× | 14.70 | 5.28 |
| Trainable | 256 | Forward + backward | 1755.87 | 1101.23 | 1.59× | 33.09 | 8.04 |
| Trainable | 1024 | Forward | 401.90 | 139.63 | 2.88× | 50.78 | 15.78 |
| Trainable | 1024 | Forward + backward | 2096.13 | 778.51 | 2.69× | 111.23 | 24.12 |
| Trainable | 4096 | Forward | 309.09 | 81.84 | 3.78× | 197.79 | 57.79 |
| Trainable | 4096 | Forward + backward | 2108.02 | 1111.42 | 1.90× | 426.23 | 88.45 |

With the understanding scale frozen and 4096 latents, forward plus backward
used 79.2% less incremental peak memory. Timings varied across runs, especially
with both scales trainable. At 256 latents, the three forward-plus-backward
speedups were 1.59×, 1.65× and 0.97×. Five additional trials in one process
with the native extension loaded ranged from 1.68× to 1.93× and are excluded
from the table. These operator measurements include any gaps between launches.
The L4 and RTX 5090 runs used different software stacks.

### Offline compilation

Triton 3.8.0 compiled all 12 SM80 kernel variants to cubins. The ROCm gfx942
target compiled to HSACO with Triton 3.8.0 and 3.9.0. Execution, numerical
parity and performance on A100 and gfx942 hardware remain unverified.

## Limitations

Only first-order local gradients are covered. This operator does not coordinate
distributed reductions. Changing the ordering of an expert's logical reduction,
the compiler or the accelerator may change the result. Cross-platform byte
equality and full-model trajectory parity require separate validation.
