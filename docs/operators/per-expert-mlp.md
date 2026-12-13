# Per-expert MLP

[Qwen3.6 Task 31](https://github.com/RL-Align/RL-Kernel/issues/642) evaluates one
local routed expert. Use a loop over these calls as a baseline for grouped
execution. The caller selects the expert, strips padding and keeps the
token and slot mapping. Apply route weights during combination. Each output
row corresponds to the input row at the same index.

## Entry point

```python
import torch

from rl_engine.ops.moe import per_expert_mlp

def leaf(rows, cols, scale):
    return (torch.randn(rows, cols, device="cuda") * scale).bfloat16().requires_grad_()

x = leaf(33, 2048, 1.0)
gate_up = leaf(1024, 2048, 0.02)
down = leaf(2048, 512, 0.02)
y = per_expert_mlp(x, gate_up, down)
dx, dgate_up, ddown = torch.autograd.grad(y, (x, gate_up, down), torch.randn_like(y))
```

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x_e` | `[M,H]` | Valid rows sent to this expert, including repeats |
| `gate_up_weight` | `[2I,H]` | `experts.gate_up_proj[e]` with gate above up |
| `down_weight` | `[H,I]` | `experts.down_proj[e]` |
| Result and incoming gradient | `[M,H]` | Unweighted output and its cotangent |

All tensors use BF16 on one NVIDIA Hopper. Pass rank-two strided tensors.
The GEMM wrapper makes contiguous copies where needed. Both widths must
be positive. The target checkpoint uses `H=2048` and `I=512`. The kernel
uses signed 32-bit element offsets and 32- or 64-column tiles. Each input and
the packed activation must contain fewer than `2**31` elements, and neither
`H` nor `2I` may exceed `65535 * 64`.

An empty expert (`M=0`) returns an empty output without launching any
projection. Backward returns an empty input gradient and zero gradients
for the requested weights. Skipping an expert entirely in the caller
can instead leave a parameter gradient unset. A singleton produces
outer products for both weight gradients.

## Backend and dispatch

The public function calls `kernel_registry.get_op("per_expert_mlp", device=x_e.device)`.
The semantic registry exposes `rlkernel.moe.per_expert_mlp.cuda.fp32.v1`
for training and rollout with `world_size=1` and `tensor_parallel_size=1`.
The backend checks SM90 at execution. It requires Triton and the compiled
`rl_engine._C.swiglu_packed_forward` and `swiglu_packed_backward` symbols.
Missing kernels, unsupported devices and mixed dtypes fail explicitly.
There is no native fallback. The dense FFN's GEMM environment selector
does not change this operator's fixed arithmetic.

## Arithmetic and accuracy

```text
[G | U] = X @ Wgu.T
A = SiLU(G) * U                         Y = A @ Wd.T
dWd = D.T @ A                           dA = D @ Wd
dG = dA * U * SiLU'(G)                  dU = dA * SiLU(G)
dWgu = [dG | dU].T @ X                  dX = dG @ Wg + dU @ Wu
```

`D` is the supplied upstream gradient. Each projection launches the same
`_det_gemm_fp32_kernel` used by `TritonDetGemmOp.forward_fp32`. Both
operands are promoted to FP32. Each output tile processes the entire K
dimension in fixed steps of 32, with TF32 and split-K disabled. The custom
first-order backward uses the same primitive. Packed CUDA SwiGLU reads and writes FP32.
The two input-gradient contributions add in FP32. Only the result and
requested leaf gradients round to BF16. This choice preserves a unit in
the regression with K-tile sums `256, 1, -256`.

For the target widths the GEMM launcher uses 16 by 32 output tiles up
to 256 output rows. It uses 32 by 32 tiles for the packed weight gradient
and 64 by 64 for the other larger projections. Only the independent
output dimensions change. Both forward weight transposes are materialized
on each call to keep reads contiguous and reflect parameter updates.
Weight gradients read transposed views directly. The output and weight
gradients round in the GEMM store. The input-gradient sum writes directly
to the BF16 destination.

The independent `rl_engine.reference.moe.per_expert_mlp.per_expert_mlp_reference`
takes FP32 or FP64 leaves. For accuracy tests, promote the same BF16
values to FP32, disable TF32 and differentiate the split PyTorch projections.
Apply WS1 `reduction` rules to each element. For CUDA BF16 on SM90 the
forward `(atol, rtol)` is `(0.05, 0.02)` and the gradient pair is
`(0.10, 0.02)`.

Compare raw bits for matched output and input-gradient rows across
repetition, batch composition, permutation and chunking. For weight
gradients, restore the complete ordered set of valid input rows and their
cotangents before reduction. Reordering the reduction or adding already
rounded partial gradients can change bits.

## Tests and benchmark

Run from the checkout with the CUDA extension built for the current source.

```bash
python -m pytest -q -rs tests/ops/moe/test_per_expert_mlp.py
python -m benchmarks.operators.moe.benchmark_per_expert_mlp \
    --output artifacts/per-expert-mlp.json
```

CPU checks cover the reference derivative, input contract and registry.
Hopper tests exercise the public operator with both ordinary and larger
cotangents, synthetic top-8 assignments, parameter views and empty experts.
The benchmark pairs prepacked PyTorch BF16 with the operator on identical
inputs. It measures single-expert calls and a five-expert loop, excluding
packing, routing, communication and combination. The JSON includes CUDA
event samples and incremental allocated and reserved memory peaks.

### Bitwise regression and performance

The optimized operator was compared directly with `718898c4` on one H200
in the same process, on identical BF16 tensors. The two versions matched
on all 119,303,789 checked elements of `Y, dX, dWg, dWu, dWd` across 37
fixtures. These included two gradient scales, 255/256/257 rows, strided
views with masked tails and the cancellation case. All 65 focused tests
passed, including graph replay with changed inputs and parameters. The test
`test_bitwise_against_materialized_fp32_projections` keeps the earlier
projection and cast sequence as a regression check.

Each cell lists the original and optimized versions in that order.
Eager measurements use five warmups and 35 timed calls. CUDA Graph
measurements report the median of 11 groups of ten replays each,
divided by ten. Graph capture is excluded. Memory is the incremental
allocated peak from a separate eager forward and backward call.

| Rows | Eager forward (ms) | Eager forward + backward (ms) | Graph forward + backward (ms) | Peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.498 / 0.388 | 1.672 / 1.265 | 0.273 / 0.162 | 14.01 / 6.03 |
| 33 | 0.492 / 0.390 | 1.707 / 1.256 | 0.300 / 0.183 | 14.45 / 7.10 |
| 128 | 0.493 / 0.386 | 1.715 / 1.263 | 0.314 / 0.208 | 15.75 / 10.25 |
| 1024 | 0.498 / 0.433 | 1.715 / 1.286 | 0.806 / 0.737 | 44.00 / 40.00 |
| 0, 1, 33, 0, 129 | 1.508 / 1.208 | 5.198 / 3.872 | 0.922 / 0.607 | 33.28 / 31.27 |

The empty path is unchanged. The 1024-row graph forward alone took
0.253 / 0.251 ms, so its improvement is small. These results compare two
fixed-order implementations. Native BF16 still has lower eager latency
for nonempty slices on this setup.

### Initial H200 baseline at `718898c4`

On a single H200 with PyTorch 2.14.0+cu130, CUDA 13.0 and Triton 3.8.0,
all 53 original focused tests passed. The following paired measurements use
`H=2048` and `I=512`, five warmups, 25 synchronized CUDA event samples
and a separate memory pass after warmup. Each cell lists PyTorch BF16
first and the FP32-intermediate expert second. Times include eager launch
overhead. The loop keeps all outputs live for a single backward call.

| Valid rows per expert | Median forward (ms) | Median forward + backward (ms) | p95 forward + backward (ms) | Extra peak allocated for forward + backward (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.068 / 0.087 | 0.457 / 0.351 | 0.501 / 0.385 | 6.00 / 6.00 |
| 1 | 0.170 / 0.504 | 0.739 / 1.688 | 0.803 / 1.829 | 6.01 / 14.01 |
| 33 | 0.174 / 0.495 | 0.757 / 1.715 | 0.805 / 1.835 | 6.32 / 14.45 |
| 128 | 0.173 / 0.502 | 0.759 / 1.722 | 0.800 / 1.780 | 7.25 / 15.75 |
| 1024 | 0.172 / 0.495 | 0.750 / 1.702 | 0.793 / 1.814 | 16.00 / 44.00 |
| 0, 1, 33, 0, 129 | 0.548 / 1.528 | 2.710 / 5.187 | 2.810 / 5.328 | 31.27 / 33.28 |

For nonempty slices the fixed-order expert takes longer than the native
comparison. The memory figures include temporary contiguous copies and
FP32 intermediate storage. Incremental reserved memory was zero after
warmup for these runs.

## Scope

This baseline covers local first-order autograd. Grouped execution,
expert-parallel transport, route probabilities, the shared expert,
cross-microbatch gradient accumulation and end-to-end engine agreement
require separate checks. Synthetic weights exercise the target dimensions.
No checkpoint or distributed model run is needed for these tests.
