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
uses signed 32-bit element offsets and a 64-column tile. Each input and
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

`D` is the supplied upstream gradient. Each projection calls
`TritonDetGemmOp.forward_fp32` with input promotion, fixed K order,
TF32 disabled and no split-K. The custom first-order backward explicitly
uses that same primitive. Packed CUDA SwiGLU reads and writes FP32.
The two input-gradient contributions add in FP32. Only the result and
requested leaf gradients round to BF16. This choice preserves a unit in
the regression with K-tile sums `256, 1, -256`.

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

### H200 baseline

On a single H200 with PyTorch 2.14.0+cu130, CUDA 13.0 and Triton 3.8.0,
all 53 focused tests passed. The following paired measurements use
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
