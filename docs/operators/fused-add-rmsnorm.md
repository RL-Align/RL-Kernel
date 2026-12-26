# Fused Add RMSNorm

Residual addition followed by RMS normalization, for the block norms and final
`norm_f` work item in [Nemotron roadmap #434](https://github.com/RL-Align/RL-Kernel/issues/434).
The target model is `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, whose roadmap
specifies hidden width **D = 2688**, FP32 norm computation/weights, and eps = 1e-5.

The model controls `residual_in_fp32` at the call site. For the BF16 checkpoint
with `residual_in_fp32=false`, pass both activations in BF16. To keep the residual
stream in FP32, pass an FP32 residual **before** the addition. Casting the
returned sum to FP32 cannot recover bits lost during a BF16 addition.

## Definition and tensor contract

Let `T = torch.result_type(x, residual)` and let $R_T$ round to that dtype.
Both outputs use T, regardless of the weight dtype. For example, two BF16
inputs give BF16 outputs. BF16 plus FP32 and BF16 plus FP16 give FP32 outputs.

Flatten the leading dimensions into M rows. For each row i and feature j,

$$
u_{ij}=R_T(x_{ij}+r_{ij}),\qquad
q_i=\left(\frac{1}{D}\sum_{k=0}^{D-1}u_{ik}^2+\epsilon\right)^{-1/2},\qquad
y_{ij}=R_T((u_{ij}q_i)w_j).
$$

Forward returns `(y, updated_residual)`. The returned sum $u$ is converted
to FP32 **after rounding** to compute the row statistics, normalization and
weight multiplication.

| Direction | Tensor | Shape | Dtype / requirements |
| --- | --- | --- | --- |
| Input | `x` | `[..., D]` | FP16, BF16, or FP32; D > 0 |
| Input | `residual` | same as x | FP16, BF16, or FP32, independently of x |
| Input | `weight` | `[D]` | FP16, BF16, or FP32; model workload uses FP32 |
| Input | `eps` | scalar | finite positive Python value; default 1e-5; no gradient |
| Output | `y`, `updated_residual` | same as x | T |

All tensors share a device. Noncontiguous inputs are accepted and copied to
contiguous storage in the Triton wrapper. Empty leading dimensions (M = 0) are
supported. Inputs must keep the sum finite in T and the squared sums finite
in FP32. Validation checks metadata and eps without scanning tensor values.

Let g and h be the incoming gradients of y and the residual output. Compute
$z = u q$ and $a = g w$ in FP32. The gradient from normalization rounds to
T before it meets the residual branch, as in autograd for `u.float()`.

$$
c_i=\frac{1}{D}\sum_{j=0}^{D-1}a_{ij}z_{ij},\qquad
d_{ij}=R_T(q_i(a_{ij}-z_{ij}c_i))+h_{ij},\qquad
\frac{\partial L}{\partial w_j}=\sum_{i=0}^{M-1}g_{ij}z_{ij}.
$$

Add the two branches in FP32 and cast $d$ to each input's original dtype.
Weight contributions and their accumulation stay in FP32.

| Direction | Tensor | Shape | Dtype / requirements |
| --- | --- | --- | --- |
| Upstream | `grad_y`, `grad_updated_residual_output` | same as x | T, with zero for an unused branch |
| Saved | `updated_residual`, `inverse_rms`, `weight` | `[..., D]`, `[M]`, `[D]` | T, FP32, original weight dtype |
| Returned | `grad_x`, `grad_residual` | same as x | corresponding input dtype |
| Returned | `grad_weight` | `[D]` | cast once to the weight dtype |

Both backends implement first-order autograd with an explicit backward pass.
Backward reuses the returned sum, so modifying it in place before backward
triggers autograd's version check.

## Usage and backends

```python
import torch
from rl_engine.runtime.registry import KernelRegistry

x = torch.randn(2, 16, 2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
residual = torch.randn_like(x, requires_grad=True)
weight = torch.ones(2688, device=x.device, dtype=torch.float32, requires_grad=True)
op = KernelRegistry().get_op("fused_add_rmsnorm", device=x.device)
residual_in_fp32 = False  # Set from the model config.
if residual_in_fp32:
    residual = residual.float()
y, updated_residual = op(x, residual, weight, eps=1e-5)
(y.float().square().mean() + updated_residual.float().square().mean()).backward()
```

| Backend | Implementation | Status |
| --- | --- | --- |
| CUDA | `TritonFusedAddRMSNormOp` | preferred |
| ROCm | same Triton implementation via `torch.cuda` | preferred; validation pending |
| PyTorch | `NativeFusedAddRMSNormOp` | CPU reference and fallback when Triton cannot load |

CPU/MUSA/NPU registry entries use PyTorch; accelerator validation for MUSA/NPU is
not claimed. A loaded Triton Op does not silently retry through PyTorch on a
validation or launch failure. Each implementation owns its validation and dtype
constants independently.

Direct Triton calls accept `cuda`, `hip`, `xpu`, and `musa`, following existing
operators. Execution requires a compatible Triton backend; XPU/MUSA validation
is pending. Standard ROCm PyTorch uses the `cuda` device type. Every launch uses the input device's
context and current stream.

## Kernel design

A nonempty training call launches one forward kernel and two backward kernels.
All three use four warps per program and `enable_fp_fusion=False` on the input
device's current stream. Forward and the first backward kernel each process
one row per program. The tile width is `next_power_of_2(D)`, with zeroes for
masked features. Forward saves the FP32 inverse RMS and reuses the returned
residual for backward.

### Feature reductions

The forward kernel converts the rounded sum to FP32 and calls
`ordered.sum(values * values, axis=-1)`.
The input gradient uses the same operation on `grad_normalized * normalized`.
Each program prepares one FP32 row, including zeroes for masked features.
For D = 2688 the shared default, `INNER_TREE`, pairs adjacent terms in a
4096-element tile for 12 rounds. Both means divide by 2688. Products and
reductions stay inside the fused kernels.

`NativeFusedAddRMSNormOp` prepares the same tile and calls the PyTorch
`ordered.sum` for both reductions. It divides each sum by an FP32 tensor
containing D on the input device. This mirrors Triton's `tl.div_rn`.
Dividing by a Python scalar on CUDA can multiply by a rounded reciprocal
and change the last bit before `rsqrt`. For a fixed D, the pairings stay
the same across batch sizes and gradient modes.

### Weight gradients

The first backward kernel writes `grad_x`, `grad_residual` and one FP32 weight
contribution per row and feature. The contributions use `4 * M * D` bytes of
temporary storage, or 672 MiB for `[65536, 2688]`.

The second kernel assigns 128 columns to each program. Triton unrolls the row
loop by four so it can overlap loads. Each column still has a single FP32
accumulator. Both backends start at positive zero, add contributions in
flattened row order and cast the final sum to `weight.dtype` once.
For zero rows the wrapper returns empty input gradients and a zero weight
gradient without launching a kernel.

### Logical-token aggregation across microbatches

Adding already-reduced microbatch `weight.grad` values introduces extra
rounding points. Permuting rows can also change the weight gradient.

Both `NativeFusedAddRMSNormOp` and `TritonFusedAddRMSNormOp` expose
`parameter_vjp_contributions_fp32`. It returns `{"weight": rows}` with
unreduced FP32 contributions of shape `[M, D]`. Each backend recomputes its
own forward statistics and rounds `grad_output` to the dtype of `y` before
applying the same FP32 multiplication as its backward pass.
Pass `grad_output=None` for a residual-only loss. Both backends return
zero contributions without recomputing the forward pass.

The caller must retain each row's logical token identity, collect all chunks,
restore their common logical order, and call the project's `reduce_rows_fp32`
with FP32 rows. Convert to `weight.dtype` only after the entire logical batch.
The upstreams and loss-normalization denominator must be identical across
layouts. This route is tested against the actual whole-batch `grad_weight`,
not merely against another recomputed reference. The default PyTorch gradient
accumulation loop does not automatically use this protocol; model integration
must explicitly consume these contributions. This PR does not claim ordinary
microbatch `.backward()` followed by summing `.grad` is bitwise invariant.

## Correctness and training/inference consistency

The tests cover the following cases.

- Both outputs and all three gradients against FP64 RMSNorm with the same
  rounding points. Coverage includes unused outputs, mixed dtypes, partial
  gradient requirements, noncontiguous tensors and empty rows.
- Rounding before the row statistic and before the two gradient paths merge.
  With BF16 inputs, `256 + 1` rounds to 256. Passing an FP32 residual gives 257.
- Byte equality of grad-enabled, `no_grad` and `inference_mode` outputs.
  Subsets and permutations preserve corresponding outputs and input gradients.
- Weight gradients against an ordered FP32 sum, including cancellation,
  partial column blocks and different launch configurations. Microbatch tests
  restore FP32 contributions to logical row order and compare the result
  bitwise with whole-batch backward.
- Repeated backward, saved-state integrity, output overwrites and CUDA Graph
  replay. Captures use fresh leaves to isolate stream metadata from live graphs.
- Noncurrent-device launches and device restoration when two GPUs are available.

The Native autograd function calls `ordered_forward` and `ordered_backward`.
Like the Triton launchers, they return `(y, updated_residual, inverse_rms)`
and `(grad_x, grad_residual, grad_weight)`, respectively. Autograd supplies
zeros for unused output gradients. Direct calls to either backward helper
must pass zero tensors for those gradients. Tests inspect intermediate sums
in `_rmsnorm_row_statistics` and `_rmsnorm_row_correction`.

- Run each backend's forward independently on the same GPU. Compare the
  saved inverse RMS, both outputs and all three gradients byte for byte.
  One BF16 case has 911 entries of 0.75 and 1777 zeros. Its exact squared
  sum is 512.4375. Dividing by 2688 exposes reciprocal rounding.
- Compare square and dot sums separately. Feed the same saved statistics
  to both backward implementations to isolate gradient arithmetic from
  differences in `rsqrt` implementations across devices.
- Check each backend against independent FP64 equations and PyTorch
  autograd with the same model rounding points. This also catches errors
  shared by the two ordered implementations.

The [ordered-reduction API](ordered-reduction.md) supplies the feature tree
for both backends. Run the shared and operator-specific tests together.

```bash
uv run --no-sync python -m pytest \
  tests/ops/norm/test_fused_add_rmsnorm*.py \
  tests/backends/shared/triton/norm/test_fused_add_rmsnorm*.py \
  tests/reference/norm/test_fused_add_rmsnorm_ordered_reference.py \
  tests/ops/reduction \
  tests/runtime/test_fused_add_rmsnorm_registry.py \
  tests/validation/operators/test_fused_add_rmsnorm.py \
  tests/benchmarks/test_fused_add_rmsnorm_benchmark.py -q -rs -x
```

The shared operator harness also covers both outputs and all three input
gradients through `fused_add_rmsnorm` registration.

## Benchmark

The benchmark measures the **original eager Nemotron formula** (`mean` and
autograd), **Native** (ordered PyTorch) and **Triton** for forward, backward
and forward+backward. The default sweep uses
M = 1, 32, 8192, 16384 and 65536 at D = 2688 in FP16/BF16/FP32. The weight
is FP32. Both upstream gradients match the output dtype. These 15 inputs produce 45
comparisons, each with measurements for all three implementations.

```bash
uv run --no-sync python benchmarks/operators/norm/benchmark_fused_add_rmsnorm.py
```

For a small check or custom shape selection:

```bash
uv run --no-sync python benchmarks/operators/norm/benchmark_fused_add_rmsnorm.py \
  --dtypes bf16 --shapes 3x129 --warmup 1 --repeat 2 \
  --output-dir /tmp/fused-rmsnorm-smoke
```

`--modes` selects any of `forward`, `backward`, `forward_backward`; `--dry-run`
prints the case plan without a GPU.

The shared `PerformanceProfiler` event timer measures 10 warmups / 50 repetitions
by default. It records median latency, sample standard deviation and extra peak
allocation. Allocation and public dispatch are included; input preparation,
correctness checks and JIT compilation are excluded.
Unused allocator cache is released before timing, without explicit GPU
data-cache eviction. Small cases can include substantial host dispatch gaps.
There is no `torch.compile` or CUDA Graph timing.

Forward uses `no_grad`; backward reuses a prebuilt graph; combined calls build a
fresh graph each time. Extra peak allocation excludes inputs and prebuilt graphs.
Speedup is original eager latency divided by Triton latency. Native measures
the cost of reproducing the ordered computation in PyTorch, including one
weight-gradient addition per row. Before timing, each case requires finite,
bitwise-equal Native and Triton outputs and gradients. The benchmark also
compares Triton outputs across training, `no_grad` and `inference_mode`.
JSON records the five maximum absolute errors and byte-comparison results.

Reports default to `artifacts/benchmarks/fused-add-rmsnorm/{report.md,results.json}` and are
checkpointed after each comparison. `complete` becomes true only after the
entire plan finishes. Attach results to the PR instead of committing them.

Include the tested revision and device with results on
[PR #461](https://github.com/RL-Align/RL-Kernel/pull/461). Runs that kept both
outputs in FP32 used a different precision contract. Qualify ROCm separately.
