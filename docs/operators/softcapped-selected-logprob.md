# Softcapped selected logprob

A shared operator that applies softcap, normalizes over the vocabulary, and
returns one selected-token log-probability per row. Introduced for Gemma
([issue #415](https://github.com/RL-Align/RL-Kernel/issues/415)), it accepts a
per-call softcap so other models can use the same operation.

For logits $x$, selected token IDs $t$, and softcap $c$:

$$
s_{ij}=c\tanh(x_{ij}/c),\qquad
\ell_i=s_{i,t_i}-\log\sum_j e^{s_{ij}}.
$$

With upstream gradient $g_i=\partial L/\partial\ell_i$ and softmax probabilities
$p_{ij}=e^{s_{ij}}/\sum_k e^{s_{ik}}$:

$$
\frac{\partial L}{\partial x_{ij}}
=g_i\bigl(\mathbf{1}_{j=t_i}-p_{ij}\bigr)\bigl(1-\tanh^2(x_{ij}/c)\bigr).
$$

## Interface and precision

| Direction | Value | Shape | Dtype / requirement |
| --- | --- | --- | --- |
| Forward input | `logits` | `[M, V]` | FP16 / BF16 / FP32; finite values; `M >= 0`, `V > 0` |
| Forward input | `token_ids` | `[M]` | int64; same device as logits; values in `[0, V)` |
| Forward argument | `softcap` | Scalar | Required keyword argument; positive real number; no gradient |
| Forward output | Selected logprob | `[M]` | FP32 |
| Backward input | Upstream gradient | `[M]` | FP16 / BF16 / FP32; computed in FP32 |
| Backward output | Logits gradient | `[M, V]` | Same dtype as logits |

Both public implementations check input metadata once. Callers supply valid
token IDs and a `softcap` for each call. Omitting the cap raises `TypeError`.
There is no ignore-index or token-masking argument.

Both implementations use FP32 arithmetic. For first-order backward they save
the contiguous inputs, the cap and two FP32 vectors of length `M` (`row_max` and
`log_sum_exp_shifted`). Calls own their output and scratch space. Strided
inputs, upstream gradients and tensors from saved-tensor hooks are supported.

The shared validator checks these bounds in log space without reading GPU data.

- `c` is finite and at least `torch.finfo(torch.float32).tiny`.
- `exp(-c) >= 2 * float32.tiny`.
- `V * exp(c) <= float32.max / 2`.

For example, `V=262144` accepts caps `30` and `50` and rejects `100`.
These conservative bounds preserve the original input domain after introducing
the maximum shift.

```python
from rl_engine.runtime.registry import kernel_registry

op = kernel_registry.get_op("softcapped_selected_logprob", device=logits.device)
selected_logprob = op(logits, token_ids, softcap=30.0)
selected_logprob_cap50 = op(logits, token_ids, softcap=50.0)
```

For direct reference/candidate calls:

```python
from rl_engine.reference.logprob.softcapped_selected_logprob import (
    NativeSoftcappedSelectedLogprobOp,
)
from rl_engine.backends.shared.triton.logprob.softcapped_selected_logprob import (
    TritonSoftcappedSelectedLogprobOp,
)

reference = NativeSoftcappedSelectedLogprobOp()
auto = TritonSoftcappedSelectedLogprobOp()
expected = reference(logits, token_ids, softcap=50.0)
actual = auto(logits, token_ids, softcap=50.0)
```

The registry prefers Triton on CUDA/ROCm and can fall back to native PyTorch
when the backend cannot load. Tests and benchmarks instantiate Triton directly
so they cannot silently validate or time a fallback. The Triton wrapper accepts
`cuda`, `hip`, `xpu` and `musa`; accepted device types do not establish numerical
or performance qualification. ROCm and other backends require their own runs.

For CUDA, use a Triton build that exposes `enable_reflect_ftz`. We tested
3.7.1. On 3.4.0 the operator raises an explicit error before launching a
nonempty input. The [compiler settings](#elementary-functions-and-rounding)
explain why a tiny probability can still produce a significant gradient.

## Reference and Triton arithmetic

The PyTorch module `NativeSoftcappedSelectedLogprobOp` and the functional
entry point `softcapped_selected_logprob` use the same custom autograd function.
Its forward calls `ordered_forward` and returns only the selected logprob.
Its backward calls `ordered_backward` with the inputs, upstream gradient,
row statistics and cap. The two functions can also run directly.

```python
from rl_engine.reference.logprob.softcapped_selected_logprob import ordered_backward, ordered_forward

output, row_max, log_sum = ordered_forward(logits, token_ids, softcap=30.0)
grad_logits = ordered_backward(logits, token_ids, upstream, row_max, log_sum, 30.0)
```

Both backends first find the maximum raw logit. A positive cap makes the transform
monotone, so applying it just once to this maximum gives the row maximum `m`.
The second pass evaluates the shifted exponentials.

```python
sum_exp_shifted = sum(exp(scores - m))
selected_logprob = (selected_score - m) - log(sum_exp_shifted)
```

Both schedules canonicalize zero maxima to positive zero and keep the two
subtractions separate. Forming `m + log(sum_exp_shifted)` would introduce
another rounding point. Tests compare the maximum with the per-element
softcap calculation across tails, ties, saturation and signed zeros.

### Elementary functions and rounding

The numerical-path audit checks Triton 3.7.1 and PyTorch 2.13.0 CUDA sources.
The explicit library choices do not make transcendental functions exact, nor
do they promise identical library results on different GPU backends.

| Operation | Triton | Native PyTorch |
| --- | --- | --- |
| Division by the cap | `tl.div_rn`, with FP32 operands | `torch.div` with a device FP32 tensor divisor; avoids Python-scalar reciprocal multiplication |
| Softcap nonlinearity | `libdevice.tanh` | Native `torch.tanh` |
| Exponentials, including backward probabilities | `libdevice.exp` | `torch.exp` |
| Logarithm of the shifted sum | `libdevice.log` | `torch.log` |
| Summation | `ordered.sum` within each tile, then add totals in order | Same tile width, tree and order |
| Multiply/add rounding | `enable_fp_fusion=False` preserves separate rounding points | Separate eager FP32 operations |
| Gradient | Cast at the final store | Cast to the logits dtype after the explicit derivative |

NVIDIA bindings select `__nv_expf`, `__nv_logf`, and `__nv_tanhf`; AMD bindings
select their OCML counterparts. These are standard device-library functions,
not the `fast_*` variants. The previous `tl.exp` NVIDIA path explicitly uses
an approximate base-two exponential. `tl.log` lowering depends on the compiler
and backend; the explicit library call makes the intended choice clear without
assuming every compiler version lowers `tl.log` to the same approximation.
See the [Triton NVIDIA bindings](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/language/cuda/libdevice.py),
[AMD bindings](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/amd/language/hip/libdevice.py),
and [NVIDIA elementwise lowering](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/ElementwiseOpToLLVM.cpp).

`_math_launch_options` also preserves subnormals: CUDA uses
`enable_reflect_ftz=False`, while ROCm uses `allow_flush_denorm=False`.
Disabling FP fusion alone does not disable CUDA libdevice's separate FTZ
(flush-to-zero) setting. A probability near `1e-39` can still contribute a
gradient near `1e-3` when the finite upstream is `1e36`; it must not be discarded
before multiplication. Backend-specific options are not passed to other backends.
See the [CUDA compiler options](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py)
and [ROCm compiler options](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/amd/backend/compiler.py).
The CUDA path requires a compiler exposing `enable_reflect_ftz` (verified in
3.7.1). Older versions such as 3.0/3.4 lack this control; the launcher raises a
clear upgrade error rather than relying on an unsupported flag being honored.

The device divisor avoids the CUDA
[scalar-division optimization](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu).
The original eager [log-softmax](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/SoftMax.cu)
uses a different reduction. Its autograd path also multiplies and divides by
the cap. The analytic derivative cancels those factors in both ordered implementations.
FP32 rounding, tanh saturation and eventual underflow remain possible. The
operator contains no matrix multiplication, so TF32 settings do not control
this arithmetic. GPU accuracy, cross-strategy consistency and performance must
be rechecked after changing library functions or compiler options.

### Vocabulary reduction

1. Find the row maximum and compute the shifted FP32 exponentials for each
   1024-element vocabulary tile. Mask invalid lanes to zero **after** taking
   the exponential, so that padding contributes nothing.
2. Call `ordered.sum(exponentials, axis=-1)` inside each program. The default
   [INNER_TREE](ordered-reduction.md) pairs adjacent values for ten rounds.
3. Start at FP32 positive zero and add tile totals in ascending vocabulary
   order. The final tile may contain just one valid term.

`ROW` keeps the running total in the row program. `PARALLEL`
stores each tile total in a fixed slot, then a second program reads the slots
in order. Producers may finish in any order. The merge belongs to this operator
because the shared reduction works within a single program. A row can contain
any positive number of tiles.

The ordered PyTorch reference pads the exponentials to the same tile boundary,
reshapes to `[M, n_tiles, tile_size]` and uses `ordered.sum` on the last axis.
Tests inspect tile totals through `ordered_exp_sum` and use FP32 half-ULP
inputs to check the inner tree and outer fold independently. Backward recomputes
the softcapped scores from logits. It retains no vocabulary-sized intermediates
from forward.

Both schedules must produce identical bits at the same tile width. Changing
`TILE_SIZE` changes FP32 pairings and the number of tiles,
so a new width needs its own accuracy and performance checks.

## Automatic forward selection

The Triton Op chooses a schedule from the input shape `[M, V]`. All supported
dtypes and devices follow the same rule. With 1,024 elements per tile,
`V=39936` fills 39 tiles and `V=39937` starts the 40th.

| Schedule | When it runs | Execution | Extra scratch |
| --- | --- | --- | --- |
| `PARALLEL` | 1–4,096 rows and at least 40 tiles per row | Four kernels with two warps per program compute tile maxima, merge maxima, compute shifted tile sums, then merge sums | One FP32 buffer of shape `[M, ceil(V / tile_size)]` |
| `ROW` | Other nonempty batches | One program scans a row for its maximum and accumulates shifted tile sums. It uses two warps above 4,096 rows and four otherwise. | None |

An empty batch returns an empty FP32 output without a kernel launch.
With few rows and a wide vocabulary, distributing tiles across programs can
offset the cost of three extra launches. Larger batches already expose
parallelism across rows. On H200 at `V=262144`, using two warps per row
reduced forward time for large batches. The selection rule
uses the same thresholds across GPUs. The [benchmark](#benchmark-and-performance-evidence)
can check the crossover on another device without changing the public API.

Parallel kernels launch on the input GPU's same current stream. Dependent
stages execute in order without host synchronization. Strategy changes preserve
the tile tree and ascending tile fold, including when automatic selection
changes after a batch split.

Both schedules save two FP32 values per row (`8 * M` bytes) and share one
backward kernel. Each backward program owns a disjoint row/vocabulary tile:
it recomputes scores, evaluates `libdevice.exp((score - row_max) - log_sum_exp_shifted)`,
applies the analytic derivative, and casts only the final gradient store.
Backward contains no reduction. Neither direction saves a full score or
probability matrix. Direct backward callers must supply the statistics and cap
from the same forward invocation.

## Tests

Regular acceptance separates consistency from independent numerical accuracy.
Cases that share input preparation collect separate pytest items for the two
layers, so an accuracy failure cannot suppress a consistency check.

| File | Responsibility |
| --- | --- |
| `tests/ops/logprob/test_softcapped_selected_logprob.py` | Public interface, autograd, cap boundaries and independent FP32 accuracy; retained precision regressions |
| `tests/ops/logprob/test_softcapped_selected_logprob_invariance.py` | Raw-bit equality across strategies, batch splits, permutations, layouts and inference modes |
| `tests/ops/logprob/test_softcapped_selected_logprob_ordered.py` | Explicit PyTorch tile tree and staged arithmetic conformance |
| `tests/backends/shared/triton/logprob/test_softcapped_selected_logprob_launch.py` | Two-GPU device restoration, scratch/output bounds and 64-bit row offsets |
| `tests/backends/shared/triton/logprob/test_softcapped_selected_logprob_config.py` | Dispatch boundaries, input validation, saved state and compiler flags |
| Runtime, validation-harness and benchmark tests | Registry binding, shared validation integration, timing boundaries and report generation |

Small GPU probes isolate differences in `log` and backward `exp` between
PyTorch and Triton. GPU accuracy tests keep the independent FP32
`torch.log_softmax` and autograd baseline. CPU accuracy tests use
`selected_shifted_score - torch.logsumexp(shifted_scores, dim=-1)` and
autograd. CPU `log_softmax` can exceed the FP32 absolute tolerance on wide
rows. Both checks run independently of the ordered reduction and GPU probes.

FP32 output accuracy uses `atol=1e-5, rtol=0`. Gradient accuracy uses the
output dtype's contract row: FP32 `1e-5`, FP16 `5e-3`, BF16 `5e-2`, with zero
relative tolerance. The reference receives the same quantized inputs promoted
to FP32 and retains FP32 gradients. It is not rounded to the candidate dtype
before comparison. The shared harness retains its contract selection by case
dtype; see the [numerical contract](../contracts/ws1-numerical-precision-standard.md).

The retained regressions include 14 caps from `1e-6` through `70`, supported
endpoints, signed zeros, saturation, masked tails, saved-state reuse, and the
five wide-input failures at `[1024, 262144]` with caps 64/70, and subnormal
probabilities amplified by large finite upstream gradients. Those wide cases
retain GPU generation, seed 415 and the original full draw order.

With the development environment installed, run:

```bash
python -m pytest tests/ops/logprob/test_softcapped_selected_logprob*.py \
  tests/backends/shared/triton/logprob/test_softcapped_selected_logprob_launch.py \
  -m softcap_consistency -q -ra
python -m pytest tests/ops/logprob/test_softcapped_selected_logprob*.py \
  tests/backends/shared/triton/logprob/test_softcapped_selected_logprob_launch.py \
  -m softcap_accuracy -q -ra
python -m pytest \
  tests/backends/shared/triton/logprob/test_softcapped_selected_logprob_config.py \
  tests/contracts/operators/test_softcapped_selected_logprob_contract.py \
  tests/runtime/test_softcapped_selected_logprob_registry.py \
  tests/validation/operators/test_softcapped_selected_logprob_harness.py \
  tests/benchmarks/test_softcapped_selected_logprob_benchmark.py -q -ra
```

### Optional FP64 diagnosis

FP64 evaluates the original formula on the same already-quantized inputs.
It remains an independent diagnostic, outside the default `tests/` collection:

```bash
python -m tools.validation.operators.check_softcapped_math -q -ra \
  --junitxml=reports/softcapped-fp64.xml
```

This command retains the previous extra targets: forward absolute error `1e-5`,
and gradient absolute errors `1e-5`, `5e-3`, `5e-2` for FP32/FP16/BF16.
Exceeding them still returns failure; no tolerance was relaxed and no case was
marked `xfail`. These goals do not redefine WS1's FP32-reference contract.
The exact FP32 division check remains in regular acceptance, even though it
uses FP64 to construct the expected rounded quotient.

For large caps, neighboring FP32 outputs can be more than `1e-5` apart.
Inspect the FP64 diagnostic separately from native FP32 agreement and
bitwise schedule consistency.

## Benchmark and performance evidence

The benchmark compares Original (eager `torch.log_softmax` with autograd),
Native (ordered PyTorch) and Triton (automatic selection) on the same GPU.
Both ordered implementations are checked against Original in FP32 before timing.

```bash
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py --softcap 30 --list-cases
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 --dtypes bf16 --shapes 3x1025 --warmup 1 --repeat 2 \
  --output-dir reports/softcapped-selected-logprob/smoke
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 \
  --output-dir reports/softcapped-selected-logprob
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 --wide \
  --output-dir reports/softcapped-selected-logprob-wide
```

`--softcap` is required. The default suite covers five shapes, three dtypes
and three modes (forward, backward and forward+backward). Use `--wide` on
a large GPU to run the tail case `[1, 1025]` and 12 inputs at `V=262144`,
with 1, 16, 128, 512, 1,024, 1,025, 2,048, 4,096, 8,192, 16,384, 32,768 and
65,536 rows. This gives 39 shape/dtype pairs and 117 comparisons. Row counts
describe tokens scored in one call. They do not set a model context limit.

At 65,536 rows the FP32 input and its gradient alone occupy 128 GiB. Use
`--shapes` instead of `--wide` if the inputs and validation buffers cannot fit.
Before timing, the benchmark checks accuracy and bitwise consistency across
schedules and training/inference on every row, even for forward-only runs.
Validation uses batches of whole rows (up to 1,024 at `V=262144`) and reports
the worst error across batches. An accuracy failure stops the run. FP64
diagnostics run separately.

Timing always uses the complete input. If a provider runs out of memory
preparing or measuring a mode, the report records `OOM` for that provider
and continues with the others. Ratios with a missing time are unavailable.

Timing uses `PerformanceProfiler` accelerator events, 10 warmups and 50 repeats
by default. No `torch.compile`, CUDA Graph capture or explicit cache eviction
is used. The benchmark reuses its inputs and times allocation and dispatch
inside each call. Compilation, input preparation and correctness checks run
outside timing. Both PyTorch paths include divisor creation in forward.
Forward uses `no_grad`; backward reuses a retained graph; forward+backward builds
a fresh graph per call. Extra peak allocation excludes inputs/prebuilt graphs.
Small cases can be dominated by host dispatch gaps.

Use `--compare-strategies` to add ROW and PARALLEL in forward and combined
forward/backward modes. The default five rounds rotate each provider through
every timing position once. Backward-only compares Original, Native and AUTO
because both Triton schedules share one backward kernel.

JSON retains latency, peak allocation, timing position and standard deviation
per round. The summary compares AUTO with the faster pinned schedule using
the median of round medians. Repeat noisy cases before retuning a threshold.

`measurement_count` counts input and mode combinations.
`provider_measurement_count` counts individual providers for each combination.
The following command checks both dispatch boundaries.

```bash
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 --dtypes bf16 --compare-strategies \
  --modes forward --rounds 5 --warmup 10 --repeat 50 \
  --shapes 16x32768 16x39936 16x39937 128x65536 512x262144 \
    1024x262144 1025x262144 4096x39937 4097x39937 4096x262144 4097x262144 \
  --output-dir reports/softcapped-selected-logprob-ranges
```

Markdown summarizes latency, speedup, extra peak memory and schedule choices.
JSON also retains environment details, source revision, round statistics and
accuracy errors. Each completed case updates both reports. An interrupted run
keeps `complete: false`.
Speedup is Original latency divided by Triton latency. Default reports go to
`reports/softcapped-selected-logprob/`; attach results to the PR rather than
committing generated output.

[PR #463](https://github.com/RL-Align/RL-Kernel/pull/463) records the measured
CUDA hardware, results and limitations. ROCm requires separate qualification.
