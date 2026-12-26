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

All intermediate arithmetic and reductions use FP32. Triton saves `row_max`
and `log_sum_exp_shifted`, each FP32 `[M]`, for backward. Inputs and saved
statistics are not modified. Noncontiguous inputs/upstreams are accepted and
copied to contiguous storage. Autograd supports first-order gradients.
There is no ignore-index or token-masking argument.

Public forward validates inputs once and always calls the custom autograd
Function; PyTorch determines whether backward state needs to be retained.
The shared launcher prepares contiguous inputs once and returns those same
tensors for autograd to save. Backward uses the saved state without repeating
forward validation; it still accepts strided upstreams and tensors restored by
saved-tensor hooks. Every call owns its output and temporary storage; buffers
are not cached across graphs.

`softcap` belongs to each forward call, not the Op's configuration. Autograd
saves that call's value, so another call cannot change an outstanding graph.
Both public Op interfaces and internal functions require an explicit cap.
Omitting `softcap` raises `TypeError`; callers choose the value for their model.

Both implementations retain the same accepted cap/vocabulary domain:

- `c` is finite and at least `torch.finfo(torch.float32).tiny`.
- `exp(-c) >= 2 * float32.tiny`.
- `V * exp(c) <= float32.max / 2`.

Validation evaluates these bounds in log space using scalar/shape metadata.
For example, `30` and `50` are accepted at `V=262144`; `100` is not. These
conservative bounds preserve the original interface. Maximum shifting does
not require all of them; extending the domain is a separate API change.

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

Both PyTorch references live in
`rl_engine/reference/logprob/softcapped_selected_logprob.py`, with separate entry points:

| Entry point | Purpose |
| --- | --- |
| `NativeSoftcappedSelectedLogprobOp(nn.Module)` | Independent accuracy and performance baseline, with native autograd |
| `ordered_forward` / `ordered_backward` | Explicit arithmetic-path checks and inspectable intermediate stages; no public Op or autograd graph |

The independent numerical reference uses native PyTorch and autograd:

1. Convert logits to FP32 and divide by an FP32 tensor containing `softcap` on
   the input device. This avoids the CUDA Python-scalar division path's rounded
   reciprocal multiplication.
2. Compute `softcap * torch.tanh(scaled_logits)` in FP32.
3. Apply `torch.log_softmax(..., dim=-1)` and gather one token per row.

Triton uses `tl.div_rn` and `libdevice.tanh` for softcap, and `libdevice.exp` for
both forward exponentials and backward probabilities. Forward first finds the
maximum FP32 logit, then applies softcap once to obtain the whole-row score
maximum `m`. For a positive cap, `max(softcap(x)) = softcap(max(x))` mathematically.
This removes per-element division/tanh from the maximum pass; the second pass
still loads logits and computes each shifted exponential:

```python
sum_exp_shifted = sum(exp(scores - m))
selected_logprob = (selected_score - m) - log(sum_exp_shifted)
```

The maximum is shared by all tiles in that row. The final two FP32 subtractions
remain separate; the kernel does not reconstruct and round an unshifted
`m + log(sum_exp_shifted)`. Maximum shifting controls the exponentials but does
not remove floating-point rounding error. Both forward log-sum paths explicitly
use `libdevice.log`.

`ROW` scans raw logits for the maximum. `PARALLEL` writes raw
tile maxima, merges them, and applies the same scalar softcap arithmetic once
per row. All paths still save the **softcapped** maximum for backward and
canonicalize zero to positive zero. Regression tests compare this maximum
against the original per-element-softcap maximum, including tails, ties,
saturation and signed zeros; numerical qualification is still backend-specific.

### Elementary functions and rounding

The numerical-path audit checks Triton 3.7.1 and PyTorch 2.13.0 CUDA sources.
The explicit library choices do not make transcendental functions exact, nor
do they promise identical library results on different GPU backends.

| Operation | Triton path | Independent PyTorch path |
| --- | --- | --- |
| Division by the cap | `tl.div_rn`, with FP32 operands | `torch.div` with a device FP32 tensor divisor; avoids Python-scalar reciprocal multiplication |
| Softcap nonlinearity | `libdevice.tanh` | Native `torch.tanh` |
| Exponentials, including backward probabilities | `libdevice.exp` | Native exponentials within `log_softmax` and its autograd backward |
| Logarithm of the shifted sum | `libdevice.log` | Native logarithm within `log_softmax` |
| Summation | Declared tile tree and ascending tile fold | Native `log_softmax` reduction; ordered PyTorch is a separate path reference |
| Multiply/add rounding | `enable_fp_fusion=False` preserves separate rounding points | Eager operations and native kernel/autograd arithmetic; not a bitwise oracle for Triton |
| Dtype conversion | FP32 inputs/intermediates/statistics; gradient cast at final store | FP32 reference input, output and autograd gradient for accuracy checks |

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

The native reference remains independent. Its tensor divisor avoids the
[scalar-division optimization](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu),
but [native log-softmax](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/SoftMax.cu)
still has its own reduction and rounding. Autograd also retains multiplication
and division by the cap, whereas the analytic Triton derivative cancels them.
FP32 rounding, tanh saturation and eventual underflow remain possible. The
operator contains no matrix multiplication, so TF32 settings do not control
this arithmetic. GPU accuracy, cross-strategy consistency and performance must
be rechecked after changing library functions or compiler options.

Shared input and arithmetic configuration lives in
`rl_engine/contracts/operators/softcapped_selected_logprob.py`:

- `SUPPORTED_DTYPES` supplies both public implementations; the cap is always
  supplied by the caller, not by shared configuration.
- `TRITON_SUPPORTED_DEVICES` records device types accepted by Triton; the
  PyTorch references remain usable on CPU.
- `REDUCTION_CONFIG.tile_size` sets the positive power-of-two vocabulary
  tile width shared by every forward schedule and the ordered PyTorch reference.

The contract contains no kernels or tensor computation. The native PyTorch
`log_softmax`/autograd reference remains independent of the ordered reduction;
the accuracy tests do not reuse the fixed-order helper.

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
It exposes both the tile totals and their left-to-right sum. Tests use FP32
half-ULP inputs to check the two orders independently. The native PyTorch Op
uses `log_softmax` and autograd for independent accuracy checks.

Both schedules must produce identical bits at the same tile width. Changing
`REDUCTION_CONFIG.tile_size` changes FP32 pairings and the number of tiles,
so a new width needs its own accuracy and performance checks.

## Automatic forward selection

The public Op chooses a schedule from the input shape `[M, V]`. All supported
dtypes and devices follow the same rule. With the default width of 1024,
`V=31744` fills 31 tiles and `V=31745` starts the 32nd tile.

| Schedule | When it runs | Execution | Extra scratch |
| --- | --- | --- | --- |
| `PARALLEL` | 1–4096 rows and at least 32 tiles per row | Compute tile maxima, merge maxima, compute shifted tile sums, then merge sums | One FP32 buffer of shape `[M, ceil(V / tile_size)]` |
| `ROW` | Other nonempty batches | One program per row scans for the maximum and then accumulates shifted tile sums | None |

An empty batch returns an empty FP32 output without a kernel launch. The
thresholds come from earlier H100 measurements at softcap 30. Use the
[benchmark](#benchmark-and-performance-evidence) to check the crossover on a
target workload before retuning them.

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

The fixed-order functions in `rl_engine/reference/logprob/softcapped_selected_logprob.py`
provide a pure PyTorch specification
of the fixed addition tree and rounding points. Its backward is explicit.
It is separate from the independent Native FP32/autograd accuracy reference and
is never the benchmark baseline. Elementary functions can differ between
PyTorch and Triton: small test-only GPU probes isolate the log/backward-exp
boundaries for arithmetic-conformance checks. Independent accuracy checks run
the complete public operation without these probes.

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

The benchmark compares public `NativeSoftcappedSelectedLogprobOp` with automatic
`TritonSoftcappedSelectedLogprobOp` on the same CUDA/ROCm GPU. It maintains no
second PyTorch baseline and imports no other operator's private helpers.

```bash
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py --softcap 30 --list-cases
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 --dtypes bf16 --shapes 3x1025 --warmup 1 --repeat 2 \
  --output-dir reports/softcapped-selected-logprob/smoke
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 \
  --output-dir reports/softcapped-selected-logprob
```

`--softcap` is required. The other defaults cover five shapes, three dtypes and
forward/backward/forward+backward:
15 inputs and 45 comparisons. `--softcap`, `--shapes`, `--dtypes` and `--modes`
can extend coverage. Accuracy and raw-bit strategy/training-inference checks
run before timing, even when only forward is timed. A failed gate stops the
case; FP64 diagnosis is separate.

Timing uses `PerformanceProfiler` accelerator events, 10 warmups and 50 repeats
by default. No `torch.compile`, CUDA Graph capture or explicit cache eviction
is used. The benchmark reuses its inputs and times allocation and dispatch
inside the public wrapper. Compilation, input preparation and correctness
checks run outside timing. Native divisor creation is included in forward.
Forward uses `no_grad`; backward reuses a retained graph; forward+backward builds
a fresh graph per call. Extra peak allocation excludes inputs/prebuilt graphs.
Small cases can be dominated by host dispatch gaps.

Use `--compare-strategies` to time four providers for forward and for combined
forward and backward. Native and AUTO use the public Ops. ROW and PARALLEL
each pin one schedule and share validation and autograd with AUTO.
The default four rounds rotate each provider through every timing position once. Backward-only
compares Native with AUTO because the two schedules share one backward kernel.

Reports retain the timing position, standard deviation and peak allocation
for each round. They also show the median of round medians, the ratio of
slowest to fastest rounds and AUTO latency divided by the faster pinned
schedule. Repeat noisy cases before changing a threshold.

Every candidate must match AUTO's output, saved maximum, saved shifted log-sum,
and gradient bytes. Training/no_grad/inference_mode outputs are also compared
for each candidate. AUTO is checked against independent Native FP32/autograd;
byte equality then transfers those same accuracy bounds to the other candidates.
Only passing cases reach timing. The plan counts input and mode combinations
in `measurement_count` and individual providers in `provider_measurement_count`.
The following command checks both dispatch boundaries.

```bash
python benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py \
  --softcap 30 --compare-strategies \
  --modes forward --rounds 4 --warmup 10 --repeat 50 \
  --shapes 16x31744 16x31745 16x32768 4096x32768 4097x32768 \
    16x65537 1024x202048 4096x202048 4097x202048 16x2097153 \
  --output-dir reports/softcapped-selected-logprob-ranges
```

JSON/Markdown reports include environment, source commit/dirty status, arithmetic
configuration, cap, chosen strategy, median latency,
standard deviation, speedup, extra allocation and accuracy errors. Reports are
saved after each completed case and remain `complete: false` on interruption.
Speedup is Native latency divided by Triton latency. Default reports go to
`reports/softcapped-selected-logprob/`; attach results to the PR rather than
committing generated output.

[PR #463](https://github.com/RL-Align/RL-Kernel/pull/463) records the measured
CUDA hardware, results and limitations. ROCm requires separate qualification.
