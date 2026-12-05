# Ordered reductions

Use these helpers when a fused Triton kernel and an eager PyTorch reference
need to combine the same values in the same order. They share two signatures.
Pass `ReductionOrdering.LEFT_FOLD.value` to visit values from left to right.

```python
sum(input, axis=None, reduction_ordering=None)
reduce(input, axis, combine_fn, reduction_ordering=None)
```

The API reduces the selected axis in the input dtype. Negative axes count from the
end and `axis=None` selects all elements in logical row-major order.
`sum` passes its arguments to `reduce` with built-in addition. Triton's
`ordered.add` and `ordered.mul` correspond to `torch.add` and `torch.mul`.

### Left fold

For a row `[a, b, c]`, built-in addition evaluates `((+0 + a) + b) + c`.
Built-in multiplication starts at one. A custom combiner `f` evaluates
`f(f(a, b), c)`, returning a single leaf directly. For a lone `-0.0`,
built-in addition gives `+0.0`. Multiplication and a custom addition preserve
`-0.0`. Each step rounds in the prepared dtype. On BF16 input `[256, 1, 1]`
the result is 256. Casting the input to FP32 before the call gives 258.

A single Triton program can load a row in two pieces. Use one accumulator in
logical position order. In FP32 the row `[1e8, 1, -1e8, 1]` yields 1. Summing
the halves independently and then adding their subtotals yields 0.

For example, to compute one product per row, choose a `ReductionOrdering`
member on the host. Pass its `.value` as the fused kernel's `ORDER` argument
and use the same member in the eager reference. Both results have shape
`(rows,)` for input of shape `(rows, columns)`.

```python
import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def row_products(tile, ORDER: tl.constexpr):
    return triton_ordered.reduce(tile, -1, triton_ordered.mul, reduction_ordering=ORDER)


def reference_row_products(x, member):
    return torch_ordered.reduce(x, -1, torch.mul, reduction_ordering=member.value)
```

Both entry points require a positive reduction-axis length. The caller handles
logical empty rows and chooses the values for masked lanes. For example, a
fused kernel can compute a sum of squares on a fixed-width tile.

```python
offsets = tl.arange(0, BLOCK)  # BLOCK is at least 1
x = tl.load(row_ptr + offsets, mask=offsets < n_cols, other=0)
total = triton_ordered.sum(x * x)
```

When `n_cols == 0`, every lane holds zero and this sum returns zero. A caller
that assigns 7 to a logical empty row can select `tl.where(n_cols == 0, 7.0, total)`
in the same kernel. A row of real zeros still sums to zero.

In PyTorch, reducing shape `(2, 0)` on axis 1 raises `ValueError`. The caller
handles those two empty rows. Shape `(0, 3)` on the same axis has zero output
rows and returns an empty tensor of shape `(0,)`.

## Adding a strategy

Import `ReductionOrdering` from `rl_engine.contracts.operators.ordered_reduction`.
Add one enum member in the same PR as its PyTorch and Triton implementations.
`reduction_ordering=None` uses the available `LEFT_FOLD` on this branch.
The release default will be chosen after the strategies have been benchmarked.

The `order` pytest fixture and the benchmark iterate over the enum. Each new
member runs the CPU sum tests and gets a benchmark case for each backend.
Exact integer-valued BF16 and FP32 inputs cover row lengths 1, 5, 255, 256,
257 and 513. The row `[M, 1, -M, 1]` distinguishes the three RFC trees with
`M=1e8` in FP32 and `M=1024` in BF16. Its output bits must match when run
alone or as the middle row of a contiguous or strided batch, including in
inference mode. Two-element rows exercise addition, multiplication and a custom
subtraction combiner. For comparisons between backends, pass the reference,
training and inference callables to `check_row_results`. Each receives the
original read-only input view, including its strides and storage offset. The
fixture saves the reference shape, dtype and output bits before training, then
checks each result before another call can reuse its buffer.

## Checking the framework

```bash
python -m pytest -q tests/ops/reduction tests/benchmarks/test_ordered_reduction.py
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --operation sum
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --list-inputs
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --measure --operation sum --warmup 5 --repeats 20
```

The benchmark CLI lists providers by default. Pass `--measure` to compare the
ordered outputs bit for bit and emit the synchronized GPU timings as JSON lines.
Use `--list-inputs` to see the row count, source length, padded width, dtype and
column stride of each input.
`benchmark_inputs(operation, device=device)` yields `(source_length, x)` for
1 and 32 rows of length 255, 256, 257, 513 and 4096. A CPU generator seeded
with 0 draws FP32 standard-normal samples. For multiplication, clamp each sample
to `[-1, 1]`, divide by 128 and add 1 before casting to BF16. Each operation
uses the BF16 values and their exact FP32 casts. Contiguous and stride-two
views contain the same logical values. For example, lengths 255, 256 and 257 use
padded widths 256, 256 and 512. Padding uses zero for sum, addition and
subtraction, or one for multiplication.

To time one input, bind all providers to the same tensor and axis. In the
example below, the caller supplies `launch_native_sum` and `launch_ordered_sum`
to launch the two Triton kernels, and `synchronize` to wait for `device`.
Check the ordered pair on this input before timing it. Comparing integer
views of the same width also checks signed zero. The two native sums serve
as timing baselines and can use different reduction trees.

```python
from functools import partial

from benchmarks.operators.reduction.benchmark_ordered_reduction import (
    benchmark_inputs,
    run_benchmark,
)
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

source_length, x = next(benchmark_inputs("sum", device=device))
providers = {
    "tl.sum": partial(launch_native_sum, x, axis=-1),
    "torch.sum": partial(torch.sum, x, dim=-1, dtype=x.dtype),
    "triton": partial(launch_ordered_sum, x, axis=-1),
    "pytorch": partial(torch_ordered.sum, x, axis=-1),
}
bits = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
for member in ReductionOrdering:
    actual = providers["triton"](reduction_ordering=member.value)
    expected = providers["pytorch"](reduction_ordering=member.value)
    if actual.dtype != x.dtype or expected.dtype != x.dtype:
        raise ValueError(f"Expected {x.dtype} output for {member.value}")
    torch.testing.assert_close(actual.view(bits), expected.view(bits), rtol=0, atol=0)

samples = run_benchmark("sum", providers, synchronize=synchronize)
```

`samples["torch.sum", None]` contains the native PyTorch times in microseconds.
For a registered `member`, `samples["triton", member.value]` and
`samples["pytorch", member.value]` contain the two sets of ordered timings.

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
