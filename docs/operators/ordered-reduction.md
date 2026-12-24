# Ordered reductions

Use these helpers when a fused Triton kernel and an eager PyTorch reference
need to combine the same values in the same order. They share two signatures.
The registered strategies are `COLUMN_FOLD_256`, `LEFT_FOLD`, and `INNER_TREE`.
The Triton backend targets Triton 3.4.0 or later for scalar results via
`tl.reshape(values, ())`.

```python
sum(input, axis=None, reduction_ordering=ReductionOrdering.INNER_TREE)
reduce(input, axis, combine_fn, reduction_ordering=ReductionOrdering.INNER_TREE)
```

The API reduces the selected axis in the input dtype. For a tensor of rank
`r > 0`, an explicit axis must satisfy `-r <= axis < r`. Negative axes count
from the end, and `axis=None` selects all elements in logical row-major order.
A scalar accepts `None`, `0`, or `-1` and returns its input. In PyTorch,
reducing a scalar or a width-one axis may return the input or a view of it.
Call `.clone()` before writing to the result if the input must stay unchanged.
An invalid axis raises `IndexError("axis out of range")` in PyTorch and
triggers a Triton compile-time assertion with the same message.

`sum` passes its arguments to `reduce` with `ordered.add`. On either backend,
`ordered.add(left, right)` and `ordered.mul(left, right)` use elementwise
addition and multiplication. Use `ordered.reduce(x, -1, ordered.mul)` for a product.
The strategy controls which operands are combined and in what order. The caller
chooses the operand dtype and a binary function supported for that dtype on each
backend. Matching results across backends requires matching arithmetic as well
as matching input values, padding and order. For example, to count true entries,
pass `mask.to(torch.int32)` to the PyTorch sum and `mask.to(tl.int32)` to the Triton sum.

Both packages export the same `ReductionOrdering` enum alongside `ordered`.
Omitting `reduction_ordering` or passing `None` selects `INNER_TREE` for both
`sum` and `reduce`. The default stays fixed across devices, batch sizes and layouts.

Changing the tree can change the result. For the FP32 row `[1e8, 1, -1e8, 1]`,
`INNER_TREE` gives `+0.0`, `COLUMN_FOLD_256` gives `2.0` and `LEFT_FOLD` gives
`1.0`. To reproduce the previous default, pass `COLUMN_FOLD_256` explicitly.

```python
from rl_engine.reference.reduction import ReductionOrdering, ordered

total = ordered.sum(x, reduction_ordering=ReductionOrdering.COLUMN_FOLD_256)
```

For one product per row, pass the same enum member to the fused kernel and the
eager reference. Within the kernel, `ORDER` is a compile-time constant. To fix a
strategy inside the kernel, bind `order: tl.constexpr = triton_ordered.ReductionOrdering.COLUMN_FOLD_256`
and pass `order` to the reducer. This annotation also works with Triton 3.4,
which requires the enum to be wrapped before it crosses a JIT function call.

```python
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def row_products(tile, ORDER: tl.constexpr):
    return triton_ordered.reduce(tile, -1, triton_ordered.mul, reduction_ordering=ORDER)


def reference_row_products(x, member):
    return torch_ordered.reduce(x, -1, torch_ordered.mul, reduction_ordering=member)
```

## Preparing and launching a reduction

Both backends require a positive power-of-two reduction width. For a given
logical row, keep the prepared width and padding identical in training and
inference. Neither the batch size nor an autotuned `BLOCK` should change them.
For example, always reduce 257 terms in the same 512 lanes. Pad the final
terms after any computation that could change the padding value.

Each row must fit in one tile in one Triton program. Splitting a row across
programs makes the caller responsible for preserving the original tree.
Combining independent partial sums can change the rounding order.

### Floating-point settings

Set `enable_fp_fusion=False` on the **outer kernel launch** when matching
a PyTorch reference that rounds multiplication and addition separately.
For example, a fused multiply-add in `x * x + x` rounds once and can change
the values entering the reduction. Fixing the tree cannot recover those bits.

For a contiguous FP32 row on the current device, the caller can compute a
sum of squares with one program. Zero padding stays zero after squaring.

```python
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered


@triton.jit
def sum_squares(row_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(row_ptr + offsets, mask=offsets < n_cols, other=0.0)
    total = triton_ordered.sum(x * x)
    tl.store(out_ptr, total)


out = row.new_empty(())
width = triton.next_power_of_2(max(1, row.numel()))
sum_squares[(1,)](row, out, row.numel(), BLOCK=width, enable_fp_fusion=False)
```

### Empty rows

When `n_cols == 0`, every lane holds zero and this sum returns zero. A caller
that assigns 7 to a logical empty row can select `tl.where(n_cols == 0, 7.0, total)`
in the same kernel. A row of real zeros still sums to zero.

Handle a physically zero-width reduction axis before invoking either reducer.
The PyTorch reference raises `ValueError` for a zero or non-power-of-two
reduction width, including the flattened width when `axis=None`.
For shape `(2, 0)` along axis 1, the caller chooses a value for each of the two
empty rows or raises an error. With a positive width and zero output positions,
the caller can return the empty output immediately. For example, `(2, 3, 0)`
along axis 0 gives shape `(3, 0)`. The PyTorch reference preserves this shape
and its gradient connection when called directly.

## Column fold (`COLUMN_FOLD_256`)

For widths up to 256, the prepared row provides the initial column values.
For larger widths, split the row into blocks of 256. Start each column at
its value in block zero, then combine the same column from each later block
in order. For 513 source values padded to 1,024 lanes, column zero combines
`x[0]`, `x[256]`, `x[512]`, and the caller's padding at `x[768]`.
Merge the first and second halves of the column totals until one value remains.
With 256 columns, the pairing distances are 128, 64, 32, 16, 8, 4, 2 and 1.
A single input retains its exact bits.

Triton gathers columns from the full tile. Check the shared memory required
for the chosen shape, strides, warp count and compiler version. Even one
contiguous FP32 row of 32,768 terms exceeded the A40 limit with Triton 3.4.0
and four warps. Packing several long rows into one program can also exceed
the device limit. Changing the ordering to fit a device can change the result.

## Sequential fold (`LEFT_FOLD`)

Each call reduces one prepared tile. Start with the first value along the axis
and combine each subsequent value on the right. For a row `[a, b, c, d]`,
every combiner `f` follows `f(f(f(a, b), c), d)`.
A Triton program fetches neighboring terms in groups. For a single row wider
than 16,384 elements, it processes chunks of 16,384 to limit shared memory
use. The last accumulator of each chunk becomes the starting value for the
next one. The eager PyTorch reference creates its operand views in batches.
Both apply `f` once per subsequent element in the original order.
A single input returns its original bits, including `-0.0`. On BF16 input
`[256, 1, 1, 0]` each addition of one rounds back to 256. Preparing that
same input in FP32 gives 258.

## Inner tree (`INNER_TREE`)

Pair adjacent values in each round and preserve left and right operand order.
For `[a, b, c, d]`, combine `a` with `b` and `c` with `d` before combining
the two results. This order differs from column fold even for short tiles.
The caller supplies the same power-of-two tile and dtype to both backends.
For a sum of five `-0.0` terms, append three `+0.0` terms to form an
eight-lane tile. The expected sum is `+0.0` on both backends.

The existing Triton [`pair_tree_sum` and `pair_tree_sum_rows`](https://github.com/RL-Align/RL-Kernel/blob/06d5a59f0701d58243846c5f3ab7acccf5faf239/rl_engine/backends/shared/triton/pair_tree.py)
and PyTorch [`adjacent_pair_sum`](https://github.com/RL-Align/RL-Kernel/blob/06d5a59f0701d58243846c5f3ab7acccf5faf239/rl_engine/reference/loss/group_advantages.py#L42-L47)
also pair adjacent terms. When migrating a caller, check its padding, dtype
and floating-point settings against the original implementation.

### Why this is the default

We compared 540 sum configurations per GPU on an NVIDIA A40 and an AMD
Instinct MI350X with Triton 3.7.1. For each configuration, we took the median
of three runs, each with two warmups and seven timed calls. `INNER_TREE`
finished within 3% of the fastest ordered Triton strategy in 463 of 540
configurations on the A40 and 521 of 540 on the MI350X. It was the fastest
ordered PyTorch implementation in 1,079 of 1,080 configurations.

`COLUMN_FOLD_256` won more often at source lengths 257 through 2,048.
At lengths of 4,096 or more, `INNER_TREE` was fastest in 275 of 288 Triton
cases. We use one default across both backends so that changing the device
or batch size preserves the reduction order. The
[benchmark results](https://github.com/RL-Align/RL-Kernel/pull/1282)
also include the native sums as timing baselines.

## Adding a strategy

Each strategy decides which operands to pass to the supplied `combine_fn` and
in what order. A lone input is already its result.

Import `ReductionOrdering` from `rl_engine.contracts.operators.ordered_reduction`.
Add the member alongside both implementations. Put each strategy in a module
of the same name under `rl_engine/backends/shared/triton/reduction/order/`
and `rl_engine/reference/reduction/order/`, for example `column_fold_256.py`.
Keep the built-in binary functions in each backend's `order/combiners.py`.
Register each strategy in the public entry point, `reduction/ordered.py`.
Both backends pass `(input, axis, combine_fn)` to the strategy with the original
tensor shape. The strategy arranges the selected axis for its own computation.
Use the enum member as the PyTorch key. In the Triton entry point, add a
keyword matching the member's string value to `builtins.dict(...)`. The lookup
runs at compile time. Both backends read `DEFAULT_ORDERING` from the shared contract.

The `order` pytest fixture and the benchmark iterate over the enum. Each new
member runs the CPU sum tests and gets a benchmark case for each backend.
Exact integer-valued BF16 and FP32 inputs cover source lengths 1, 5, 255, 256,
257 and 513, padded to the same widths as the Triton tiles. The row
`[M, 1, -M, 1]` distinguishes the three RFC trees with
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
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --measure --operation sum
```

The benchmark CLI lists providers by default. With an empty ordering registry,
`sum` and `add` print a notice that only the two native baselines are available.
Listing or timing `mul` or `sub` reports an error until a strategy is available.
Use `--list-inputs` to inspect all 540 configurations per operation without
allocating the input tensors. `benchmark_inputs(operation, device=device)`
yields `(source_length, x)` for each combination of the following dimensions.

- Source lengths 16, 32, 64, 128, 255, 256, 257, 512, 513, 1024, 2048, 4096, 8192, 16384 and 32768
- Row counts 1, 8, 32, 128, 512 and 2048
- FP16, BF16 and FP32
- Column strides 1 and 2

A CPU generator seeded once with 0 draws one FP32 batch per length from a
standard normal distribution. For multiplication, clamp each sample to `[-1, 1]`, divide by
128 and add 1. Cast the same FP32 batch directly to each dtype and take row
prefixes for smaller batches. Contiguous and stride-two views contain the same
logical values. Lengths 255, 256 and 257 use padded widths 256, 256 and 512.
Padding uses zero for sum, addition and subtraction, or one for multiplication.

To time one input, bind all providers to the same tensor and axis. In the
example below, the caller supplies `launch_native_sum` and `launch_ordered_sum`
to launch the two Triton kernels, and `synchronize` to wait for `device`.
Check the ordered pair on this input before timing it. Comparing raw byte
views also checks signed zero. The two native sums serve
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
for member in ReductionOrdering:
    actual = providers["triton"](reduction_ordering=member)
    expected = providers["pytorch"](reduction_ordering=member)
    if actual.dtype != x.dtype or expected.dtype != x.dtype:
        raise ValueError(f"Expected {x.dtype} output for {member.value}")
    torch.testing.assert_close(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8), rtol=0, atol=0
    )

samples = run_benchmark("sum", providers, synchronize=synchronize)
```

`samples["torch.sum", None]` contains the native PyTorch times in microseconds.
For a registered `member`, `samples["triton", member.value]` and
`samples["pytorch", member.value]` contain the two sets of ordered timings.

On a GPU, `--measure` first compares both ordered outputs bit for bit for each
input. It writes newline-delimited JSON with the GPU and software versions,
followed by the median and individual end-to-end samples for each provider.
Use `--operation add`, `mul`, or `sub` to exercise the general reduction.

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
