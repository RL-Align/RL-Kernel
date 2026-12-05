# Ordered reductions

The Triton and PyTorch entry points share two signatures. A fused kernel imports
`ordered` from `rl_engine.backends.shared.triton.reduction`. Its eager reference
imports `ordered` from `rl_engine.reference.reduction`.

```python
sum(input, axis=None, reduction_ordering=None, empty_value=None, axis_is_empty=False)
reduce(input, axis, combine_fn, reduction_ordering=None, empty_value=None, axis_is_empty=False)
```

The API reduces the selected axis in the input dtype. Negative axes count from the
end and `axis=None` selects all elements in logical row-major order.
`sum` passes its arguments to `reduce` with built-in addition. Triton's
`ordered.add` and `ordered.mul` correspond to `torch.add` and `torch.mul`.

A zero-length reduction axis requires a scalar `empty_value`. At `axis=1`,
shape `(2, 0)` with `empty_value=7` returns `[7, 7]` in the input dtype.
The PyTorch reference reads the tensor's shape and raises `ValueError` for a
missing fill. Shape `(0, 3)` has zero output rows and returns shape `(0,)`.

Inside a fused Triton kernel, a physical tile has positive width. If the
logical row can be empty, pass a scalar predicate along with the tile. For
example, a program processing one row can compute a sum of squares directly:

```python
offsets = tl.arange(0, BLOCK)  # BLOCK is at least 1
x = tl.load(row_ptr + offsets, mask=offsets < n_cols, other=0)
total = ordered.sum(x * x, empty_value=7, axis_is_empty=(n_cols == 0))
```

An empty row produces 7. A row containing real zeros takes the selected
reduction path and sums to zero. The predicate applies to the whole axis
in this program. On a nonempty row every prepared lane participates,
including caller-supplied padding. Call `ordered.sum(x)` for a known
nonempty tile. A known empty axis without a fill fails Triton compilation.
A runtime predicate also requires a fill because it can select the empty
branch at execution time. The PyTorch reference accepts the same keyword
when comparing padded tiles.

## Adding a strategy

`COLUMN_FOLD_256` accumulates the values in each of 256 columns in input
order. For example, a row of 513 terms gives column zero the indices 0, 256,
and 512. The column totals are then combined at distances 128, 64, down to 1.
Built-in addition starts each column at positive zero and multiplication at
one. A custom function starts at its first occupied slot. Unpaired column
totals carry forward. Padding in the caller's tile counts as input to the tree.
Boolean addition wraps in one bit. Cast a mask to a wider integer before
calling `sum` to count its true entries.

Add each enum member alongside its PyTorch and Triton implementations.
Omitting the ordering currently selects the only implemented strategy.
Task 5 will choose the release default after comparing all strategies.

The `order` pytest fixture and the benchmark iterate over the enum. Each new
member runs the CPU sum tests and gets a benchmark case for each backend.
Exact integer-valued BF16 and FP32 inputs cover row lengths 1, 5, 255, 256,
257 and 513. The row `[M, 1, -M, 1]` distinguishes the three RFC trees with
`M=1e8` in FP32 and `M=1024` in BF16. Its output bits must match when run
alone or as the middle row of a contiguous or strided batch, including in
inference mode. Two-element rows exercise addition, multiplication and a custom
subtraction combiner. For comparisons between backends, pass the reference,
training and inference callables to `check_row_results`. It checks shape, dtype
and output bits on the same input.

## Checking the framework

```bash
python -m pytest -q tests/ops/reduction tests/benchmarks/test_ordered_reduction.py
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --operation sum
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --list-inputs
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --measure --operation sum
```

The benchmark CLI lists providers by default. Use `--list-inputs` to see the
row count, source length, padded width, dtype and column stride of each input.
`benchmark_inputs(operation, device=device)` yields `(source_length, x)` for
1 and 32 rows of length 255, 256, 257, 513 and 4096. A fixed seed generates
BF16 values and their exact FP32 casts. Contiguous and stride-two views contain
the same logical values. For example, source lengths 255, 256 and 257 use
padded widths 256, 256 and 512. Padding uses zero for sum, addition and
subtraction, or one for multiplication.

For each input, bind all providers to the same prepared tensor `x` and call
`run_benchmark(operation, providers, synchronize=...)`. The harness collects
raw end-to-end samples in microseconds. For addition it runs native `tl.sum`
and `torch.sum` once per workload, then measures the `triton` and `pytorch`
providers for each registered ordering.

On a GPU, `--measure` first compares both ordered outputs bit for bit for each
input. It writes newline-delimited JSON with the GPU and software versions,
followed by the median and individual end-to-end samples for each provider.
Use `--operation add`, `mul`, or `sub` to exercise the general reduction.

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
