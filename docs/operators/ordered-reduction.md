# Ordered reductions

The Triton and PyTorch entry points share two signatures. A fused kernel imports
`ordered` from `rl_engine.backends.shared.triton.reduction`. Its eager reference
imports `ordered` from `rl_engine.reference.reduction`.

```python
sum(input, axis=None, reduction_ordering=None)
reduce(input, axis, combine_fn, reduction_ordering=None)
```

The API reduces the selected axis in the input dtype. Negative axes count from the
end and `axis=None` selects all elements in logical row-major order.
`sum` passes its arguments to `reduce` with built-in addition. Triton's
`ordered.add` and `ordered.mul` correspond to `torch.add` and `torch.mul`.

Both entry points require a positive reduction-axis length. The caller handles
logical empty rows and chooses the values for masked lanes. For example, a
fused kernel can compute a sum of squares on a fixed-width tile.

```python
offsets = tl.arange(0, BLOCK)  # BLOCK is at least 1
x = tl.load(row_ptr + offsets, mask=offsets < n_cols, other=0)
total = ordered.sum(x * x)
```

When `n_cols == 0`, every lane holds zero and this sum returns zero. A caller
that assigns 7 to a logical empty row can select `tl.where(n_cols == 0, 7.0, total)`
in the same kernel. A row of real zeros still sums to zero.

In PyTorch, reducing shape `(2, 0)` on axis 1 raises `ValueError`. The caller
handles those two empty rows. Shape `(0, 3)` on the same axis has zero output
rows and returns an empty tensor of shape `(0,)`.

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
