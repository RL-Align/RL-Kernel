# Ordered reductions

The Triton and PyTorch entry points share two signatures. A fused kernel imports
`ordered` from `rl_engine.backends.shared.triton.reduction`. Its eager reference
imports `ordered` from `rl_engine.reference.reduction`.

```python
sum(input, axis=None, reduction_ordering=None, empty_value=None)
reduce(input, axis, combine_fn, reduction_ordering=None, empty_value=None)
```

The API reduces the selected axis in the input dtype. Negative axes count from the
end and `axis=None` selects all elements in logical row-major order.
`sum` passes its arguments to `reduce` with built-in addition. Triton's
`ordered.add` and `ordered.mul` correspond to `torch.add` and `torch.mul`.

A zero-length reduction axis requires a scalar `empty_value`. At `axis=1`,
shape `(2, 0)` with `empty_value=7` returns `[7, 7]` in the input dtype.
Omitting the value or passing `None` raises `ValueError`. Shape `(0, 3)` has
zero output rows and returns shape `(0,)`.

PyTorch `reduce` and Triton launchers share `ordered.reduce_if_empty`.
Before launching a Triton kernel, pass the tensor with the shape and dtype
that the reduction will use. The helper returns the result on the input
device for empty inputs and `None` for nonempty inputs, including rows of zeros.

```python
empty_output = ordered.reduce_if_empty(x, axis=-1, empty_value=empty_value)
if empty_output is not None:
    return empty_output
```

## Adding a strategy

The framework starts with an empty `ReductionOrdering` enum and a placeholder
in each backend's `reduce` for nonempty inputs. Add one enum member in the
same PR as its PyTorch and Triton implementations. The release default will be
chosen after the strategies have been benchmarked.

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

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
