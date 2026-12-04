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
zero output rows and returns shape `(0,)`. The eager entry point calls
`rl_engine.contracts.operators.ordered_reduction.empty_result` for zero-element
inputs. A Triton caller uses the same helper before launch.

## Adding a strategy

The framework starts with an empty `ReductionOrdering` enum and a placeholder
in each backend's `reduce` for nonempty inputs. Add one enum member in the
same PR as its PyTorch and Triton implementations. The release default will be
chosen after the strategies have been benchmarked.

The `order` pytest fixture and the benchmark iterate over the enum. A new
member automatically gets a PyTorch sum smoke test and a benchmark case for
each backend. For numerical acceptance, pass that ordering and the reference,
training and inference callables to `check_row_results`. It checks shape, dtype
and output bits on the same input.

## Checking the framework

```bash
python -m pytest -q tests/ops/reduction tests/benchmarks/test_ordered_reduction.py
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --operation sum
```

The second command lists the benchmark cases. For measurements, use
`run_benchmark(operation, providers, synchronize=...)`. Bind each provider to
the same prepared workload and supply its device's completion barrier. The
harness collects raw end-to-end samples in microseconds. For addition it runs
native `tl.sum` and `torch.sum` once per workload, then measures the
`triton` and `pytorch` providers for each registered ordering.
The initial sum benchmark therefore lists just the two native baselines.

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
