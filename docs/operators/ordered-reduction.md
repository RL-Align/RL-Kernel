# Ordered reductions

The Triton and PyTorch entry points share two signatures. A fused kernel imports
`ordered` from `rl_engine.backends.shared.triton.reduction`. Its eager reference
imports `ordered` from `rl_engine.reference.reduction`.

```python
sum(input, axis=None, reduction_ordering=None, empty_value=None)
reduce(input, axis, combine_fn, reduction_ordering=None, empty_value=None)
```

Both entry points remove the selected axis. Negative axes count from the end.
`axis=None` flattens in logical row-major order. The input dtype sets the precision.
`sum` passes its arguments to `reduce` with built-in addition. Triton's
`ordered.add` and `ordered.mul` correspond to `torch.add` and `torch.mul`.

A zero-length reduction axis requires a scalar `empty_value`. At `axis=1`,
shape `(2, 0)` with `empty_value=7` returns `[7, 7]` in the input dtype.
Omitting the value or passing `None` raises `ValueError`. Shape `(0, 3)` has
zero output rows and returns shape `(0,)`. The eager entry point calls
`rl_engine.contracts.operators.ordered_reduction.empty_result` for zero-element
inputs. A Triton caller uses the same helper before launch.

## Adding a strategy

`ReductionOrdering` names the three planned strategies. The common framework
handles the API and dispatch. Until a strategy is implemented, a nonempty input
reports that strategy's name, including for a single element.

1. Add the PyTorch implementation to `_IMPLEMENTATIONS`. It receives the input
   with the reduction axis last and the original binary combiner.
2. Connect the matching branch of Triton's `_reduce_axis` to an inlined
   `@triton.jit` function. It receives the prepared tile, normalized axis and
   compile-time combiner.
3. Use the shared `order` pytest fixture to exercise each ordering.
   `check_row_results` takes the same input and three callables for the PyTorch
   reference, training and inference. It checks shape, dtype and output bits.
   The strategy PR supplies the real callables and records its device results.

Omitted and explicit `None` orderings use the same provisional default.
The release default will be selected after benchmarking all three implementations.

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
`triton` and `pytorch` providers for every ordering. Other combiners run
only the two ordered providers. Use `orderings=[ReductionOrdering.LEFT_FOLD]`,
for example, to benchmark a strategy as soon as its implementations are ready.

The [implementation plan](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan)
lists the per-strategy numerical acceptance cases and benchmark workloads.
