# Ordered reductions

Use `sum` or `reduce` inside a fused Triton kernel to select the tree for values it
already holds. The eager PyTorch reference accepts the same arguments. A fixed strategy
preserves the pairs of logical positions for a given axis length. Bitwise comparisons
require identical input bits, combiner, dtype, padding and floating-point settings.

```python
from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered as torch_ordered

order = ReductionOrdering.INNER_TREE.value
# Inside @triton.jit, with the host passing order as ORDER: tl.constexpr
row_sum = ordered.sum(tile, axis=-1, reduction_ordering=ORDER)
# Matching eager call
reference = torch_ordered.sum(x, axis=-1, reduction_ordering=order)
```

```python
sum(input, axis=None, reduction_ordering=None, empty_value=None)
reduce(input, axis, combine_fn, reduction_ordering=None, empty_value=None)
```

- Both calls remove one axis. A negative axis counts from the end. Passing `axis=None`
  flattens in logical row-major order. Cast the input before calling to change the
  arithmetic and output dtype.
- `sum` calls `reduce` with built-in addition. The named combiners `ordered.add` and
  `ordered.mul` correspond to `torch.add` and `torch.mul`. A custom elementwise
  binary function receives left and right operands in tree order and returns their dtype.
- A zero-length reduction axis requires a scalar `empty_value` or raises `ValueError`.
  For a zero-element input, Triton callers call
  `rl_engine.contracts.operators.ordered_reduction.empty_result(x, axis, empty_value)`
  before launch. At `axis=1`, shape `(2, 0)` needs two fill values whereas `(0, 3)`
  returns shape `(0,)` with no fill. A nonempty axis ignores `empty_value`.
- The PyTorch reference implements all three trees. The initial Triton framework
  handles singleton axes. Each multi-element strategy has an explicit compile-time
  dispatch branch for its implementation PR. Both backends currently resolve an omitted
  ordering to the RFC reference's provisional `COLUMN_FOLD_256`.

## Developing a strategy

Implement its multi-element helper in the shared Triton backend and connect the
matching branch of `ordered.reduce`. Accept a tensor tile in one program. Callers
prepare padding in the final terms and preserve the same tile width across runs.
The independent PyTorch reference defines the pairs and the rounding at each step.

```bash
python -m pytest tests/ops/reduction/test_ordered_reduction.py -q
python -m pytest tests/ops/reduction/test_triton.py -q
python -m benchmarks.operators.reduction.benchmark_ordered_reduction --json ordered-timings.json
```

Both the GPU conformance suite and the benchmark iterate over `ReductionOrdering`.
For a strategy PR, run `-k 'conformance and LEFT_FOLD'` (substitute the strategy
name) as well as the shared framework checks. An unimplemented multi-element tree
fails conformance. The benchmark reports failed providers, finishes the other
measurements and exits nonzero if any failed. For a framework smoke benchmark,
use `--lengths 1`; a singleton does not measure the multi-element algorithm.

The sum benchmark times native `tl.sum` and `torch.sum` once per configuration and
each ordered backend for each strategy. `--operation mul` or `sub` exercises
general reduction. Times include allocation, submission and device completion.
The JSON records the original length, actual padded width, strides, device,
software versions, raw samples and medians.

The implementation plan and per-strategy acceptance cases are in [RFC #728](https://github.com/RL-Align/RL-Kernel/issues/728#user-content-implementation-plan).
