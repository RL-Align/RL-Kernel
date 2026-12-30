# Batch-invariant token linear

Use the same projection for a single token, a batch of tokens or packed Q/K/V
weights. The caller chooses the projection dimensions and bias.

```python
from rl_engine.backends.cuda.gemm.token_linear import token_linear

y = token_linear(x, weight, bias)
```

The CUDA operator takes BF16 `x[..., K]` and `weight[N, K]` with an optional
BF16 or FP32 `bias[N]`. Each row accumulates in FP32 in a fixed order. Bias
is added in FP32 before rounding once to BF16. Set `out_dtype=torch.float32`
to inspect the accumulator. The output shape is `[..., N]`.

The handwritten SM90 [deterministic GEMM](det-gemm.md) rounds each 32-term
partial sum to BF16 before merging. Adding bias to the BF16 output of
`DetGemmOp.linear` can differ from adding it to the FP32 accumulator here.

By default, for BF16 inputs, Triton uses 64×64 tiles for up to 1,048,576 output
elements and 128×128 tiles for larger outputs. On SM90, small tiles use five pipeline
stages when K ≥ 320 and three otherwise. For at least 4,194,304 output elements
and K ≥ 1,024, SM90 uses 128×256 tiles. All configurations traverse K in the
same order, 64 elements at a time. The kernel omits K bounds checks when K
is divisible by 64.

Flattening strided inputs to `M` rows may require a copy. For each Triton
GEMM with output `[M, N]`, the [CUDA grid limits](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
require `ceil(M / BM) ≤ 2³¹ − 1` and `ceil(N / BN) ≤ 65,535`. At the default `BM=128`,
70,000 rows use 547 blocks along x. Both backends reduce bias gradients
in blocks of 32 columns, so computing `db` requires `N ≤ 2,097,120`.

By default the tile follows the output size M × N, so the row count can change
it. Pass `fixed_tile=True` to keep the same tile for every row count.
BF16 products then use one tile for every size: 64×128, K in ascending blocks of
64, and 8 warps, in the forward product and in both gradient products. On SM90
the pipeline stages of the weight gradient still follow the row count; they do not
change the order of the sum. Only `backend="triton"` has this option;
`backend="quack"` raises a `ValueError`.

For aligned BF16 products, eager execution reuses a Triton launcher or a
Quack execution plan. RL-Kernel's launcher cache holds up to 128 entries.
Triton and Quack manage their own caches separately. The launcher key
includes the device, matrix dimensions and strides, backend, weight
orientation, bias type (absent, BF16 or FP32) and `fixed_tile`. Each call uses the current
tensors and CUDA stream. The cache retains no tensors. FP32 results and
`torch.compile` bypass this cache. Misaligned Triton views use regular JIT
dispatch.

On SM90 and SM100, `backend="quack"` uses `quack-kernels`. With the plan
API, small SM90 outputs (up to 1,048,576 elements) use 64×128 tiles without
clustering. Larger outputs and SM100 use Quack's architecture defaults.
Older releases without plan replay use Quack's untuned GEMM interface.
Quack requires 16-byte aligned operands and bias. Each output row must span
a multiple of 16 bytes (8 BF16 or 4 FP32 elements). For BF16 output, Quack
also requires K divisible by 8 when computing input or weight gradients.
This extra constraint does not apply to inference or bias-only gradients.
Backward copies the upstream gradient only if a Quack GEMM needs a different layout.

FP32 upstream gradients use the IEEE Triton path for both backends. Bias
gradients accumulate in FP32 in groups of 256 rows, then in group order.
There is no cuBLAS fallback.

With identical weights and upstream rows, regrouping tokens preserves each
output row and input gradient. Weight and bias gradients reduce the rows
of one call in a fixed order. Accumulating separately rounded microbatch
gradients can change their bits.

Packing Q/K/V into one weight gives the same output and weight-gradient
bytes as three projections. The packed input gradient rounds once after
the full dot product. Three separate calls round their input gradients
before autograd adds them, so their sum can differ. We check both against
the same FP64 reference under the WS1 gradient tolerance. Keep the packing
fixed across training runs that require bitwise reproducibility.

Avoiding split-K limits scheduling choices. Across [21 BF16 shapes on H100](https://github.com/RL-Align/RL-Kernel/pull/1493) with the default tile,
median forward throughput was 80.7% of cuBLAS for Triton and 81.8% for
Quack. Including backward, the medians were 76.1% and 80.8%, respectively.

## Limits

- Second derivatives are not supported. With `create_graph=True`, a loss made of
  the gradient alone raises; a loss that adds other terms silently misses the
  second-order part.
- A `torch._neg_view` input silently gives wrong values.

## LingBot-VLA 2.0

This operator covers the widths of the BF16 projections of the vision tower, the
mergers, the prefix model, the action expert, the action and time projections
and the value head, except the router and the routed experts (rows 13 to 15 of
[RFC #1539](https://github.com/RL-Align/RL-Kernel/issues/1539)). `patch_embed`
calls it; the other layers are not bound yet (row 25). Call it with
`fixed_tile=True` there:

```python
y = token_linear(x, weight, bias, fixed_tile=True)
```

```bash
python -m benchmarks.operators.gemm.benchmark_token_linear --profile lingbot-vla2
```

`action_projection` in `rl_engine.models.lingbot_vla2.action_projections` calls it that way for
the state, action and time layers (row 06). `time_embedding` gives the time features, and
`suffix_embeddings` composes the state and action tokens from the layers that the caller passes.
The time features are computed in FP32 and rounded to BF16. `time_embedding` is a graph break
under `torch.compile`.

## Reproduce

Run from the repository root. The operator check uses the WS1 reduction
tolerances. The benchmark reports median wall time against PyTorch/cuBLAS, and
the peak memory that one step adds, without and with the cuBLAS workspace. Its
default profile has 256, 390 and 2,730 tokens; `lingbot-vla2` has 1, 51, 286
and 768 rows for each of 1, 4 and 16 samples, and also times `fixed_tile=True`.
Add `--quack` to include the optional backend.

```bash
python -m pytest -q tests/ops/gemm/test_token_linear.py
python tools/validation/operators/check_operator.py --op token_linear --candidate cuda --device cuda --dtype bf16 --batch 1 --seq 256 --k-dim 192 --n-dim 2048 --check-grad
python -m benchmarks.operators.gemm.benchmark_token_linear
```

Adapted from [Wan row 07 by @daii-0818](https://github.com/RL-Align/RL-Kernel/pull/1364)
for [Cosmos3 row 10](https://github.com/RL-Align/RL-Kernel/issues/1476).
