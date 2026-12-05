# Muse LM-head numerical contract (proposal)

The [Muse manifest](https://github.com/RL-Align/RL-Kernel/pull/558) pins the
[Transformers output head](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L1165-L1172).
It fixes the score transformation below. The vocabulary reduction order and
test thresholds are proposed for the single-device WS1 operator.

## Model arithmetic

```text
x[j] = bf16(dot(hidden, weight[j]) + bias[j])
u[j] = bf16(multiplier * x[j])
q[j] = bf16(u[j] / cap)
t[j] = bf16(tanh(q[j]))
z[j] = bf16(cap * t[j])
```

The Muse head has no bias, multiplier 0.19611613513818404 and cap 20.
The fused GPU kernels accumulate the projection in FP32 and round to BF16
at each of the five model stores. The output and vocabulary statistics
are FP32. The pinned model's separate division and tanh stores matter.
For example, an already-scaled BF16 score of 1.75 produces 1.75 after
the Muse softcap. Applying the whole softcap in FP32 and rounding once
produces 1.7421875.

## Vocabulary reduction

A canonical tile contains 128 vocabulary entries, processed as two
64-column subtiles in ascending order. For each token position a tile
produces its maximum score, the shifted exponential sum over its
**non-target** columns, and the target score if present (zero otherwise).
Each subtile sums by repeatedly pairing the lower and upper halves.
The maximum includes the target column.

For a row, let `M` be the maximum across tiles and `Z` the selected score.
In ascending tile order accumulate
`R = sum(other_sum[t] * exp(tile_max[t] - M))`. The final values are

```text
logp = -log1p(R * exp(M - Z))
lse  = M + log(R + exp(Z - M))
```

A one-entry vocabulary gives positive zero for logp. The score cap bounds
`M - Z` by 40. Keeping the non-target terms together preserves small
probabilities when the selected score dominates.

## Backward

For upstream gradient `g`, the selected column receives `-g * expm1(logp)`
and each other column receives `-g * exp(z[j] - lse)`. The BF16 softcap
backward follows the model stores. CUDA and Triton share the fixed-order
Triton GEMM for recomputation and the hidden and weight gradients. Weight
gradient accumulation proceeds over row blocks of up to 256, and casts
each completed vocabulary chunk to the parameter dtype. The single-row-block
path writes the final BF16 gradient directly.

## Correctness checks

At the full Muse dimensions the runner checks the forward maximum absolute
error against 0.002, and the hidden and weight gradient normalized L2 errors
against 0.02 each. It uses an independent FP64 projection and normalization
with the model's BF16 stores. The comparison to an unrounded FP64 formula
is reported separately. These thresholds apply to this implementation's
tests. Strict CUDA/Triton comparisons use byte equality.

The concentrated-target test puts the high-scoring word at the first or
last vocabulary position. At `D=32` and `V=202048`, hidden is
`[1, 0, ...]` and the first weight column is +65 for the target and -65
elsewhere. All other weights are zero. With unit upstream gradient the
FP64 reference gives logp -3.41837e-5 and target weight gradient
4.58956e-6. The test checks the small forward value and both gradients.

See the [operator documentation](../operators/lm-head-softcap-logprob.md#reproduce)
for the CPU and GPU commands.
