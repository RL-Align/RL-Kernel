# Stable top-4 sigmoid router

[LingBot-VLA 2.0, RFC #1539 row 13](https://github.com/RL-Align/RL-Kernel/issues/1539)
routes each action token independently of its batch. The gate is frozen.
The input still receives a gradient through the selected weights.

```python
from rl_engine.ops.moe.expert_router import expert_router

result = expert_router(hidden.reshape(-1, 768), gate.weight, correction_bias)
plan = result.plan
dispatched_weights = result.weights.flatten()[plan.perm]
```

## Contract

All tensors are on one NVIDIA GPU. Inputs are finite BF16 values. Strided
inputs are made contiguous as needed. Use at least one token.

| Tensor | Shape | Dtype |
| --- | --- | --- |
| hidden, gate weight, correction bias | [T, 768], [32, 768], [32] | BF16 |
| logits | [T, 32] | FP32 |
| indices, weights, weights_fp32 | [T, 4] | int64, BF16, FP32 |
| plan.perm, plan.token, plan.inv | [4T], [4T], [T, 4] | int64 |
| plan.expert_offsets | [33] | int32 |

The registry ID is `rlkernel.cuda.expert_router.sigmoid_top4.v1` for training
and rollout. Both use Triton on CUDA with the same fixed FP32 GEMM for
projection and input gradients. There is no fallback. ROCm, distributed
routing, trainable gate parameters and higher derivatives are unsupported.

Use `s = 1 / (1 + exp(-logit))` in FP32 for both signs. Sort by descending
`s + bias`, breaking ties by ascending expert ID. For the four **unbiased**
scores in that order, divide by `(((s0 + s1) + s2) + s3) + 1e-20`, multiply
by four and round once to BF16. Only the four selected scores receive gradients.

A stable integer sort groups slots by expert, then token, then slot.
`perm[r] = 4 * token + slot` and `inv[token, slot] = r`. Expert e owns rows
`[expert_offsets[e], expert_offsets[e+1])`, possibly empty. Rebuild the plan
for each chunk. Row addresses are local to the chunk.

## Validation and timing

```bash
python -m pytest -qs tests/ops/moe/test_expert_router.py tests/runtime/test_expert_router_dispatch.py
python -m benchmarks.operators.moe.bench_expert_router
```

Compare with the [RLinf router arithmetic](https://github.com/RLinf/lingbot-vla-v2/blob/c1a56c5968d3/lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py#L279-L306)
using the WS1 reduction tier, TF32 off. Native top-k tie ordering and the
four-term reduction can differ. Tests count changed ordered routes, near
ties and weight differences, including a comparison that changes only the
sum. They also report choices and BF16 weight differences with RLinf's TF32 setting.
Strict chunks and repeats must match byte for byte within one profile.
For A09, apply `flip_router_input_bit(hidden, token, channel)` from
`rl_engine.validation.ablation.expert_router` to just one arm before routing.

The benchmark compares the native formula (TF32 enabled) with strict
routing including plan construction, at 1, 4 and 16 samples of 51 tokens.
It excludes expert computation and runtime statistics. Each of three
alternating rounds has five warm-ups and 20 CUDA event timings per arm.
Report the ratio of medians and peak allocated bytes above the input baseline.
