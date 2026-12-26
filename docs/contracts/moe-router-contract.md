# MoE Router Contract

Tracking: [RFC #642](https://github.com/RL-Align/RL-Kernel/issues/642) task 29. Same weight
arithmetic as `moe.softmax_fixed_tree.v1` in [#710](https://github.com/RL-Align/RL-Kernel/pull/710).

## What the router does

For each token, the router gets one score (logit) per expert. It picks the `top_k` experts with
the highest scores and gives each one a weight. The token's output is the weighted sum of those
experts' outputs.

Training and rollout must pick the same experts, in the same slot order, with the same weights.
Today they do not always agree, mostly because of ties and rounding. This contract fixes every
step where they could differ. It is profile `moe.router.v1` in
`rl_engine.contracts.operators.moe_router`.

## Rules

| Step | Rule |
| --- | --- |
| Input | FP32 logits `[num_tokens, num_experts]`, no NaN or infinity |
| Pick experts | The `top_k` largest logits. Slot 0 holds the largest, slot 1 the next, and so on |
| Ties | If two logits are equal, the expert with the lower ID comes first. -0.0 counts as equal to +0.0 |
| Weights | `e = exp(logit - max logit)` for every expert; `p = e / sum(e)`; each selected `p` divided by the sum of the selected `p` |
| Summation order | Add neighbours in pairs `(0+1), (2+3), ...`; if one value is left over, carry it up unchanged; repeat until one value remains. The sum over all experts runs in expert-ID order, the sum over selected experts in slot order |
| Precision | FP32 throughout; very small values are kept, not flushed to zero |
| Gradient | Zero for experts that were not picked. For the expert in slot `s`: `w_s * (g_s - sum over slots of w * g)`, summed in the same pair order |
| Replay (R3) | Given the expert IDs, skip the pick step and compute the weights for those IDs |

Example of the summation order for five values: `((v0 + v1) + (v2 + v3)) + v4`.

Floating-point addition gives different results in different orders, so the order is part of the
contract.

## Why the input is FP32

On Qwen3.6-35B-A3B router inputs (3.0M token-layer rows, all 40 MoE layers, one H200), the current
SGLang router picked a different expert set from Megatron for 14.94% of tokens and a different
slot order for another 28.14%. SGLang rounds the logits to BF16 first. After that rounding, 25.4%
of tokens had two experts tied for the last slot. With FP32 logits on both sides, both routers
picked the same experts for every token.

Producing FP32 logits in SGLang is part of tasks 12, 13 and 46. The operator also accepts BF16 or
FP16 logits and converts them to FP32 first; that conversion is exact.

## What an implementation must meet

- Expert IDs and slots: exactly equal to the reference `rl_engine.reference.moe`.
- Weights and gradients: within the shared FP32 `reduction` tolerance of the reference. They
  cannot be bit-for-bit equal across devices, because `exp` on a GPU and on a CPU can differ in
  the last bit.
- On one device: a token's IDs, weights and gradient are bit-for-bit identical whatever the batch
  size, the token's position and the token order.
