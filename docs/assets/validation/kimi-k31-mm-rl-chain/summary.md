# Kimi-K3.1 multimodal RL full chain (item 60)

Device: H20 96GB HBM3. Generated 2026-12-07.

## Consistency

| row | expectation | result | first drift |
|---|---|---|---|
| A0 | bitwise | PASS | - |
| A0p | bitwise | PASS | - |
| T0 | bitwise | PASS | - |
| C0 | bitwise | PASS | - |
| C1 | bitwise | PASS | - |
| C2 | bitwise | PASS | - |
| U0 | bitwise | PASS | - |
| U1 | bitwise | PASS | - |
| U2 | bitwise | PASS | - |
| W2 | bitwise | PASS | - |
| W2g | bitwise | PASS | - |
| M1 | drift | PASS | {'stage': 'vision', 'layer': 'features', 'op': 'projector', 'image': 1, 'token': 0, 'element': [0], 'detail': {'row': 0, 'element': [0], 'value_a': -0.020751953125, 'value_b': -0.0205078125, 'mismatch_rows': 8, 'valid_rows': 8}} |
| M2 | drift | PASS | {'stage': 'vision', 'layer': 'layer0', 'op': 'vit', 'image': 0, 'image_name': 'vga480x640', 'token': None, 'element': [0, 3], 'detail': {'shape_a': [1656, 1024], 'shape_b': [1656, 1024], 'element': [0, 3], 'value_a': 0.06689453125, 'value_b': 0.06640625, 'num_differing': 383524}} |
| M3 | report | PASS | - |
| M4 | drift | PASS | {'stage': 'merge', 'layer': -1, 'op': 'merged_embedding', 'token': 2113, 'request': 2, 'pos_in_request': 1323, 'element': [0], 'detail': {'row': 2113, 'element': [0], 'value_a': -0.0257568359375, 'value_b': -0.022216796875, 'mismatch_rows': 512, 'valid_rows': 2671}} |
| M5 | drift | PASS | {'stage': 'merge', 'layer': -1, 'op': 'labels', 'token': 36, 'request': 0, 'pos_in_request': 36, 'element': [], 'detail': {'row': 36, 'element': [], 'value_a': -100.0, 'value_b': 163605.0, 'mismatch_rows': 2405, 'valid_rows': 2671}} |
| M6 | drift | PASS | {'stage': 'chain', 'layer': 0, 'op': 'q_proj', 'group': 'attention', 'token': 0, 'request': 0, 'pos_in_request': 0, 'element': [0], 'value_a': 0.0498046875, 'value_b': 0.03759765625, 'mismatch_rows': 3120} |
| HF | report | PASS | - |

## Performance (warm)

| stage | seconds |
|---|---|
| rollout.vision_encode_s | 0.14325690269470215 |
| rollout.prefill_s | 2.40744948387146 |
| rollout.decode_s | 0.6333119869232178 |
| rollout.prefill_tokens | 3064 |
| rollout.decode_tokens | 56 |
| rollout.images | 12 |
| trainer.vision_merge_s | 0.11706089973449707 |
| trainer.forward_s | 1.2868733406066895 |
| trainer.loss_s | 0.00019598007202148438 |
| trainer.backward_s | 7.351385831832886 |
| trainer.tokens | 3120 |
| update.reduce_s | 0.0028874874114990234 |
| update.optimizer_s | 0.02783370018005371 |

One RL step: 11.97 s. Share of the step:

* rollout (vision+prefill+decode): 26.6%
* trainer vision+merge: 1.0%
* trainer forward: 10.8%
* loss kernel: 0.0%
* backward: 61.4%
* reduce+AdamW: 0.3%

Bottleneck: the trainer backward (host launch bound: the DSA sparse-attention backward stand-in issues ~6e5 small kernels, see docs/contracts/mm_rl_full_chain.md); the loss kernel is a negligible share.

## Loss kernel vs torch

| rows | kernel us | torch us | speedup | byte-equal |
|---|---|---|---|---|
| 32768 | 70.9 | 4542.8 | 64.1x | True |
| 1048576 | 75.0 | 33356.7 | 444.7x | True |
| 16777216 | 327.7 | 134926.8 | 411.8x | True |

## Roofline

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| k31_mm_rl_grpo_loss (CUDA) | 1.25 | 1024.0 | 819.2 | memory | 20.5% | 24.4% |
