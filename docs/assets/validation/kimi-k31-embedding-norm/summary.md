### Kimi-K3.1 embedding / RMSNorm (NVIDIA RTX PRO 5000 72GB Blackwell)

Checkpoint `moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Rollout arm: `emulated fp32 epilogue`.
Cells are `element mismatch / row mismatch / max ulp` (BF16).

Trainer vs rollout on the same inputs (strict arms: two independent calls):

| site | native trainer vs rollout | row-tree kernel (chain stand-in) | k31 fp32_epilogue | k31 round_then_weight | k31 == bit-exact golden |
|---|---|---|---|---|---|
| hidden (input/post_attention/final) | 25.80% / 100.00% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | yes |
| q_a_layernorm | 25.73% / 100.00% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | yes |
| kv_a_layernorm | 25.90% / 100.00% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | yes |
| routed_expert_norm | 25.80% / 100.00% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | yes |

Decode (one row at a time) vs prefill (all rows), same tokens:

| site | native trainer (NeMo order) | native rollout (SGLang order) | row-tree kernel (chain stand-in) | k31 fp32_epilogue | k31 round_then_weight |
|---|---|---|---|---|---|
| hidden (input/post_attention/final) | 0.00% / 0.17% / 2 | 0.00% / 2.32% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 |
| q_a_layernorm | 0.00% / 0.02% / 1 | 0.00% / 0.56% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 |
| kv_a_layernorm | 0.00% / 0.05% / 1 | 0.00% / 0.12% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 |
| routed_expert_norm | 0.00% / 0.02% / 1 | 0.00% / 0.83% / 1 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 |

Accuracy against the correctly rounded FP64 result:

| site | native trainer (NeMo order) | native rollout (SGLang order) | row-tree kernel (chain stand-in) | k31 fp32_epilogue | k31 round_then_weight |
|---|---|---|---|---|---|
| hidden (input/post_attention/final) | 25.80% / 100.00% / 1 | 0.00% / 4.20% / 1 | 0.00% / 3.30% / 1 | 0.00% / 3.39% / 1 | 25.80% / 100.00% / 1 |
| q_a_layernorm | 25.73% / 100.00% / 1 | 0.00% / 1.10% / 1 | 0.00% / 1.03% / 1 | 0.00% / 1.15% / 1 | 25.73% / 100.00% / 1 |
| kv_a_layernorm | 25.90% / 100.00% / 1 | 0.00% / 0.27% / 1 | 0.00% / 0.39% / 1 | 0.00% / 0.51% / 1 | 25.90% / 100.00% / 1 |
| routed_expert_norm | 25.80% / 100.00% / 1 | 0.00% / 2.00% / 1 | 0.00% / 2.10% / 1 | 0.00% / 2.22% / 1 | 25.80% / 100.00% / 1 |

Ablations (one factor changed between trainer and rollout; strict k31 fp32_epilogue otherwise):

| row | factor | hidden 7168 | q_a 1536 | kv_a 512 | routed_expert 3584 |
|---|---|---|---|---|---|
| A1 | rollout uses round_then_weight | 25.80% / 100.00% / 1 | 25.73% / 100.00% / 1 | 25.90% / 100.00% / 1 | 25.80% / 100.00% / 1 |
| A2 | rollout uses the torch.mean statistic (same cast order) | 0.00% / 4.91% / 1 | 0.00% / 1.07% / 1 | 0.00% / 0.39% / 1 | 0.00% / 2.91% / 1 |
| A3 | MLA norm eps 1e-5 instead of 1e-6 (input RMS 0.03) | n/a | 87.28% / 100.00% / 2 | 87.22% / 100.00% / 2 | n/a |
| A4 | rollout uses the row-tree kernel | 0.00% / 3.49% / 1 | 0.00% / 1.17% / 1 | 0.00% / 0.32% / 1 | 0.00% / 2.25% / 1 |
| A5 | embedding dW without padding_idx | 1 dW row(s) differ (pad row: True) | | | |

MLA norm eps 1e-6 (reference) vs `rms_norm_eps` 1e-5, by input RMS:

| site | rms 0.001 | rms 0.003 | rms 0.01 | rms 0.03 | rms 0.1 | rms 1 |
|---|---|---|---|---|---|---|
| q_a_layernorm | 100.00% / 100.00% / 166 | 100.00% / 100.00% / 71 | 100.00% / 100.00% / 11 | 87.28% / 100.00% / 2 | 8.20% / 100.00% / 1 | 0.08% / 65.06% / 1 |
| kv_a_layernorm | 100.00% / 100.00% / 166 | 100.00% / 100.00% / 71 | 100.00% / 100.00% / 11 | 87.22% / 100.00% / 2 | 8.31% / 100.00% / 1 | 0.08% / 32.71% / 1 |

Measured device copy bandwidth: 1106 GB/s.

RMSNorm GPU time (ms, median of CUDA events, cold L2 before every iteration; host overhead overlaps the flush and is not included). `fwd+dx`: frozen weight (the LoRA RL path); `+dW`: adds the deterministic FP32 dW row fold. `kernel only`: the extension call without contract checks or autograd. `% copy`: forward read-x + write-y bytes per second as a share of the measured copy.

| site | T | native fwd+dx | row-tree fwd+dx | k31 fp32e fwd+dx | k31 rtw fwd+dx | row-tree fwd | k31 fp32e fwd | k31 kernel only fwd | row-tree fwd % copy | k31 fwd % copy | native +dW | k31 +dW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hidden 7168 | 1 | 0.1294 | 0.0266 | 0.0174 | 0.0174 | 0.0184 | 0.0123 | 0.0123 | 0.1% | 0.2% | 0.1495 | 0.0479 |
| hidden 7168 | 16 | 0.1344 | 0.0266 | 0.0184 | 0.0184 | 0.0184 | 0.0123 | 0.0123 | 2.2% | 3.4% | 0.1561 | 0.0453 |
| hidden 7168 | 128 | 0.1444 | 0.0328 | 0.0225 | 0.0225 | 0.0184 | 0.0143 | 0.0143 | 18.0% | 23.1% | 0.1649 | 0.0584 |
| hidden 7168 | 1024 | 0.4618 | 0.0983 | 0.0573 | 0.0594 | 0.0594 | 0.0307 | 0.0307 | 44.7% | 86.4% | 0.4772 | 0.3000 |
| hidden 7168 | 4096 | 3.0290 | 0.3318 | 0.2662 | 0.2662 | 0.1516 | 0.1106 | 0.1106 | 70.0% | 96.0% | 3.1857 | 2.5549 |
| hidden 7168 | 16384 | 12.5624 | 1.2001 | 1.0547 | 1.0547 | 0.5222 | 0.4301 | 0.4321 | 81.3% | 98.7% | 13.3571 | 10.0813 |
| q_a 1536 | 1 | 0.1468 | 0.0123 | 0.0113 | 0.0123 | 0.0082 | 0.0082 | 0.0082 | 0.1% | 0.1% | 0.1657 | 0.0475 |
| q_a 1536 | 16 | 0.1406 | 0.0123 | 0.0123 | 0.0123 | 0.0082 | 0.0082 | 0.0082 | 1.1% | 1.1% | 0.1624 | 0.0484 |
| q_a 1536 | 128 | 0.1509 | 0.0143 | 0.0123 | 0.0123 | 0.0087 | 0.0102 | 0.0102 | 8.2% | 6.9% | 0.1762 | 0.0533 |
| q_a 1536 | 1024 | 0.1549 | 0.0328 | 0.0174 | 0.0174 | 0.0184 | 0.0102 | 0.0102 | 30.9% | 55.5% | 0.1843 | 0.1905 |
| q_a 1536 | 4096 | 0.3348 | 0.0881 | 0.0492 | 0.0492 | 0.0492 | 0.0266 | 0.0266 | 46.3% | 85.4% | 0.3645 | 0.7158 |
| q_a 1536 | 16384 | 2.5446 | 0.3174 | 0.2294 | 0.2304 | 0.1495 | 0.0942 | 0.0942 | 60.9% | 96.6% | 2.6634 | 6.3631 |
| kv_a 512 | 1 | 0.1363 | 0.0082 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 0.0% | 0.0% | 0.1597 | 0.0477 |
| kv_a 512 | 16 | 0.1397 | 0.0082 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 0.5% | 0.4% | 0.1609 | 0.0473 |
| kv_a 512 | 128 | 0.1438 | 0.0102 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 3.9% | 2.9% | 0.1661 | 0.0478 |
| kv_a 512 | 1024 | 0.1581 | 0.0205 | 0.0123 | 0.0123 | 0.0123 | 0.0082 | 0.0082 | 15.4% | 23.1% | 0.1836 | 0.1690 |
| kv_a 512 | 4096 | 0.1570 | 0.0532 | 0.0215 | 0.0205 | 0.0287 | 0.0123 | 0.0123 | 26.4% | 61.7% | 0.1833 | 0.6267 |
| kv_a 512 | 16384 | 0.5233 | 0.1802 | 0.0676 | 0.0696 | 0.0901 | 0.0348 | 0.0348 | 33.7% | 87.1% | 0.5601 | 2.4873 |
| routed_expert 3584 | 1 | 0.1370 | 0.0164 | 0.0123 | 0.0123 | 0.0123 | 0.0102 | 0.0102 | 0.1% | 0.1% | 0.1620 | 0.0473 |
| routed_expert 3584 | 16 | 0.1419 | 0.0184 | 0.0133 | 0.0143 | 0.0123 | 0.0102 | 0.0102 | 1.7% | 2.0% | 0.1533 | 0.0417 |
| routed_expert 3584 | 128 | 0.1461 | 0.0205 | 0.0164 | 0.0154 | 0.0123 | 0.0102 | 0.0102 | 13.5% | 16.2% | 0.1663 | 0.0508 |
| routed_expert 3584 | 1024 | 0.1597 | 0.0594 | 0.0307 | 0.0348 | 0.0328 | 0.0184 | 0.0184 | 40.5% | 72.0% | 0.1741 | 0.2284 |
| routed_expert 3584 | 4096 | 1.1121 | 0.1618 | 0.1331 | 0.1331 | 0.0881 | 0.0553 | 0.0553 | 60.3% | 96.0% | 1.2022 | 1.1274 |
| routed_expert 3584 | 16384 | 6.2566 | 0.6236 | 0.5284 | 0.5304 | 0.2785 | 0.2171 | 0.2171 | 76.2% | 97.8% | 6.6314 | 7.9391 |

Embedding, Zipf(1.1) token ids (ms, median; reference dW skipped when its padded FP32 buffer would not fit):

| T | unique ids | max count | gather (torch) | gather (sm90) | dW fold | dW reference | reference buffer | fold == reference |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 0.006 | - | 2.157 | 10.487 | 4.7 GB | True |
| 16 | 15 | 2 | 0.016 | - | 2.169 | 10.491 | 4.7 GB | True |
| 128 | 82 | 19 | 0.008 | - | 2.163 | 10.625 | 4.7 GB | True |
| 1024 | 463 | 135 | 0.041 | - | 2.183 | 13.846 | 6.5 GB | True |
| 4096 | 1547 | 560 | 0.111 | - | 2.310 | 91.602 | 29.5 GB | True |
| 16384 | 4736 | 2201 | 0.376 | - | 3.407 | - | 303.6 GB | - |
