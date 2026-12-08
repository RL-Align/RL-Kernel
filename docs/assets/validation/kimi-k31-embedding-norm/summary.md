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

| row | factor | hidden 7168 | q_a 1536 | kv_a 512 | routed 3584 |
|---|---|---|---|---|---|
| A1 | rollout uses round_then_weight | 25.80% / 100.00% / 1 | 25.73% / 100.00% / 1 | 25.90% / 100.00% / 1 | 25.80% / 100.00% / 1 |
| A2 | rollout uses the torch.mean statistic (same cast order) | 0.00% / 4.91% / 1 | 0.00% / 1.07% / 1 | 0.00% / 0.39% / 1 | 0.00% / 2.91% / 1 |
| A3 | MLA norm eps 1e-5 instead of 1e-6 (input RMS 0.03) | n/a | 87.28% / 100.00% / 2 | 87.22% / 100.00% / 2 | n/a |
| A4 | rollout uses the row-tree kernel | 0.00% / 3.49% / 1 | 0.00% / 1.17% / 1 | 0.00% / 0.32% / 1 | 0.00% / 2.25% / 1 |
| A5 | embedding dW without padding_idx | 1 dW row(s) differ (pad row: True) | | | |

Relative L2 error vs FP64 autograd (out / dx / dW), and dx decode vs prefill:

| site | native trainer (NeMo order) | row-tree kernel (chain stand-in) | k31 fp32_epilogue | k31 round_then_weight |
|---|---|---|---|---|
| hidden (input/post_attention/final) | 2.34e-03 / 2.34e-03 / 2.35e-03; dx 0.00% / 3.12% / 1 | 1.66e-03 / 1.66e-03 / 1.80e-03; dx 0.00% / 0.00% / 0 | 1.66e-03 / 1.66e-03 / 1.80e-03; dx 0.00% / 0.00% / 0 | 2.34e-03 / 2.34e-03 / 2.46e-03; dx 0.00% / 0.00% / 0 |
| q_a_layernorm | 2.35e-03 / 2.34e-03 / 2.70e-03; dx 0.00% / 0.39% / 1 | 1.65e-03 / 1.66e-03 / 1.67e-03; dx 0.00% / 0.00% / 0 | 1.65e-03 / 1.66e-03 / 1.67e-03; dx 0.00% / 0.00% / 0 | 2.35e-03 / 2.34e-03 / 2.54e-03; dx 0.00% / 0.00% / 0 |
| kv_a_layernorm | 2.35e-03 / 2.35e-03 / 2.44e-03; dx 0.00% / 0.20% / 1 | 1.66e-03 / 1.66e-03 / 1.52e-03; dx 0.00% / 0.00% / 0 | 1.66e-03 / 1.66e-03 / 1.52e-03; dx 0.00% / 0.00% / 0 | 2.35e-03 / 2.35e-03 / 1.95e-03; dx 0.00% / 0.00% / 0 |
| routed_expert_norm | 2.33e-03 / 2.34e-03 / 2.04e-03; dx 0.00% / 0.98% / 1 | 1.65e-03 / 1.66e-03 / 1.64e-03; dx 0.00% / 0.00% / 0 | 1.65e-03 / 1.66e-03 / 1.64e-03; dx 0.00% / 0.00% / 0 | 2.33e-03 / 2.34e-03 / 1.73e-03; dx 0.00% / 0.00% / 0 |

MLA norm eps 1e-6 (reference) vs `rms_norm_eps` 1e-5, by input RMS:

| site | rms 0.001 | rms 0.003 | rms 0.01 | rms 0.03 | rms 0.1 | rms 1 |
|---|---|---|---|---|---|---|
| q_a_layernorm | 100.00% / 100.00% / 166 | 100.00% / 100.00% / 71 | 100.00% / 100.00% / 11 | 87.28% / 100.00% / 2 | 8.20% / 100.00% / 1 | 0.08% / 65.06% / 1 |
| kv_a_layernorm | 100.00% / 100.00% / 166 | 100.00% / 100.00% / 71 | 100.00% / 100.00% / 11 | 87.22% / 100.00% / 2 | 8.31% / 100.00% / 1 | 0.08% / 32.71% / 1 |

Measured device copy bandwidth: 1104 GB/s.

RMSNorm GPU time (ms, median of CUDA events, cold L2 before every iteration; host overhead overlaps the flush and is not included). `fwd+dx`: frozen weight (the LoRA RL path); `+dW`: adds the deterministic FP32 dW row fold. `kernel only`: the extension call without contract checks or autograd. `% copy`: forward read-x + write-y bytes per second as a share of the measured copy.

| site | T | native fwd+dx | row-tree fwd+dx | k31 fp32e fwd+dx | k31 rtw fwd+dx | row-tree fwd | k31 fp32e fwd | k31 kernel only fwd | row-tree fwd % copy | k31 fwd % copy | native +dW | k31 +dW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hidden 7168 | 1 | 0.1360 | 0.0266 | 0.0174 | 0.0174 | 0.0184 | 0.0123 | 0.0123 | 0.1% | 0.2% | 0.1568 | 0.0479 |
| hidden 7168 | 16 | 0.1444 | 0.0266 | 0.0184 | 0.0184 | 0.0184 | 0.0123 | 0.0123 | 2.3% | 3.4% | 0.1678 | 0.0510 |
| hidden 7168 | 128 | 0.1532 | 0.0328 | 0.0225 | 0.0215 | 0.0205 | 0.0143 | 0.0143 | 16.2% | 23.2% | 0.1763 | 0.0647 |
| hidden 7168 | 1024 | 0.4649 | 0.0993 | 0.0573 | 0.0584 | 0.0594 | 0.0328 | 0.0328 | 44.8% | 81.2% | 0.4782 | 0.3021 |
| hidden 7168 | 4096 | 3.0198 | 0.3297 | 0.2673 | 0.2673 | 0.1536 | 0.1106 | 0.1106 | 69.3% | 96.2% | 3.1867 | 2.5539 |
| hidden 7168 | 16384 | 12.5696 | 1.1971 | 1.0547 | 1.0527 | 0.5263 | 0.4301 | 0.4301 | 80.9% | 99.0% | 13.3652 | 10.0690 |
| q_a 1536 | 1 | 0.1469 | 0.0123 | 0.0123 | 0.0113 | 0.0082 | 0.0082 | 0.0082 | 0.1% | 0.1% | 0.1639 | 0.0449 |
| q_a 1536 | 16 | 0.1381 | 0.0123 | 0.0123 | 0.0123 | 0.0082 | 0.0082 | 0.0082 | 1.1% | 1.1% | 0.1609 | 0.0471 |
| q_a 1536 | 128 | 0.1488 | 0.0143 | 0.0123 | 0.0133 | 0.0082 | 0.0082 | 0.0102 | 8.7% | 8.7% | 0.1707 | 0.0509 |
| q_a 1536 | 1024 | 0.1544 | 0.0328 | 0.0174 | 0.0174 | 0.0184 | 0.0102 | 0.0102 | 30.9% | 55.7% | 0.1806 | 0.1894 |
| q_a 1536 | 4096 | 0.3287 | 0.0891 | 0.0492 | 0.0492 | 0.0492 | 0.0266 | 0.0266 | 46.4% | 85.6% | 0.3615 | 0.7158 |
| q_a 1536 | 16384 | 2.5405 | 0.3174 | 0.2314 | 0.2314 | 0.1495 | 0.0942 | 0.0942 | 61.0% | 96.8% | 2.6624 | 6.4225 |
| kv_a 512 | 1 | 0.1350 | 0.0102 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 0.0% | 0.0% | 0.1538 | 0.0465 |
| kv_a 512 | 16 | 0.1375 | 0.0102 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 0.5% | 0.4% | 0.1599 | 0.0476 |
| kv_a 512 | 128 | 0.1404 | 0.0102 | 0.0102 | 0.0102 | 0.0061 | 0.0082 | 0.0082 | 3.9% | 2.9% | 0.1628 | 0.0474 |
| kv_a 512 | 1024 | 0.1540 | 0.0205 | 0.0123 | 0.0123 | 0.0123 | 0.0082 | 0.0082 | 15.5% | 23.2% | 0.1814 | 0.1690 |
| kv_a 512 | 4096 | 0.1535 | 0.0532 | 0.0205 | 0.0215 | 0.0287 | 0.0123 | 0.0123 | 26.5% | 61.8% | 0.1805 | 0.6257 |
| kv_a 512 | 16384 | 0.5192 | 0.1802 | 0.0666 | 0.0676 | 0.0901 | 0.0369 | 0.0369 | 33.7% | 82.5% | 0.5601 | 2.4893 |
| routed 3584 | 1 | 0.1376 | 0.0184 | 0.0131 | 0.0133 | 0.0123 | 0.0102 | 0.0102 | 0.1% | 0.1% | 0.1581 | 0.0439 |
| routed 3584 | 16 | 0.1412 | 0.0184 | 0.0133 | 0.0143 | 0.0123 | 0.0102 | 0.0102 | 1.7% | 2.0% | 0.1612 | 0.0496 |
| routed 3584 | 128 | 0.1558 | 0.0205 | 0.0154 | 0.0154 | 0.0123 | 0.0102 | 0.0102 | 13.5% | 16.2% | 0.1793 | 0.0588 |
| routed 3584 | 1024 | 0.1587 | 0.0594 | 0.0307 | 0.0307 | 0.0328 | 0.0184 | 0.0184 | 40.6% | 72.2% | 0.1775 | 0.2273 |
| routed 3584 | 4096 | 1.1059 | 0.1618 | 0.1290 | 0.1311 | 0.0881 | 0.0553 | 0.0553 | 60.4% | 96.2% | 1.2052 | 1.1274 |
| routed 3584 | 16384 | 6.2577 | 0.6216 | 0.5304 | 0.5294 | 0.2785 | 0.2171 | 0.2171 | 76.4% | 98.0% | 6.6243 | 7.9401 |

Roofline at T = 16384 (memory roof = measured copy; FLOP and compulsory bytes per element: forward 4 / 4, forward + dx 11 / 8):

| site | mode | native trainer (NeMo order) | row-tree kernel (chain stand-in) | k31 fp32_epilogue |
|---|---|---|---|---|
| hidden 7168 | fwd | 11% of roof | 81% of roof | 99% of roof |
| hidden 7168 | fwd_dx | 7% of roof | 71% of roof | 81% of roof |
| q_a 1536 | fwd | 13% of roof | 61% of roof | 97% of roof |
| q_a 1536 | fwd_dx | 7% of roof | 57% of roof | 79% of roof |
| kv_a 512 | fwd | 23% of roof | 34% of roof | 82% of roof |
| kv_a 512 | fwd_dx | 12% of roof | 34% of roof | 91% of roof |
| routed 3584 | fwd | 11% of roof | 76% of roof | 98% of roof |
| routed 3584 | fwd_dx | 7% of roof | 68% of roof | 80% of roof |

Embedding, Zipf(1.1) token ids (ms, median; reference dW skipped when its padded FP32 buffer would not fit):

| T | unique ids | max count | gather (torch) | gather (sm90) | dW fold | dW reference | reference buffer | fold == reference |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 0.006 | - | 2.183 | 10.513 | 4.7 GB | True |
| 16 | 15 | 2 | 0.014 | - | 2.178 | 10.537 | 4.7 GB | True |
| 128 | 82 | 19 | 0.008 | - | 2.174 | 10.749 | 4.7 GB | True |
| 1024 | 463 | 135 | 0.039 | - | 2.194 | 13.897 | 6.5 GB | True |
| 4096 | 1547 | 560 | 0.112 | - | 2.314 | 92.484 | 29.5 GB | True |
| 16384 | 4736 | 2201 | 0.374 | - | 2.911 | - | 303.6 GB | - |
