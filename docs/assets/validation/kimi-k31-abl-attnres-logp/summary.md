# Kimi-K3.1 AttnRes / norm / LM-head / logp ablation (RFC #924 item 51)

Device: NVIDIA H20; H = 7168, V = 163840, bf16 activations and LM head, FP32 mix weights, eps = 1e-05. Ablation: T = 1024 tokens, k = 8 block entries, rollout slices 1/7/64.

## A/C matrix

Each cell is `max_abs / mismatch fraction` (0 / 0 = bitwise equal). Gradient columns compare the train and the rollout configuration, both differentiated on the full batch.

| row | expect | bitwise | first boundary | first token | out | x | logits | logp | d_prefix | d_block | d_norm_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 all strict | bitwise | True | - | - | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 |
| A1 AttnRes native (NeMo eager) on the train side | drift | False | out | 2 | 1.56e-02 / 2.26e-04 | 1.56e-02 / 2.33e-04 | 5.33e-03 / 7.71e-02 | 1.42e-03 / 7.32e-02 | 3.12e-02 / 1.03e-01 | 3.12e-02 / 1.05e-01 | 7.81e-03 / 3.92e-02 |
| A1t AttnRes native (NeMo Triton) on the train side | drift | False | out | 2 | 1.56e-02 / 2.26e-04 | 1.56e-02 / 2.29e-04 | 5.90e-03 / 6.89e-02 | 1.28e-03 / 6.45e-02 | 3.12e-02 / 9.23e-02 | 3.12e-02 / 9.44e-02 | 7.81e-03 / 3.29e-02 |
| A2 RMSNorm native (torch) on the train side | drift | False | x | 11 | 0.00e+00 / 0.00e+00 | 7.81e-03 / 4.50e-06 | 1.08e-03 / 1.46e-02 | 3.72e-04 / 1.46e-02 | 7.81e-03 / 2.00e-03 | 7.81e-03 / 1.11e-03 | 7.81e-03 / 4.32e-03 |
| A3 LM-head cuBLAS on the train side, deterministic on rollout | drift | False | logits | 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 3.12e-02 / 1.00e+00 | 1.49e-02 / 1.00e+00 | 6.25e-02 / 2.51e-01 | 6.25e-02 / 2.46e-01 | 1.56e-02 / 6.81e-01 |
| A4 native log_softmax on the train side, strict logp on rollout | drift | False | logp | 1 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 1.91e-06 / 3.58e-01 | 7.81e-03 / 6.26e-03 | 1.56e-02 / 5.93e-03 | 3.91e-03 / 6.70e-03 |
| A5a fused AttnRes+norm kernel (rollout) vs unfused strict (train) | bitwise | True | - | - | - | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 |
| A5b fused linear_logp (rollout) vs lm_head-then-logp (train), both strict | report | False | logp | 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | - | 8.39e-05 / 9.96e-01 | 6.25e-02 / 2.56e-01 | 6.25e-02 / 2.53e-01 | 1.56e-02 / 7.03e-01 |
| A5c both fused (rollout) vs fully unfused strict (train) | report | False | logp | 0 | - | 0.00e+00 / 0.00e+00 | - | 8.39e-05 / 9.96e-01 | 6.25e-02 / 2.56e-01 | 6.25e-02 / 2.53e-01 | 1.56e-02 / 7.03e-01 |
| C0 batch invariance (strict, chunks 1/7/64 vs one batch) | bitwise | True | - | - | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | - |
| C1 token-position / packing invariance (strict) | bitwise | True | - | - | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | - |
| C2 run-to-run (strict, fwd+bwd) | bitwise | True | - | - | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 |

Per-boundary first divergent token of the drift rows:

- A0: {'out': None, 'x': None, 'logits': None, 'logp': None}
- A1: {'out': 2, 'x': 2, 'logits': 2, 'logp': 2}
- A1t: {'out': 2, 'x': 2, 'logits': 2, 'logp': 2}
- A2: {'out': None, 'x': 11, 'logits': 11, 'logp': 11}
- A3: {'out': None, 'x': None, 'logits': 0, 'logp': 0}
- A4: {'out': None, 'x': None, 'logits': None, 'logp': 1}
- A5a: {'x': None, 'logits': None, 'logp': None}
- A5b: {'out': None, 'x': None, 'logp': 0}
- A5c: {'x': None, 'logp': 0}

## Fused AttnRes + norm vs unfused vs native (forward, no_grad, ms)

| k | T | native-eager | native-triton | unfused-strict | fused-strict | fused speedup vs unfused | vs native-eager | fused GB/s |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.0951 | 0.1020 | 0.0211 | 0.0154 | 1.37x | 6.17x | 8 |
| 1 | 64 | 0.1262 | 0.1242 | 0.0203 | 0.0162 | 1.25x | 7.77x | 175 |
| 1 | 4096 | 2.3888 | 0.7071 | 0.2203 | 0.1991 | 1.11x | 11.99x | 885 |
| 1 | 16384 | 9.2553 | 2.6924 | 0.8121 | 0.7487 | 1.08x | 12.36x | 941 |
| 4 | 1 | 0.0930 | 0.1037 | 0.0215 | 0.0174 | 1.24x | 5.33x | 10 |
| 4 | 64 | 0.1519 | 0.1018 | 0.0231 | 0.0195 | 1.19x | 7.81x | 287 |
| 4 | 4096 | 4.7468 | 0.8275 | 0.3351 | 0.3235 | 1.04x | 14.67x | 1089 |
| 4 | 16384 | 18.6701 | 3.1827 | 1.2718 | 1.2363 | 1.03x | 15.10x | 1140 |
| 8 | 1 | 0.0917 | 0.0996 | 0.0250 | 0.0206 | 1.22x | 4.46x | 11 |
| 8 | 64 | 0.1903 | 0.0999 | 0.0292 | 0.0230 | 1.27x | 8.27x | 402 |
| 8 | 4096 | 7.8054 | 1.0074 | 0.5095 | 0.5085 | 1.00x | 15.35x | 1155 |
| 8 | 16384 | 30.9166 | 3.8720 | 1.9751 | 1.9546 | 1.01x | 15.82x | 1202 |

## Forward + backward of the pair (ms)

| shape | unfused-strict | fused-strict |
|---|---|---|
| k1_T64 | 0.2756 | 0.4701 |
| k1_T4096 | 1.3167 | 1.5140 |
| k8_T64 | 0.2208 | 0.3915 |
| k8_T4096 | 2.2795 | 2.7962 |

## End-to-end chain forward (ms, no_grad)

| config | T=1 | T=64 | T=1024 |
|---|---|---|---|
| all strict (A0) | 8.782 | 213.987 | 3341.279 |
| attnres nemo-eager (A1) | 8.813 | 214.119 | 3343.033 |
| attnres nemo-triton (A1t) | 8.781 | 213.995 | 3341.376 |
| norm native (A2) | 8.795 | 214.020 | 3341.653 |
| lm_head cuBLAS (A3) | 0.752 | 1.242 | 18.193 |
| logp native (A4) | 8.727 | 213.968 | 3341.948 |
| fused attn+norm (A5a) | 8.778 | 213.992 | 3341.386 |
| fused linear_logp (A5b) | 13.933 | 13.961 | 33.501 |
| both fused (A5c) | 13.858 | 13.953 | 33.517 |
| all native | 0.757 | 1.379 | 20.560 |

## Roofline (forward, memory-bound)

Roof: measured device copy bandwidth 3.35 TB/s (datasheet 4.00 TB/s). FLOPs: 6*T*(k+1)*H (mix) + 4*T*H (norm). Compulsory HBM bytes: fused = (k+2)*T*H*2 + 12*H (read k+1 rows, write the normed row); unfused = fused + 2*T*H*2 (`out` written and read back).

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| fused-strict k=1 T=4096 | 2.67 | 2358.8 | 885.0 | memory | 22.1% | 26.4% |
| unfused-strict k=1 T=4096 | 1.6 | 2132.0 | 1332.9 | memory | 33.3% | 39.7% |
| fused-strict k=1 T=16384 | 2.67 | 2509.9 | 941.3 | memory | 23.5% | 28.1% |
| unfused-strict k=1 T=16384 | 1.6 | 2313.7 | 1446.2 | memory | 36.2% | 43.1% |
| fused-strict k=4 T=4096 | 2.83 | 3085.8 | 1089.4 | memory | 27.2% | 32.5% |
| unfused-strict k=4 T=4096 | 2.12 | 2979.1 | 1402.2 | memory | 35.1% | 41.8% |
| fused-strict k=4 T=16384 | 2.83 | 3229.9 | 1140.0 | memory | 28.5% | 34.0% |
| unfused-strict k=4 T=16384 | 2.12 | 3139.5 | 1477.5 | memory | 36.9% | 44.1% |
| fused-strict k=8 T=4096 | 2.9 | 3348.6 | 1154.9 | memory | 28.9% | 34.4% |
| unfused-strict k=8 T=4096 | 2.42 | 3342.0 | 1383.1 | memory | 34.6% | 41.2% |
| fused-strict k=8 T=16384 | 2.9 | 3484.8 | 1201.7 | memory | 30.0% | 35.8% |
| unfused-strict k=8 T=16384 | 2.42 | 3448.8 | 1427.1 | memory | 35.7% | 42.6% |

