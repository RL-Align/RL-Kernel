# Kimi-K3.1 SiTU-GLU benchmark

Device: NVIDIA H20; I = 3072, bf16, routing weights, beta = 4.0, linear_beta = 25.0.

| impl | rows | fwd ms | fwd+bwd ms |
|---|---|---|---|
| cuda | 1024 | 0.0168 | 0.0673 |
| cuda | 8192 | 0.1041 | 0.2440 |
| cuda | 32768 | 0.3530 | 0.8276 |
| triton | 1024 | 0.0199 | 0.1096 |
| triton | 8192 | 0.1360 | 0.3448 |
| triton | 32768 | 0.4618 | 1.1400 |
| eager | 1024 | 0.1485 | 0.4309 |
| eager | 8192 | 1.1749 | 2.7210 |
| eager | 32768 | 3.9209 | 10.4919 |

## Accuracy (relative L2 vs FP64 reference, 4096 rows)

| impl | out | dx | dw |
|---|---|---|---|
| cuda | 1.660e-03 | 1.659e-03 | 1.419e-07 |
| triton | 1.660e-03 | 1.659e-03 | 1.368e-07 |
| eager | 1.660e-03 | 1.659e-03 | 1.496e-07 |
## Roofline (bytes = compulsory HBM traffic; % of the attainable datasheet roof)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| fwd cuda rows=32768 | 2 | 3422.3 | 1711.1 | memory | 42.8% | 51.0% |
| fwd+bwd cuda rows=32768 | 2.38 | 4622.0 | 1946.1 | memory | 48.7% | 58.1% |
| fwd triton rows=32768 | 2 | 2615.6 | 1307.8 | memory | 32.7% | 39.0% |
| fwd+bwd triton rows=32768 | 2.38 | 3355.5 | 1412.8 | memory | 35.3% | 42.2% |
| fwd eager rows=32768 | 2 | 308.1 | 154.0 | memory | 3.9% | 4.6% |
| fwd+bwd eager rows=32768 | 2.38 | 364.6 | 153.5 | memory | 3.8% | 4.6% |


## Train/rollout consistency (4096 rows)

### Train (fwd+bwd, full batch) vs rollout (fwd, no_grad, row slices [1, 7, 64, 256])

| pair | mismatch fraction | max abs diff |
|---|---|---|
| native (compiled train vs eager rollout) | 5.245e-06 | 3.125e-02 |
| strict-cuda | 0.000e+00 | 0.000e+00 |
| strict-triton | 0.000e+00 | 0.000e+00 |

### Batch invariance (worst over subset sizes [1, 7, 64, 512] at starts [0, 1000]; max abs diff / mismatch fraction)

| stack | out | dx | dw |
|---|---|---|---|
| native-eager | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 3.815e-05 / 1.000e+00 |
| native-compiled | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 4.578e-05 / 1.000e+00 |
| strict-cuda | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 |
| strict-triton | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 |

### dw run-to-run determinism (10 runs)

| stack | repeat runs not bitwise equal to first |
|---|---|
| native-eager | 0 / 9 |
| native-compiled | 0 / 9 |
| strict-cuda | 0 / 9 |
| strict-triton | 0 / 9 |

### Cross-profile: strict-cuda vs strict-triton

| tensor | mismatch fraction | max abs diff |
|---|---|---|
| out | 0.000e+00 | 0.000e+00 |
| dx | 0.000e+00 | 0.000e+00 |
| dw | 7.954e-01 | 6.104e-05 |

### Native compiled vs eager output, bf16 ulp distance histogram (last bin >= 7)

| ulp | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| elements | 12582846 | 66 | 0 | 0 | 0 | 0 | 0 | 0 |
