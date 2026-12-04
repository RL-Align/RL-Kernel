# Kimi-K3.1 SiTU-GLU benchmark

Device: NVIDIA H100 80GB HBM3; I = 3072, bf16, routing weights, beta = 4.0, linear_beta = 25.0.

| impl | rows | fwd ms | fwd+bwd ms |
|---|---|---|---|
| cuda | 1024 | 0.0219 | 0.0438 |
| cuda | 8192 | 0.1002 | 0.2386 |
| cuda | 32768 | 0.3688 | 0.8977 |
| triton | 1024 | 0.0191 | 0.1657 |
| triton | 8192 | 0.1042 | 0.2241 |
| triton | 32768 | 0.3975 | 0.8528 |
| eager | 1024 | 0.1315 | 0.3883 |
| eager | 8192 | 1.0193 | 2.8270 |
| eager | 32768 | 3.9186 | 10.8601 |

## Accuracy (relative L2 vs FP64 reference, 4096 rows)

| impl | out | dx | dw |
|---|---|---|---|
| cuda | 1.659e-03 | 1.658e-03 | 1.406e-07 |
| triton | 1.659e-03 | 1.658e-03 | 1.342e-07 |
| eager | 1.659e-03 | 1.658e-03 | 1.450e-07 |
## Roofline (bytes = compulsory HBM traffic; % of the attainable datasheet roof)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| fwd cuda rows=32768 | 2 | 3275.1 | 1637.6 | memory | 48.9% | 54.0% |
| fwd+bwd cuda rows=32768 | 2.38 | 4261.1 | 1794.1 | memory | 53.6% | 59.1% |
| fwd triton rows=32768 | 2 | 3038.9 | 1519.5 | memory | 45.4% | 50.1% |
| fwd+bwd triton rows=32768 | 2.38 | 4485.3 | 1888.6 | memory | 56.4% | 62.2% |
| fwd eager rows=32768 | 2 | 308.3 | 154.1 | memory | 4.6% | 5.1% |
| fwd+bwd eager rows=32768 | 2.38 | 352.2 | 148.3 | memory | 4.4% | 4.9% |


## Train/rollout consistency (4096 rows)

### Train (fwd+bwd, full batch) vs rollout (fwd, no_grad, row slices [1, 7, 64, 256])

| pair | mismatch fraction | max abs diff |
|---|---|---|
| native (compiled train vs eager rollout) | 5.643e-06 | 3.125e-02 |
| strict-cuda | 0.000e+00 | 0.000e+00 |
| strict-triton | 0.000e+00 | 0.000e+00 |

### Batch invariance (worst over subset sizes [1, 7, 64, 512] at starts [0, 1000]; max abs diff / mismatch fraction)

| stack | out | dx | dw |
|---|---|---|---|
| native-eager | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 3.052e-05 / 1.000e+00 |
| native-compiled | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 3.052e-05 / 1.000e+00 |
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
| dw | 7.878e-01 | 7.629e-05 |

### Native compiled vs eager output, bf16 ulp distance histogram (last bin >= 7)

| ulp | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| elements | 12582841 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
