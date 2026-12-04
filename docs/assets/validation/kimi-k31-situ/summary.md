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
