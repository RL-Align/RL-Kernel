### Kimi-K3.1 KDA (H=HV=12, K=V=128, lower_bound=-5.0, NVIDIA H100 80GB HBM3)

Train-vs-rollout consistency (lengths [1500, 300, 700]):

| stack | mismatched elems | max abs diff | logprob mismatched tokens | max logprob diff | rel L2 train / rollout vs FP64 |
|---|---|---|---|---|---|
| native | 6.193e-01 | 4.883e-04 | 2456/2500 | 8.869e-05 | 4.12e-03 / 1.66e-03 |
| native-prefill-rollout | 6.193e-01 | 4.883e-04 | 2456/2500 | 8.869e-05 | 4.12e-03 / 1.66e-03 |
| strict-cuda | 0.000e+00 | 0.000e+00 | 0/2500 | 0.000e+00 | 1.66e-03 / 1.66e-03 |
| strict-triton | 0.000e+00 | 0.000e+00 | 0/2500 | 0.000e+00 | 1.66e-03 / 1.66e-03 |

Batch invariance (sequence #2 alone vs packed):

| stack | mismatch fraction | max abs |
|---|---|---|
| native | 0.000e+00 | 0.000e+00 |
| strict-cuda | 0.000e+00 | 0.000e+00 |
| strict-triton | 0.000e+00 | 0.000e+00 |

Prefill forward (ms):

| impl | 2048 | 8192 | 32768 |
|---|---|---|---|
| strict-cuda | 0.585 | 2.191 | 8.572 |
| strict-triton | 1.485 | 5.660 | 22.349 |
| fla-chunk | 1.051 | 1.210 | 2.190 |
| fla-fused-recurrent | 0.592 | 2.086 | 8.078 |

Forward+backward (ms):

| impl | 2048 | 8192 | 32768 |
|---|---|---|---|
| strict-cuda | 3.529 | 13.334 | 51.859 |
| strict-triton | 6.059 | 23.433 | 92.925 |
| fla-chunk | 2.533 | 2.809 | 6.921 |

Forward+backward peak memory delta (MiB):

| impl | 2048 | 8192 | 32768 |
|---|---|---|---|
| strict-cuda | 318.235 | 889.695 | 3558.757 |
| strict-triton | 394.423 | 988.689 | 3558.757 |
| fla-chunk | 134.328 | 529.312 | 2117.250 |

Decode step (ms):

| impl | 1 | 8 | 32 | 128 | 256 |
|---|---|---|---|---|---|
| strict-cuda | 0.012 | 0.016 | 0.030 | 0.084 | 0.156 |
| strict-triton | 0.010 | 0.013 | 0.030 | 0.095 | 0.180 |
| fla-fused-recurrent | 0.046 | 0.047 | 0.048 | 0.082 | 0.150 |

Roofline (FLOPs = useful recurrence work; bytes = compulsory HBM traffic; % of the attainable datasheet roof):

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| prefill strict-cuda T=32768 | 89.5 | 5260.8 | 58.8 | compute | 7.9% | 7.9% |
| prefill strict-triton T=32768 | 89.5 | 2017.9 | 22.6 | compute | 3.0% | 3.0% |
| prefill fla-chunk T=32768 | 89.5 | 20588.5 | 230.1 | memory | 6.9% | 7.6% |
| prefill fla-fused-recurrent T=32768 | 89.5 | 5582.4 | 62.4 | compute | 8.3% | 8.3% |
| fwd+bwd strict-cuda T=32768 | 123 | 3354.2 | 27.2 | compute | 5.0% | 5.0% |
| fwd+bwd strict-triton T=32768 | 123 | 1871.9 | 15.2 | compute | 2.8% | 2.8% |
| fwd+bwd fla-chunk T=32768 | 123 | 25134.9 | 204.0 | memory | 6.1% | 6.7% |
| decode strict-cuda N=1 | 0.867 | 113.2 | 130.6 | memory | 3.9% | 4.3% |
| decode strict-triton N=1 | 0.867 | 136.5 | 157.6 | memory | 4.7% | 5.2% |
| decode fla-fused-recurrent N=1 | 0.867 | 29.9 | 34.5 | memory | 1.0% | 1.1% |
| decode strict-cuda N=256 | 0.867 | 2262.6 | 2611.2 | memory | 77.9% | 86.1% |
| decode strict-triton N=256 | 0.867 | 1954.9 | 2256.0 | memory | 67.3% | 74.4% |
| decode fla-fused-recurrent N=256 | 0.867 | 2344.1 | 2705.1 | memory | 80.8% | 89.2% |

