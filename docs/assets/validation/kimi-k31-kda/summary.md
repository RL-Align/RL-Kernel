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

