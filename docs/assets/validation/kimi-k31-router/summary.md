### Kimi-K3.1 router (896 experts, top-16, hidden 7168, NVIDIA H20)

Train (one batch of 16384 tokens) vs rollout (decode batches):

| stack | rollout batch | set differs | order differs | max weight diff | logit bits differ | dX bits differ | max dX diff |
|---|---|---|---|---|---|---|---|
| native | 1 | 6.104e-05 | 1.831e-04 | 6.203e-02 | 9.809e-01 | 9.933e-01 | 6.374e-09 |
| native | 8 | 6.104e-05 | 1.831e-04 | 6.203e-02 | 9.813e-01 | 9.934e-01 | 6.345e-09 |
| native | 64 | 1.221e-04 | 2.441e-04 | 6.203e-02 | 9.816e-01 | 9.935e-01 | 7.480e-09 |
| strict | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| strict | 8 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| strict | 64 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

Native tokens with a flipped expert set (any batch): 2, median 16/17 key gap 2.99e-07 (all tokens: 1.05e-03, max flipped gap 4.48e-07).

Logit max relative error vs FP64 (first 1024 tokens): native 3.55e-06, strict 3.06e-07.

Router forward, eager (ms):

| impl | 1 | 8 | 64 | 512 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| strict (FMA GEMM) | 0.054 | 0.053 | 0.085 | 0.466 | 2.487 | 9.911 |
| strict (rowwise det-GEMM) | 0.052 | 0.130 | 0.787 | 6.002 | 47.761 | - |
| native (NeMo) | 0.046 | 0.073 | 0.092 | 0.348 | 2.016 | 7.736 |

Router forward, CUDA-graph replay (ms):

| impl | 1 | 8 | 64 | 512 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| strict (FMA GEMM) | 0.043 | 0.045 | 0.078 | 0.458 | 2.484 | 9.908 |
| native (NeMo) | 0.028 | 0.059 | 0.075 | 0.335 | 1.994 | 7.700 |

Router backward, eager (ms):

| impl | 1 | 8 | 64 | 512 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| strict | 0.026 | 0.027 | 0.028 | 0.060 | 0.333 | 1.248 |
| native (autograd) | 0.078 | 0.079 | 0.094 | 0.306 | 1.818 | 6.866 |

Router backward, CUDA-graph replay (ms):

| impl | 1 | 8 | 64 | 512 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| strict | 0.011 | 0.011 | 0.012 | 0.052 | 0.325 | 1.239 |

Forward components (ms):

| impl | 1 | 8 | 64 | 512 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| FMA GEMM (FP32) | 0.034 | 0.035 | 0.066 | 0.442 | 2.379 | 9.500 |
| rowwise det-GEMM | 0.034 | 0.112 | 0.765 | 5.974 | 47.655 | - |
| cuBLAS FP32 (not invariant) | 0.016 | 0.042 | 0.052 | 0.263 | 1.796 | 6.918 |
| top-16 kernel | 0.015 | 0.014 | 0.014 | 0.018 | 0.084 | 0.410 |

Roofline (compulsory HBM bytes; top-16 flops estimated at ~60 ops per logit):

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| gate GEMM cuBLAS FP32 T=64 | 29.6 | 18079.5 | 610.4 | compute | 41.1% | 41.1% |
| gate GEMM FMA GEMM T=64 | 29.6 | 13452.8 | 454.2 | compute | 30.6% | 30.6% |
| gate GEMM rowwise det-GEMM T=64 | 29.6 | 1196.3 | 40.4 | compute | 2.7% | 2.7% |
| top-16 + weights T=64 | 14.3 | 238.3 | 16.7 | compute | 0.5% | 0.5% |
| dgrad gather T=64 | 0.533 | 1227.6 | 2302.8 | memory | 57.6% | 68.8% |
| gate GEMM cuBLAS FP32 T=16384 | 380 | 30364.8 | 80.0 | compute | 69.0% | 69.0% |
| gate GEMM FMA GEMM T=16384 | 380 | 22149.4 | 58.3 | compute | 50.3% | 50.3% |
| gate GEMM rowwise det-GEMM T=16384 | 380 | 1104.4 | 2.9 | compute | 2.5% | 2.5% |
| top-16 + weights T=16384 | 14.5 | 2135.1 | 147.4 | compute | 4.9% | 4.9% |
| dgrad gather T=16384 | 7.54 | 3039.5 | 403.3 | memory | 10.1% | 12.0% |

