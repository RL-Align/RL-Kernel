# Kimi-K3.1 AttnRes mix benchmark

Device: NVIDIA H100 80GB HBM3; H = 7168, bf16 activations, FP32 weights, eps = 1e-05. native-eager = NeMo AutoModel `_attn_res_core` (verbatim); native-compiled = `torch.compile` of it; native-triton = NeMo's own fused Triton kernels (`benchmarks/_nemo_attn_res_triton.py`, verbatim); strict-cuda = `attn-res-cuda-v1`.

## Train/rollout consistency (T = 4096, k = 8)

### Train (fwd+bwd, full batch) vs rollout (no_grad fwd, slices [1, 7, 64, 256])

| pair | mismatch fraction | max abs diff |
|---|---|---|
| native (compiled train vs eager rollout) | 2.489e-04 | 1.562e-02 |
| native-eager (train vs rollout) | 0.000e+00 | 0.000e+00 |
| strict-cuda | 0.000e+00 | 0.000e+00 |

### Batch invariance (worst over sizes [1, 7, 64, 512] at starts [0, 1000]; max abs diff / mismatch fraction). `d_param` is the parameter gradient of the whole batch vs re-aggregation from micro-batches [7, 64, 256, 1] (strict-rows: per-token rows concatenated in token order and reduced with `reduce_rows_fp32`; the strict op's own left-fold kernel is bit-identical to it)

| stack | out | d_prefix | d_block | d_param |
|---|---|---|---|---|
| native-eager | 0.000e+00 / 0.000e+00 | 1.233e-32 / 6.975e-04 | 1.881e-37 / 4.011e-04 | 6.104e-04 / 8.548e-01 |
| native-compiled | 1.562e-02 / 3.466e-04 | 5.000e-01 / 1.415e-03 | 5.000e-01 / 1.031e-03 | 2.426e-02 / 9.969e-01 |
| native-triton | 1.562e-02 / 2.504e-04 | 2.500e-01 / 9.559e-04 | 5.000e-01 / 8.947e-04 | 4.883e-04 / 8.622e-01 |
| strict-cuda | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 0.000e+00 / 0.000e+00 | 2.197e-03 / 9.498e-01 |
| strict-rows | - | - | - | 0.000e+00 / 0.000e+00 |

### Parameter-gradient run-to-run determinism (10 runs, full batch)

| stack | repeat runs not bitwise equal to first | max abs diff |
|---|---|---|
| native-eager | 0 / 9 | 0.000e+00 |
| native-compiled | 0 / 9 | 0.000e+00 |
| native-triton | 0 / 9 | 0.000e+00 |
| strict-cuda | 0 / 9 | 0.000e+00 |

## Accuracy, relative L2 vs FP64 (bfloat16 inputs, T = 4096, k = 8)

| stack | out | d_prefix | d_block | d_norm | d_proj |
|---|---|---|---|---|---|
| native-eager | 5.225e-04 | 1.630e-03 | 1.637e-03 | 1.105e-05 | 1.093e-05 |
| native-compiled | 5.225e-04 | 1.630e-03 | 1.637e-03 | 6.253e-06 | 6.176e-06 |
| native-triton | 5.225e-04 | 1.630e-03 | 1.637e-03 | 7.935e-06 | 7.788e-06 |
| strict-cuda | 5.225e-04 | 1.630e-03 | 1.637e-03 | 7.718e-06 | 7.803e-06 |

## Accuracy, relative L2 vs FP64 (float32 inputs, T = 4096, k = 8)

| stack | out | d_prefix | d_block | d_norm | d_proj |
|---|---|---|---|---|---|
| native-eager | 1.090e-06 | 1.028e-05 | 1.121e-05 | 1.093e-05 | 1.113e-05 |
| native-compiled | 8.533e-07 | 5.816e-06 | 6.820e-06 | 6.588e-06 | 6.767e-06 |
| native-triton | 7.958e-07 | 5.451e-06 | 6.981e-06 | 7.034e-06 | 6.983e-06 |
| strict-cuda | 8.258e-07 | 5.184e-06 | 8.285e-06 | 8.128e-06 | 8.242e-06 |

## Performance (ms, median; peak MiB = extra memory of one fwd+bwd)

| k | T | impl | fwd ms | fwd GB/s | fwd+bwd ms | fwd+bwd GB/s | fwd+bwd peak MiB | speedup vs native-eager (fwd / fwd+bwd) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | native-eager | 0.4197 | 105 | 1.2659 | 139 | 378 | 1.00x / 1.00x |
| 1 | 1024 | native-compiled | 0.0594 | 742 | 0.3803 | 463 | 42 | 7.07x / 3.33x |
| 1 | 1024 | native-triton | 0.0243 | 1815 | 0.3073 | 573 | 18 | 17.30x / 4.12x |
| 1 | 1024 | strict-cuda | 0.0293 | 1506 | 0.0995 | 1770 | 42 | 14.35x / 12.72x |
| 1 | 8192 | native-eager | 2.7977 | 126 | 8.6386 | 163 | 2576 | 1.00x / 1.00x |
| 1 | 8192 | native-compiled | 0.4210 | 837 | 1.2012 | 1173 | 337 | 6.64x / 7.19x |
| 1 | 8192 | native-triton | 0.1394 | 2528 | 0.4932 | 2857 | 196 | 20.07x / 17.52x |
| 1 | 8192 | strict-cuda | 0.1430 | 2463 | 0.5466 | 2578 | 336 | 19.56x / 15.81x |
| 1 | 32768 | native-eager | 10.9656 | 129 | 33.9848 | 166 | 10304 | 1.00x / 1.00x |
| 1 | 32768 | native-compiled | 1.6381 | 860 | 4.5988 | 1226 | 1345 | 6.69x / 7.39x |
| 1 | 32768 | native-triton | 0.5212 | 2704 | 1.8698 | 3015 | 694 | 21.04x / 18.18x |
| 1 | 32768 | strict-cuda | 0.5307 | 2656 | 2.0811 | 2709 | 1345 | 20.66x / 16.33x |
| 4 | 1024 | native-eager | 0.8665 | 102 | 2.7241 | 113 | 784 | 1.00x / 1.00x |
| 4 | 1024 | native-compiled | 0.1388 | 634 | 0.4571 | 674 | 224 | 6.24x / 5.96x |
| 4 | 1024 | native-triton | 0.0567 | 1552 | 0.3133 | 984 | 18 | 15.27x / 8.69x |
| 4 | 1024 | strict-cuda | 0.0478 | 1842 | 0.1448 | 2129 | 42 | 18.12x / 18.82x |
| 4 | 8192 | native-eager | 6.4572 | 109 | 20.4880 | 120 | 6272 | 1.00x / 1.00x |
| 4 | 8192 | native-compiled | 0.9703 | 726 | 3.4000 | 725 | 1792 | 6.65x / 6.03x |
| 4 | 8192 | native-triton | 0.3486 | 2021 | 1.0685 | 2308 | 197 | 18.52x / 19.17x |
| 4 | 8192 | strict-cuda | 0.2650 | 2659 | 0.9099 | 2711 | 337 | 24.37x / 22.52x |
| 4 | 32768 | native-eager | 25.7273 | 110 | 81.7253 | 121 | 25088 | 1.00x / 1.00x |
| 4 | 32768 | native-compiled | 3.8115 | 739 | 13.3558 | 739 | 7170 | 6.75x / 6.12x |
| 4 | 32768 | native-triton | 1.3487 | 2090 | 4.1421 | 2382 | 696 | 19.08x / 19.73x |
| 4 | 32768 | strict-cuda | 1.0004 | 2817 | 3.5061 | 2814 | 1346 | 25.72x / 23.31x |
| 8 | 1024 | native-eager | 1.5151 | 97 | 4.7609 | 102 | 1400 | 1.00x / 1.00x |
| 8 | 1024 | native-compiled | 0.5101 | 288 | 1.0503 | 461 | 392 | 2.97x / 4.53x |
| 8 | 1024 | native-triton | 0.1076 | 1364 | 0.3092 | 1567 | 18 | 14.08x / 15.40x |
| 8 | 1024 | strict-cuda | 0.0852 | 1723 | 0.2388 | 2029 | 42 | 17.78x / 19.94x |
| 8 | 8192 | native-eager | 11.3824 | 103 | 36.3115 | 107 | 11200 | 1.00x / 1.00x |
| 8 | 8192 | native-compiled | 3.8884 | 302 | 7.7831 | 498 | 3137 | 2.93x / 4.67x |
| 8 | 8192 | native-triton | 0.6951 | 1689 | 1.9495 | 1988 | 197 | 16.37x / 18.63x |
| 8 | 8192 | strict-cuda | 0.4945 | 2375 | 1.5667 | 2474 | 337 | 23.02x / 23.18x |
| 8 | 32768 | native-eager | 45.4375 | 103 | 144.9851 | 107 | 44800 | 1.00x / 1.00x |
| 8 | 32768 | native-compiled | 14.7428 | 319 | 30.8209 | 503 | 12547 | 3.08x / 4.70x |
| 8 | 32768 | native-triton | 2.6871 | 1748 | 8.5474 | 1814 | 699 | 16.91x / 16.96x |
| 8 | 32768 | strict-cuda | 1.8869 | 2490 | 6.1226 | 2532 | 1347 | 24.08x / 23.68x |

## Roofline (memory-bound op; roof = measured device copy bandwidth 2.60 TB/s, datasheet 3.35 TB/s)

FLOP model: forward 6 per element per entry (6*T*(k+1)*H); fwd+bwd 15 per element per entry plus T*H adds of the token reduction. Bytes are the compulsory HBM traffic (bf16 activations, FP32 parameter rows): forward reads (k+1)*T*H and writes T*H values; backward reads (k+2)*T*H, writes (k+1)*T*H grads and T*H FP32 rows; the reduction reads the rows once.

### Forward

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| native-eager k=1 T=8192 | 2 | 251.9 | 125.9 | memory | 3.8% | 4.8% |
| native-compiled k=1 T=8192 | 2 | 1673.6 | 836.8 | memory | 25.0% | 32.2% |
| native-triton k=1 T=8192 | 2 | 5056.1 | 2528.0 | memory | 75.5% | 97.2% |
| strict-cuda k=1 T=8192 | 2 | 4926.6 | 2463.3 | memory | 73.5% | 94.7% |
| native-eager k=1 T=32768 | 2 | 257.0 | 128.5 | memory | 3.8% | 4.9% |
| native-compiled k=1 T=32768 | 2 | 1720.7 | 860.3 | memory | 25.7% | 33.1% |
| native-triton k=1 T=32768 | 2 | 5408.3 | 2704.2 | memory | 80.7% | 104.0% |
| strict-cuda k=1 T=32768 | 2 | 5311.4 | 2655.7 | memory | 79.3% | 102.1% |
| native-eager k=4 T=8192 | 2.5 | 272.8 | 109.1 | memory | 3.3% | 4.2% |
| native-compiled k=4 T=8192 | 2.5 | 1815.5 | 726.2 | memory | 21.7% | 27.9% |
| native-triton k=4 T=8192 | 2.5 | 5053.6 | 2021.4 | memory | 60.3% | 77.8% |
| strict-cuda k=4 T=8192 | 2.5 | 6647.9 | 2659.1 | memory | 79.4% | 102.3% |
| native-eager k=4 T=32768 | 2.5 | 273.9 | 109.6 | memory | 3.3% | 4.2% |
| native-compiled k=4 T=32768 | 2.5 | 1848.7 | 739.5 | memory | 22.1% | 28.4% |
| native-triton k=4 T=32768 | 2.5 | 5224.7 | 2089.9 | memory | 62.4% | 80.4% |
| strict-cuda k=4 T=32768 | 2.5 | 7043.3 | 2817.3 | memory | 84.1% | 108.4% |
| native-eager k=8 T=8192 | 2.7 | 278.6 | 103.2 | memory | 3.1% | 4.0% |
| native-compiled k=8 T=8192 | 2.7 | 815.5 | 302.0 | memory | 9.0% | 11.6% |
| native-triton k=8 T=8192 | 2.7 | 4561.5 | 1689.5 | memory | 50.4% | 65.0% |
| strict-cuda k=8 T=8192 | 2.7 | 6412.7 | 2375.1 | memory | 70.9% | 91.4% |
| native-eager k=8 T=32768 | 2.7 | 279.1 | 103.4 | memory | 3.1% | 4.0% |
| native-compiled k=8 T=32768 | 2.7 | 860.3 | 318.6 | memory | 9.5% | 12.3% |
| native-triton k=8 T=32768 | 2.7 | 4720.1 | 1748.2 | memory | 52.2% | 67.2% |
| strict-cuda k=8 T=32768 | 2.7 | 6721.8 | 2489.6 | memory | 74.3% | 95.8% |

### Forward + backward

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| native-eager k=1 T=8192 | 1.29 | 210.7 | 163.1 | memory | 4.9% | 6.3% |
| native-compiled k=1 T=8192 | 1.29 | 1515.5 | 1173.3 | memory | 35.0% | 45.1% |
| native-triton k=1 T=8192 | 1.29 | 3690.9 | 2857.5 | memory | 85.3% | 109.9% |
| strict-cuda k=1 T=8192 | 1.29 | 3330.5 | 2578.4 | memory | 77.0% | 99.2% |
| native-eager k=1 T=32768 | 1.29 | 214.3 | 165.9 | memory | 5.0% | 6.4% |
| native-compiled k=1 T=32768 | 1.29 | 1583.3 | 1225.8 | memory | 36.6% | 47.1% |
| native-triton k=1 T=32768 | 1.29 | 3894.1 | 3014.8 | memory | 90.0% | 116.0% |
| strict-cuda k=1 T=32768 | 1.29 | 3498.9 | 2708.8 | memory | 80.9% | 104.2% |
| native-eager k=4 T=8192 | 1.81 | 217.8 | 120.4 | memory | 3.6% | 4.6% |
| native-compiled k=4 T=8192 | 1.81 | 1312.6 | 725.4 | memory | 21.7% | 27.9% |
| native-triton k=4 T=8192 | 1.81 | 4176.7 | 2308.2 | memory | 68.9% | 88.8% |
| strict-cuda k=4 T=8192 | 1.81 | 4904.8 | 2710.5 | memory | 80.9% | 104.3% |
| native-eager k=4 T=32768 | 1.81 | 218.4 | 120.7 | memory | 3.6% | 4.6% |
| native-compiled k=4 T=32768 | 1.81 | 1336.6 | 738.6 | memory | 22.0% | 28.4% |
| native-triton k=4 T=32768 | 1.81 | 4309.6 | 2381.6 | memory | 71.1% | 91.6% |
| strict-cuda k=4 T=32768 | 1.81 | 5091.5 | 2813.7 | memory | 84.0% | 108.2% |
| native-eager k=8 T=8192 | 2.06 | 219.9 | 106.7 | memory | 3.2% | 4.1% |
| native-compiled k=8 T=8192 | 2.06 | 1026.1 | 497.9 | memory | 14.9% | 19.2% |
| native-triton k=8 T=8192 | 2.06 | 4096.3 | 1987.9 | memory | 59.3% | 76.5% |
| strict-cuda k=8 T=8192 | 2.06 | 5097.4 | 2473.7 | memory | 73.8% | 95.1% |
| native-eager k=8 T=32768 | 2.06 | 220.3 | 106.9 | memory | 3.2% | 4.1% |
| native-compiled k=8 T=32768 | 2.06 | 1036.4 | 503.0 | memory | 15.0% | 19.3% |
| native-triton k=8 T=32768 | 2.06 | 3737.3 | 1813.7 | memory | 54.1% | 69.8% |
| strict-cuda k=8 T=32768 | 2.06 | 5217.3 | 2531.9 | memory | 75.6% | 97.4% |

