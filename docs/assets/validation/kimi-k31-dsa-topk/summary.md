### Kimi-K3.1 DSA top-k (top-k=2048, NVIDIA H100 80GB HBM3)

Train (NeMo-style 2048-query chunked `torch.topk`) vs rollout (one row per decode token) selection; same scores in every row. stable_topk breaks ties toward the larger index, torch.topk toward the smaller.

| T | stack | queries with different SET | differing keys | first divergent (query, key) | toy attention: queries differing / max abs |
|---|---|---|---|---|---|
| 4096 | torch.topk train vs torch.topk rollout | 0/4096 (0.00%) | 0 | - | 0.00% / 0.00e+00 |
| 4096 | torch.topk train vs stable_topk rollout | 1703/4096 (41.58%) | 1198307 | (2049, 1) | 41.58% / 1.87e-01 |
| 4096 | stable_topk train vs stable_topk rollout | 0/4096 (0.00%) | 0 | - | 0.00% / 0.00e+00 |
| 8192 | torch.topk train vs torch.topk rollout | 0/8192 (0.00%) | 0 | - | 0.00% / 0.00e+00 |
| 8192 | torch.topk train vs stable_topk rollout | 5839/8192 (71.28%) | 6194923 | (2049, 0) | 71.28% / 3.85e-01 |
| 8192 | stable_topk train vs stable_topk rollout | 0/8192 (0.00%) | 0 | - | 0.00% / 0.00e+00 |

Tie groups at the top-k cutoff:

| T | exact-zero scores | queries > top-k visible | straddling cutoff | mean / max cutoff group | strict run-to-run equal |
|---|---|---|---|---|---|
| 4096 | 74.4% | 2048 | 1703 (83.2%) | 2400 / 3069 | True |
| 8192 | 75.4% | 6144 | 5839 (95.0%) | 3969 / 6196 | True |

Decode selection (ms):

| case | torch.topk | stable_topk | speedup |
|---|---|---|---|
| N=1 W=8192 | 0.075 | 0.032 | 2.35x |
| N=8 W=8192 | 0.070 | 0.032 | 2.16x |
| N=32 W=8192 | 0.078 | 0.034 | 2.33x |
| N=128 W=8192 | 0.103 | 0.034 | 3.04x |
| N=1 W=32768 | 0.085 | 0.052 | 1.63x |
| N=8 W=32768 | 0.089 | 0.055 | 1.63x |
| N=32 W=32768 | 0.106 | 0.055 | 1.92x |
| N=128 W=32768 | 0.146 | 0.058 | 2.54x |
| N=1 W=65536 | 0.089 | 0.072 | 1.24x |
| N=8 W=65536 | 0.102 | 0.075 | 1.37x |
| N=32 W=65536 | 0.117 | 0.075 | 1.56x |
| N=128 W=65536 | 0.228 | 0.084 | 2.70x |
| N=1 W=131072 | 0.099 | 0.120 | 0.82x |
| N=8 W=131072 | 0.121 | 0.122 | 0.99x |
| N=32 W=131072 | 0.145 | 0.125 | 1.16x |
| N=128 W=131072 | 0.319 | 0.150 | 2.13x |

Prefill selection (ms):

| case | torch.topk (2048-query chunks) | stable_topk | speedup |
|---|---|---|---|
| T=4096 | 0.306 | 0.325 | 0.94x |
| T=8192 | 3.616 | 0.829 | 4.36x |
| T=16384 | 8.697 | 2.033 | 4.28x |

Launch-shape sweep for `stable_topk` decode (ms; every shape returns identical bytes, verified by tests) vs the HBM floor for reading the scores once at 3.35 TB/s:

| case | threads=auto | 256 | 512 | 1024 | HBM floor (1 pass) | auto / floor |
|---|---|---|---|---|---|---|
| N=1 W=8192 | 0.0317 | 0.0341 | 0.0316 | 0.0363 | 0.0000 | 3239x |
| N=8 W=8192 | 0.0324 | 0.0346 | 0.0323 | 0.0364 | 0.0001 | 414x |
| N=32 W=8192 | 0.0333 | 0.0356 | 0.0333 | 0.0374 | 0.0003 | 107x |
| N=128 W=8192 | 0.0340 | 0.0362 | 0.0339 | 0.0386 | 0.0013 | 27x |
| N=1 W=32768 | 0.0526 | 0.0752 | 0.0611 | 0.0526 | 0.0000 | 1345x |
| N=8 W=32768 | 0.0546 | 0.0783 | 0.0627 | 0.0545 | 0.0003 | 175x |
| N=32 W=32768 | 0.0552 | 0.0785 | 0.0636 | 0.0551 | 0.0013 | 44x |
| N=128 W=32768 | 0.0576 | 0.0809 | 0.0658 | 0.0576 | 0.0050 | 12x |
| N=1 W=65536 | 0.0723 | 0.1231 | 0.0944 | 0.0724 | 0.0001 | 924x |
| N=8 W=65536 | 0.0746 | 0.1249 | 0.0962 | 0.0745 | 0.0006 | 119x |
| N=32 W=65536 | 0.0751 | 0.1266 | 0.0974 | 0.0753 | 0.0025 | 30x |
| N=128 W=65536 | 0.0845 | 0.1478 | 0.1117 | 0.0847 | 0.0100 | 8x |
| N=1 W=131072 | 0.1199 | 0.2420 | 0.1677 | 0.1200 | 0.0002 | 766x |
| N=8 W=131072 | 0.1223 | 0.2446 | 0.1705 | 0.1223 | 0.0013 | 98x |
| N=32 W=131072 | 0.1247 | 0.2489 | 0.1737 | 0.1245 | 0.0050 | 25x |
| N=128 W=131072 | 0.1495 | 0.3205 | 0.2168 | 0.1496 | 0.0200 | 7x |

Reading the numbers: `stable_topk` launches one block per row, so it is latency bound (flat in the row count up to the SM count, 100-1000x above the HBM floor), not bandwidth bound: with <= 128 rows it reaches 0.1-15% of the measured copy roof (decode N=1 sits at the latency floor of its multi-pass radix select). It makes 2-3 passes over the row (histogram, gather, plus one extra split pass when the k-th key's bucket holds more than 2048 keys, e.g. rows >= 128K). Timings use the allocation-free hot path (`out=`, `zero_starts=`, `check_ranges=False`) and precomputed ranges.

Roofline (compulsory HBM traffic = visible scores + row ranges + indices out; FLOP = 1 comparison per scanned score; `dsa-topk-roofline.png`):

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| torch.topk decode N=1 W=8K | 0.2 | 0.1 | 0.5 | memory | 0.0% | 0.0% |
| stable_topk decode N=1 W=8K | 0.2 | 0.3 | 1.3 | memory | 0.0% | 0.0% |
| torch.topk decode N=128 W=8K | 0.2 | 10.2 | 50.9 | memory | 1.5% | 1.7% |
| stable_topk decode N=128 W=8K | 0.2 | 31.0 | 155.0 | memory | 4.6% | 5.1% |
| torch.topk decode N=1 W=64K | 0.242 | 0.7 | 3.0 | memory | 0.1% | 0.1% |
| stable_topk decode N=1 W=64K | 0.242 | 0.9 | 3.7 | memory | 0.1% | 0.1% |
| torch.topk decode N=128 W=64K | 0.242 | 36.8 | 151.6 | memory | 4.5% | 5.0% |
| stable_topk decode N=128 W=64K | 0.242 | 99.3 | 409.8 | memory | 12.2% | 13.5% |
| torch.topk decode N=1 W=128K | 0.246 | 1.3 | 5.4 | memory | 0.2% | 0.2% |
| stable_topk decode N=1 W=128K | 0.246 | 1.1 | 4.4 | memory | 0.1% | 0.1% |
| torch.topk decode N=128 W=128K | 0.246 | 52.6 | 213.5 | memory | 6.4% | 7.0% |
| stable_topk decode N=128 W=128K | 0.246 | 112.0 | 455.1 | memory | 13.6% | 15.0% |
| torch.topk prefill T=4096 | 0.125 | 27.4 | 219.2 | memory | 6.5% | 7.2% |
| stable_topk prefill T=4096 | 0.125 | 25.8 | 206.4 | memory | 6.2% | 6.8% |
| torch.topk prefill T=8192 | 0.167 | 9.3 | 55.7 | memory | 1.7% | 1.8% |
| stable_topk prefill T=8192 | 0.167 | 40.5 | 243.1 | memory | 7.3% | 8.0% |
| torch.topk prefill T=16384 | 0.2 | 15.4 | 77.2 | memory | 2.3% | 2.5% |
| stable_topk prefill T=16384 | 0.2 | 66.0 | 330.2 | memory | 9.9% | 10.9% |

