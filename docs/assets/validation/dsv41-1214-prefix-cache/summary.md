# DSv4.1-1214 CUDA Multi-Turn Prefix-Cache Replay (H20 96GB HBM3, #1125 Task 07)

> Scope: Single-GPU H20 SM90 qualification on full-topology 7-layer DSv4.1 model (WINDOW + FULL r2/Engram + REUSE r2 + FULL r1/L20-candidates + REUSE r1 + REINDEX r1 + REUSE r1). Full 40-layer EP4 qualification stays on 4xH200 gate #06.

## Consistency Gate (#230)

| row | expect | prefix P | suffix tokens | FP32 logprob mismatches | max abs diff | mean abs diff | hidden diff cells | ok |
|---|---|---|---|---|---|---|---|---|
| `A0_even_hit_P128` | bitwise | 128 | 64 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A0_odd_hit_P127` | bitwise | 127 | 64 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A0_odd_hit_P191` | bitwise | 191 | 64 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A0_engram_P3` | bitwise | 3 | 64 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A0_parallel_toolcall` | bitwise | 177 | 66 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A0_hit_decode_graph` | bitwise | 243 | 8 | **0** | 0.000e+00 | 0.000e+00 | 0 | True |
| `A1_drop_r2_carry` | drift | 127 | 64 | **64** | 1.093e+00 | 2.178e-01 | 324881 | True |
| `A2_drop_engram_lb` | drift | 128 | 64 | **64** | 1.263e+00 | 2.750e-01 | 325606 | True |

## Prefix-Cache HIT vs Cold-Prefill MISS (Odd Prefix Cuts, Ratio-2 Carry Active)

| prefix P | suffix q | MISS ms | HIT ms | TTFT speedup | HIT eff. tok/s |
|---|---|---|---|---|---|
| 255 | 64 | 30.92 | 26.28 | **1.18x** | 12138 |
| 511 | 64 | 41.96 | 27.32 | **1.54x** | 21047 |
| 1023 | 64 | 64.61 | 25.92 | **2.49x** | 41942 |
| 2047 | 64 | 110.09 | 25.71 | **4.28x** | 82112 |

## Post-HIT Decode CUDA Graphs vs Eager

| batch | eager ms | DecodeGraphs ms | speedup | graph tok/s |
|---|---|---|---|---|
| B=1 | 23.01 | 5.91 | **3.90x** | 169 |
| B=8 | 23.99 | 7.47 | **3.21x** | 1070 |
| B=16 | 24.37 | 8.59 | **2.84x** | 1864 |

Measured H20 copy bandwidth: 3336 GB/s.

## Roofline

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| MISS cold prefill T=319 | 106 | 25286.0 | 238.9 | compute | 17.1% | 17.1% |
| HIT suffix q=64 (P=255) | 21.9 | 5968.0 | 272.7 | memory | 6.8% | 8.2% |
| MISS cold prefill T=575 | 203 | 36801.7 | 181.3 | compute | 24.9% | 24.9% |
| HIT suffix q=64 (P=511) | 24 | 6291.2 | 262.4 | memory | 6.6% | 7.9% |
| MISS cold prefill T=1087 | 371 | 46182.1 | 124.5 | compute | 31.2% | 31.2% |
| HIT suffix q=64 (P=1023) | 24.5 | 6779.1 | 276.6 | memory | 6.9% | 8.3% |
| MISS cold prefill T=2111 | 649 | 52638.6 | 81.1 | compute | 35.6% | 35.6% |
| HIT suffix q=64 (P=2047) | 24.5 | 6833.9 | 278.8 | memory | 7.0% | 8.4% |
| Post-HIT decode graph B=1 | 1.37 | 444.7 | 323.4 | memory | 8.1% | 9.7% |
| Post-HIT decode graph B=8 | 8.43 | 2812.9 | 333.9 | memory | 8.3% | 10.0% |
| Post-HIT decode graph B=16 | 13.3 | 4896.9 | 368.4 | memory | 9.2% | 11.0% |
