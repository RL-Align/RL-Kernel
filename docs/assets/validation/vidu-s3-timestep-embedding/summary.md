# Vidu S3 timestep embedding (item 25) -- validation summary

Device NVIDIA H20, torch 2.8.0+cu128; profile `vidu-s3-temb-cuda-v1`. Cold = L2 flushed before each call. `det` = features kernel + cuBLASLt no-split-K addmm (repo det_gemm contract, process started with the det env) + SiLU kernel; `fused` = single-kernel fixed split-K tensor-core path; torch eager measured in a process without the det env.

## Forward latency, cold HBM (us), hidden 4096

| M | det | fused | torch eager | det vs torch | fused vs torch |
|---|---|---|---|---|---|
| 1 | 28.8 | 37.2 | 50.9 | 1.77x | 1.37x |
| 4 | 29.1 | 39.7 | 51.3 | 1.77x | 1.29x |
| 8 | 29.2 | 41.7 | 50.4 | 1.73x | 1.21x |
| 64 | 35.0 | 123.8 | 56.6 | 1.61x | 0.46x |
| 256 | 89.5 | 389.9 | 111.6 | 1.25x | 0.29x |
| 1024 | 301.3 | 1425.6 | 317.9 | 1.06x | 0.22x |
| 4096 | 1199.0 | 5597.6 | 1177.0 | 0.98x | 0.21x |

L2-warm latency (us):

| M | det | fused | torch eager |
|---|---|---|---|
| 1 | 114.3 | 25.7 | 134.9 |
| 4 | 113.6 | 28.0 | 135.8 |
| 8 | 113.8 | 29.7 | 136.1 |
| 64 | 113.2 | 112.4 | 136.6 |
| 256 | 113.9 | 378.2 | 136.4 |
| 1024 | 299.4 | 1414.9 | 316.1 |
| 4096 | 1201.5 | 5599.8 | 1182.8 |

CPU precompute of the released table (5 rows, one batch-1 call each): 1.97 ms (once per model load).

## Training step (forward + backward incl. weight/bias grads), ms

| M | det | fused | torch autograd | det vs torch |
|---|---|---|---|---|
| 64 | 0.553 | 0.402 | 0.418 | 0.76x |
| 1024 | 0.987 | 2.111 | 0.976 | 0.99x |
| 4096 | 3.676 | 8.077 | 3.478 | 0.95x |

## Roofline (measured copy BW 3.35 TB/s of 4.0 TB/s datasheet)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| det fwd M=1 | 0.999 | 1236.5 | 1237.9 | memory | 30.9% | 36.9% |
| fused fwd M=1 | 0.999 | 957.1 | 958.2 | memory | 24.0% | 28.6% |
| torch eager fwd M=1 | 0.999 | 700.3 | 701.1 | memory | 17.5% | 20.9% |
| det fwd M=8 | 7.95 | 9783.6 | 1230.3 | memory | 30.8% | 36.7% |
| fused fwd M=8 | 7.95 | 6832.4 | 859.2 | memory | 21.5% | 25.6% |
| torch eager fwd M=8 | 7.95 | 5655.4 | 711.1 | memory | 17.8% | 21.2% |
| det fwd M=256 | 218 | 101989.2 | 468.9 | compute | 68.9% | 68.9% |
| fused fwd M=256 | 218 | 23410.7 | 107.6 | compute | 15.8% | 15.8% |
| torch eager fwd M=256 | 218 | 81793.1 | 376.0 | compute | 55.3% | 55.3% |
| det fwd M=4096 | 1.07e+03 | 121789.8 | 113.7 | compute | 82.3% | 82.3% |
| fused fwd M=4096 | 1.07e+03 | 26087.8 | 24.4 | compute | 17.6% | 17.6% |
| torch eager fwd M=4096 | 1.07e+03 | 124064.5 | 115.8 | compute | 83.8% | 83.8% |

## Consistency

### synthetic (avatar, table sha256 prefix `063956c5701f04ac`, 16384 elements)

| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |
|---|---|---|
| CPU, one batched call | 5 | 0.000488 |
| CPU, mkldnn off | 3 | 0.000488 |
| CUDA torch, one batched call | 38 | 0.00195 |
| CUDA torch, M=1 per time | 38 | 0.00195 |
| CUDA temb det | 38 | 0.00195 |
| CUDA temb det, M=1 per time | 38 | 0.00195 |
| CUDA temb fused | 46 | 0.00391 |
| CUDA temb fused, M=1 per time | 46 | 0.00391 |

features CPU vs CUDA: 1 / 1024 differ

| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |
|---|---|---|
| CUDA temb det | 0 / 262144 | 0 / 65536 |
| CUDA temb fused | 0 / 262144 | 0 / 65536 |
| CUDA torch | 0 / 262144 | 0 / 65536 |
| CPU torch | 0 / 262144 | 10 / 65536 |

### avatar-mini (avatar, table sha256 prefix `withheld`, 16384 elements)

| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |
|---|---|---|
| CPU, one batched call | 3 | 0.000122 |
| CPU, mkldnn off | 23 | 6.1e-05 |
| CUDA torch, one batched call | 100 | 0.000488 |
| CUDA torch, M=1 per time | 100 | 0.000488 |
| CUDA temb det | 100 | 0.000488 |
| CUDA temb det, M=1 per time | 100 | 0.000488 |
| CUDA temb fused | 71 | 0.000244 |
| CUDA temb fused, M=1 per time | 71 | 0.000244 |

features CPU vs CUDA: 1 / 1024 differ

| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |
|---|---|---|
| CUDA temb det | 0 / 262144 | 0 / 65536 |
| CUDA temb fused | 0 / 262144 | 0 / 65536 |
| CUDA torch | 0 / 262144 | 0 / 65536 |
| CPU torch | 0 / 262144 | 20 / 65536 |

### editing-mini (editing, table sha256 prefix `withheld`, 12288 elements)

| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |
|---|---|---|
| CPU, one batched call | 2 | 6.1e-05 |
| CPU, mkldnn off | 83 | 0.000122 |
| CUDA torch, one batched call | 104 | 0.000244 |
| CUDA torch, M=1 per time | 104 | 0.000244 |
| CUDA temb det | 104 | 0.000244 |
| CUDA temb det, M=1 per time | 104 | 0.000244 |
| CUDA temb fused | 83 | 0.000122 |
| CUDA temb fused, M=1 per time | 83 | 0.000122 |

features CPU vs CUDA: 1 / 768 differ

| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |
|---|---|---|
| CUDA temb det | 0 / 262144 | 0 / 65536 |
| CUDA temb fused | 0 / 262144 | 0 / 65536 |
| CUDA torch | 0 / 262144 | 0 / 65536 |
| CPU torch | 0 / 262144 | 22 / 65536 |

### avatar-pro (avatar, table sha256 prefix `withheld`, 16384 elements)

| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |
|---|---|---|
| CPU, one batched call | 18 | 6.1e-05 |
| CPU, mkldnn off | 49 | 0.000244 |
| CUDA torch, one batched call | 93 | 0.000244 |
| CUDA torch, M=1 per time | 93 | 0.000244 |
| CUDA temb det | 93 | 0.000244 |
| CUDA temb det, M=1 per time | 93 | 0.000244 |
| CUDA temb fused | 71 | 0.000244 |
| CUDA temb fused, M=1 per time | 71 | 0.000244 |

features CPU vs CUDA: 1 / 1024 differ

| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |
|---|---|---|
| CUDA temb det | 0 / 262144 | 0 / 65536 |
| CUDA temb fused | 0 / 262144 | 0 / 65536 |
| CUDA torch | 0 / 262144 | 0 / 65536 |
| CPU torch | 0 / 262144 | 55 / 65536 |

### editing-pro (editing, table sha256 prefix `withheld`, 12288 elements)

| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |
|---|---|---|
| CPU, one batched call | 6 | 3.05e-05 |
| CPU, mkldnn off | 6 | 6.1e-05 |
| CUDA torch, one batched call | 52 | 0.000244 |
| CUDA torch, M=1 per time | 52 | 0.000244 |
| CUDA temb det | 52 | 0.000244 |
| CUDA temb det, M=1 per time | 52 | 0.000244 |
| CUDA temb fused | 13 | 6.1e-05 |
| CUDA temb fused, M=1 per time | 13 | 6.1e-05 |

features CPU vs CUDA: 1 / 768 differ

| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |
|---|---|---|
| CUDA temb det | 0 / 262144 | 0 / 65536 |
| CUDA temb fused | 0 / 262144 | 0 / 65536 |
| CUDA torch | 0 / 262144 | 0 / 65536 |
| CPU torch | 0 / 262144 | 61 / 65536 |
