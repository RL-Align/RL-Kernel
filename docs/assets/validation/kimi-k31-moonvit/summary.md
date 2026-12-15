# Kimi-K3.1 MoonViT vision path (H20 96GB HBM3)

## New glue kernels

| kernel | rows | torch golden ms | kernel ms | speedup | GB/s |
|---|---|---|---|---|---|---|
| patchify | 7408 | 0.322 | 0.022 | 14.3x | 582 |
| pos_add | 7408 | 13.169 | 0.029 | 452.2x | 1330 |
| rope2d | 7408 | 0.806 | 0.061 | 13.2x | 2241 |
| merge_pool | 7408 | 0.131 | 0.017 | 7.8x | 1817 |

Measured device copy bandwidth: 3353 GB/s.

## Encoder throughput

| set | images | patch tokens | strict img/s (flash) | strict img/s (det. core) | reference img/s | flash / ref time |
|---|---|---|---|---|---|---|
| 4 x 448x448 | 4 | 4096 | 86.93 | 4.89 | 65.39 | 0.75x |
| mixed set (8 images) | 8 | 8156 | 81.27 | 2.60 | 67.82 | 0.83x |

## Roofline

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| k31_moonvit_patchify | 0.667 | 387.8 | 581.7 | memory | 14.5% | 17.3% |
| k31_moonvit_pos_add | 1.57 | 2084.0 | 1330.1 | memory | 33.3% | 39.7% |
| k31_moonvit_rope2d | 0.5 | 1120.5 | 2241.1 | memory | 56.0% | 66.8% |
| k31_moonvit_merge_pool | 0.25 | 454.1 | 1816.5 | memory | 45.4% | 54.2% |
| strict GEMM patch embed (K=588 pad 640) M=4096 | 359 | 73103.3 | 203.5 | compute | 49.4% | 49.4% |
| strict GEMM wqkv M=4096 | 696 | 134651.6 | 193.6 | compute | 91.0% | 91.0% |
| strict GEMM wo M=4096 | 534 | 115241.3 | 215.7 | compute | 77.9% | 77.9% |
| strict GEMM mlp fc0 M=4096 | 683 | 128361.3 | 188.0 | compute | 86.7% | 86.7% |
| strict GEMM mlp fc1 M=4096 | 683 | 120563.9 | 176.6 | compute | 81.5% | 81.5% |
| strict GEMM projector fc0 M=1024 | 683 | 133583.2 | 195.7 | compute | 90.3% | 90.3% |
| strict GEMM projector fc1 M=1024 | 735 | 133180.8 | 181.2 | compute | 90.0% | 90.0% |
| strict attention (pinned flash) S=1024 | 512 | 47027.9 | 91.9 | compute | 31.8% | 31.8% |
| strict attention (deterministic core, FP32 scores) S=1024 | 512 | 884.4 | 1.7 | compute | 0.6% | 0.6% |
| reference SDPA (unpinned) S=1024 | 512 | 49796.3 | 97.3 | compute | 33.6% | 33.6% |
| strict attention (pinned flash) S=4096 | 2.05e+03 | 83490.4 | 40.8 | compute | 56.4% | 56.4% |
| strict attention (deterministic core, FP32 scores) S=4096 | 2.05e+03 | 894.8 | 0.4 | compute | 0.6% | 0.6% |
| reference SDPA (unpinned) S=4096 | 2.05e+03 | 85251.4 | 41.6 | compute | 57.6% | 57.6% |

## Consistency rows

| row | expect | divergent cells | images divergent | ok |
|---|---|---|---|---|
| A0 | bitwise | 0 | 0/9 | True |
| A1 | drift | 210 | 7/9 | True |
| A1b | report | 270 | 9/9 | True |
| A5 | report | 261 | 9/9 | True |
| A2 | drift | 270 | 9/9 | True |
| A3 | drift | 270 | 9/9 | True |
| A4 | drift | 9 | 9/9 | True |
| C0 | bitwise | 0 | 0/9 | True |
| C1 | bitwise | 0 | 0/9 | True |
| C2 | bitwise | 0 | 0/9 | True |

cuBLAS-default child process: drifts=True, alone-vs-packed divergent images: ['min_1x1', 'tiny_28x28', 'odd_37x100', 'multiframe_t3_112x112']

## Strict vs HF-transcription reference (different contracts)

| image | soft tokens | final rel. Frobenius | final max abs |
|---|---|---|---|
| min_1x1 | 1 | 0.0176 | 0.003 |
| tiny_28x28 | 1 | 0.0000 | 0.000 |
| odd_37x100 | 8 | 0.0181 | 0.008 |
| odd_513x1023 | 703 | 0.0339 | 0.119 |
| portrait_2000x37 | 144 | 0.0408 | 0.115 |
| sideclamp_100x20000 | 512 | 0.0238 | 0.042 |
| vga_480x640 | 414 | 0.0379 | 0.176 |
| square_448x448 | 256 | 0.0356 | 0.174 |
| multiframe_t3_112x112 | 16 | 0.0520 | 0.017 |
