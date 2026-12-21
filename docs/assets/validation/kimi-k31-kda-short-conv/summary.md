### Kimi-K3.1 KDA short conv (k31-kda-short-conv-v1, C=12288, K=4, NVIDIA H20)

Weights: real Kimi-K3.1 layer-0 q/k/v conv weights. Pack lengths [37, 700, 1, 129, 256, 513].

| check | mismatched elements | elements |
|---|---|---|
| q: prefill y vs golden | 0 | 20103168 |
| q: final state vs golden | 0 | 221184 |
| q: dX vs golden | 0 | 20103168 |
| q: dW vs golden | 0 | 49152 |
| q: decode y + state vs golden | 0 | 344064 |
| chunked prefill, chunk=1 vs one-shot | 0 | 20140032 |
| chunked prefill, chunk=7 vs one-shot | 0 | 20140032 |
| chunked prefill, chunk=64 vs one-shot | 0 | 20140032 |
| chunked prefill, chunk=100 vs one-shot | 0 | 20140032 |
| prefill half + token-by-token decode vs one-shot | 0 | 10088448 |
| batch invariance: sequence alone vs packed (y, dX) | 0 | 40206336 |
| run-to-run x5 (y, dX, dW) | 0 | 201277440 |
| k: prefill y vs golden | 0 | 20103168 |
| k: final state vs golden | 0 | 221184 |
| k: dX vs golden | 0 | 20103168 |
| k: dW vs golden | 0 | 49152 |
| k: decode y + state vs golden | 0 | 344064 |
| v: prefill y vs golden | 0 | 20103168 |
| v: final state vs golden | 0 | 221184 |
| v: dX vs golden | 0 | 20103168 |
| v: dW vs golden | 0 | 49152 |
| v: decode y + state vs golden | 0 | 344064 |
| fused q|k|v launch vs 3 separate launches | 0 | 60973056 |
| CONTRAST torch F.conv1d+silu vs golden | 3084022 | 12582912 |

Prefill forward (ms), single q/k/v conv:

| impl | 2048 | 8192 | 32768 | 65536 | 131072 |
|---|---|---|---|---|---|
| cuda | 0.139 | 0.321 | 1.145 | 2.237 | 4.407 |
| torch-golden | 1.379 | 5.379 | 20.690 | 41.117 | - |
| torch-cudnn | 0.879 | 3.465 | 13.852 | 27.721 | 55.503 |
| speedup vs torch-golden | 9.9x | 16.8x | 18.1x | 18.4x | - |
| speedup vs torch-cudnn | 6.3x | 10.8x | 12.1x | 12.4x | 12.6x |

Prefill forward (ms), fused q|k|v (C=36864):

| impl | 4096 | 16384 | 32768 |
|---|---|---|---|
| cuda | 0.474 | 1.696 | 3.315 |
| torch-cudnn | 5.170 | 20.580 | 41.319 |
| speedup vs torch-golden | - | - | - |
| speedup vs torch-cudnn | 10.9x | 12.1x | 12.5x |

Forward + backward (ms):

| impl | 2048 | 8192 | 32768 | 65536 | 131072 |
|---|---|---|---|---|---|
| cuda | 0.447 | 1.435 | 5.076 | 9.896 | 19.687 |
| torch-golden | 78.887 | 74.261 | 111.293 | 205.441 | - |
| torch-cudnn | 2.280 | 8.735 | 34.670 | 69.299 | 138.678 |
| speedup vs torch-golden | 176.6x | 51.8x | 21.9x | 20.8x | - |
| speedup vs torch-cudnn | 5.1x | 6.1x | 6.8x | 7.0x | 7.0x |

Decode step (ms):

| impl | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| cuda | 0.016 | 0.016 | 0.018 | 0.019 | 0.053 | 0.192 |
| torch-golden | 0.183 | 0.184 | 0.181 | 0.186 | 0.398 | 1.506 |
| torch-cudnn | 0.039 | 0.039 | 0.040 | 0.070 | 0.246 | 0.991 |
| speedup vs torch-golden | 11.1x | 11.3x | 10.3x | 9.6x | 7.5x | 7.9x |
| speedup vs torch-cudnn | 2.4x | 2.4x | 2.3x | 3.6x | 4.6x | 5.2x |

Roofline (FLOPs nominal: fwd 2K+3, bwd 8K+9 per element; bytes = compulsory BF16 traffic):

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| prefill cuda T=131072 | 2.75 | 4020.0 | 1461.8 | memory | 36.5% | 43.6% |
| fwd+bwd cuda T=131072 | 5.2 | 4254.2 | 818.1 | memory | 20.5% | 24.4% |
| prefill torch-cudnn T=131072 | 2.75 | 319.2 | 116.1 | memory | 2.9% | 3.5% |
| decode cuda N=1024 | 0.688 | 722.7 | 1051.2 | memory | 26.3% | 31.4% |

