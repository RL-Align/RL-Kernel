### Kimi-K3.1 DSA top-k ablation (RFC #924 item 47), NVIDIA H20

Consistency: top-k=2048, 32 heads x 128. Train = packed causal prefill, rollout = chunked prefill + token-by-token paged decode. set / order = share of queries whose top-k set / rank order differs; first divergence = (query position, rank, key A vs key B); gap = score margin at the cutoff of flipped queries.

**long** lengths [8192]: 6144 queries with more than top-k visible keys, 69.0% of visible scores exactly 0, ties at the cutoff for 75.7% of them, 2048 decoded tokens.

| row | factor | bitwise | set diff | order diff | first divergent token | rank | first set-diff token | key A vs B | tie share of flips | out max_abs | required |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Strict everywhere | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A1 | Indexer precision | no | 42.14% | 99.60% | 31 | 4 | 2110 | 30 vs 17 | 60% (n=3452) | 0.0474 | ok |
| A2 | Tie order | no | 56.79% | 88.39% | 1 | 0 | 2048 | 1 vs 0 | 100% (n=4652) | 0.18 | ok |
| A3a | Paged-cache decode vs contiguous prefill | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A3b | Prefix-cache hit vs recompute | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A4 | Sparse KV gather order | no | 0.00% | 99.99% | 1 | 0 | - | 1 vs 0 | - | 3.58e-07 | ok |
| C0 | Batch / row-position invariance | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| C1 | Context-parallel query shard | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| C2 | Run-to-run | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |

A3a logits: paged decode vs contiguous prefill, 0 mismatching entries over 2048 decoded tokens, max_abs 0.

**packed** lengths [3000, 1500, 2600, 1092]: 1504 queries with more than top-k visible keys, 69.4% of visible scores exactly 0, ties at the cutoff for 100.0% of them, 2048 decoded tokens.

| row | factor | bitwise | set diff | order diff | first divergent token | rank | first set-diff token | key A vs B | tie share of flips | out max_abs | required |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Strict everywhere | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A1 | Indexer precision | no | 2.20% | 98.19% | 31 | 4 | 2110 | 30 vs 17 | 100% (n=180) | 0.0208 | ok |
| A2 | Tie order | no | 18.36% | 99.95% | 1 | 0 | 2048 | 1 vs 0 | 100% (n=1504) | 0.18 | ok |
| A3a | Paged-cache decode vs contiguous prefill | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A3b | Prefix-cache hit vs recompute | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| A4 | Sparse KV gather order | no | 0.00% | 99.95% | 1 | 0 | - | 1 vs 0 | - | 3.58e-07 | ok |
| C0 | Batch / row-position invariance | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| C1 | Context-parallel query shard | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |
| C2 | Run-to-run | yes | 0.00% | 0.00% | - | - | - | - | - | 0 | ok |

A3a logits: paged decode vs contiguous prefill, 0 mismatching entries over 2048 decoded tokens, max_abs 0.


**Indexer logits (ms): prefill vs paged decode**

| case | prefill (contiguous K) | decode (paged cache) |
|---|---|---|
| Q=1 H=4096 | 0.0430 | 0.0100 |
| Q=64 H=4096 | 0.0434 | 0.0187 |
| Q=4096 H=4096 | 0.5270 | 0.5077 |
| Q=1 H=16384 | 0.1531 | 0.0107 |
| Q=64 H=16384 | 0.1542 | 0.0421 |
| Q=4096 H=16384 | 2.0795 | 1.9598 |
| Q=1 H=65536 | 0.5935 | 0.0138 |
| Q=64 H=65536 | 0.5997 | 0.1343 |
| Q=4096 H=65536 | 8.2840 | 7.8085 |

**Top-2048 selection (ms)**

| case | stable_topk | torch.topk |
|---|---|---|
| Q=1 H=4096 | 0.0234 | 0.0448 |
| Q=64 H=4096 | 0.0247 | 0.0562 |
| Q=4096 H=4096 | 0.5621 | 0.8876 |
| Q=1 H=16384 | 0.0372 | 0.0904 |
| Q=64 H=16384 | 0.0389 | 0.1068 |
| Q=4096 H=16384 | 0.9532 | 2.0553 |
| Q=1 H=65536 | 0.0709 | 0.0814 |
| Q=64 H=65536 | 0.0737 | 0.1802 |
| Q=4096 H=65536 | 2.6410 | 6.6638 |

**First-divergence locator (ms), R rows x 2048**

| case | CUDA kernel (32-bit keys) | CUDA kernel (max_key, 17 bits) | torch reference |
|---|---|---|---|
| R=1024 identical | 0.0258 | 0.0255 | 0.6522 |
| R=1024 order-only (every row) | 0.2318 | 0.0339 | 0.6531 |
| R=1024 set differs (every row) | 0.2316 | 0.0336 | 0.6544 |
| R=8192 identical | 0.0771 | 0.0752 | 4.1851 |
| R=8192 order-only (every row) | 1.6036 | 0.1253 | 4.1793 |
| R=8192 set differs (every row) | 1.6058 | 0.1261 | 4.1783 |
| R=32768 identical | 0.2205 | 0.2072 | 15.9551 |
| R=32768 order-only (every row) | 6.3105 | 0.4300 | 15.9584 |
| R=32768 set differs (every row) | 6.3050 | 0.4321 | 15.9588 |

**Roofline (compulsory HBM traffic)**

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| indexer logits prefill Q=64 H=16K | 1.3e+03 | 55703.6 | 43.0 | compute | 18.8% | 18.8% |
| indexer logits decode Q=64 H=16K | 1.3e+03 | 203823.4 | 157.3 | compute | 68.9% | 68.9% |
| indexer logits prefill Q=4096 H=16K | 1.91e+03 | 264366.7 | 138.4 | compute | 89.3% | 89.3% |
| indexer logits decode Q=4096 H=16K | 1.91e+03 | 280519.7 | 146.9 | compute | 94.8% | 94.8% |
| indexer logits prefill Q=4096 H=64K | 2e+03 | 265455.8 | 132.7 | compute | 89.7% | 89.7% |
| indexer logits decode Q=4096 H=64K | 2e+03 | 281617.6 | 140.8 | compute | 95.1% | 95.1% |
| stable_topk Q=64 H=16K | 0.222 | 26.9 | 121.3 | memory | 3.0% | 3.6% |
| torch.topk Q=64 H=16K | 0.222 | 9.8 | 44.2 | memory | 1.1% | 1.3% |
| stable_topk Q=4096 H=16K | 0.222 | 70.4 | 316.8 | memory | 7.9% | 9.5% |
| torch.topk Q=4096 H=16K | 0.222 | 32.7 | 147.0 | memory | 3.7% | 4.4% |
| stable_topk Q=1 H=64K | 0.242 | 0.9 | 3.8 | memory | 0.1% | 0.1% |
| torch.topk Q=1 H=64K | 0.242 | 0.8 | 3.3 | memory | 0.1% | 0.1% |
| locator CUDA (17-bit keys) R=32768 identical | 0.125 | 323.9 | 2593.4 | memory | 64.8% | 77.4% |
| locator torch R=32768 identical | 0.125 | 4.2 | 33.7 | memory | 0.8% | 1.0% |
| locator CUDA (17-bit keys) R=32768 set differs (every row) | 0.125 | 155.3 | 1243.4 | memory | 31.1% | 37.1% |
| locator torch R=32768 set differs (every row) | 0.125 | 4.2 | 33.7 | memory | 0.8% | 1.0% |
