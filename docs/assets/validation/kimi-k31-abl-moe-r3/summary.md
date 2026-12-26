### Kimi-K3.1 router / R3 ablation (NVIDIA H20)

Reduced layer: 896 routed experts top-16 + 2 shared, hidden 7168, expert ffn 256 (real 3072), vocab 32768 (real 163840). 8192 training tokens (one packed batch, grad) vs decode batches 1 / 8 / 64 on the same tokens (batch 1 and 8 cover the first tokens only). dX = d sum(logp) / d x.

Routing divergence (a) and numeric drift (b) are separate groups. `first` = first divergent boundary (token).

| row | case | tokens | set div | order div | max w diff | out mism | out max_abs | logp mism | logp max_abs | dX mism | dX max_abs | first | 16/17 gap flipped (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | decode1 | 512 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A0 | decode8 | 2048 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A0 | decode64 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A1 | decode1 | 512 | 0 | 0 | 1.49e-08 | 7.45e-04 | 1.56e-02 | 3.91e-03 | 1.90e-02 | 2.34e-01 | 6.28e-04 | router_logits (0) | - |
| A1 | decode8 | 2048 | 0 | 0 | 1.86e-08 | 2.36e-04 | 1.56e-02 | 2.93e-03 | 1.90e-02 | 2.32e-01 | 5.20e-04 | router_logits (0) | - |
| A1 | decode64 | 8192 | 0 | 0 | 2.24e-08 | 1.32e-04 | 1.56e-02 | 2.32e-03 | 1.90e-02 | 2.43e-01 | 6.28e-04 | router_logits (0) | - |
| A1s | decode1 | 512 | 0 | 0 | 2.98e-08 | 3.93e-04 | 1.56e-02 | 3.91e-03 | 3.88e-03 | 1.29e-01 | 5.93e-04 | router_logits (0) | - |
| A1s | decode8 | 2048 | 0 | 0 | 2.98e-08 | 1.09e-04 | 1.56e-02 | 1.46e-03 | 3.48e-03 | 1.32e-01 | 3.84e-04 | router_logits (0) | - |
| A1s | decode64 | 8192 | 1.22e-04 | 2.44e-04 | 6.15e-02 | 2.95e-04 | 1.58e-01 | 3.66e-03 | 1.54e-01 | 1.46e-01 | 5.93e-04 | router_logits (0) | 3.21e-08 |
| A2 | decode1 | 512 | 0 | 0 | 1.49e-08 | 7.45e-04 | 1.56e-02 | 3.91e-03 | 1.90e-02 | 2.34e-01 | 6.28e-04 | router_logits (0) | - |
| A2 | decode8 | 2048 | 0 | 0 | 1.86e-08 | 2.36e-04 | 1.56e-02 | 2.93e-03 | 1.90e-02 | 2.32e-01 | 5.20e-04 | router_logits (0) | - |
| A2 | decode64 | 8192 | 0 | 0 | 2.24e-08 | 1.32e-04 | 1.56e-02 | 2.32e-03 | 1.90e-02 | 2.43e-01 | 6.28e-04 | router_logits (0) | - |
| A2s | decode1 | 512 | 0 | 0 | 2.98e-08 | 3.93e-04 | 1.56e-02 | 3.91e-03 | 3.88e-03 | 1.29e-01 | 5.93e-04 | router_logits (0) | - |
| A2s | decode8 | 2048 | 0 | 0 | 2.98e-08 | 1.09e-04 | 1.56e-02 | 1.46e-03 | 3.48e-03 | 1.32e-01 | 3.84e-04 | router_logits (0) | - |
| A2s | decode64 | 8192 | 0 | 0 | 2.98e-08 | 1.77e-04 | 1.56e-02 | 3.54e-03 | 8.58e-03 | 1.46e-01 | 5.93e-04 | router_logits (0) | - |
| A3 | decode1 | 512 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A3 | decode8 | 2048 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A3 | decode64 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| A4 | expert_id | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2.07e-01 | 2.98e-08 | dx (0) | - |
| A4 | ep_rank | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4.39e-01 | 5.96e-08 | dx (0) | - |
| A4 | ep_rank_bf16 | 8192 | 0 | 0 | 0 | 3.06e-01 | 3.12e-02 | 1.00e+00 | 3.72e-02 | 1.00e+00 | 2.78e-03 | combine (0) | - |
| A5 | quant | 8192 | 0 | 0 | 0 | 9.68e-01 | 3.59e-01 | 1.00e+00 | 1.08e+00 | 1.00e+00 | 3.90e-02 | expert_out (0) | - |
| A6 | unsorted | 8192 | 0 | 1.00e+00 | 0 | 0 | 0 | 0 | 0 | 1.92e-01 | 2.98e-08 | router_ids_order (0) | - |
| C0 | batch7 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| C0 | batch1000 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| C0 | batch4096 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| C1 | permuted | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |
| C2 | repeat | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none (-1) | - |

- **A0**: strict router + strict experts, R3 off: train vs decode
- **A1**: native router (cuBLAS + topk unsorted), R3 off: train vs decode
- **A1s**: native router (cuBLAS + topk unsorted), R3 off: train vs decode [dense keys: gate logit std 0.25]
- **A2**: native router, R3 on: train replays decode ids
- **A2s**: native router, R3 on: train replays decode ids [dense keys: gate logit std 0.25]
- **A3**: strict router, R3 on vs off (train, replayed vs recomputed)
- **A4**: combine order: slot vs expert-id / EP-rank
- **A5**: MXFP8 act quant on vs BF16 (reference experts)
- **A6**: slot order: rank-sorted vs native unsorted, same set
- **C0**: batch invariance: strict train vs other batch sizes
- **C1**: token reorder inside the batch
- **C2**: run to run

Router forward, ms (median):

| impl | T=1 | T=64 | T=4096 | T=16384 |
|---|---|---|---|---|
| strict | 0.051 | 0.085 | 2.837 | 11.299 |
| native | 0.053 | 0.097 | 2.157 | 8.262 |
| strict R3 replay | 0.237 | 0.278 | 3.046 | 11.547 |
| native R3 replay | 0.042 | 0.084 | 1.970 | 7.543 |

Combine (18 rows), ms (median):

| impl | T=1 | T=64 | T=4096 | T=16384 |
|---|---|---|---|---|
| k31_moe_combine (CUDA) | 0.004 | 0.005 | 0.380 | 1.506 |
| golden (torch, fixed order) | 0.272 | 0.319 | 6.763 | 26.286 |
| torch gather + sum (not strict) | 0.017 | 0.064 | 3.872 | 15.464 |

MoE layer forward, ms (median):

| impl | T=1 | T=64 | T=4096 | T=16384 |
|---|---|---|---|---|
| strict, R3 off | 0.429 | 4.087 | 11.060 | 36.749 |
| strict, R3 on | 0.667 | 4.342 | 11.287 | 37.078 |
| native, R3 off | 0.428 | 4.089 | 10.367 | 33.995 |
| native, R3 on | 0.412 | 4.079 | 10.157 | 33.445 |

R3 on vs off, layer time change (%):

| stack | T=1 | T=64 | T=4096 | T=16384 |
|---|---|---|---|---|
| strict | +55.7 | +6.2 | +2.0 | +0.9 |
| native | -3.8 | -0.3 | -2.0 | -1.6 |

Roofline (compulsory HBM bytes):

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| combine BF16 rows -> BF16 T=64 | 0.447 | 1504.4 | 3364.5 | memory | 84.1% | 100.4% |
| dX fan-in FP32 rows -> FP32 T=64 | 0.224 | 1197.6 | 5355.4 | memory | 133.9% | 159.8% |
| gate GEMM (FMA) T=64 | 30.6 | 13418.0 | 438.0 | compute | 30.5% | 30.5% |
| top-16 + weights T=64 | 14.3 | 224.4 | 15.7 | compute | 0.5% | 0.5% |
| combine BF16 rows -> BF16 T=16384 | 0.447 | 1451.0 | 3245.1 | memory | 81.1% | 96.9% |
| dX fan-in FP32 rows -> FP32 T=16384 | 0.224 | 807.4 | 3610.6 | memory | 90.3% | 107.8% |
| gate GEMM (FMA) T=16384 | 659 | 19359.5 | 29.4 | compute | 44.0% | 44.0% |
| top-16 + weights T=16384 | 14.5 | 2141.3 | 147.9 | compute | 4.9% | 4.9% |
