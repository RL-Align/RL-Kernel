# Kimi-K3.1 13-layer AttnRes-boundary chain (item 28): consistency, perf, roofline

Device: NVIDIA H20. Fixture lengths [2176, 2088, 96] (4360 tokens, decode steps: 16 per request). 1 x H20, no multi-GPU. Tensors: real Kimi-K3.1-Pro layers 0-12 (restricted-expert subsets, eager expert weights), see docs/contracts/13layer_boundary.md.

## Consistency matrix

| row | what | result |
|---|---|---|
| A0 | strict train vs rollout, 392 boundaries + selected logp, 380 #966 trace events | bitwise 0 |
| C0 | batch composition (6 cases) | bitwise 0 |
| C1 | request reorder (2 cases) | bitwise 0 |
| C2 | run-to-run (2 cases) | bitwise 0 |
| B0-B2 | backward grads (15 grad boundaries): composition, reorder, run-to-run | bitwise 0 |

| ablation | detected | first drift (layer, op, token) | expected | correct | logp rows differing | max abs logp diff |
|---|---|---|---|---|---|---|
| A1 | True | L3 indexer_topk.dsa_topk (tok 170, pos 170, elem [111]) | L3 dsa_topk | True | 3204 / 4360 | 0.524 |
| A2 | True | L0 attention.kda_core (tok 512, pos 512, elem [0, 2]) | L0 kda_core | True | 3256 / 4360 | 0.526 |
| A3 | True | L0 attention.f_a_proj (tok 2049, pos 2049, elem [18]) | L0 beta_raw/f_a_proj/g_proj/g_raw/k_proj/q_proj/v_proj | True | 262 / 4360 | 0.199 |
| A4 | True | L1 moe_mlp.moe_combine (tok 12, pos 12, elem [2782]) | L1 moe_combine | True | 4356 / 4360 | 0.521 |
| A5 | True | L0 attnres.mlp_mix (tok 0, pos 0, elem [7]) | L0 mlp_mix | True | 4360 / 4360 | 0.516 |
| A6 | True | L12 attnres.history (tok 0, pos 0, elem [7168]) | L12 history | True | 4360 / 4360 | 4.61 |
| A6b | True | L11 attnres.history (tok 0, pos 0, elem [7168]) | L11 history | True | 4360 / 4360 | 3.66 |
| A7 | True | L12 attnres.history (tok 0, pos 0, elem [0]) | L12 history | True | 0 / 4360 | 0 |
| A8 | True | L3 indexer_topk.dsa_topk (tok 2048, pos 2048, elem [0]) | L3 dsa_topk | True | 168 / 4360 | 1.09 |

HF reference: first drift L0 norm.input_norm (token 0); selected-logp max |diff| 19.46, mean 13.09, 0/4360 rows bitwise equal. Different contracts; zero is not claimed.

### Drift growth along the chain (max |a-b| / boundary amax per layer; '-' = bitwise 0)

| layer | A1 | A2 | A3 | A4 | A5 | A6 | A6b | A7 | A8 | HF |
|---|---|---|---|---|---|---|---|---|---|---|
| global | 6.93e-02 | 6.74e-02 | 6.41e-02 | 6.84e-02 | 6.96e-02 | 7.50e-01 | 1.00e+00 | - | 2.70e-01 | inf |
| L0 KDA+dense | - | 4.72e-03 | 7.04e-03 | - | 6.76e-03 | - | - | - | - | 9.43e-03 |
| L1 KDA | - | 9.64e-01 | 9.02e-01 | 4.13e-03 | 9.41e-01 | - | - | - | - | 9.64e-01 |
| L2 KDA | - | 9.99e-01 | 7.97e-01 | 9.02e-01 | 9.22e-01 | - | - | - | - | 9.50e-01 |
| L3 DSA | 8.86e-01 | 9.90e-01 | 9.93e-01 | 9.93e-01 | 9.95e-01 | - | - | - | 1.31e+00 | inf |
| L4 KDA | 9.23e-01 | 9.90e-01 | 1.17e+00 | 1.02e+00 | 1.06e+00 | - | - | - | 1.25e+00 | inf |
| L5 KDA | 9.87e-01 | 1.00e+00 | 9.65e-01 | 1.00e+00 | 1.00e+00 | - | - | - | 1.21e+00 | inf |
| L6 KDA | 9.48e-01 | 9.48e-01 | 9.48e-01 | 9.48e-01 | 9.48e-01 | - | - | - | 1.03e+00 | inf |
| L7 DSA | 9.91e-01 | 9.90e-01 | 9.94e-01 | 9.98e-01 | 9.88e-01 | - | - | - | 1.08e+00 | inf |
| L8 KDA | 9.12e-01 | 9.12e-01 | 8.91e-01 | 9.12e-01 | 9.12e-01 | - | - | - | 9.12e-01 | inf |
| L9 KDA | 9.10e-01 | 9.78e-01 | 9.58e-01 | 8.84e-01 | 9.21e-01 | - | - | - | 9.97e-01 | inf |
| L10 KDA | 9.80e-01 | 9.80e-01 | 9.80e-01 | 9.80e-01 | 9.80e-01 | - | - | - | 9.80e-01 | inf |
| L11 DSA | 9.93e-01 | 9.93e-01 | 9.93e-01 | 9.91e-01 | 9.93e-01 | - | 4.35e+00 | - | 1.00e+00 | inf |
| L12 KDA | 9.83e-01 | 9.83e-01 | 1.20e+00 | 1.37e+00 | 1.33e+00 | 1.80e+02 | 1.17e+00 | 1.00e+00 | 1.18e+00 | inf |

### DSA history at every DSA layer (from the recorded `dsa_topk` boundaries)

| side | layer | request | length | rows with history > 2048 | kept = 2048 on all | max keys dropped |
|---|---|---|---|---|---|---|
| train | L3 | 0 | 2176 | 128 | True | 128 |
| train | L3 | 1 | 2088 | 40 | True | 40 |
| train | L3 | 2 | 96 | 0 | True | 0 |
| train | L7 | 0 | 2176 | 128 | True | 128 |
| train | L7 | 1 | 2088 | 40 | True | 40 |
| train | L7 | 2 | 96 | 0 | True | 0 |
| train | L11 | 0 | 2176 | 128 | True | 128 |
| train | L11 | 1 | 2088 | 40 | True | 40 |
| train | L11 | 2 | 96 | 0 | True | 0 |
| rollout | L3 | 0 | 2176 | 128 | True | 128 |
| rollout | L3 | 1 | 2088 | 40 | True | 40 |
| rollout | L3 | 2 | 96 | 0 | True | 0 |
| rollout | L7 | 0 | 2176 | 128 | True | 128 |
| rollout | L7 | 1 | 2088 | 40 | True | 40 |
| rollout | L7 | 2 | 96 | 0 | True | 0 |
| rollout | L11 | 0 | 2176 | 128 | True | 128 |
| rollout | L11 | 1 | 2088 | 40 | True | 40 |
| rollout | L11 | 2 | 96 | 0 | True | 0 |

![consistency](13layer-boundary-consistency.png)

![heatmaps](13layer-boundary-heatmaps.png)

## Perf (strict chain, 1 x H20)

| mode | tokens/s | notes |
|---|---|---|
| train prefill (packed varlen, 4360 tok) | 325 | 13.42 s |
| rollout chunked prefill (512) | 295 | |
| rollout decode (batch 3) | 16.0 | 187.3 ms / step |
| train fwd+bwd (with boundary capture) | 46 | 95.09 s |
| HF reference train prefill | 888 | strict takes 2.73x the HF time |

Per-layer share of the strict train prefill stream time: L0 0.7%, L1 0.8%, L2 0.8%, L3 30.3%, L4 0.8%, L5 0.8%, L6 0.8%, L7 30.2%, L8 0.8%, L9 0.8%, L10 0.8%, L11 30.2%, L12 1.2% (global 1.0%).

### AttnRes block-history commit kernel (this PR's new kernel)

| k -> k+1 slots | kernel ms | torch.cat ms | speedup | torch.stack ms (legacy gather) | kernel GB/s | bytes equal to golden |
|---|---|---|---|---|---|---|
| 0 -> 1 | 0.0080 | 0.0071 | 0.89x | nan | 0 | True |
| 1 -> 2 | 0.0859 | 0.1802 | 2.10x | 0.0478 | 2910 | True |
| 2 -> 3 | 0.1200 | 0.2624 | 2.19x | 0.1032 | 3126 | True |

Chain glue (13 layers, 2 mixes each): torch.stack per mix 1.559 ms vs commit per block 0.128 ms (12.2x). Stream time of the two mixes per call (incl. the gather): train 2.49 vs 3.62 ms (legacy), decode step 2.584 vs 3.642 ms. End to end: train prefill 325 tok/s (kernel) vs 325 (legacy stack glue); decode 16.0 vs 15.8 tok/s.
Prefix accumulation (a + b, 26 per pass): 0.0593 ms each, 1.543 ms per pass; a fused add+commit could save at most 0.1187 ms per pass (2 commits), so no fused kernel was written.

### Bottlenecks (strict chain, per call, CUDA-stream time)

* train prefill: 13480.4 ms. L3 attention.sparse_attn 3988.7 ms (30%); L7 attention.sparse_attn 3988.3 ms (30%); L11 attention.sparse_attn 3988.0 ms (30%); L-1 lm_head_logp.logp 133.9 ms (1%); L12 moe_mlp.expert_out 95.5 ms (1%). By group: attention 92%, moe_mlp 6%, lm_head_logp 1%, dense_mlp 0%.
* rollout prefill chunk: 1345.9 ms. L7 attention.sparse_attn 359.1 ms (27%); L3 attention.sparse_attn 358.7 ms (27%); L11 attention.sparse_attn 358.5 ms (27%); L-1 lm_head_logp.logp 16.2 ms (1%); L2 moe_mlp.expert_out 13.8 ms (1%). By group: attention 84%, moe_mlp 13%, lm_head_logp 1%, router 0%.
* rollout decode step: 205.6 ms. L-1 lm_head_logp.logp 14.0 ms (7%); L12 moe_mlp.expert_out 11.1 ms (5%); L8 moe_mlp.expert_out 11.0 ms (5%); L10 moe_mlp.expert_out 10.9 ms (5%); L1 moe_mlp.expert_out 10.7 ms (5%). By group: moe_mlp 67%, attention 13%, indexer_topk 9%, lm_head_logp 7%.

![perf](13layer-boundary-perf.png)

## Roofline (H20)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| det-GEMM q_proj [2848x7168]x[7168x12288] | 1.75e+03 | 134745.5 | 77.1 | compute | 91.0% | 91.0% |
| KDA core (H=96, K=V=128, T=2848) | 102 | 5074.7 | 49.6 | compute | 11.5% | 11.5% |
| DSA sparse attention ref (stand-in, T=2304, top-2048) | 438 | 72.5 | 0.2 | compute | 0.2% | 0.2% |
| MoE expert MLP (w1,w3,w2; M=1424, 3584x3072; per expert) | 774 | 111596.8 | 144.1 | compute | 75.4% | 75.4% |
| LM-head logp (fused det-GEMM, 2848x7168x163840) | 2.8e+03 | 79331.9 | 28.3 | compute | 53.6% | 53.6% |
| k31_kda_short_conv (CUDA, T=2848, C=12288) | 3.5 | 2823.8 | 807.9 | memory | 20.2% | 24.1% |
| k31_attn_res_history_commit (CUDA, T=4360, k=1->2, byte move) | 0.25 | 738.5 | 2953.9 | memory | 73.8% | 88.1% |
| k31_attn_res_history_commit (CUDA, T=4360, k=2->3, byte move) | 0.25 | 791.2 | 3164.9 | memory | 79.1% | 94.4% |

![roofline](13layer-boundary-roofline.png)
