# Kimi-K3.1 four-layer chain (item 27): consistency, perf, roofline

Device: NVIDIA H20. Fixture lengths [2304, 416, 128] (2848 tokens). 1 x H20, no multi-GPU. Tensors: real Kimi-K3.1-Pro layers 0-3 (restricted-expert subset, see docs/contracts/four_layer_chain.md).

## Consistency matrix

| row | what | result |
|---|---|---|
| A0 | strict train vs rollout, 114 boundaries + selected logp, 111 #966 trace events | bitwise 0 |
| C0 | batch composition (6 cases) | bitwise 0 |
| C1 | request reorder (2 cases) | bitwise 0 |
| C2 | run-to-run (2 cases) | bitwise 0 |
| B0-B2 | backward grads (6 grad boundaries): composition, reorder, run-to-run | bitwise 0 |

| ablation | detected | first drift (layer, op, token) | expected | correct | logp rows differing | max abs logp diff |
|---|---|---|---|---|---|---|
| A1 | True | L3 indexer_topk.dsa_topk (tok 170, elem (111,)) | L3 dsa_topk | True | 76 / 2848 | 0.0119 |
| A2 | True | L0 attention.kda_core (tok 512, elem (0, 2)) | L0 kda_core | True | 1824 / 2848 | 0.403 |
| A3 | True | L0 attention.f_a_proj (tok 2288, elem (80,)) | L0 beta_raw/f_a_proj/g_proj/g_raw/k_proj/q_proj/v_proj | True | 161 / 2848 | 0.28 |
| A4 | True | L1 moe_mlp.moe_combine (tok 12, elem (2782,)) | L1 moe_combine | True | 2842 / 2848 | 0.409 |
| A5 | True | L0 attnres.mlp_mix (tok 0, elem (7,)) | L0 mlp_mix | True | 2848 / 2848 | 0.545 |

HF reference: first drift L0 norm.input_norm (token 0); selected-logp max |diff| 14.84, mean 0.5243, 0/2848 rows bitwise equal. Different contracts; zero is not claimed.

![consistency](four-layer-chain-consistency.png)

## Perf (strict chain, 1 x H20)

| mode | tokens/s | notes |
|---|---|---|
| train prefill (packed varlen, 2848 tok) | 1,035 | 2.75 s |
| rollout chunked prefill (512) | 968 | |
| rollout decode (batch 3) | 53.3 | 56.3 ms / step |
| train fwd+bwd (with boundary capture) | 221 | 12.91 s |
| HF reference train prefill | 2,931 | strict takes 2.83x the HF time |

Short-conv kernel vs torch stand-in inside the chain (q/k/v of 3 KDA layers, stream ms per call):

| mode | CUDA kernel | torch stand-in | speedup |
|---|---|---|---|
| train prefill | 1.893 | 12.960 | 6.8x |
| rollout prefill chunk | 1.482 | 2.665 | 1.8x |
| rollout decode step | 0.337 | 1.691 | 5.0x |

End to end: train prefill 1,035 tok/s (kernel) vs 1,053 (stand-in); decode 53.3 vs 50.6 tok/s.

Isolated, layer-0 q weights, T=2848: cuda_one_ms 0.1725, torch_standin_one_ms 1.459, cuda_3x_ms 0.4656, cuda_fused_ms_given_cat 0.4139, cuda_fused_ms_with_cat 0.5519, speedup_vs_torch_standin 8.458

### Bottlenecks (strict chain, per call, CUDA-stream time)

* train prefill: 2709.5 ms. L3 attention.sparse_attn 2365.7 ms (87%); L-1 lm_head_logp.logp 83.3 ms (3%); L3 moe_mlp.expert_out 31.8 ms (1%); L2 moe_mlp.expert_out 31.5 ms (1%)
* rollout prefill chunk: 418.6 ms. L3 attention.sparse_attn 334.8 ms (80%); L-1 lm_head_logp.logp 16.1 ms (4%); L3 moe_mlp.expert_out 12.7 ms (3%); L1 moe_mlp.expert_out 12.6 ms (3%)
* rollout decode step: 59.4 ms. L-1 lm_head_logp.logp 13.9 ms (23%); L1 moe_mlp.expert_out 9.6 ms (16%); L2 moe_mlp.expert_out 9.3 ms (16%); L3 moe_mlp.expert_out 9.0 ms (15%)

![perf](four-layer-chain-perf.png)

## Roofline (H20)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| det-GEMM q_proj [2848x7168]x[7168x12288] | 1.75e+03 | 134897.3 | 77.2 | compute | 91.1% | 91.1% |
| KDA core (H=96, K=V=128, T=2848) | 102 | 5099.5 | 49.9 | compute | 11.6% | 11.6% |
| DSA sparse attention ref (stand-in, T=2304, top-2048) | 438 | 72.5 | 0.2 | compute | 0.2% | 0.2% |
| MoE expert MLP (w1,w3,w2; M=1424, 3584x3072; per expert) | 774 | 112536.7 | 145.3 | compute | 76.0% | 76.0% |
| LM-head logp (fused det-GEMM, 2848x7168x163840) | 2.8e+03 | 80138.4 | 28.6 | compute | 54.1% | 54.1% |
| k31_kda_short_conv (CUDA, T=2848, C=12288) | 3.5 | 2817.9 | 806.2 | memory | 20.2% | 24.1% |

![roofline](four-layer-chain-roofline.png)
