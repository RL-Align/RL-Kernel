# Kimi-K3.1 Vime future gate (RFC #924 item 45)

No new CUDA kernel is added by this item: it is a documentation and gate task.

- Gate status: **BLOCKED**, baseline claim allowed: **False**
- Vime main HEAD `b9ecdf5d6b359e9421aabc9a90ffb6bb666f6716` (tree `2479a14af4db3717e47a88638f397cbe4ba0217e`); companion base `c80200e7aef08edc918e50a3998ea981bd689934`; companion tested commit `4a25438f5172aa75a076a51574a0564937757aa1` (not fetchable from GitHub)
- Unmet requirements: V01, V02, V03, V04, V05, V06, V07, V08, V09, V10, V11, V12, V13
- Framework gate (item 02) consistent: True
- Evidence entries verified against snapshots: 43/43

## Requirements

| id | area | status | Vime-side PR | RL-Kernel items |
|---|---|---|---|---|
| V01 | model registry / Megatron model provider | missing | none open | 01 (open), 05 (open), 07 (#970) |
| V02 | HF<->Megatron weight converter | missing | none open | 05 (open), 41 (#979) |
| V03 | KDA linear attention with conv state | missing | none open | 11 (#930), 12 (#930), 13 (#930), 19 (#967) |
| V04 | Gated DSA + 32x128 indexer, top-2048 | partial | none open | 14 (open), 15 (open), 16 (#932), 17 (open), 18 (#971) |
| V05 | AttnRes residual | missing | none open | 24 (#935) |
| V06 | SiTU-GLU activation | missing | none open | 23 (#931) |
| V07 | latent MoE: 896 experts, top-16, sigmoid router with e_score_correction_bias | partial | none open | 20 (#958), 21 (open) |
| V08 | MXFP4 compressed-tensors expert format | missing | none open | 10 (open), 22 (open) |
| V09 | routed-expert LoRA and adapter-only weight sync | missing | none open | 25 (#968), 41 (#979), 50 (#972) |
| V10 | rollout engine K3.1 support | missing | none open | 44 (open) |
| V11 | MoonViT-V2 multimodal path | missing | none open | 58 (#973), 59 (#969), 60 (open) |
| V12 | RL-Kernel Vime providers bind only selected-logp and ROCm attention | partial | - | 26 (open), 42 (#980), 06 (#966) |
| V13 | K3.1 recipe and independent full train+rollout smoke | missing | none open | 03 (#986), 42 (#980) |

## CUDA provider-kernel evidence (NVIDIA H20, torch 2.8.0+cu128)

| path | T | ms provider | ms torch | speedup | run-to-run | row alone | reversed batch | row-alone max abs | max abs vs torch |
|---|---|---|---|---|---|---|---|---|---|
| logp_provider | 1 | 5.208 | 0.045 | 0.01x | True | True | True | 0 | 0 |
| logp_provider | 64 | 5.757 | 0.126 | 0.02x | True | True | True | 0 | 1.91e-06 |
| logp_provider | 1024 | 6.376 | 1.576 | 0.25x | True | False | True | 1.91e-06 | 1.91e-06 |
| logp_provider | 4096 | 15.866 | 6.194 | 0.39x | True | True | True | 0 | 1.91e-06 |
| local_logits_sm90 | 1 | 0.390 | 0.045 | 0.12x | True | True | True | 0 | 0 |
| local_logits_sm90 | 64 | 0.403 | 0.128 | 0.32x | True | True | True | 0 | 1.91e-06 |
| local_logits_sm90 | 1024 | 1.053 | 1.577 | 1.50x | True | True | True | 0 | 1.91e-06 |
| local_logits_sm90 | 4096 | 3.608 | 6.193 | 1.72x | True | True | True | 0 | 1.91e-06 |
| fused_linear_logp_sm90 | 1 | 13.853 | 0.682 | 0.05x | True | True | True | 0 | 5.25e-05 |
| fused_linear_logp_sm90 | 64 | 13.902 | 1.190 | 0.09x | True | True | True | 0 | 0.00353 |
| fused_linear_logp_sm90 | 1024 | 33.346 | 18.566 | 0.56x | True | True | True | 0 | 0.00769 |
| fused_linear_logp_sm90 | 4096 | 116.892 | 73.643 | 0.63x | True | True | True | 0 | 0.0078 |

Attention provider on CUDA: **not_runnable_on_cuda** (RuntimeError: No attention backend supports the requested WS2 contract on cuda: role=train, mode=prefill, dtype=bf16, TP=1, CP=1. Rejections: PYTORCH_CP_ATTENTION: backend_id=pytorch-deterministic-cp-attention-reference does not match requested_backend=aiter.rocm.ck_dense_mha | CUDA_DETERMINISTIC_ATTENTION: no AttentionBackendCapability declared | PYTORCH_NATIVE_ATTENTION: attention-domain LSE exp)

## H20 roofline

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| logp_provider T=64 | 2 | 7.3 | 3.6 | memory | 0.1% | 0.1% |
| logp_provider T=1024 | 2 | 105.3 | 52.6 | memory | 1.3% | 1.7% |
| logp_provider T=4096 | 2 | 169.2 | 84.6 | memory | 2.1% | 2.7% |
| local_logits_sm90 T=64 | 2 | 104.1 | 52.0 | memory | 1.3% | 1.7% |
| local_logits_sm90 T=1024 | 2 | 637.1 | 318.5 | memory | 8.0% | 10.1% |
| local_logits_sm90 T=4096 | 2 | 744.1 | 372.1 | memory | 9.3% | 11.8% |
| fused_linear_logp_sm90 T=64 | 64 | 10815.9 | 169.0 | compute | 7.3% | 7.3% |
| fused_linear_logp_sm90 T=1024 | 1.02e+03 | 72148.1 | 70.9 | compute | 48.7% | 48.7% |
| fused_linear_logp_sm90 T=4096 | 4e+03 | 82327.6 | 20.6 | compute | 55.6% | 55.6% |

## Provider coverage

| K3.1 op | RFC items | Vime provider |
|---|---|---|
| selected logprob (LM head, vocab 163840) | 26 lm_head_selected_logp: open | present |
| dense attention core (post-RoPE Q/K/V) | 14 gated_mla_projection_rope: open | present |
| KDA scan / decode / backward | 11 kda_prefill_state: PR #930; 12 kda_prefill_decode_parity: PR #930; 13 kda_backward: PR #930; 19 hybrid_state_cache: PR #967 | MISSING |
| Gated DSA indexer + top-2048 + sparse attention | 15 dsa_indexer_scores: open; 16 dsa_topk_exact: PR #932; 17 dsa_sparse_attention_fwd: open; 18 dsa_sparse_attention_bwd: PR #971 | MISSING |
| AttnRes residual | 24 attnres_residual: PR #935 | MISSING |
| SiTU-GLU | 23 situ_glu_activation: PR #931 | MISSING |
| latent MoE router / expert mapping | 20 moe_router_top16: PR #958; 21 latent_expert_mapping: open | MISSING |
| MXFP4 dequant / grouped expert GEMM | 10 mxfp4_weight_dequant: open; 22 mxfp4_grouped_expert_gemm: open | MISSING |
| expert / all-linear LoRA epilogues | 25 all_linear_expert_lora: PR #968 | MISSING |
| MoonViT-V2 vision encoder + merge | 58 moonvit_vision_trace: PR #973; 59 vision_merge_mask: PR #969 | MISSING |
