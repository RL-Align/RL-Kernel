### Kimi-K3.1 embedding / RMSNorm (NVIDIA RTX PRO 5000 72GB Blackwell)

Checkpoint `moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Rollout arm: `emulated fp32 epilogue`.
Cells are `element mismatch / row mismatch / max ulp` (BF16).

| site | native train vs rollout | strict rtw train vs rollout | strict fp32e train vs rollout | native train decode vs prefill | strict decode vs prefill |
|---|---|---|---|---|---|
| hidden (input/post_attention/final) | 25.80% / 100.0% / 1 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 0 | 0.00% / 0.2% / 2 | 0.00% / 0.0% / 0 |
| q_a_layernorm | 25.73% / 100.0% / 1 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 1 | 0.00% / 0.0% / 0 |
| kv_a_layernorm | 25.90% / 100.0% / 1 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 1 | 0.00% / 0.0% / 0 |
| routed_expert_norm | 25.80% / 100.0% / 1 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 0 | 0.00% / 0.0% / 1 | 0.00% / 0.0% / 0 |

Accuracy against the correctly rounded FP64 result:

| site | native train | native rollout | strict rtw | strict fp32e |
|---|---|---|---|---|
| hidden (input/post_attention/final) | 25.80% / 100.0% / 1 | 0.00% / 4.2% / 1 | 25.80% / 100.0% / 1 | 0.00% / 3.3% / 1 |
| q_a_layernorm | 25.73% / 100.0% / 1 | 0.00% / 1.1% / 1 | 25.73% / 100.0% / 1 | 0.00% / 1.0% / 1 |
| kv_a_layernorm | 25.90% / 100.0% / 1 | 0.00% / 0.3% / 1 | 25.90% / 100.0% / 1 | 0.00% / 0.4% / 1 |
| routed_expert_norm | 25.80% / 100.0% / 1 | 0.00% / 2.0% / 1 | 25.80% / 100.0% / 1 | 0.00% / 2.1% / 1 |

MLA norm eps 1e-6 (reference) vs `rms_norm_eps` 1e-5, by input RMS:

| site | rms 0.001 | rms 0.003 | rms 0.01 | rms 0.03 | rms 0.1 | rms 1 |
|---|---|---|---|---|---|---|
| q_a_layernorm | 100.00% / 100.0% / 167 | 100.00% / 100.0% / 72 | 100.00% / 100.0% / 13 | 78.14% / 100.0% / 3 | 7.14% / 65.7% / 2 | 0.00% / 0.1% / 1 |
| kv_a_layernorm | 100.00% / 100.0% / 167 | 100.00% / 100.0% / 72 | 100.00% / 100.0% / 13 | 78.42% / 100.0% / 3 | 7.36% / 68.7% / 2 | 0.00% / 0.1% / 1 |

RMSNorm latency (ms, median). `fwd_dx`: frozen weight (the LoRA RL path); `fwd_bwd`: adds the deterministic FP32 dW row fold.

| site | T | native_train_fwd_ms | native_train_fwd_dx_ms | native_train_fwd_bwd_ms | native_rollout_fwd_ms | strict_round_then_weight_fwd_ms | strict_round_then_weight_fwd_dx_ms | strict_round_then_weight_fwd_bwd_ms | strict_fp32_epilogue_fwd_ms | strict_fp32_epilogue_fwd_dx_ms | strict_fp32_epilogue_fwd_bwd_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hidden (input/post_attention/final) | 1 | 0.0709 | 0.2753 | 0.2963 | 0.0791 | 0.0431 | 0.1421 | 0.1991 | 0.0341 | 0.1156 | 0.1851 |
| hidden (input/post_attention/final) | 16 | 0.0723 | 0.2756 | 0.2990 | 0.0804 | 0.0425 | 0.1428 | 0.1994 | 0.0336 | 0.1153 | 0.1842 |
| hidden (input/post_attention/final) | 128 | 0.0716 | 0.2714 | 0.2960 | 0.0794 | 0.0423 | 0.1408 | 0.1996 | 0.0338 | 0.1157 | 0.1846 |
| hidden (input/post_attention/final) | 1024 | 0.0916 | 0.4627 | 0.4776 | 0.1068 | 0.0578 | 0.1422 | 0.3773 | 0.0408 | 0.1168 | 0.3692 |
| hidden (input/post_attention/final) | 4096 | 0.8541 | 3.0275 | 3.1790 | 0.9794 | 0.2656 | 0.5596 | 2.5871 | 0.1516 | 0.3353 | 2.5828 |
| hidden (input/post_attention/final) | 16384 | 3.7627 | 12.5644 | 13.3623 | 4.1947 | 0.9684 | 2.0830 | 10.1764 | 0.5251 | 1.2033 | 10.1421 |
| q_a_layernorm | 1 | 0.0788 | 0.3038 | 0.3196 | 0.0824 | 0.0433 | 0.1486 | 0.2064 | 0.0337 | 0.1209 | 0.1880 |
| q_a_layernorm | 16 | 0.0716 | 0.2726 | 0.2946 | 0.0790 | 0.0423 | 0.1412 | 0.1990 | 0.0333 | 0.1160 | 0.1860 |
| q_a_layernorm | 128 | 0.0719 | 0.2728 | 0.2984 | 0.0798 | 0.0432 | 0.1410 | 0.2012 | 0.0335 | 0.1172 | 0.1855 |
| q_a_layernorm | 1024 | 0.0720 | 0.2752 | 0.3008 | 0.0800 | 0.0423 | 0.1424 | 0.2922 | 0.0333 | 0.1162 | 0.2794 |
| q_a_layernorm | 4096 | 0.0817 | 0.3444 | 0.3783 | 0.1050 | 0.0596 | 0.1439 | 0.8213 | 0.0458 | 0.1176 | 0.8174 |
| q_a_layernorm | 16384 | 0.6884 | 2.5295 | 2.6534 | 0.8117 | 0.2132 | 0.4880 | 6.4874 | 0.1281 | 0.3299 | 6.6063 |
| kv_a_layernorm | 1 | 0.0718 | 0.2754 | 0.2935 | 0.0782 | 0.0418 | 0.1390 | 0.1952 | 0.0334 | 0.1152 | 0.1824 |
| kv_a_layernorm | 16 | 0.0715 | 0.2722 | 0.2943 | 0.0791 | 0.0425 | 0.1413 | 0.1962 | 0.0334 | 0.1149 | 0.1829 |
| kv_a_layernorm | 128 | 0.0715 | 0.2717 | 0.2954 | 0.0793 | 0.0422 | 0.1401 | 0.1964 | 0.0334 | 0.1147 | 0.1823 |
| kv_a_layernorm | 1024 | 0.0714 | 0.2723 | 0.2979 | 0.0788 | 0.0424 | 0.1367 | 0.2778 | 0.0332 | 0.1137 | 0.2675 |
| kv_a_layernorm | 4096 | 0.0716 | 0.2734 | 0.2996 | 0.0796 | 0.0457 | 0.1403 | 0.7174 | 0.0395 | 0.1142 | 0.7002 |
| kv_a_layernorm | 16384 | 0.1061 | 0.5238 | 0.5636 | 0.1257 | 0.1140 | 0.2292 | 2.6492 | 0.0953 | 0.1861 | 2.6222 |
| routed_expert_norm | 1 | 0.0720 | 0.2740 | 0.2915 | 0.0788 | 0.0427 | 0.1396 | 0.1957 | 0.0332 | 0.1154 | 0.1830 |
| routed_expert_norm | 16 | 0.0712 | 0.2724 | 0.2955 | 0.0791 | 0.0426 | 0.1450 | 0.1977 | 0.0332 | 0.1158 | 0.1828 |
| routed_expert_norm | 128 | 0.0722 | 0.2723 | 0.2956 | 0.0791 | 0.0427 | 0.1408 | 0.1979 | 0.0331 | 0.1155 | 0.1823 |
| routed_expert_norm | 1024 | 0.0719 | 0.2738 | 0.3008 | 0.0790 | 0.0425 | 0.1426 | 0.2987 | 0.0340 | 0.1159 | 0.2848 |
| routed_expert_norm | 4096 | 0.2723 | 1.1017 | 1.2025 | 0.3042 | 0.0920 | 0.2348 | 1.1814 | 0.0595 | 0.1526 | 1.3053 |
| routed_expert_norm | 16384 | 1.8429 | 6.2558 | 6.6236 | 2.0612 | 0.5002 | 1.0652 | 8.0028 | 0.2812 | 0.6275 | 8.0172 |

Embedding (ms, median):

| T | deterministic_dw_ms | torch_gather_ms |
|---|---|---|
| 1 | 10.6001 | 0.0249 |
| 16 | 10.5669 | 0.0252 |
| 128 | 10.5876 | 0.0288 |
| 1024 | 10.6955 | 0.0289 |
| 4096 | 12.2172 | 0.0804 |
| 16384 | - | 0.4368 |
