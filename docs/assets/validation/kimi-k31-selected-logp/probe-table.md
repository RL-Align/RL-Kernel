# probe.json

Data table for the summary in this directory. Generated mechanically from the measurement json; the raw file is not committed.

| key | value |
| --- | --- |
| device | NVIDIA H200 (sm_90), CUDA 13.0, torch 2.14.1+cu130 |
| shape | [163840, 7168] |
| tokens | 256 |
| values | W = randn*0.02 (BF16), hidden = randn (BF16), seed 0 |
| fused_strict_tp1.batch_invariance_mismatch | 0 |
| fused_strict_tp1.rerun_mismatch | 0 |
| fused_strict_tp1.max_abs_err_vs_fp64 | 6.346e-05 |
| fused_strict_tp1.logits_max_abs_err_vs_fp64 | 7.745e-05 |
| existing_strict_tp_entry.tp2_vs_tp1_mismatch | 256/256 |
| existing_strict_tp_entry.tp4_vs_tp1_mismatch | 256/256 |
| existing_strict_tp_entry.tp8_vs_tp1_mismatch | 256/256 |
| existing_strict_tp_entry.max_abs_vs_tp1 | 0.0369 |
| existing_strict_tp_entry.max_abs_err_vs_fp64 | 0.0369 |
| existing_strict_tp_entry.tp4_vs_tp2_mismatch | 76/256 |
| existing_strict_tp_entry.tp8_vs_tp2_mismatch | 69/256 |
| fused_global_target_rank_merge.tp2_vs_tp1_mismatch | 71/256 |
| fused_global_target_rank_merge.tp4_vs_tp1_mismatch | 53/256 |
| fused_global_target_rank_merge.tp8_vs_tp1_mismatch | 38/256 |
| fused_global_target_rank_merge.max_abs_vs_tp1 | 1.907e-06 |
| native.sglang_fp32_head_max_abs_err_vs_fp64 | 6.346e-05 |
| native.sglang_fp32_head_vs_fused_mismatch | 87/256 |
| native.sglang_fp32_head_decode_vs_prefill_logits_mismatch | 0 |
| native.megatron_bf16_logits_max_abs_err_vs_fp64 | 0.01207 |
| native.megatron_vs_sglang_mismatch_frac | 1.0 |
| native.megatron_vs_sglang_max_abs | 0.01206 |
| item51_strict_profile.lmheadop_fp32_logits_vs_fused_logits_mismatch_frac | 0.998 |
| item51_strict_profile.logp_vs_fused_mismatch | 64/64 |
| shared_strict_backward_before_fix.peak_extra_GB_N129 | 11.22 |
| shared_strict_backward_before_fix.rerun_mismatch | 0 |
| shared_strict_backward_before_fix.decode_vs_prefill_mismatch_rows | 8/8 |
| shared_strict_backward_before_fix.tf32_flag_changes_grad_elements | 56661 |
| split_partials_path.partials_plus_combine_equals_fused_entry | true |
| split_partials_path.golden_fold_fma_S_eold_plus_s_enew | 0/4096 split sums differ (T=1 and T=0.7) |
| split_partials_path.golden_fold_other_orders | 1407-1531/4096 (fma on the tile term), 600-665/4096 (no fma) |
| split_partials_path.golden_combine_fma | 0/64 logp, 0/64 lse |
| split_partials_path.golden_combine_no_fma | 1-3/64 |
