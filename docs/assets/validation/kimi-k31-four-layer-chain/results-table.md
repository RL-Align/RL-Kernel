# results.json

Data table for the charts `four-layer-chain-consistency.png`, `four-layer-chain-perf.png`, `four-layer-chain-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| device | NVIDIA H20 |
| reps | 3 |
| fixture_lengths | [2304, 416, 128] |
| tokens | 2848 |
| manifest.tensors | 687 |
| manifest.bytes | 9828025344 |
| manifest.files | 9 |
| consistency.A0.bitwise_zero | true |
| consistency.A0.compared_boundaries | 114 |
| consistency.A0.identical_boundaries | 114 |
| consistency.A0.first_drift | null |
| consistency.A0.logp_bitwise_equal | true |
| consistency.A0.trace_events | 111 |
| consistency.A0.trace_identical | true |
| consistency.A0.trace_first_divergence | null |
| consistency.A0.train_tokens_per_s_recorded | 749.127 |
| consistency.A0.rollout.prefill_seconds | 3.65042 |
| consistency.A0.rollout.decode_seconds | 1.07608 |
| consistency.A0.rollout.prefill_tokens | 2800 |
| consistency.A0.rollout.decode_tokens | 48 |
| consistency.A0.rollout.calls.prefill | 7 |
| consistency.A0.rollout.calls.decode | 16 |
| consistency.C0.cases.train_alone_req1.bitwise_zero | true |
| consistency.C0.cases.train_alone_req1.compared_boundaries | 114 |
| consistency.C0.cases.train_alone_req1.identical_boundaries | 114 |
| consistency.C0.cases.train_alone_req1.first_drift | null |
| consistency.C0.cases.train_alone_req1.logp_bitwise_equal | true |
| consistency.C0.cases.train_subset_req0_req2.bitwise_zero | true |
| consistency.C0.cases.train_subset_req0_req2.compared_boundaries | 114 |
| consistency.C0.cases.train_subset_req0_req2.identical_boundaries | 114 |
| consistency.C0.cases.train_subset_req0_req2.first_drift | null |
| consistency.C0.cases.train_subset_req0_req2.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_alone_req0.bitwise_zero | true |
| consistency.C0.cases.rollout_alone_req0.compared_boundaries | 114 |
| consistency.C0.cases.rollout_alone_req0.identical_boundaries | 114 |
| consistency.C0.cases.rollout_alone_req0.first_drift | null |
| consistency.C0.cases.rollout_alone_req0.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_subset_req1_req2.bitwise_zero | true |
| consistency.C0.cases.rollout_subset_req1_req2.compared_boundaries | 114 |
| consistency.C0.cases.rollout_subset_req1_req2.identical_boundaries | 114 |
| consistency.C0.cases.rollout_subset_req1_req2.first_drift | null |
| consistency.C0.cases.rollout_subset_req1_req2.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_other_chunk_decode.bitwise_zero | true |
| consistency.C0.cases.rollout_other_chunk_decode.compared_boundaries | 114 |
| consistency.C0.cases.rollout_other_chunk_decode.identical_boundaries | 114 |
| consistency.C0.cases.rollout_other_chunk_decode.first_drift | null |
| consistency.C0.cases.rollout_other_chunk_decode.logp_bitwise_equal | true |
| consistency.C0.cases.train_vs_rollout_other_chunk.bitwise_zero | true |
| consistency.C0.cases.train_vs_rollout_other_chunk.compared_boundaries | 114 |
| consistency.C0.cases.train_vs_rollout_other_chunk.identical_boundaries | 114 |
| consistency.C0.cases.train_vs_rollout_other_chunk.first_drift | null |
| consistency.C0.cases.train_vs_rollout_other_chunk.logp_bitwise_equal | true |
| consistency.C0.bitwise_zero | true |
| consistency.C1.cases.train_reordered.bitwise_zero | true |
| consistency.C1.cases.train_reordered.compared_boundaries | 114 |
| consistency.C1.cases.train_reordered.identical_boundaries | 114 |
| consistency.C1.cases.train_reordered.first_drift | null |
| consistency.C1.cases.train_reordered.logp_bitwise_equal | true |
| consistency.C1.cases.rollout_reordered_new_pages_slots.bitwise_zero | true |
| consistency.C1.cases.rollout_reordered_new_pages_slots.compared_boundaries | 114 |
| consistency.C1.cases.rollout_reordered_new_pages_slots.identical_boundaries | 114 |
| consistency.C1.cases.rollout_reordered_new_pages_slots.first_drift | null |
| consistency.C1.cases.rollout_reordered_new_pages_slots.logp_bitwise_equal | true |
| consistency.C1.bitwise_zero | true |
| consistency.C2.cases.train_rerun.bitwise_zero | true |
| consistency.C2.cases.train_rerun.compared_boundaries | 114 |
| consistency.C2.cases.train_rerun.identical_boundaries | 114 |
| consistency.C2.cases.train_rerun.first_drift | null |
| consistency.C2.cases.train_rerun.logp_bitwise_equal | true |
| consistency.C2.cases.rollout_rerun.bitwise_zero | true |
| consistency.C2.cases.rollout_rerun.compared_boundaries | 114 |
| consistency.C2.cases.rollout_rerun.identical_boundaries | 114 |
| consistency.C2.cases.rollout_rerun.first_drift | null |
| consistency.C2.cases.rollout_rerun.logp_bitwise_equal | true |
| consistency.C2.bitwise_zero | true |
| consistency.B.B2_run_to_run.bitwise_zero | true |
| consistency.B.B2_run_to_run.compared_boundaries | 6 |
| consistency.B.B2_run_to_run.identical_boundaries | 6 |
| consistency.B.B2_run_to_run.first_drift | null |
| consistency.B.B2_run_to_run.logp_bitwise_equal | true |
| consistency.B.B0_composition.alone_req1.bitwise_zero | true |
| consistency.B.B0_composition.alone_req1.compared_boundaries | 6 |
| consistency.B.B0_composition.alone_req1.identical_boundaries | 6 |
| consistency.B.B0_composition.alone_req1.first_drift | null |
| consistency.B.B0_composition.alone_req1.logp_bitwise_equal | true |
| consistency.B.B0_composition.subset_req0_req2.bitwise_zero | true |
| consistency.B.B0_composition.subset_req0_req2.compared_boundaries | 6 |
| consistency.B.B0_composition.subset_req0_req2.identical_boundaries | 6 |
| consistency.B.B0_composition.subset_req0_req2.first_drift | null |
| consistency.B.B0_composition.subset_req0_req2.logp_bitwise_equal | true |
| consistency.B.B1_reorder.bitwise_zero | true |
| consistency.B.B1_reorder.compared_boundaries | 6 |
| consistency.B.B1_reorder.identical_boundaries | 6 |
| consistency.B.B1_reorder.first_drift | null |
| consistency.B.B1_reorder.logp_bitwise_equal | true |
| consistency.B.grad_boundaries | 6 |
| consistency.B.train_backward_seconds | 13.0282 |
| consistency.B.train_backward_tokens_per_s | 218.603 |
| consistency.B.bitwise_zero | true |
| consistency.A1.bitwise_zero | false |
| consistency.A1.compared_boundaries | 114 |
| consistency.A1.identical_boundaries | 93 |
| consistency.A1.first_drift.layer | 3 |
| consistency.A1.first_drift.group | indexer_topk |
| consistency.A1.first_drift.name | dsa_topk |
| consistency.A1.first_drift.row | 170 |
| consistency.A1.first_drift.request | 0 |
| consistency.A1.first_drift.pos_in_request | 170 |
| consistency.A1.first_drift.element | [111] |
| consistency.A1.first_drift.value_a | 44 |
| consistency.A1.first_drift.value_b | 7 |
| consistency.A1.first_drift.abs_diff | 37 |
| consistency.A1.first_drift.mismatch_rows | 674 |
| consistency.A1.first_drift.valid_rows | 2848 |
| consistency.A1.logp_bitwise_equal | false |
| consistency.A1.comparison | strict train vs ablated rollout |
| consistency.A1.detected | true |
| consistency.A1.expected_first_drift.layer | 3 |
| consistency.A1.expected_first_drift.ops | dsa_topk |
| consistency.A1.first_drift_correct | true |
| consistency.A1.logp_max_abs_diff_vs_strict_train | 0.0119305 |
| consistency.A1.logp_mean_abs_diff_vs_strict_train | 0.000102478 |
| consistency.A1.logp_rows_differing | 76 |
| consistency.A2.bitwise_zero | false |
| consistency.A2.compared_boundaries | 114 |
| consistency.A2.identical_boundaries | 12 |
| consistency.A2.first_drift.layer | 0 |
| consistency.A2.first_drift.group | attention |
| consistency.A2.first_drift.name | kda_core |
| consistency.A2.first_drift.row | 512 |
| consistency.A2.first_drift.request | 0 |
| consistency.A2.first_drift.pos_in_request | 512 |
| consistency.A2.first_drift.element | [0, 2] |
| consistency.A2.first_drift.value_a | -2.07424e-05 |
| consistency.A2.first_drift.value_b | -2.08616e-05 |
| consistency.A2.first_drift.abs_diff | 1.19209e-07 |
| consistency.A2.first_drift.mismatch_rows | 1824 |
| consistency.A2.first_drift.valid_rows | 2848 |
| consistency.A2.logp_bitwise_equal | false |
| consistency.A2.comparison | strict train vs ablated rollout |
| consistency.A2.detected | true |
| consistency.A2.expected_first_drift.layer | 0 |
| consistency.A2.expected_first_drift.ops | kda_core |
| consistency.A2.first_drift_correct | true |
| consistency.A2.logp_max_abs_diff_vs_strict_train | 0.403249 |
| consistency.A2.logp_mean_abs_diff_vs_strict_train | 0.0112367 |
| consistency.A2.logp_rows_differing | 1824 |
| consistency.A3.bitwise_zero | false |
| consistency.A3.compared_boundaries | 114 |
| consistency.A3.identical_boundaries | 9 |
| consistency.A3.first_drift.layer | 0 |
| consistency.A3.first_drift.group | attention |
| consistency.A3.first_drift.name | f_a_proj |
| consistency.A3.first_drift.row | 2288 |
| consistency.A3.first_drift.request | 0 |
| consistency.A3.first_drift.pos_in_request | 2288 |
| consistency.A3.first_drift.element | [80] |
| consistency.A3.first_drift.value_a | 1.625 |
| consistency.A3.first_drift.value_b | 1.63281 |
| consistency.A3.first_drift.abs_diff | 0.0078125 |
| consistency.A3.first_drift.mismatch_rows | 24 |
| consistency.A3.first_drift.valid_rows | 2848 |
| consistency.A3.logp_bitwise_equal | false |
| consistency.A3.comparison | native-GEMM train vs native-GEMM rollout |
| consistency.A3.detected | true |
| consistency.A3.expected_first_drift.layer | 0 |
| consistency.A3.expected_first_drift.ops | beta_raw, f_a_proj, g_proj, g_raw, k_proj, q_proj, v_proj |
| consistency.A3.first_drift_correct | true |
| consistency.A3.logp_max_abs_diff_vs_strict_train | 0.279539 |
| consistency.A3.logp_mean_abs_diff_vs_strict_train | 0.00108467 |
| consistency.A3.logp_rows_differing | 161 |
| consistency.A4.bitwise_zero | false |
| consistency.A4.compared_boundaries | 114 |
| consistency.A4.identical_boundaries | 47 |
| consistency.A4.first_drift.layer | 1 |
| consistency.A4.first_drift.group | moe_mlp |
| consistency.A4.first_drift.name | moe_combine |
| consistency.A4.first_drift.row | 12 |
| consistency.A4.first_drift.request | 0 |
| consistency.A4.first_drift.pos_in_request | 12 |
| consistency.A4.first_drift.element | [2782] |
| consistency.A4.first_drift.value_a | 1.67638e-07 |
| consistency.A4.first_drift.value_b | 1.66707e-07 |
| consistency.A4.first_drift.abs_diff | 9.31323e-10 |
| consistency.A4.first_drift.mismatch_rows | 530 |
| consistency.A4.first_drift.valid_rows | 2848 |
| consistency.A4.logp_bitwise_equal | false |
| consistency.A4.comparison | strict train vs ablated rollout |
| consistency.A4.detected | true |
| consistency.A4.expected_first_drift.layer | 1 |
| consistency.A4.expected_first_drift.ops | moe_combine |
| consistency.A4.first_drift_correct | true |
| consistency.A4.logp_max_abs_diff_vs_strict_train | 0.408784 |
| consistency.A4.logp_mean_abs_diff_vs_strict_train | 0.0102303 |
| consistency.A4.logp_rows_differing | 2842 |
| consistency.A5.bitwise_zero | false |
| consistency.A5.compared_boundaries | 114 |
| consistency.A5.identical_boundaries | 16 |
| consistency.A5.first_drift.layer | 0 |
| consistency.A5.first_drift.group | attnres |
| consistency.A5.first_drift.name | mlp_mix |
| consistency.A5.first_drift.row | 0 |
| consistency.A5.first_drift.request | 0 |
| consistency.A5.first_drift.pos_in_request | 0 |
| consistency.A5.first_drift.element | [7] |
| consistency.A5.first_drift.value_a | -0.00193787 |
| consistency.A5.first_drift.value_b | -0.00193024 |
| consistency.A5.first_drift.abs_diff | 7.62939e-06 |
| consistency.A5.first_drift.mismatch_rows | 2848 |
| consistency.A5.first_drift.valid_rows | 2848 |
| consistency.A5.logp_bitwise_equal | false |
| consistency.A5.comparison | strict train vs ablated rollout |
| consistency.A5.detected | true |
| consistency.A5.expected_first_drift.layer | 0 |
| consistency.A5.expected_first_drift.ops | mlp_mix |
| consistency.A5.first_drift_correct | true |
| consistency.A5.logp_max_abs_diff_vs_strict_train | 0.545188 |
| consistency.A5.logp_mean_abs_diff_vs_strict_train | 0.023401 |
| consistency.A5.logp_rows_differing | 2848 |
| consistency.HF.bitwise_zero | false |
| consistency.HF.compared_boundaries | 114 |
| consistency.HF.identical_boundaries | 1 |
| consistency.HF.first_drift.layer | 0 |
| consistency.HF.first_drift.group | norm |
| consistency.HF.first_drift.name | input_norm |
| consistency.HF.first_drift.row | 0 |
| consistency.HF.first_drift.request | 0 |
| consistency.HF.first_drift.pos_in_request | 0 |
| consistency.HF.first_drift.element | [1] |
| consistency.HF.first_drift.value_a | 0.0673828 |
| consistency.HF.first_drift.value_b | 0.0678711 |
| consistency.HF.first_drift.abs_diff | 0.000488281 |
| consistency.HF.first_drift.mismatch_rows | 2848 |
| consistency.HF.first_drift.valid_rows | 2848 |
| consistency.HF.logp_max_abs_diff | 14.8417 |
| consistency.HF.logp_mean_abs_diff | 0.524341 |
| consistency.HF.logp_bitwise_equal_rows | 0 |
| consistency.HF.rows | 2848 |
| consistency.HF.note | different contracts (HF: default cuBLAS bf16, torch fp32 norm/softmax, token-serial fp3... |
| consistency.HF.reference_seconds | 1.10248 |
| perf.strict.train_prefill_seconds | 2.75072 |
| perf.strict.train_prefill_tokens_per_s | 1035.37 |
| perf.strict.rollout_chunked_prefill_tokens_per_s | 967.702 |
| perf.strict.rollout_decode_tokens_per_s | 53.2902 |
| perf.strict.rollout_decode_ms_per_step | 56.2955 |
| perf.strict.train_fwd_bwd_seconds | 12.9075 |
| perf.strict.train_fwd_bwd_tokens_per_s | 220.646 |
| perf.strict.tokens | 2848 |
| perf.strict.lengths | [2304, 416, 128] |
| perf.strict.decode_batch | 3 |
| perf.strict_torch_conv_standin.train_prefill_seconds | 2.70413 |
| perf.strict_torch_conv_standin.train_prefill_tokens_per_s | 1053.2 |
| perf.strict_torch_conv_standin.rollout_chunked_prefill_tokens_per_s | 961.585 |
| perf.strict_torch_conv_standin.rollout_decode_tokens_per_s | 50.6421 |
| perf.strict_torch_conv_standin.rollout_decode_ms_per_step | 59.2393 |
| perf.hf_reference.train_prefill_seconds | 0.971687 |
| perf.hf_reference.train_prefill_tokens_per_s | 2930.99 |
| perf.strict_vs_hf_train_prefill_speedup | 0.353249 |
| perf.per_op.strict.train.calls | 1 |
| perf.per_op.strict.prefill.calls | 7 |
| perf.per_op.strict.decode.calls | 16 |
| perf.per_op.torch_conv_standin.train.calls | 1 |
| perf.per_op.torch_conv_standin.prefill.calls | 7 |
| perf.per_op.torch_conv_standin.decode.calls | 16 |
| perf.conv_ms_per_call_in_chain.strict.train | 1.89251 |
| perf.conv_ms_per_call_in_chain.strict.prefill | 1.48216 |
| perf.conv_ms_per_call_in_chain.strict.decode | 0.336934 |
| perf.conv_ms_per_call_in_chain.torch_conv_standin.train | 12.9599 |
| perf.conv_ms_per_call_in_chain.torch_conv_standin.prefill | 2.66535 |
| perf.conv_ms_per_call_in_chain.torch_conv_standin.decode | 1.69146 |
| perf.bottlenecks.train.stream_ms_per_call | 2709.54 |
| perf.bottlenecks.prefill.stream_ms_per_call | 418.577 |
| perf.bottlenecks.decode.stream_ms_per_call | 59.3884 |
| conv_microbench.cuda_one_ms | 0.172512 |
| conv_microbench.torch_standin_one_ms | 1.45904 |
| conv_microbench.cuda_3x_ms | 0.4656 |
| conv_microbench.cuda_fused_ms_given_cat | 0.413856 |
| conv_microbench.cuda_fused_ms_with_cat | 0.551872 |
| conv_microbench.speedup_vs_torch_standin | 8.45762 |
| roofline.device | H20 96GB HBM3 |
| roofline.measured_copy_bw_GBps | 3352.3 |
| roofline.dsa_ref_seconds | 2.22244 |
| roofline.moe_expert_tokens | 1424 |

## consistency.A1.growth (21 rows)

Same in every row: valid_rows=2848

| layer | group | name | mismatch_rows | max_abs | max_rel_to_boundary_amax |
|---|---|---|---|---|---|
| 3 | indexer_topk | dsa_topk | 674 | 1927 | 0.836735 |
| 3 | attention | sparse_attn | 131 | 0.000976562 | 0.00177305 |
| 3 | attention | gated_attn | 123 | 6.10352e-05 | 0.000244141 |
| 3 | attention | attn_out | 84 | 0.000244141 | 0.000385802 |
| 3 | attnres | prefix_attn | 77 | 0.000488281 | 0.000702247 |
| 3 | attnres | mlp_mix | 75 | 0.000976562 | 0.00231481 |
| 3 | norm | post_norm | 75 | 0.015625 | 0.00420168 |
| 3 | router | gate_logits | 75 | 0.00753999 | 0.00189673 |
| 3 | router | moe_ids | 2 | 570 | 0.65442 |
| 3 | router | moe_weights | 75 | 0.0283124 | 0.165846 |
| 3 | moe_mlp | down_latent | 75 | 0.00195312 | 0.00411523 |
| 3 | moe_mlp | expert_out | 75 | 0.15625 | 0.56338 |
| 3 | moe_mlp | moe_combine | 75 | 0.000244141 | 0.00333333 |
| 3 | moe_mlp | routed_norm | 75 | 0.000244141 | 0.00480769 |
| 3 | moe_mlp | routed_up | 75 | 0.00195312 | 0.00606061 |
| 3 | moe_mlp | shared_out | 75 | 0.00195312 | 0.00549451 |
| 3 | moe_mlp | moe_out | 75 | 0.00390625 | 0.00613497 |
| 3 | attnres | layer_out | 76 | 0.00390625 | 0.0121212 |
| -1 | attnres | output_mix | 76 | 0.00366211 | 0.0123355 |
| -1 | norm | final_norm | 76 | 0.078125 | 0.0163399 |
| -1 | lm_head_logp | logp | 76 | 0.0119305 | 0.000639511 |

## consistency.A2.growth (102 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 102 | min=-1 max=3 mean=1.70588 |
| group | 102 | 8 distinct |
| name | 102 | 48 distinct |
| mismatch_rows | 102 | min=368 max=1824 mean=1785.03 |
| valid_rows | 102 | min=2848 max=2848 mean=2848 |
| max_abs | 102 | min=0.000488281 max=2288 mean=45.3885 |
| max_rel_to_boundary_amax | 102 | min=0.00320513 max=0.993487 mean=0.0979376 |

## consistency.A3.growth (105 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 105 | min=-1 max=3 mean=1.65714 |
| group | 105 | 8 distinct |
| name | 105 | 48 distinct |
| mismatch_rows | 105 | min=17 max=189 mean=147.219 |
| valid_rows | 105 | min=2848 max=2848 mean=2848 |
| max_abs | 105 | min=0.00012207 max=2293 mean=41.6666 |
| max_rel_to_boundary_amax | 105 | min=0.000992063 max=0.995658 mean=0.0801875 |

## consistency.A4.growth (67 rows)

Same in every row: valid_rows=2848

| layer | group | name | mismatch_rows | max_abs | max_rel_to_boundary_amax |
|---|---|---|---|---|---|
| 1 | moe_mlp | moe_combine | 530 | 0.00012207 | 0.00145349 |
| 1 | moe_mlp | routed_norm | 476 | 0.00012207 | 0.00271739 |
| 1 | moe_mlp | routed_up | 323 | 0.000244141 | 0.00214592 |
| 1 | moe_mlp | moe_out | 267 | 0.000488281 | 0.00257732 |
| 1 | attnres | layer_out | 237 | 0.000976562 | 0.00413223 |
| 2 | attnres | attn_mix | 229 | 0.000488281 | 0.00285714 |
| 2 | norm | input_norm | 229 | 0.00390625 | 0.00212766 |
| 2 | attention | q_proj | 228 | 0.0625 | 0.00347222 |
| 2 | attention | k_proj | 228 | 0.0625 | 0.00210084 |
| 2 | attention | v_proj | 228 | 0.03125 | 0.00228311 |
| 2 | attention | q_conv | 797 | 0.0078125 | 0.00196078 |
| 2 | attention | k_conv | 801 | 0.03125 | 0.00364964 |
| 2 | attention | v_conv | 799 | 0.0078125 | 0.0037594 |
| 2 | attention | f_a_proj | 206 | 0.03125 | 0.0037037 |
| 2 | attention | g_raw | 206 | 0.03125 | 0.00357143 |
| 2 | attention | beta_raw | 177 | 0.03125 | 0.00333333 |
| 2 | attention | kda_core | 2800 | 0.000244141 | 0.00378788 |
| 2 | attention | g_proj | 228 | 0.03125 | 0.00404858 |
| 2 | attention | o_norm | 2800 | 0.000976562 | 0.00431034 |
| 2 | attention | attn_out | 2800 | 0.00195312 | 0.00469484 |
| 2 | attnres | prefix_attn | 2800 | 0.00195312 | 0.00308642 |
| 2 | attnres | mlp_mix | 2800 | 0.00195312 | 0.00555556 |
| 2 | norm | post_norm | 2800 | 0.0625 | 0.00510204 |
| 2 | router | gate_logits | 2800 | 0.028893 | 0.00502417 |
| 2 | router | moe_ids | 138 | 763 | 0.901891 |
| 2 | router | moe_weights | 2800 | 0.0842177 | 0.158954 |
| 2 | moe_mlp | down_latent | 2800 | 0.00195312 | 0.00367647 |
| 2 | moe_mlp | expert_out | 2800 | 0.216858 | 0.516424 |
| 2 | moe_mlp | moe_combine | 2813 | 0.00831604 | 0.0660126 |
| 2 | moe_mlp | routed_norm | 2813 | 0.00872421 | 0.19527 |
| 2 | moe_mlp | routed_up | 2810 | 0.013443 | 0.0580828 |
| 2 | moe_mlp | shared_out | 2800 | 0.00390625 | 0.00574713 |
| 2 | moe_mlp | moe_out | 2809 | 0.0134277 | 0.0152102 |
| 2 | attnres | layer_out | 2808 | 0.0134277 | 0.0104802 |
| 3 | attnres | attn_mix | 2808 | 0.0116692 | 0.0103011 |
| 3 | norm | input_norm | 2808 | 0.25 | 0.00595238 |
| 3 | attention | q_a_proj | 2808 | 0.171875 | 0.0115063 |
| 3 | attention | q_a_norm | 2808 | 0.148438 | 0.0167254 |
| 3 | attention | q_b_proj | 2808 | 0.703186 | 0.0323304 |
| 3 | attention | kv_a_proj | 2808 | 0.386719 | 0.0583726 |
| 3 | attention | kv_a_norm | 2808 | 0.0507812 | 0.0555556 |
| 3 | attention | g_proj | 2808 | 0.5 | 0.064 |
| 3 | indexer_topk | index_q | 2808 | 0.226562 | 0.0298354 |
| 3 | indexer_topk | index_k | 2805 | 0.0234375 | 0.00837989 |
| 3 | indexer_topk | index_w | 2729 | 0.00195312 | 0.00704225 |
| 3 | indexer_topk | dsa_topk | 2775 | 2293 | 0.995658 |
| 3 | attention | kv_b_proj | 2808 | 0.0585938 | 0.0347222 |
| 3 | attention | sparse_attn | 2841 | 0.0244141 | 0.0345304 |
| 3 | attention | gated_attn | 2841 | 0.00695801 | 0.0226911 |
| 3 | attention | attn_out | 2841 | 0.00415039 | 0.00583791 |
| 3 | attnres | prefix_attn | 2841 | 0.0135498 | 0.0180664 |
| 3 | attnres | mlp_mix | 2841 | 0.0078125 | 0.0142857 |
| 3 | norm | post_norm | 2841 | 0.0625 | 0.0153846 |
| 3 | router | gate_logits | 2841 | 0.0929353 | 0.022105 |
| 3 | router | moe_ids | 589 | 749 | 0.859931 |
| 3 | router | moe_weights | 2841 | 0.0617354 | 0.332255 |
| 3 | moe_mlp | down_latent | 2841 | 0.043457 | 0.0756803 |
| 3 | moe_mlp | expert_out | 2841 | 0.329346 | 0.864744 |
| 3 | moe_mlp | moe_combine | 2842 | 0.0175171 | 0.205 |
| 3 | moe_mlp | routed_norm | 2842 | 0.0183105 | 0.271739 |
| 3 | moe_mlp | routed_up | 2842 | 0.0335083 | 0.0927365 |
| 3 | moe_mlp | shared_out | 2841 | 0.00457764 | 0.0116027 |
| 3 | moe_mlp | moe_out | 2842 | 0.0334473 | 0.0486506 |
| 3 | attnres | layer_out | 2842 | 0.0334473 | 0.0823317 |
| -1 | attnres | output_mix | 2842 | 0.0292358 | 0.0748438 |
| -1 | norm | final_norm | 2842 | 0.673828 | 0.100291 |
| -1 | lm_head_logp | logp | 2842 | 0.408784 | 0.0201345 |

## consistency.A5.growth (98 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 98 | min=-1 max=3 mean=1.77551 |
| group | 98 | 8 distinct |
| name | 98 | 48 distinct |
| mismatch_rows | 98 | min=1022 max=2848 mean=2795.11 |
| valid_rows | 98 | min=2848 max=2848 mean=2848 |
| max_abs | 98 | min=0.000488281 max=2285 mean=47.6156 |
| max_rel_to_boundary_amax | 98 | min=0.00292398 max=0.992184 mean=0.1152 |

## consistency.HF.growth (113 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 113 | min=-1 max=3 mean=1.53982 |
| group | 113 | 8 distinct |
| name | 113 | 48 distinct |
| mismatch_rows | 113 | min=2832 max=2848 mean=2847.86 |
| valid_rows | 113 | min=2848 max=2848 mean=2848 |
| max_abs | 113 | min=0.000488281 max=inf mean=inf |
| max_rel_to_boundary_amax | 113 | min=0.00347222 max=inf mean=inf |

## perf.per_op.strict.train.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.002656 max=2365.69 mean=23.7679 |

## perf.per_op.strict.prefill.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.00284343 max=334.804 mean=3.67173 |

## perf.per_op.strict.decode.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.002932 max=13.9028 mean=0.520951 |

## perf.per_op.torch_conv_standin.train.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.002912 max=2345.37 mean=23.6902 |

## perf.per_op.torch_conv_standin.prefill.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.00291657 max=331.277 mean=3.6487 |

## perf.per_op.torch_conv_standin.decode.rows (114 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 114 | min=-1 max=3 mean=1.51754 |
| group | 114 | 9 distinct |
| name | 114 | 49 distinct |
| op | 114 | 13 distinct |
| ms_per_call | 114 | min=0.002892 max=13.8808 mean=0.532229 |

## perf.bottlenecks.train.top (4 rows)

| layer | op | ms | pct |
|---|---|---|---|
| 3 | attention.sparse_attn | 2365.69 | 87.3095 |
| -1 | lm_head_logp.logp | 83.3058 | 3.07453 |
| 3 | moe_mlp.expert_out | 31.8248 | 1.17455 |
| 2 | moe_mlp.expert_out | 31.5302 | 1.16367 |

## perf.bottlenecks.prefill.top (4 rows)

| layer | op | ms | pct |
|---|---|---|---|
| 3 | attention.sparse_attn | 334.804 | 79.9862 |
| -1 | lm_head_logp.logp | 16.1454 | 3.8572 |
| 3 | moe_mlp.expert_out | 12.6791 | 3.0291 |
| 1 | moe_mlp.expert_out | 12.5763 | 3.00455 |

## perf.bottlenecks.decode.top (4 rows)

| layer | op | ms | pct |
|---|---|---|---|
| -1 | lm_head_logp.logp | 13.9028 | 23.41 |
| 1 | moe_mlp.expert_out | 9.62047 | 16.1992 |
| 2 | moe_mlp.expert_out | 9.29558 | 15.6522 |
| 3 | moe_mlp.expert_out | 9.01777 | 15.1844 |

## roofline.rows (6 rows)

| label | flop_per_byte | gflop_per_s | gb_per_s | bound | pct_of_roof | pct_of_measured_roof |
|---|---|---|---|---|---|---|
| det-GEMM q_proj [2848x7168]x[7168x12288] | 1748.21 | 134897 | 77.163 | compute | 91.1469 | 91.1469 |
| KDA core (H=96, K=V=128, T=2848) | 102.24 | 5099.48 | 49.8774 | compute | 11.5897 | 11.5897 |
| DSA sparse attention ref (stand-in, T=2304, top-2048) | 437.778 | 72.4986 | 0.165606 | compute | 0.16477 | 0.16477 |
| MoE expert MLP (w1,w3,w2; M=1424, 3584x3072; per expert) | 774.422 | 112537 | 145.317 | compute | 76.0383 | 76.0383 |
| LM-head logp (fused det-GEMM, 2848x7168x163840) | 2799.34 | 80138.4 | 28.6276 | compute | 54.1476 | 54.1476 |
| k31_kda_short_conv (CUDA, T=2848, C=12288) | 3.49509 | 2817.86 | 806.234 | memory | 20.1558 | 24.0502 |
