# results.json

Data table for the charts `13layer-boundary-consistency.png`, `13layer-boundary-heatmaps.png`, `13layer-boundary-perf.png`, `13layer-boundary-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| device | NVIDIA H20 |
| reps | 3 |
| experts_mode | eager |
| fixture_lengths | [2176, 2088, 96] |
| tokens | 4360 |
| decode_tokens | 16 |
| manifest.tensors | 2665 |
| manifest.bytes | 25474272768 |
| manifest.files | 27 |
| expected_first_drift.A1.0 | 3 |
| expected_first_drift.A1.1 | dsa_topk |
| expected_first_drift.A2.0 | 0 |
| expected_first_drift.A2.1 | kda_core |
| expected_first_drift.A3.0 | 0 |
| expected_first_drift.A3.1 | beta_raw, f_a_proj, g_proj, g_raw, k_proj, q_proj, v_proj |
| expected_first_drift.A4.0 | 1 |
| expected_first_drift.A4.1 | moe_combine |
| expected_first_drift.A5.0 | 0 |
| expected_first_drift.A5.1 | mlp_mix |
| expected_first_drift.A6.0 | 12 |
| expected_first_drift.A6.1 | history |
| expected_first_drift.A6b.0 | 11 |
| expected_first_drift.A6b.1 | history |
| expected_first_drift.A7.0 | 12 |
| expected_first_drift.A7.1 | history |
| expected_first_drift.A8.0 | 3 |
| expected_first_drift.A8.1 | dsa_topk |
| consistency.A0.bitwise_zero | true |
| consistency.A0.compared_boundaries | 392 |
| consistency.A0.identical_boundaries | 392 |
| consistency.A0.first_drift | null |
| consistency.A0.logp_bitwise_equal | true |
| consistency.A0.trace_events | 380 |
| consistency.A0.trace_identical | true |
| consistency.A0.trace_first_divergence | null |
| consistency.A0.train_tokens_per_s_recorded | 96.8998 |
| consistency.A0.rollout.prefill_seconds | 64.2445 |
| consistency.A0.rollout.decode_seconds | 18.0863 |
| consistency.A0.rollout.prefill_tokens | 4312 |
| consistency.A0.rollout.decode_tokens | 48 |
| consistency.A0.rollout.calls.prefill | 11 |
| consistency.A0.rollout.calls.decode | 16 |
| consistency.C0.cases.train_alone_req1.bitwise_zero | true |
| consistency.C0.cases.train_alone_req1.compared_boundaries | 392 |
| consistency.C0.cases.train_alone_req1.identical_boundaries | 392 |
| consistency.C0.cases.train_alone_req1.first_drift | null |
| consistency.C0.cases.train_alone_req1.logp_bitwise_equal | true |
| consistency.C0.cases.train_subset_req0_req2.bitwise_zero | true |
| consistency.C0.cases.train_subset_req0_req2.compared_boundaries | 392 |
| consistency.C0.cases.train_subset_req0_req2.identical_boundaries | 392 |
| consistency.C0.cases.train_subset_req0_req2.first_drift | null |
| consistency.C0.cases.train_subset_req0_req2.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_alone_req0.bitwise_zero | true |
| consistency.C0.cases.rollout_alone_req0.compared_boundaries | 392 |
| consistency.C0.cases.rollout_alone_req0.identical_boundaries | 392 |
| consistency.C0.cases.rollout_alone_req0.first_drift | null |
| consistency.C0.cases.rollout_alone_req0.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_subset_req1_req2.bitwise_zero | true |
| consistency.C0.cases.rollout_subset_req1_req2.compared_boundaries | 392 |
| consistency.C0.cases.rollout_subset_req1_req2.identical_boundaries | 392 |
| consistency.C0.cases.rollout_subset_req1_req2.first_drift | null |
| consistency.C0.cases.rollout_subset_req1_req2.logp_bitwise_equal | true |
| consistency.C0.cases.rollout_other_chunk_decode.bitwise_zero | true |
| consistency.C0.cases.rollout_other_chunk_decode.compared_boundaries | 392 |
| consistency.C0.cases.rollout_other_chunk_decode.identical_boundaries | 392 |
| consistency.C0.cases.rollout_other_chunk_decode.first_drift | null |
| consistency.C0.cases.rollout_other_chunk_decode.logp_bitwise_equal | true |
| consistency.C0.cases.train_vs_rollout_other_chunk.bitwise_zero | true |
| consistency.C0.cases.train_vs_rollout_other_chunk.compared_boundaries | 392 |
| consistency.C0.cases.train_vs_rollout_other_chunk.identical_boundaries | 392 |
| consistency.C0.cases.train_vs_rollout_other_chunk.first_drift | null |
| consistency.C0.cases.train_vs_rollout_other_chunk.logp_bitwise_equal | true |
| consistency.C0.bitwise_zero | true |
| consistency.C1.cases.train_reordered.bitwise_zero | true |
| consistency.C1.cases.train_reordered.compared_boundaries | 392 |
| consistency.C1.cases.train_reordered.identical_boundaries | 392 |
| consistency.C1.cases.train_reordered.first_drift | null |
| consistency.C1.cases.train_reordered.logp_bitwise_equal | true |
| consistency.C1.cases.rollout_reordered_new_pages_slots.bitwise_zero | true |
| consistency.C1.cases.rollout_reordered_new_pages_slots.compared_boundaries | 392 |
| consistency.C1.cases.rollout_reordered_new_pages_slots.identical_boundaries | 392 |
| consistency.C1.cases.rollout_reordered_new_pages_slots.first_drift | null |
| consistency.C1.cases.rollout_reordered_new_pages_slots.logp_bitwise_equal | true |
| consistency.C1.bitwise_zero | true |
| consistency.C2.cases.train_rerun.bitwise_zero | true |
| consistency.C2.cases.train_rerun.compared_boundaries | 392 |
| consistency.C2.cases.train_rerun.identical_boundaries | 392 |
| consistency.C2.cases.train_rerun.first_drift | null |
| consistency.C2.cases.train_rerun.logp_bitwise_equal | true |
| consistency.C2.cases.rollout_rerun.bitwise_zero | true |
| consistency.C2.cases.rollout_rerun.compared_boundaries | 392 |
| consistency.C2.cases.rollout_rerun.identical_boundaries | 392 |
| consistency.C2.cases.rollout_rerun.first_drift | null |
| consistency.C2.cases.rollout_rerun.logp_bitwise_equal | true |
| consistency.C2.bitwise_zero | true |
| consistency.B.B2_run_to_run.bitwise_zero | true |
| consistency.B.B2_run_to_run.compared_boundaries | 15 |
| consistency.B.B2_run_to_run.identical_boundaries | 15 |
| consistency.B.B2_run_to_run.first_drift | null |
| consistency.B.B2_run_to_run.logp_bitwise_equal | true |
| consistency.B.B0_composition.alone_req1.bitwise_zero | true |
| consistency.B.B0_composition.alone_req1.compared_boundaries | 15 |
| consistency.B.B0_composition.alone_req1.identical_boundaries | 15 |
| consistency.B.B0_composition.alone_req1.first_drift | null |
| consistency.B.B0_composition.alone_req1.logp_bitwise_equal | true |
| consistency.B.B0_composition.subset_req0_req2.bitwise_zero | true |
| consistency.B.B0_composition.subset_req0_req2.compared_boundaries | 15 |
| consistency.B.B0_composition.subset_req0_req2.identical_boundaries | 15 |
| consistency.B.B0_composition.subset_req0_req2.first_drift | null |
| consistency.B.B0_composition.subset_req0_req2.logp_bitwise_equal | true |
| consistency.B.B1_reorder.bitwise_zero | true |
| consistency.B.B1_reorder.compared_boundaries | 15 |
| consistency.B.B1_reorder.identical_boundaries | 15 |
| consistency.B.B1_reorder.first_drift | null |
| consistency.B.B1_reorder.logp_bitwise_equal | true |
| consistency.B.grad_boundaries | 15 |
| consistency.B.train_backward_seconds | 92.5565 |
| consistency.B.train_backward_tokens_per_s | 47.1064 |
| consistency.B.bitwise_zero | true |
| consistency.A1.bitwise_zero | false |
| consistency.A1.compared_boundaries | 392 |
| consistency.A1.identical_boundaries | 106 |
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
| consistency.A1.first_drift.mismatch_rows | 1116 |
| consistency.A1.first_drift.valid_rows | 4360 |
| consistency.A1.logp_bitwise_equal | false |
| consistency.A1.comparison | strict train vs ablated rollout |
| consistency.A1.detected | true |
| consistency.A1.expected_first_drift.layer | 3 |
| consistency.A1.expected_first_drift.ops | dsa_topk |
| consistency.A1.first_drift_correct | true |
| consistency.A1.logp_max_abs_diff_vs_strict_train | 0.523807 |
| consistency.A1.logp_mean_abs_diff_vs_strict_train | 0.0140476 |
| consistency.A1.logp_rows_differing | 3204 |
| consistency.A2.bitwise_zero | false |
| consistency.A2.compared_boundaries | 392 |
| consistency.A2.identical_boundaries | 25 |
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
| consistency.A2.first_drift.mismatch_rows | 3256 |
| consistency.A2.first_drift.valid_rows | 4360 |
| consistency.A2.logp_bitwise_equal | false |
| consistency.A2.comparison | strict train vs ablated rollout |
| consistency.A2.detected | true |
| consistency.A2.expected_first_drift.layer | 0 |
| consistency.A2.expected_first_drift.ops | kda_core |
| consistency.A2.first_drift_correct | true |
| consistency.A2.logp_max_abs_diff_vs_strict_train | 0.526279 |
| consistency.A2.logp_mean_abs_diff_vs_strict_train | 0.0161693 |
| consistency.A2.logp_rows_differing | 3256 |
| consistency.A3.bitwise_zero | false |
| consistency.A3.compared_boundaries | 392 |
| consistency.A3.identical_boundaries | 22 |
| consistency.A3.first_drift.layer | 0 |
| consistency.A3.first_drift.group | attention |
| consistency.A3.first_drift.name | f_a_proj |
| consistency.A3.first_drift.row | 2049 |
| consistency.A3.first_drift.request | 0 |
| consistency.A3.first_drift.pos_in_request | 2049 |
| consistency.A3.first_drift.element | [18] |
| consistency.A3.first_drift.value_a | -0.0234375 |
| consistency.A3.first_drift.value_b | -0.0233154 |
| consistency.A3.first_drift.abs_diff | 0.00012207 |
| consistency.A3.first_drift.mismatch_rows | 47 |
| consistency.A3.first_drift.valid_rows | 4360 |
| consistency.A3.logp_bitwise_equal | false |
| consistency.A3.comparison | native-GEMM train vs native-GEMM rollout |
| consistency.A3.detected | true |
| consistency.A3.expected_first_drift.layer | 0 |
| consistency.A3.expected_first_drift.ops | beta_raw, f_a_proj, g_proj, g_raw, k_proj, q_proj, v_proj |
| consistency.A3.first_drift_correct | true |
| consistency.A3.logp_max_abs_diff_vs_strict_train | 0.198555 |
| consistency.A3.logp_mean_abs_diff_vs_strict_train | 0.00120996 |
| consistency.A3.logp_rows_differing | 262 |
| consistency.A4.bitwise_zero | false |
| consistency.A4.compared_boundaries | 392 |
| consistency.A4.identical_boundaries | 60 |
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
| consistency.A4.first_drift.mismatch_rows | 771 |
| consistency.A4.first_drift.valid_rows | 4360 |
| consistency.A4.logp_bitwise_equal | false |
| consistency.A4.comparison | strict train vs ablated rollout |
| consistency.A4.detected | true |
| consistency.A4.expected_first_drift.layer | 1 |
| consistency.A4.expected_first_drift.ops | moe_combine |
| consistency.A4.first_drift_correct | true |
| consistency.A4.logp_max_abs_diff_vs_strict_train | 0.521258 |
| consistency.A4.logp_mean_abs_diff_vs_strict_train | 0.021706 |
| consistency.A4.logp_rows_differing | 4356 |
| consistency.A5.bitwise_zero | false |
| consistency.A5.compared_boundaries | 392 |
| consistency.A5.identical_boundaries | 29 |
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
| consistency.A5.first_drift.mismatch_rows | 4360 |
| consistency.A5.first_drift.valid_rows | 4360 |
| consistency.A5.logp_bitwise_equal | false |
| consistency.A5.comparison | strict train vs ablated rollout |
| consistency.A5.detected | true |
| consistency.A5.expected_first_drift.layer | 0 |
| consistency.A5.expected_first_drift.ops | mlp_mix |
| consistency.A5.first_drift_correct | true |
| consistency.A5.logp_max_abs_diff_vs_strict_train | 0.515577 |
| consistency.A5.logp_mean_abs_diff_vs_strict_train | 0.0264062 |
| consistency.A5.logp_rows_differing | 4360 |
| consistency.A6.bitwise_zero | false |
| consistency.A6.compared_boundaries | 391 |
| consistency.A6.identical_boundaries | 373 |
| consistency.A6.first_drift.layer | 12 |
| consistency.A6.first_drift.group | attnres |
| consistency.A6.first_drift.name | history |
| consistency.A6.first_drift.row | 0 |
| consistency.A6.first_drift.request | 0 |
| consistency.A6.first_drift.pos_in_request | 0 |
| consistency.A6.first_drift.element | [7168] |
| consistency.A6.first_drift.value_a | 1.20312 |
| consistency.A6.first_drift.value_b | 0 |
| consistency.A6.first_drift.abs_diff | 1.20312 |
| consistency.A6.first_drift.mismatch_rows | 4360 |
| consistency.A6.first_drift.valid_rows | 4360 |
| consistency.A6.logp_bitwise_equal | false |
| consistency.A6.comparison | strict train vs ablated rollout |
| consistency.A6.detected | true |
| consistency.A6.boundaries_only_in_strict | (12, 'attnres', 'block_commit') |
| consistency.A6.expected_first_drift.layer | 12 |
| consistency.A6.expected_first_drift.ops | history |
| consistency.A6.first_drift_correct | true |
| consistency.A6.logp_max_abs_diff_vs_strict_train | 4.60654 |
| consistency.A6.logp_mean_abs_diff_vs_strict_train | 0.635844 |
| consistency.A6.logp_rows_differing | 4360 |
| consistency.A6b.bitwise_zero | false |
| consistency.A6b.compared_boundaries | 391 |
| consistency.A6b.identical_boundaries | 343 |
| consistency.A6b.first_drift.layer | 11 |
| consistency.A6b.first_drift.group | attnres |
| consistency.A6b.first_drift.name | history |
| consistency.A6b.first_drift.row | 0 |
| consistency.A6b.first_drift.request | 0 |
| consistency.A6b.first_drift.pos_in_request | 0 |
| consistency.A6b.first_drift.element | [7168] |
| consistency.A6b.first_drift.value_a | 0 |
| consistency.A6b.first_drift.value_b | 2.84375 |
| consistency.A6b.first_drift.abs_diff | 2.84375 |
| consistency.A6b.first_drift.mismatch_rows | 4360 |
| consistency.A6b.first_drift.valid_rows | 4360 |
| consistency.A6b.logp_bitwise_equal | false |
| consistency.A6b.comparison | strict train vs ablated rollout |
| consistency.A6b.detected | true |
| consistency.A6b.boundaries_only_in_strict | (12, 'attnres', 'block_commit') |
| consistency.A6b.boundaries_only_in_ablated | (11, 'attnres', 'block_commit') |
| consistency.A6b.expected_first_drift.layer | 11 |
| consistency.A6b.expected_first_drift.ops | history |
| consistency.A6b.first_drift_correct | true |
| consistency.A6b.logp_max_abs_diff_vs_strict_train | 3.65887 |
| consistency.A6b.logp_mean_abs_diff_vs_strict_train | 0.663983 |
| consistency.A6b.logp_rows_differing | 4360 |
| consistency.A7.bitwise_zero | false |
| consistency.A7.compared_boundaries | 392 |
| consistency.A7.identical_boundaries | 391 |
| consistency.A7.first_drift.layer | 12 |
| consistency.A7.first_drift.group | attnres |
| consistency.A7.first_drift.name | history |
| consistency.A7.first_drift.row | 0 |
| consistency.A7.first_drift.request | 0 |
| consistency.A7.first_drift.pos_in_request | 0 |
| consistency.A7.first_drift.element | [0] |
| consistency.A7.first_drift.value_a | 0.0146484 |
| consistency.A7.first_drift.value_b | 1.20312 |
| consistency.A7.first_drift.abs_diff | 1.18848 |
| consistency.A7.first_drift.mismatch_rows | 4360 |
| consistency.A7.first_drift.valid_rows | 4360 |
| consistency.A7.logp_bitwise_equal | true |
| consistency.A7.comparison | strict train vs ablated rollout |
| consistency.A7.detected | true |
| consistency.A7.expected_first_drift.layer | 12 |
| consistency.A7.expected_first_drift.ops | history |
| consistency.A7.first_drift_correct | true |
| consistency.A7.logp_max_abs_diff_vs_strict_train | 0 |
| consistency.A7.logp_mean_abs_diff_vs_strict_train | 0 |
| consistency.A7.logp_rows_differing | 0 |
| consistency.A8.bitwise_zero | false |
| consistency.A8.compared_boundaries | 392 |
| consistency.A8.identical_boundaries | 106 |
| consistency.A8.first_drift.layer | 3 |
| consistency.A8.first_drift.group | indexer_topk |
| consistency.A8.first_drift.name | dsa_topk |
| consistency.A8.first_drift.row | 2048 |
| consistency.A8.first_drift.request | 0 |
| consistency.A8.first_drift.pos_in_request | 2048 |
| consistency.A8.first_drift.element | [0] |
| consistency.A8.first_drift.value_a | 0 |
| consistency.A8.first_drift.value_b | 2048 |
| consistency.A8.first_drift.abs_diff | 2048 |
| consistency.A8.first_drift.mismatch_rows | 168 |
| consistency.A8.first_drift.valid_rows | 4360 |
| consistency.A8.logp_bitwise_equal | false |
| consistency.A8.comparison | strict train vs ablated rollout |
| consistency.A8.detected | true |
| consistency.A8.expected_first_drift.layer | 3 |
| consistency.A8.expected_first_drift.ops | dsa_topk |
| consistency.A8.first_drift_correct | true |
| consistency.A8.logp_max_abs_diff_vs_strict_train | 1.09277 |
| consistency.A8.logp_mean_abs_diff_vs_strict_train | 0.0104273 |
| consistency.A8.logp_rows_differing | 168 |
| consistency.HF.bitwise_zero | false |
| consistency.HF.compared_boundaries | 392 |
| consistency.HF.identical_boundaries | 14 |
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
| consistency.HF.first_drift.mismatch_rows | 4360 |
| consistency.HF.first_drift.valid_rows | 4360 |
| consistency.HF.logp_max_abs_diff | 19.4559 |
| consistency.HF.logp_mean_abs_diff | 13.0947 |
| consistency.HF.logp_bitwise_equal_rows | 0 |
| consistency.HF.rows | 4360 |
| consistency.HF.note | different contracts (HF: default cuBLAS bf16, torch fp32 norm/softmax, token-serial fp3... |
| consistency.HF.reference_seconds | 29.7083 |
| perf.strict.train_prefill_seconds | 13.4249 |
| perf.strict.train_prefill_tokens_per_s | 324.769 |
| perf.strict.rollout_chunked_prefill_tokens_per_s | 294.941 |
| perf.strict.rollout_decode_tokens_per_s | 16.0192 |
| perf.strict.rollout_decode_ms_per_step | 187.275 |
| perf.strict.train_fwd_bwd_seconds | 95.0901 |
| perf.strict.train_fwd_bwd_tokens_per_s | 45.8513 |
| perf.strict.tokens | 4360 |
| perf.strict.lengths | [2176, 2088, 96] |
| perf.strict.decode_batch | 3 |
| perf.strict_legacy_stack_glue.train_prefill_seconds | 13.4178 |
| perf.strict_legacy_stack_glue.train_prefill_tokens_per_s | 324.941 |
| perf.strict_legacy_stack_glue.rollout_chunked_prefill_tokens_per_s | 294.707 |
| perf.strict_legacy_stack_glue.rollout_decode_tokens_per_s | 15.8432 |
| perf.strict_legacy_stack_glue.rollout_decode_ms_per_step | 189.355 |
| perf.hf_reference.train_prefill_seconds | 4.91206 |
| perf.hf_reference.train_prefill_tokens_per_s | 887.611 |
| perf.strict_vs_hf_train_prefill_speedup | 0.36589 |
| perf.per_op.strict.train.calls | 1 |
| perf.per_op.strict.prefill.calls | 11 |
| perf.per_op.strict.decode.calls | 16 |
| perf.per_op.legacy_stack_glue.train.calls | 1 |
| perf.per_op.legacy_stack_glue.prefill.calls | 11 |
| perf.per_op.legacy_stack_glue.decode.calls | 16 |
| perf.history_ms_per_call_in_chain.strict.train | 2.49098 |
| perf.history_ms_per_call_in_chain.strict.prefill | 1.00665 |
| perf.history_ms_per_call_in_chain.strict.decode | 2.58428 |
| perf.history_ms_per_call_in_chain.legacy_stack_glue.train | 3.61581 |
| perf.history_ms_per_call_in_chain.legacy_stack_glue.prefill | 1.41219 |
| perf.history_ms_per_call_in_chain.legacy_stack_glue.decode | 3.64198 |
| perf.bottlenecks.train.stream_ms_per_call | 13480.4 |
| perf.bottlenecks.train.groups_pct.attention | 92.1979 |
| perf.bottlenecks.train.groups_pct.moe_mlp | 5.98932 |
| perf.bottlenecks.train.groups_pct.lm_head_logp | 0.9933 |
| perf.bottlenecks.train.groups_pct.dense_mlp | 0.344806 |
| perf.bottlenecks.train.groups_pct.router | 0.336923 |
| perf.bottlenecks.train.groups_pct.indexer_topk | 0.0748483 |
| perf.bottlenecks.train.groups_pct.norm | 0.0313069 |
| perf.bottlenecks.train.groups_pct.attnres | 0.0294081 |
| perf.bottlenecks.train.groups_pct.embedding | 0.00222926 |
| perf.bottlenecks.prefill.stream_ms_per_call | 1345.92 |
| perf.bottlenecks.prefill.groups_pct.attention | 84.1782 |
| perf.bottlenecks.prefill.groups_pct.moe_mlp | 13.4913 |
| perf.bottlenecks.prefill.groups_pct.lm_head_logp | 1.20397 |
| perf.bottlenecks.prefill.groups_pct.router | 0.359302 |
| perf.bottlenecks.prefill.groups_pct.dense_mlp | 0.323653 |
| perf.bottlenecks.prefill.groups_pct.indexer_topk | 0.269963 |
| perf.bottlenecks.prefill.groups_pct.attnres | 0.105293 |
| perf.bottlenecks.prefill.groups_pct.norm | 0.0546965 |
| perf.bottlenecks.prefill.groups_pct.embedding | 0.0136217 |
| perf.bottlenecks.decode.stream_ms_per_call | 205.626 |
| perf.bottlenecks.decode.groups_pct.moe_mlp | 67.3282 |
| perf.bottlenecks.decode.groups_pct.attention | 13.1221 |
| perf.bottlenecks.decode.groups_pct.indexer_topk | 9.19213 |
| perf.bottlenecks.decode.groups_pct.lm_head_logp | 6.81783 |
| perf.bottlenecks.decode.groups_pct.attnres | 1.74588 |
| perf.bottlenecks.decode.groups_pct.router | 0.918479 |
| perf.bottlenecks.decode.groups_pct.norm | 0.527262 |
| perf.bottlenecks.decode.groups_pct.dense_mlp | 0.262934 |
| perf.bottlenecks.decode.groups_pct.embedding | 0.0850961 |
| perf.layer_share_train.-1.ms | 134.485 |
| perf.layer_share_train.-1.pct | 0.99764 |
| perf.layer_share_train.0.ms | 88.6628 |
| perf.layer_share_train.0.pct | 0.657719 |
| perf.layer_share_train.1.ms | 113.366 |
| perf.layer_share_train.1.pct | 0.840974 |
| perf.layer_share_train.2.ms | 112.592 |
| perf.layer_share_train.2.pct | 0.83523 |
| perf.layer_share_train.3.ms | 4080.55 |
| perf.layer_share_train.3.pct | 30.2703 |
| perf.layer_share_train.4.ms | 106.882 |
| perf.layer_share_train.4.pct | 0.792872 |
| perf.layer_share_train.5.ms | 107.874 |
| perf.layer_share_train.5.pct | 0.800229 |
| perf.layer_share_train.6.ms | 107.908 |
| perf.layer_share_train.6.pct | 0.800481 |
| perf.layer_share_train.7.ms | 4071.36 |
| perf.layer_share_train.7.pct | 30.2022 |
| perf.layer_share_train.8.ms | 109.482 |
| perf.layer_share_train.8.pct | 0.812161 |
| perf.layer_share_train.9.ms | 110.706 |
| perf.layer_share_train.9.pct | 0.821238 |
| perf.layer_share_train.10.ms | 107.122 |
| perf.layer_share_train.10.pct | 0.794651 |
| perf.layer_share_train.11.ms | 4072.48 |
| perf.layer_share_train.11.pct | 30.2105 |
| perf.layer_share_train.12.ms | 156.892 |
| perf.layer_share_train.12.pct | 1.16385 |
| history_microbench.tokens | 4360 |
| history_microbench.hidden | 7168 |
| history_microbench.chain_glue_ms_legacy_stack_per_mix | 1.55898 |
| history_microbench.chain_glue_ms_kernel_commit_per_block | 0.127936 |
| history_microbench.chain_glue_speedup | 12.1856 |
| history_microbench.prefix_add_ms | 0.059344 |
| history_microbench.prefix_adds_per_pass | 26 |
| history_microbench.prefix_add_total_ms | 1.54294 |
| history_microbench.fused_add_commit_upper_bound_saving_ms | 0.118688 |
| roofline.device | H20 96GB HBM3 |
| roofline.measured_copy_bw_GBps | 3354.39 |
| roofline.dsa_ref_seconds | 2.22105 |
| roofline.moe_expert_tokens | 1424 |

## dsa_history.train.3.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## dsa_history.train.7.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## dsa_history.train.11.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## dsa_history.rollout.3.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## dsa_history.rollout.7.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## dsa_history.rollout.11.requests (3 rows)

Same in every row: kept_equals_topk_on_all_over_rows=true; kept_equals_valid_on_short_rows=true

| request | length | rows_filled | max_valid_history | rows_over_topk | kept_max | max_dropped_keys | sampled_rows_unique_and_causal |
|---|---|---|---|---|---|---|---|
| 0 | 2176 | 2176 | 2176 | 128 | 2048 | 128 | true |
| 1 | 2088 | 2088 | 2088 | 40 | 2048 | 40 | true |
| 2 | 96 | 96 | 96 | 0 | 96 | 0 |  |

## consistency.A1.growth (286 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 286 | min=-1 max=12 mean=7.62587 |
| group | 286 | 7 distinct |
| name | 286 | 46 distinct |
| mismatch_rows | 286 | min=4 max=3221 mean=2826.58 |
| valid_rows | 286 | min=4360 max=4360 mean=4360 |
| max_abs | 286 | min=0.00012207 max=2160 mean=50.0532 |
| max_rel_to_boundary_amax | 286 | min=0.000385802 max=0.993103 mean=0.121753 |

## consistency.A2.growth (367 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 367 | min=-1 max=12 mean=6.27793 |
| group | 367 | 8 distinct |
| name | 367 | 50 distinct |
| mismatch_rows | 367 | min=662 max=3256 mean=3198.46 |
| valid_rows | 367 | min=4360 max=4360 mean=4360 |
| max_abs | 367 | min=0.000204802 max=2160 mean=44.6197 |
| max_rel_to_boundary_amax | 367 | min=0.00320513 max=1 mean=0.1301 |

## consistency.A3.growth (370 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 370 | min=-1 max=12 mean=6.22703 |
| group | 370 | 8 distinct |
| name | 370 | 50 distinct |
| mismatch_rows | 370 | min=28 max=263 mean=253.984 |
| valid_rows | 370 | min=4360 max=4360 mean=4360 |
| max_abs | 370 | min=0.00012207 max=2161 mean=43.1166 |
| max_rel_to_boundary_amax | 370 | min=0.00115207 max=1.19522 mean=0.106807 |

## consistency.A4.growth (332 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 332 | min=-1 max=12 mean=6.86747 |
| group | 332 | 7 distinct |
| name | 332 | 46 distinct |
| mismatch_rows | 332 | min=204 max=4358 mean=4074.35 |
| valid_rows | 332 | min=4360 max=4360 mean=4360 |
| max_abs | 332 | min=0.00012207 max=2171 mean=46.9961 |
| max_rel_to_boundary_amax | 332 | min=0.00135135 max=1.36957 mean=0.129297 |

## consistency.A5.growth (363 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 363 | min=-1 max=12 mean=6.34711 |
| group | 363 | 8 distinct |
| name | 363 | 50 distinct |
| mismatch_rows | 363 | min=1549 max=4360 mean=4296.09 |
| valid_rows | 363 | min=4360 max=4360 mean=4360 |
| max_abs | 363 | min=0.000260353 max=2164 mean=45.1841 |
| max_rel_to_boundary_amax | 363 | min=0.00344828 max=1.32979 mean=0.131415 |

## consistency.A6.growth (18 rows)

Same in every row: mismatch_rows=4360; valid_rows=4360

| layer | group | name | max_abs | max_rel_to_boundary_amax |
|---|---|---|---|---|
| 12 | attnres | history | 24.25 | 179.942 |
| 12 | attnres | prefix_attn | 24.2344 | 1.05943 |
| 12 | attnres | mlp_mix | 7.71289 | 1.03703 |
| 12 | norm | post_norm | 9.55469 | 0.873571 |
| 12 | router | gate_logits | 10.5201 | 1.03723 |
| 12 | router | moe_ids | 864 | 0.982935 |
| 12 | router | moe_weights | 0.434468 | 0.865764 |
| 12 | moe_mlp | down_latent | 0.836998 | 0.978409 |
| 12 | moe_mlp | expert_out | 0.292118 | 0.997096 |
| 12 | moe_mlp | moe_combine | 0.0829799 | 0.999664 |
| 12 | moe_mlp | routed_norm | 0.428146 | 1.00555 |
| 12 | moe_mlp | routed_up | 0.676056 | 0.994657 |
| 12 | moe_mlp | shared_out | 0.637817 | 1.02693 |
| 12 | moe_mlp | moe_out | 0.782715 | 1.01199 |
| 12 | attnres | layer_out | 24.0156 | 1.05563 |
| -1 | attnres | output_mix | 10.875 | 0.639706 |
| -1 | norm | final_norm | 5.15625 | 0.75 |
| -1 | lm_head_logp | logp | 4.60654 | 0.219628 |

## consistency.A6b.growth (48 rows)

Same in every row: mismatch_rows=4360; valid_rows=4360

| layer | group | name | max_abs | max_rel_to_boundary_amax |
|---|---|---|---|---|
| 11 | attnres | history | 25.25 | 1 |
| 11 | attnres | prefix_attn | 25.2812 | 4.34946 |
| 11 | attnres | mlp_mix | 0.640625 | 0.372727 |
| 11 | norm | post_norm | 1.40625 | 0.200893 |
| 11 | router | gate_logits | 1.723 | 0.268095 |
| 11 | router | moe_ids | 820 | 0.983213 |
| 11 | router | moe_weights | 0.120842 | 0.254188 |
| 11 | moe_mlp | down_latent | 0.531982 | 0.356512 |
| 11 | moe_mlp | expert_out | 3.98145 | 0.884766 |
| 11 | moe_mlp | moe_combine | 0.410156 | 0.276316 |
| 11 | moe_mlp | routed_norm | 0.604492 | 0.669913 |
| 11 | moe_mlp | routed_up | 1.26562 | 0.338912 |
| 11 | moe_mlp | shared_out | 1.71875 | 0.177419 |
| 11 | moe_mlp | moe_out | 2.375 | 0.195876 |
| 11 | attnres | layer_out | 24.8125 | 1.89048 |
| 12 | attnres | attn_mix | 6.4375 | 0.616766 |
| 12 | attnres | history | 13.1875 | 0.522277 |
| 12 | norm | input_norm | 3.48438 | 0.462656 |
| 12 | attention | q_proj | 9.5 | 0.173516 |
| 12 | attention | k_proj | 8.125 | 0.157005 |
| 12 | attention | v_proj | 10.75 | 0.215 |
| 12 | attention | q_conv | 1.03125 | 0.105096 |
| 12 | attention | k_conv | 1.15625 | 0.15678 |
| 12 | attention | v_conv | 1.1875 | 0.128378 |
| 12 | attention | f_a_proj | 1.24536 | 0.222634 |
| 12 | attention | g_raw | 2.25 | 0.255319 |
| 12 | attention | beta_raw | 3.15039 | 0.384781 |
| 12 | attention | kda_core | 0.125 | 0.109589 |
| 12 | attention | g_proj | 2.90234 | 0.494016 |
| 12 | attention | o_norm | 0.0957031 | 0.235577 |
| 12 | attention | attn_out | 0.109375 | 0.0518519 |
| 12 | attnres | prefix_attn | 13.0625 | 0.920705 |
| 12 | attnres | mlp_mix | 8.75781 | 1.16771 |
| 12 | norm | post_norm | 9.86719 | 0.881983 |
| 12 | router | gate_logits | 10.1979 | 1.05295 |
| 12 | router | moe_ids | 864 | 0.982935 |
| 12 | router | moe_weights | 0.427244 | 0.863803 |
| 12 | moe_mlp | down_latent | 0.857361 | 0.979841 |
| 12 | moe_mlp | expert_out | 0.293205 | 1.00081 |
| 12 | moe_mlp | moe_combine | 0.0844448 | 0.99967 |
| 12 | moe_mlp | routed_norm | 0.420334 | 1.00566 |
| 12 | moe_mlp | routed_up | 0.679096 | 0.993421 |
| 12 | moe_mlp | shared_out | 0.641724 | 1.02676 |
| 12 | moe_mlp | moe_out | 0.806335 | 0.997207 |
| 12 | attnres | layer_out | 13.2109 | 0.927083 |
| -1 | attnres | output_mix | 8.1875 | 0.572052 |
| -1 | norm | final_norm | 5.42188 | 1.00289 |
| -1 | lm_head_logp | logp | 3.65887 | 0.178227 |

## consistency.A7.growth (1 rows)

| layer | group | name | mismatch_rows | valid_rows | max_abs | max_rel_to_boundary_amax |
|---|---|---|---|---|---|---|
| 12 | attnres | history | 4360 | 4360 | 24.2413 | 0.999643 |

## consistency.A8.growth (286 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 286 | min=-1 max=12 mean=7.62587 |
| group | 286 | 7 distinct |
| name | 286 | 46 distinct |
| mismatch_rows | 286 | min=168 max=168 mean=168 |
| valid_rows | 286 | min=4360 max=4360 mean=4360 |
| max_abs | 286 | min=0.000320435 max=2175 mean=52.0942 |
| max_rel_to_boundary_amax | 286 | min=0.0162214 max=1.30527 mean=0.226237 |

## consistency.HF.growth (378 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 378 | min=-1 max=12 mean=6.09524 |
| group | 378 | 8 distinct |
| name | 378 | 50 distinct |
| mismatch_rows | 378 | min=4338 max=4360 mean=4359.94 |
| valid_rows | 378 | min=4360 max=4360 mean=4360 |
| max_abs | 378 | min=0.000488281 max=inf mean=inf |
| max_rel_to_boundary_amax | 378 | min=0.00280899 max=inf mean=inf |

## perf.per_op.strict.train.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.002752 max=3988.75 mean=35.7569 |

## perf.per_op.strict.prefill.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.002784 max=359.072 mean=3.57008 |

## perf.per_op.strict.decode.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.0028 max=14.0192 mean=0.545428 |

## perf.per_op.legacy_stack_glue.train.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.002592 max=4005.83 mean=35.6776 |

## perf.per_op.legacy_stack_glue.prefill.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.00278982 max=358.763 mean=3.58178 |

## perf.per_op.legacy_stack_glue.decode.rows (377 rows)

Column summary (the per-row series is the plotted curve):

| column | n | summary |
|---|---|---|
| layer | 377 | min=-1 max=12 mean=6.04509 |
| group | 377 | 9 distinct |
| name | 377 | 49 distinct |
| op | 377 | 13 distinct |
| ms_per_call | 377 | min=0.00282 max=14.0283 mean=0.55537 |

## perf.bottlenecks.train.top (5 rows)

| layer | op | ms | pct |
|---|---|---|---|
| 3 | attention.sparse_attn | 3988.75 | 29.5893 |
| 7 | attention.sparse_attn | 3988.29 | 29.5859 |
| 11 | attention.sparse_attn | 3988 | 29.5837 |
| -1 | lm_head_logp.logp | 133.9 | 0.9933 |
| 12 | moe_mlp.expert_out | 95.5181 | 0.708572 |

## perf.bottlenecks.prefill.top (5 rows)

| layer | op | ms | pct |
|---|---|---|---|
| 7 | attention.sparse_attn | 359.072 | 26.6786 |
| 3 | attention.sparse_attn | 358.715 | 26.652 |
| 11 | attention.sparse_attn | 358.497 | 26.6358 |
| -1 | lm_head_logp.logp | 16.2045 | 1.20397 |
| 2 | moe_mlp.expert_out | 13.7838 | 1.02412 |

## perf.bottlenecks.decode.top (5 rows)

| layer | op | ms | pct |
|---|---|---|---|
| -1 | lm_head_logp.logp | 14.0192 | 6.81783 |
| 12 | moe_mlp.expert_out | 11.0511 | 5.37438 |
| 8 | moe_mlp.expert_out | 11.0402 | 5.36906 |
| 10 | moe_mlp.expert_out | 10.8811 | 5.29171 |
| 1 | moe_mlp.expert_out | 10.738 | 5.22212 |

## history_microbench.cases (3 rows)

Same in every row: bytes_equal_to_golden=true

| k | kernel_ms | torch_cat_ms | speedup_vs_cat | bytes | kernel_GBps | torch_stack_ms |
|---|---|---|---|---|---|---|
| 0 | 0.007968 | 0.007088 | 0.889558 | 0 | 0 |  |
| 1 | 0.08592 | 0.180224 | 2.09758 | 250019840 | 2909.91 | 0.04776 |
| 2 | 0.119968 | 0.262352 | 2.18685 | 375029760 | 3126.08 | 0.103184 |

## roofline.rows (8 rows)

| label | flop_per_byte | gflop_per_s | gb_per_s | bound | pct_of_roof | pct_of_measured_roof |
|---|---|---|---|---|---|---|
| det-GEMM q_proj [2848x7168]x[7168x12288] | 1748.21 | 134745 | 77.0761 | compute | 91.0442 | 91.0442 |
| KDA core (H=96, K=V=128, T=2848) | 102.24 | 5074.7 | 49.635 | compute | 11.5334 | 11.5334 |
| DSA sparse attention ref (stand-in, T=2304, top-2048) | 437.778 | 72.544 | 0.16571 | compute | 0.164873 | 0.164873 |
| MoE expert MLP (w1,w3,w2; M=1424, 3584x3072; per expert) | 774.422 | 111597 | 144.103 | compute | 75.4032 | 75.4032 |
| LM-head logp (fused det-GEMM, 2848x7168x163840) | 2799.34 | 79331.9 | 28.3395 | compute | 53.6026 | 53.6026 |
| k31_kda_short_conv (CUDA, T=2848, C=12288) | 3.49509 | 2823.84 | 807.944 | memory | 20.1986 | 24.0861 |
| k31_attn_res_history_commit (CUDA, T=4360, k=1->2, byte move) | 0.25 | 738.48 | 2953.92 | memory | 73.848 | 88.0612 |
| k31_attn_res_history_commit (CUDA, T=4360, k=2->3, byte move) | 0.25 | 791.229 | 3164.91 | memory | 79.1229 | 94.3513 |
