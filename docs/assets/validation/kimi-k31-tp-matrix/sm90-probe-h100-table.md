# sm90-probe-h100.json

Data table for the charts `tp-matrix-consistency-h100.png`, `tp-matrix-consistency.png`, `tp-matrix-latency-h100.png`, `tp-matrix-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| cuda | 13.0 |
| det_gemm.det_gemm_tma_compiled | true |
| gated_mla.tokens | 512 |
| gpu | NVIDIA H100 |
| indexer.P3_query_chunked_vs_whole.bitwise_equal | true |
| indexer.P3_query_chunked_vs_whole.elements | 262144 |
| indexer.P3_query_chunked_vs_whole.max_abs_diff | nan |
| indexer.P3_query_chunked_vs_whole.mismatched | 0 |
| indexer.P3_run_to_run.bitwise_equal | true |
| indexer.P3_run_to_run.elements | 262144 |
| indexer.P3_run_to_run.max_abs_diff | nan |
| indexer.P3_run_to_run.mismatched | 0 |
| indexer.tokens | 512 |
| schema | rlkernel.k31.tp_sm90_probe.v1 |
| torch | 2.13.0+cu130 |

## det_gemm.cells (12 rows)

Same in every row: P4_tma_tree.bitwise_equal=true; P4_tma_tree.elements=3670016; P4_tma_tree.max_abs_diff=0; P4_tma_tree.mismatched=0; P4_vs_unchunked_tp1.elements=3670016; P5_cublaslt_nosplitk.bitwise_equal=false; P5_cublaslt_nosplitk.elements=3670016

| k | op | tp | tp1_k_chunks | P4_vs_unchunked_tp1.bitwise_equal | P4_vs_unchunked_tp1.max_abs_diff | P4_vs_unchunked_tp1.mismatched | P5_cublaslt_nosplitk.max_abs_diff | P5_cublaslt_nosplitk.mismatched |
|---|---|---|---|---|---|---|---|---|
| 12288 | kda.o_proj | 2 | 1 | true | 0 | 0 | 0.0078125 | 1375200 |
| 12288 | kda.o_proj | 4 | 1 | true | 0 | 0 | 0.0078125 | 1807017 |
| 12288 | kda.o_proj | 8 | 1 | true | 0 | 0 | 0.00878906 | 2057450 |
| 12288 | dsa.o_proj | 2 | 1 | true | 0 | 0 | 0.0078125 | 1373909 |
| 12288 | dsa.o_proj | 4 | 1 | true | 0 | 0 | 0.015625 | 1805527 |
| 12288 | dsa.o_proj | 8 | 1 | true | 0 | 0 | 0.0117188 | 2058120 |
| 33792 | dense.down_proj | 2 | 2 | false | 0.03125 | 2755445 | 0.015625 | 1375009 |
| 33792 | dense.down_proj | 4 | 2 | false | 0.03125 | 2755445 | 0.015625 | 1807469 |
| 33792 | dense.down_proj | 8 | 2 | false | 0.03125 | 2755445 | 0.015625 | 2057875 |
| 6144 | shared.down_proj | 2 | 1 | true | 0 | 0 | 0.0078125 | 1375377 |
| 6144 | shared.down_proj | 4 | 1 | true | 0 | 0 | 0.0078125 | 1806251 |
| 6144 | shared.down_proj | 8 | 1 | true | 0 | 0 | 0.0078125 | 2056262 |

## gated_mla.cells (3 rows)

Same in every row: P1_q_absorbed_heads_bitwise=true; P1_replicated_q_lora_kv_bitwise=true; P2_output_gate_oproj_fixed_tree_vs_tp1.bitwise_equal=false; P2_output_gate_oproj_fixed_tree_vs_tp1.elements=3670016

| tp | P2_output_gate_oproj_fixed_tree_vs_tp1.max_abs_diff | P2_output_gate_oproj_fixed_tree_vs_tp1.mismatched |
|---|---|---|
| 2 | 0.000976562 | 1373614 |
| 4 | 0.000976562 | 1805648 |
| 8 | 0.00195312 | 2057129 |
