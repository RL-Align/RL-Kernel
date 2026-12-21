# results-h100-2x4-prior-art.json

Data table for the charts `tp-matrix-consistency-h100.png`, `tp-matrix-consistency.png`, `tp-matrix-latency-h100.png`, `tp-matrix-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| collective_tree_check_all_equal | true |
| collective_tree_check_groups | 14 |
| manifest.canonical_tp | 8 |
| manifest.fixtures.k31_13layer_attnres_boundary.num_layers | 13 |
| manifest.fixtures.k31_13layer_attnres_boundary.seqlens | [2560, 512] |
| manifest.fixtures.k31_4layer_kda_dsa.num_layers | 4 |
| manifest.fixtures.k31_4layer_kda_dsa.seqlens | [2560, 512] |
| manifest.fixtures.reduced_13layer.num_layers | 13 |
| manifest.fixtures.reduced_13layer.reduced | true |
| manifest.fixtures.reduced_13layer.seqlens | [96, 32] |
| manifest.fixtures.reduced_4layer.num_layers | 4 |
| manifest.fixtures.reduced_4layer.reduced | true |
| manifest.fixtures.reduced_4layer.seqlens | [96, 32] |
| manifest.gemm_contracts.cublas | cublas_default(fp32_accum, heuristic_split_k) |
| manifest.gemm_contracts.det_gemm_tree | bf16_leaf_det_tree(leaf=32, fp32_in_leaf, bf16_nodes, midpoint) |
| manifest.gemm_contracts.vllm_bi | triton_persistent(fp32_accum, sequential_k, block_k=64) |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.k_chunks | 2 |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.k_per_rank | 33792 |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dense.down_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.n_per_rank | 33792 |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dense.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.n_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.g_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.n_per_rank | 32 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.weights_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.placement | replicated |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wk.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.n_per_rank | 4096 |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.placement | replicated |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.indexer.wq_b.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.n_per_rank | 576 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.kv_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.k_per_rank | 512 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.n_per_rank | 24576 |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.kv_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.k_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.q_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.n_per_rank | 18432 |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.dsa.q_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.n_per_rank | 96 |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.b_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.f_a/g_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.k_per_rank | 128 |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.n_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.f_b/g_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.k_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.n_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.kda.q/k/v_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.lm_head.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.lm_head.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.lm_head.n_per_rank | 163840 |
| manifest.gemm_routes_sm100.tp1.lm_head.placement | column |
| manifest.gemm_routes_sm100.tp1.lm_head.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.lm_head.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.k_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.shared.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.n_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp1.shared.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.k_per_rank | 16896 |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dense.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.n_per_rank | 16896 |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dense.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.n_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.g_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.n_per_rank | 32 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.weights_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.placement | replicated |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wk.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.n_per_rank | 4096 |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.placement | replicated |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.indexer.wq_b.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.n_per_rank | 576 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.kv_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.k_per_rank | 512 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.n_per_rank | 12288 |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.kv_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.k_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.q_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.n_per_rank | 9216 |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.dsa.q_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.n_per_rank | 48 |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.b_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.f_a/g_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.k_per_rank | 128 |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.n_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.f_b/g_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.k_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.n_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.kda.q/k/v_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.lm_head.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.lm_head.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.lm_head.n_per_rank | 81920 |
| manifest.gemm_routes_sm100.tp2.lm_head.placement | column |
| manifest.gemm_routes_sm100.tp2.lm_head.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.lm_head.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.k_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.shared.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.n_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp2.shared.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.k_per_rank | 8448 |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dense.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.n_per_rank | 8448 |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dense.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.n_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.g_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.n_per_rank | 32 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.weights_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.placement | replicated |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wk.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.n_per_rank | 4096 |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.placement | replicated |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.indexer.wq_b.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.n_per_rank | 576 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.kv_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.k_per_rank | 512 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.n_per_rank | 6144 |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.kv_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.k_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.q_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.n_per_rank | 4608 |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.dsa.q_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.n_per_rank | 24 |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.b_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.f_a/g_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.k_per_rank | 128 |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.n_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.f_b/g_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.k_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.n_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.kda.q/k/v_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.lm_head.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.lm_head.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.lm_head.n_per_rank | 40960 |
| manifest.gemm_routes_sm100.tp4.lm_head.placement | column |
| manifest.gemm_routes_sm100.tp4.lm_head.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.lm_head.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.shared.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp4.shared.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.k_per_rank | 4224 |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dense.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.n_per_rank | 4224 |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dense.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.g_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.n_per_rank | 32 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.weights_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.placement | replicated |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wk.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.n_per_rank | 4096 |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.placement | replicated |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.indexer.wq_b.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.n_per_rank | 576 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.kv_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.k_per_rank | 512 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.n_per_rank | 3072 |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.kv_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.q_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.n_per_rank | 2304 |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.dsa.q_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.n_per_rank | 12 |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.route | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.b_proj.route_without_chunking | naive_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.n_per_rank | 128 |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.placement | replicated |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.f_a/g_a_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.k_per_rank | 128 |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.f_b/g_b_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.k_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.placement | row |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.o_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.n_per_rank | 1536 |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.kda.q/k/v_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.lm_head.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.lm_head.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.lm_head.n_per_rank | 20480 |
| manifest.gemm_routes_sm100.tp8.lm_head.placement | column |
| manifest.gemm_routes_sm100.tp8.lm_head.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.lm_head.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.k_per_rank | 768 |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.n_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.placement | row |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.shared.down_proj.route_without_chunking | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.k_chunks | 1 |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.k_per_rank | 7168 |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.n_per_rank | 768 |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.placement | column |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.route | tma_midpoint_tree |
| manifest.gemm_routes_sm100.tp8.shared.gate/up_proj.route_without_chunking | tma_midpoint_tree |
| manifest.k_tree_leaf | 32 |
| manifest.kernels.attn_res | rlk_k31_attn_res_cuda_v1 |
| manifest.kernels.cublas | native_cublas_linear |
| manifest.kernels.det_gemm_tree | rlk_k31_det_gemm_midpoint_ktree |
| manifest.kernels.dsa_portable | rlk_k31_dsa_portable_per_head_fp32 |
| manifest.kernels.fixed_tree | rlk_cuda_strict_ipc_fixed_tree_all_reduce |
| manifest.kernels.global_tile | rlk_cuda_strict_vocab_parallel_logp_ws2 |
| manifest.kernels.kda | rlk_k31_kda_recurrent_cuda_v1 |
| manifest.kernels.nccl | native_nccl_all_reduce_sum |
| manifest.kernels.rank_linear_fp32 | priorart_rank_linear_fp32_sum |
| manifest.kernels.rank_lse | native_rank_lse_merge |
| manifest.kernels.rmsnorm | rlk_cuda_strict_rmsnorm_rows |
| manifest.kernels.router | rlk_k31_router_fma_v1 |
| manifest.kernels.situ_glu | rlk_k31_situ_glu_cuda |
| manifest.kernels.topk | rlk_k31_dsa_topk_stable_cuda |
| manifest.kernels.vllm_bi | priorart_vllm_matmul_persistent |
| manifest.placement.attn_res.mix | replicated |
| manifest.placement.dsa.indexer+top2048 | replicated(32_heads) |
| manifest.placement.dsa.o_proj | row_parallel(heads)+fixed_tree_all_reduce |
| manifest.placement.dsa.q_a_proj/kv_a_proj | replicated(low_rank) |
| manifest.placement.dsa.q_b_proj/kv_b_proj/g_proj | column_parallel(heads) |
| manifest.placement.dsa.sparse_attention | head_sharded |
| manifest.placement.kda.f_a_proj/g_a_proj | replicated(low_rank_128) |
| manifest.placement.kda.f_b_proj/g_b_proj/b_proj | column_parallel(heads) |
| manifest.placement.kda.o_proj | row_parallel(heads)+fixed_tree_all_reduce |
| manifest.placement.kda.q_proj/k_proj/v_proj | column_parallel(heads) |
| manifest.placement.kda.recurrence | head_sharded |
| manifest.placement.kda.short_conv | channel_sharded(heads) |
| manifest.placement.lm_head | column_parallel(vocab) |
| manifest.placement.mlp.down_proj | row_parallel(intermediate)+fixed_tree_all_reduce |
| manifest.placement.mlp.gate_proj/up_proj | column_parallel(intermediate) |
| manifest.placement.moe.routed_experts | not_in_scope(EP item 32) |
| manifest.placement.moe.router | replicated |
| manifest.placement.norm.rmsnorm | replicated |
| manifest.placement.selected_logp | vocab_parallel(global_64_tile_order) |
| manifest.schema | rlkernel.k31.tp_matrix.v1 |
| manifest.supported_tp | [1, 2, 4, 8] |
| measured_at | 3726f6374 (H100 sm_90a, KERNEL_ALIGN_DET_GEMM_SM90=1) |
| nodes | 2 |
| note | 2 nodes x 4 H100; TP groups inside a node, so TP1/TP2/TP4 only (TP8 needs an 8-GPU node) |
| reference | strict TP1, global rank 0 (node 0) |
| schema | rlkernel.k31.tp_matrix.results.v1 |
| strict_all_bitwise | true |
| strict_cells | 28 |
| unsupported_topologies.16 | rejected: TP=16 is not a qualified topology; supported: (1, 2, 4, 8) |
| unsupported_topologies.3 | rejected: TP=3 is not a qualified topology; supported: (1, 2, 4, 8) |
| world_size | 8 |

## manifest.cases (8 rows)

| canonical_chunking | fault | gemm | logp | name | reduce |
|---|---|---|---|---|---|
| true | null | det_gemm_tree | global_tile | strict | fixed_tree |
| true | null | det_gemm_tree | global_tile | nc_nccl_reduce | nccl |
| true | null | cublas | global_tile | nc_cublas_gemm | fixed_tree |
| true | null | det_gemm_tree | rank_lse | nc_rank_lse | fixed_tree |
| true |  | det_gemm_tree | global_tile | nc_fault_oproj | fixed_tree |
| false | null | det_gemm_tree | global_tile | nc_route_switch | fixed_tree |
| false | null | det_gemm_tree | global_tile | pa_sglang_det_reduce | rank_linear_fp32 |
| false | null | vllm_bi | global_tile | pa_vllm_bi_gemm | nccl |

## rows (18 rows)

Same in every row: tokens=3072

| bitwise_vs_own_tp1 | bitwise_vs_strict_tp1 | case | cells | first_drift_vs_own_tp1 | fixture | max_logp_abs_diff_vs_strict_tp1 | max_logp_mismatched_tokens_vs_own_tp1 | max_logp_mismatched_tokens_vs_strict_tp1 | median_forward_seconds_warm | tp | first_drift_vs_strict_tp1.kind | first_drift_vs_strict_tp1.layer | first_drift_vs_strict_tp1.op | first_drift_vs_strict_tp1.owner_tp_rank | first_drift_vs_strict_tp1.row |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| null | false | pa_sglang_det_reduce | 8 | null | k31_13layer_attnres_boundary | 1.25134 | null | 3037 | 1.74368 | 1 | value_drift | 0 | dense.down_reduced | null | 0 |
| false | true | pa_sglang_det_reduce | 4 |  | k31_13layer_attnres_boundary | 0 | 3037 | 0 | 0.751905 | 2 |  |  |  |  |  |
| false | false | pa_sglang_det_reduce | 2 |  | k31_13layer_attnres_boundary | 2.41275 | 3031 | 3035 | 0.464478 | 4 | value_drift | 0 | kda.o_proj_reduced | null | 0 |
| null | false | pa_vllm_bi_gemm | 8 | null | k31_13layer_attnres_boundary | 2.66363 | null | 3072 | 0.63033 | 1 | value_drift | 0 | kda.q_conv | 0 | 0 |
| false | false | pa_vllm_bi_gemm | 4 |  | k31_13layer_attnres_boundary | 2.78115 | 3016 | 3071 | 0.407883 | 2 | value_drift | 0 | kda.q_conv | 0 | 0 |
| false | false | pa_vllm_bi_gemm | 2 |  | k31_13layer_attnres_boundary | 2.7498 | 3021 | 3072 | 0.285421 | 4 | value_drift | 0 | kda.q_conv | 0 | 0 |
| null | true | strict | 8 | null | k31_13layer_attnres_boundary | 0 | null | 0 | 1.32495 | 1 |  |  |  |  |  |
| null | true | strict | 4 | null | k31_13layer_attnres_boundary | 0 | null | 0 | 0.749739 | 2 |  |  |  |  |  |
| null | true | strict | 2 | null | k31_13layer_attnres_boundary | 0 | null | 0 | 0.442327 | 4 |  |  |  |  |  |
| null | false | pa_sglang_det_reduce | 8 | null | k31_4layer_kda_dsa | 0.148197 | null | 2899 | 0.987705 | 1 | value_drift | 0 | dense.down_reduced | null | 0 |
| false | true | pa_sglang_det_reduce | 4 |  | k31_4layer_kda_dsa | 0 | 2899 | 0 | 0.315454 | 2 |  |  |  |  |  |
| false | false | pa_sglang_det_reduce | 2 |  | k31_4layer_kda_dsa | 0.218538 | 2905 | 2894 | 0.194286 | 4 | value_drift | 0 | kda.o_proj_reduced | null | 0 |
| null | false | pa_vllm_bi_gemm | 8 | null | k31_4layer_kda_dsa | 0.371097 | null | 3072 | 6.13864 | 1 | value_drift | 0 | kda.q_conv | 0 | 0 |
| false | false | pa_vllm_bi_gemm | 4 |  | k31_4layer_kda_dsa | 0.373331 | 2847 | 3069 | 0.16372 | 2 | value_drift | 0 | kda.q_conv | 0 | 0 |
| false | false | pa_vllm_bi_gemm | 2 |  | k31_4layer_kda_dsa | 0.368557 | 2836 | 3069 | 1.42207 | 4 | value_drift | 0 | kda.q_conv | 0 | 0 |
| null | true | strict | 8 | null | k31_4layer_kda_dsa | 0 | null | 0 | 1.12567 | 1 |  |  |  |  |  |
| null | true | strict | 4 | null | k31_4layer_kda_dsa | 0 | null | 0 | 0.316213 | 2 |  |  |  |  |  |
| null | true | strict | 2 | null | k31_4layer_kda_dsa | 0 | null | 0 | 0.187508 | 4 |  |  |  |  |  |
