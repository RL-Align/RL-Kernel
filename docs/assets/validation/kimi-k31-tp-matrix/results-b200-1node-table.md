# results-b200-1node.json

Data table for the charts `tp-matrix-consistency-h100.png`, `tp-matrix-consistency.png`, `tp-matrix-latency-h100.png`, `tp-matrix-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| collective_tree_check_all_equal | true |
| collective_tree_check_groups | 15 |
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
| manifest.kernels.rank_lse | native_rank_lse_merge |
| manifest.kernels.rmsnorm | rlk_cuda_strict_rmsnorm_rows |
| manifest.kernels.router | rlk_k31_router_fma_v1 |
| manifest.kernels.situ_glu | rlk_k31_situ_glu_cuda |
| manifest.kernels.topk | rlk_k31_dsa_topk_stable_cuda |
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
| measured_at | 6baa3aea8 (csrc identical; strict, control and collective arithmetic identical, later c... |
| nodes | 1 |
| schema | rlkernel.k31.tp_matrix.results.v1 |
| unsupported_topologies.16 | rejected: TP=16 is not a qualified topology; supported: (1, 2, 4, 8) |
| unsupported_topologies.3 | rejected: TP=3 is not a qualified topology; supported: (1, 2, 4, 8) |
| world_size | 8 |

## manifest.cases (6 rows)

| canonical_chunking | fault | gemm | logp | name | reduce |
|---|---|---|---|---|---|
| true | null | det_gemm_tree | global_tile | strict | fixed_tree |
| true | null | det_gemm_tree | global_tile | nc_nccl_reduce | nccl |
| true | null | cublas | global_tile | nc_cublas_gemm | fixed_tree |
| true | null | det_gemm_tree | rank_lse | nc_rank_lse | fixed_tree |
| true |  | det_gemm_tree | global_tile | nc_fault_oproj | fixed_tree |
| false | null | det_gemm_tree | global_tile | nc_route_switch | fixed_tree |

## rows (64 rows)

Same in every row: tokens=3072

| bitwise_vs_own_tp1 | bitwise_vs_strict_tp1 | case | cells | fixture | max_logp_abs_diff_vs_strict_tp1 | max_logp_mismatched_tokens_vs_own_tp1 | max_logp_mismatched_tokens_vs_strict_tp1 | median_forward_seconds_warm | tp | first_drift_vs_strict_tp1.kind | first_drift_vs_strict_tp1.layer | first_drift_vs_strict_tp1.op | first_drift_vs_strict_tp1.owner_tp_rank | first_drift_vs_strict_tp1.row | first_drift_vs_own_tp1.kind | first_drift_vs_own_tp1.layer | first_drift_vs_own_tp1.op |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| null | false | nc_cublas_gemm | 8 | k31_13layer_attnres_boundary | 2.57343 | null | 3070 | 0.308488 | 1 | value_drift | 0 | kda.q_conv | 0 | null |  |  |  |
| false | false | nc_cublas_gemm | 4 | k31_13layer_attnres_boundary | 2.58934 | 3021 | 3071 | 0.267562 | 2 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | nc_cublas_gemm | 2 | k31_13layer_attnres_boundary | 2.58133 | 3015 | 3071 | 0.219667 | 4 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.recurrence |
| false | false | nc_cublas_gemm | 1 | k31_13layer_attnres_boundary | 2.59701 | 3025 | 3071 | 0.281114 | 8 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.recurrence |
| null | true | nc_fault_oproj | 8 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.766863 | 1 |  |  |  |  |  |  |  |  |
| false | false | nc_fault_oproj | 4 | k31_13layer_attnres_boundary | 0 | 0 | 0 | 0.463154 | 2 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 1 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| false | false | nc_fault_oproj | 2 | k31_13layer_attnres_boundary | 0 | 0 | 0 | 0.318475 | 4 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 3 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| false | false | nc_fault_oproj | 1 | k31_13layer_attnres_boundary | 0.601252 | 502 | 502 | 0.265488 | 8 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 7 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| null | true | nc_nccl_reduce | 8 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.770856 | 1 |  |  |  |  |  |  |  |  |
| true | true | nc_nccl_reduce | 4 | k31_13layer_attnres_boundary | 0 | 0 | 0 | 0.469561 | 2 |  |  |  |  |  |  |  |  |
| false | false | nc_nccl_reduce | 2 | k31_13layer_attnres_boundary | 1.43293 | 3034 | 3034 | 0.318368 | 4 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | nc_nccl_reduce | 1 | k31_13layer_attnres_boundary | 1.85084 | 3039 | 3039 | 0.253097 | 8 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| null | false | nc_rank_lse | 8 | k31_13layer_attnres_boundary | 9.53674e-07 | null | 89 | 0.773238 | 1 | value_drift | -1 | selected_logp | null | null |  |  |  |
| false | false | nc_rank_lse | 4 | k31_13layer_attnres_boundary | 9.53674e-07 | 772 | 757 | 0.463501 | 2 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| false | false | nc_rank_lse | 2 | k31_13layer_attnres_boundary | 9.53674e-07 | 570 | 539 | 0.32321 | 4 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| false | false | nc_rank_lse | 1 | k31_13layer_attnres_boundary | 9.53674e-07 | 497 | 478 | 0.260694 | 8 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| null | false | nc_route_switch | 8 | k31_13layer_attnres_boundary | 1.45574 | null | 3031 | 1.28476 | 1 | value_drift | 0 | dense.down_reduced | null | null |  |  |  |
| false | true | nc_route_switch | 4 | k31_13layer_attnres_boundary | 0 | 3031 | 0 | 0.459272 | 2 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | true | nc_route_switch | 2 | k31_13layer_attnres_boundary | 0 | 3031 | 0 | 0.321619 | 4 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | true | nc_route_switch | 1 | k31_13layer_attnres_boundary | 0 | 3031 | 0 | 0.325559 | 8 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| null | false | pa_sglang_det_reduce | 8 | k31_13layer_attnres_boundary | 1.45574 | null | 3031 | 1.29088 | 1 | value_drift | 0 | dense.down_reduced | null | null |  |  |  |
| false | true | pa_sglang_det_reduce | 4 | k31_13layer_attnres_boundary | 0 | 3031 | 0 | 0.470266 | 2 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | false | pa_sglang_det_reduce | 2 | k31_13layer_attnres_boundary | 2.22774 | 3035 | 3039 | 0.472611 | 4 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_sglang_det_reduce | 1 | k31_13layer_attnres_boundary | 1.31061 | 3039 | 3040 | 0.286092 | 8 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| null | false | pa_vllm_bi_gemm | 8 | k31_13layer_attnres_boundary | 2.58133 | null | 3071 | 0.479991 | 1 | value_drift | 0 | kda.q_conv | 0 | null |  |  |  |
| false | false | pa_vllm_bi_gemm | 4 | k31_13layer_attnres_boundary | 2.59703 | 3024 | 3070 | 0.309624 | 2 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_vllm_bi_gemm | 2 | k31_13layer_attnres_boundary | 2.58129 | 3017 | 3072 | 0.219937 | 4 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_vllm_bi_gemm | 1 | k31_13layer_attnres_boundary | 2.57339 | 3019 | 3071 | 0.289577 | 8 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| null | true | strict | 16 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.775547 | 1 |  |  |  |  |  |  |  |  |
| null | true | strict | 8 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.466245 | 2 |  |  |  |  |  |  |  |  |
| null | true | strict | 4 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.325923 | 4 |  |  |  |  |  |  |  |  |
| null | true | strict | 2 | k31_13layer_attnres_boundary | 0 | null | 0 | 0.255931 | 8 |  |  |  |  |  |  |  |  |
| null | false | nc_cublas_gemm | 8 | k31_4layer_kda_dsa | 0.397479 | null | 3072 | 0.243646 | 1 | value_drift | 0 | kda.q_conv | 0 | null |  |  |  |
| false | false | nc_cublas_gemm | 4 | k31_4layer_kda_dsa | 0.366297 | 2842 | 3069 | 0.0905151 | 2 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | nc_cublas_gemm | 2 | k31_4layer_kda_dsa | 0.311378 | 2853 | 3070 | 0.0883413 | 4 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.recurrence |
| false | false | nc_cublas_gemm | 1 | k31_4layer_kda_dsa | 0.402365 | 2864 | 3068 | 0.0917273 | 8 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.recurrence |
| null | true | nc_fault_oproj | 8 | k31_4layer_kda_dsa | 0 | null | 0 | 0.324412 | 1 |  |  |  |  |  |  |  |  |
| false | false | nc_fault_oproj | 4 | k31_4layer_kda_dsa | 0 | 0 | 0 | 0.195756 | 2 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 1 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| false | false | nc_fault_oproj | 2 | k31_4layer_kda_dsa | 0 | 0 | 0 | 0.138722 | 4 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 3 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| false | false | nc_fault_oproj | 1 | k31_4layer_kda_dsa | 0.0390177 | 455 | 455 | 0.116088 | 8 | value_drift | 1 | layers.1.self_attn.o_proj.weight_t | 7 | null | value_drift | 1 | layers.1.self_attn.o_proj.weight_t |
| null | true | nc_nccl_reduce | 8 | k31_4layer_kda_dsa | 0 | null | 0 | 0.324477 | 1 |  |  |  |  |  |  |  |  |
| true | true | nc_nccl_reduce | 4 | k31_4layer_kda_dsa | 0 | 0 | 0 | 0.197285 | 2 |  |  |  |  |  |  |  |  |
| false | false | nc_nccl_reduce | 2 | k31_4layer_kda_dsa | 0.280483 | 2905 | 2905 | 0.137058 | 4 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | nc_nccl_reduce | 1 | k31_4layer_kda_dsa | 0.231095 | 2907 | 2907 | 0.217835 | 8 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| null | false | nc_rank_lse | 8 | k31_4layer_kda_dsa | 9.53674e-07 | null | 96 | 0.323309 | 1 | value_drift | -1 | selected_logp | null | null |  |  |  |
| false | false | nc_rank_lse | 4 | k31_4layer_kda_dsa | 9.53674e-07 | 798 | 770 | 0.201702 | 2 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| false | false | nc_rank_lse | 2 | k31_4layer_kda_dsa | 9.53674e-07 | 583 | 587 | 0.159272 | 4 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| false | false | nc_rank_lse | 1 | k31_4layer_kda_dsa | 9.53674e-07 | 474 | 482 | 0.139269 | 8 | value_drift | -1 | selected_logp | null | null | value_drift | -1 | selected_logp |
| null | false | nc_route_switch | 8 | k31_4layer_kda_dsa | 0.148226 | null | 2895 | 0.840225 | 1 | value_drift | 0 | dense.down_reduced | null | null |  |  |  |
| false | true | nc_route_switch | 4 | k31_4layer_kda_dsa | 0 | 2895 | 0 | 0.18811 | 2 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | true | nc_route_switch | 2 | k31_4layer_kda_dsa | 0 | 2895 | 0 | 0.135884 | 4 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | true | nc_route_switch | 1 | k31_4layer_kda_dsa | 0 | 2895 | 0 | 0.113922 | 8 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| null | false | pa_sglang_det_reduce | 8 | k31_4layer_kda_dsa | 0.148226 | null | 2895 | 0.839181 | 1 | value_drift | 0 | dense.down_reduced | null | null |  |  |  |
| false | true | pa_sglang_det_reduce | 4 | k31_4layer_kda_dsa | 0 | 2895 | 0 | 0.213894 | 2 |  |  |  |  |  | value_drift | 0 | dense.down_reduced |
| false | false | pa_sglang_det_reduce | 2 | k31_4layer_kda_dsa | 0.218538 | 2909 | 2899 | 0.150918 | 4 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_sglang_det_reduce | 1 | k31_4layer_kda_dsa | 0.210705 | 2901 | 2902 | 0.119794 | 8 | value_drift | 0 | kda.o_proj_reduced | null | null | value_drift | 0 | kda.o_proj_reduced |
| null | false | pa_vllm_bi_gemm | 8 | k31_4layer_kda_dsa | 0.371097 | null | 3071 | 7.27613 | 1 | value_drift | 0 | kda.q_conv | 0 | null |  |  |  |
| false | false | pa_vllm_bi_gemm | 4 | k31_4layer_kda_dsa | 0.373343 | 2846 | 3069 | 0.138135 | 2 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_vllm_bi_gemm | 2 | k31_4layer_kda_dsa | 0.341383 | 2861 | 3071 | 3.56535 | 4 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| false | false | pa_vllm_bi_gemm | 1 | k31_4layer_kda_dsa | 0.430037 | 2854 | 3070 | 0.138496 | 8 | value_drift | 0 | kda.q_conv | 0 | null | value_drift | 0 | kda.o_proj_reduced |
| null | true | strict | 16 | k31_4layer_kda_dsa | 0 | null | 0 | 0.328914 | 1 |  |  |  |  |  |  |  |  |
| null | true | strict | 8 | k31_4layer_kda_dsa | 0 | null | 0 | 0.18965 | 2 |  |  |  |  |  |  |  |  |
| null | true | strict | 4 | k31_4layer_kda_dsa | 0 | null | 0 | 0.160968 | 4 |  |  |  |  |  |  |  |  |
| null | true | strict | 2 | k31_4layer_kda_dsa | 0 | null | 0 | 0.119107 | 8 |  |  |  |  |  |  |  |  |
