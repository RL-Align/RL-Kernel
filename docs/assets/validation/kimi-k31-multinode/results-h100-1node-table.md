# results-h100-1node.json

Data table for the charts `multinode-consistency.png`, `multinode-controls.png`, `multinode-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| manifest.comm_orders.cp_gather | cp_zigzag_canonical_merge |
| manifest.comm_orders.cp_kda_relay | cp_kda_state_relay_p2p |
| manifest.comm_orders.ep_combine | ep_slot_asc_fp32_home_rank |
| manifest.comm_orders.local | local_only |
| manifest.comm_orders.pp_handoff | pp_stage_p2p_ordered |
| manifest.comm_orders.tp_reduce_ipc | fixed_tree_fp32_rank_asc |
| manifest.comm_orders.tp_reduce_nccl_gather | fixed_tree_fp32_rank_asc |
| manifest.contract | k31-multinode-matrix-v1 |
| manifest.fixtures.k31_13layer_attnres_boundary.base | k31_13layer_attnres_boundary |
| manifest.fixtures.k31_13layer_attnres_boundary.routed_ffn | 0 |
| manifest.fixtures.k31_13layer_attnres_boundary_moe.base | k31_13layer_attnres_boundary |
| manifest.fixtures.k31_13layer_attnres_boundary_moe.routed_ffn | 1024 |
| manifest.fixtures.k31_4layer_kda_dsa.base | k31_4layer_kda_dsa |
| manifest.fixtures.k31_4layer_kda_dsa.routed_ffn | 0 |
| manifest.fixtures.k31_4layer_kda_dsa_moe.base | k31_4layer_kda_dsa |
| manifest.fixtures.k31_4layer_kda_dsa_moe.routed_ffn | 1024 |
| manifest.fixtures.reduced_13layer_moe.base | reduced_13layer |
| manifest.fixtures.reduced_13layer_moe.routed_ffn | 64 |
| manifest.fixtures.reduced_4layer.base | reduced_4layer |
| manifest.fixtures.reduced_4layer.routed_ffn | 0 |
| manifest.fixtures.reduced_4layer_moe.base | reduced_4layer |
| manifest.fixtures.reduced_4layer_moe.routed_ffn | 64 |
| manifest.kernels.attn_res | rlk_k31_attn_res_cuda_v1 |
| manifest.kernels.cp_topk_merge | rlk_k31_cp_exact_topk_merge |
| manifest.kernels.cp_zigzag_map | rlk_k31_cp_zigzag_index_map |
| manifest.kernels.cublas | native_cublas_linear |
| manifest.kernels.det_gemm_tree | rlk_k31_det_gemm_midpoint_ktree |
| manifest.kernels.dsa_portable | rlk_k31_dsa_portable_per_head_fp32 |
| manifest.kernels.ep_combine | rlk_k31_moe_combine_slot_asc_fp32 |
| manifest.kernels.fixed_tree | rlk_cuda_strict_ipc_fixed_tree_all_reduce |
| manifest.kernels.global_tile | rlk_cuda_strict_vocab_parallel_logp_ws2 |
| manifest.kernels.kda | rlk_k31_kda_recurrent_cuda_v1 |
| manifest.kernels.nccl | native_nccl_all_reduce_sum |
| manifest.kernels.provenance_hash | rlk_k31_rank_slice_provenance_hash |
| manifest.kernels.rank_linear_fp32 | priorart_rank_linear_fp32_sum |
| manifest.kernels.rank_lse | native_rank_lse_merge |
| manifest.kernels.rmsnorm | rlk_cuda_strict_rmsnorm_rows |
| manifest.kernels.routed_experts | rlk_k31_ref_grouped_bf16_situ_v1 |
| manifest.kernels.routed_latent | rlk_k31_ref_latent_bf16_v1 |
| manifest.kernels.router | rlk_k31_router_fma_v1 |
| manifest.kernels.row_fingerprint | rlk_k31_row_fingerprint |
| manifest.kernels.situ_glu | rlk_k31_situ_glu_cuda |
| manifest.kernels.topk | rlk_k31_dsa_topk_stable_cuda |
| manifest.kernels.vllm_bi | priorart_vllm_matmul_persistent |
| manifest.pending.cp_query_sharded_dsa | needs an M-invariant DSA attention; strict #956/#957 are SM90-only (H100 runbook) |
| manifest.pending.full_checkpoint | 93-layer real-checkpoint cells follow item 29 (unclaimed) |
| manifest.pending.sp_x_routed_ep | item 35's EP family (#984 latent MoE layer on the SP group) is qualified by item 35 on ... |
| manifest.placements | contiguous, reverse_local, node_reversed, round_robin_nodes, shuffled |
| manifest.schema | rlkernel.k31.multinode_matrix.v1 |
| manifest.supported.cp | [1, 2, 4, 8] |
| manifest.supported.ep | [1, 2, 4, 8, 16, 32] |
| manifest.supported.pp | [1, 2, 4, 8] |
| manifest.supported.sp | [1, 2, 4, 8] |
| manifest.supported.tp | [1, 2, 4, 8] |
| manifest.tp_transports | ipc, nccl_gather |
| nodes | 1 |
| routed_ffn_override | 1024 |
| total_seconds | 73.9108 |
| world_size | 4 |

## cells (54 rows)

Same in every row: layout.pp_policy=auto

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | status | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 2.2328 | ran | true | 16 | 3.61443 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 3.63293 | ran | true | 52 | 7.41835 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 0.56294 | ran | true | 16 | 1.23766 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 1.32577 | ran | true | 52 | 2.77349 | 4 | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 22.06 | contiguous | 0.56594 | ran | true | 16 | 0.623579 | 4 | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 22.06 | contiguous | 1.33068 | ran | true | 52 | 1.387 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 | 0 | 21.09 | contiguous | 0.73435 | ran | true | 16 | 0.841146 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 21.06 | contiguous | 0.70815 | ran | true | 16 | 0.864101 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 0 | 23.4 | contiguous | 1.2674 | ran | true | 8 | 1.30473 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp4_cp1_ep1 | 0 | 23.4 | contiguous | 1.34372 | ran | true | 4 | 1.36281 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 0 | 22.77 | contiguous | 0.807455 | ran | true | 16 | 0.846824 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 22.45 | contiguous | 0.505206 | ran | true | 16 | 0.539567 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep2 | 0 | 23.4 | contiguous | 1.28788 | ran | true | 16 | 1.33617 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep4 | 0 | 23.4 | contiguous | 1.97925 | ran | true | 16 | 2.04659 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep1 | 0 | 21.84 | contiguous | 1.89805 | ran | true | 52 | 1.94493 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 21.06 | contiguous | 1.03679 | ran | true | 52 | 1.08251 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep1 | 0 | 23.4 | contiguous | 3.61262 | ran | true | 26 | 3.63244 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp4_cp1_ep1 | 0 | 23.4 | contiguous | 3.58937 | ran | true | 13 | 3.62086 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep1 | 0 | 22.77 | contiguous | 2.11001 | ran | true | 52 | 2.15851 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 22.45 | contiguous | 1.34449 | ran | true | 52 | 1.38992 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep2 | 0 | 23.4 | contiguous | 3.68574 | ran | true | 52 | 3.88074 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep4 | 0 | 23.4 | contiguous | 3.72949 | ran | true | 52 | 3.81085 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | contiguous | 0.597603 | ran | true | 8 | 0.624266 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | contiguous | 0.641388 | ran | true | 16 | 0.776715 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp2_ep2 | 0 | 22.77 | contiguous | 0.671823 | ran | true | 8 | 0.701289 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep4 | 0 | 21.84 | contiguous | 0.606652 | ran | true | 16 | 0.642071 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | contiguous | 1.92395 | ran | true | 26 | 1.9408 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | contiguous | 1.18518 | ran | true | 52 | 1.23019 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp2_ep2 | 0 | 22.77 | contiguous | 2.13081 | ran | true | 26 | 2.14821 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep4 | 0 | 21.84 | contiguous | 1.95975 | ran | true | 52 | 2.01411 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | reverse_local | 0.375265 | ran | true | 16 | 0.40111 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | reverse_local | 0.601552 | ran | true | 8 | 0.62968 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | reverse_local | 1.18855 | ran | true | 52 | 1.23495 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | reverse_local | 1.90939 | ran | true | 26 | 1.92612 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | shuffled | 0.375282 | ran | true | 16 | 0.405009 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | shuffled | 0.597185 | ran | true | 8 | 0.626407 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 21.44 | shuffled | 1.18395 | ran | true | 52 | 1.22838 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 21.84 | shuffled | 1.92094 | ran | true | 26 | 1.93812 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp1_cp1_ep1_sp2 | 0 | 21.87 | contiguous | 0.305346 | ran | true | 16 | 0.33504 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 21.01 | contiguous | 0.175645 | ran | true | 16 | 0.205775 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp2_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp2_cp1_ep1_sp2 | 0 | 21.87 | contiguous | 0.302606 | ran | true | 8 | 0.330706 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp1_cp1_ep1_sp2 | 0 | 21.87 | contiguous | 0.724354 | ran | true | 52 | 0.769568 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 21.01 | contiguous | 0.417615 | ran | true | 52 | 0.461125 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp2_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp2_cp1_ep1_sp2 | 0 | 21.87 | contiguous | 0.722046 | ran | true | 26 | 0.737897 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 21.01 | reverse_local | 0.175226 | ran | true | 16 | 0.202582 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 21.01 | reverse_local | 0.419279 | ran | true | 52 | 0.46472 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp2_cp1_ep1_sp2__shuffled__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp2_cp1_ep1_sp2 | 0 | 21.87 | shuffled | 0.300797 | ran | true | 8 | 0.328582 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp2_cp1_ep1_sp2__shuffled__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp2_cp1_ep1_sp2 | 0 | 21.87 | shuffled | 0.807062 | ran | true | 26 | 0.828721 | 1 | false | false |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep1 | 1648 | 21.84 | contiguous | 0.589092 | ran | false | 8 | 0.618341 | 1 | false | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 2928 | 21.06 | contiguous | 0.326626 | ran | false | 16 | 0.35839 | 1 | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 2375 | 23.4 | contiguous | 1.12228 | ran | false | 8 | 1.15856 | 2 | false | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 2152 | 22.77 | contiguous | 0.665234 | ran | false | 16 | 0.706412 | 2 | false | false |
|  | nc_layout_disagree | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__nc_layout_disagree | item37 |  | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 |  |  | contiguous |  | rejected | false |  | 0.00148769 |  |  |  |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__contiguous__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 21.01 | contiguous | 0.176996 | ran | false | 16 | 0.20445 | 1 | false | false |

## manifest.stage_map_vs_977_93_layers (3 rows)

Same in every row: equal=false

| pp |
|---|
| 2 |
| 4 |
| 8 |

## rejected_layouts (15 rows)

Same in every row: result=rejected; tp_transport=auto

| code | fixture | placement | reason | layout.cp | layout.ep | layout.pp | layout.pp_policy | layout.sp | layout.tp |
|---|---|---|---|---|---|---|---|---|---|
| tp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [tp_unsupported] tp=3 not in (1, 2, 4, 8) | 1 | 1 | 1 | auto | 1 | 3 |
| tp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [tp_unsupported] tp=16 not in (1, 2, 4, 8) | 1 | 1 | 1 | auto | 1 | 16 |
| ep_unsupported | k31_4layer_kda_dsa_moe | contiguous | [ep_unsupported] ep=64 not in (1, 2, 4, 8, 16, 32) | 1 | 64 | 1 | auto | 1 | 1 |
| ep_unsupported | k31_4layer_kda_dsa_moe | contiguous | [ep_unsupported] ep=3 not in (1, 2, 4, 8, 16, 32) | 1 | 3 | 1 | auto | 1 | 1 |
| cp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [cp_unsupported] cp=16 not in (1, 2, 4, 8) | 16 | 1 | 1 | auto | 1 | 1 |
| cp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [cp_unsupported] cp=3 not in (1, 2, 4, 8) | 3 | 1 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 4 not divisible by tp*pp*cp=8 | 1 | 1 | 8 | auto | 1 | 1 |
| pp_block_aligned_refused | k31_4layer_kda_dsa_moe | contiguous | [pp_block_aligned_refused] K3 has 1 attention-residual blocks, so it cannot be split in... | 1 | 1 | 2 | block_aligned | 1 | 1 |
| ep_spans_pp_stages | k31_4layer_kda_dsa_moe | contiguous | [ep_spans_pp_stages] ep=4 does not divide the 2 ranks of a pipeline stage | 1 | 4 | 2 | auto | 1 | 1 |
| sp_with_routed_experts_not_composed | k31_4layer_kda_dsa_moe | contiguous | [sp_with_routed_experts_not_composed] item 35's SP chain has no routed-expert term; its... | 1 | 1 | 1 | auto | 2 | 2 |
| sp_must_equal_tp | k31_4layer_kda_dsa | contiguous | [sp_must_equal_tp] item 35 runs SP on the TP group (sp = tp) | 1 | 1 | 1 | auto | 2 | 4 |
| sp_with_cp_not_qualified | k31_4layer_kda_dsa | contiguous | [sp_with_cp_not_qualified] item 35 fails SP x CP closed: #976 provides CP kernels, not ... | 2 | 1 | 1 | auto | 2 | 2 |
| ep_without_routed_experts | k31_4layer_kda_dsa | contiguous | [ep_without_routed_experts] fixture k31_4layer_kda_dsa has no routed experts | 1 | 2 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 4 not divisible by tp*pp*cp=32 | 1 | 1 | 4 | auto | 1 | 8 |
| placement_needs_nodes | k31_4layer_kda_dsa_moe | round_robin_nodes | [placement_needs_nodes] round_robin_nodes needs >= 2 nodes | 1 | 1 | 1 | auto | 1 | 2 |
