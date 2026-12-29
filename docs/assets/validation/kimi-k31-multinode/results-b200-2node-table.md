# results-b200-2node.json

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
| manifest.fixtures.k31_13layer_attnres_boundary_moe.routed_ffn | 3072 |
| manifest.fixtures.k31_4layer_kda_dsa.base | k31_4layer_kda_dsa |
| manifest.fixtures.k31_4layer_kda_dsa.routed_ffn | 0 |
| manifest.fixtures.k31_4layer_kda_dsa_moe.base | k31_4layer_kda_dsa |
| manifest.fixtures.k31_4layer_kda_dsa_moe.routed_ffn | 3072 |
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
| nodes | 2 |
| total_seconds | 367.247 |
| world_size | 16 |

## cells (49 rows)

Same in every row: info.nodes=2; info.world=16; layout.pp_policy=auto; status=ran

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | placement | seconds_median | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp | info.inter_node.tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 9.26128 | true | 64 | 18.0743 | 16 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 18.8897 | true | 208 | 37.9676 | 16 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.18117 | true | 64 | 14.5084 | 16 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 15.2536 | true | 208 | 30.6823 | 16 | false | false | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.19809 | true | 64 | 7.27215 | 16 | false | false | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 15.2563 | true | 208 | 15.4335 | 16 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp2_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp2_cp1_ep1_sp8 | 0 | contiguous | 15.1039 | true | 32 | 22.1942 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp2_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp2_cp1_ep1_sp8 | 0 | contiguous | 1.85845 | true | 104 | 1.89183 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__round_robin_nodes__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | round_robin_nodes | 1.72075 | true | 64 | 7.12591 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | round_robin_nodes | 2.0654 | true | 32 | 6.68098 | 2 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__round_robin_nodes__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | round_robin_nodes | 1.94883 | true | 208 | 1.97748 | 2 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | round_robin_nodes | 3.46717 | true | 104 | 3.47927 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa__tp8_pp2_cp1_ep1_sp8__node_reversed__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp2_cp1_ep1_sp8 | 0 | node_reversed | 0.95497 | true | 32 | 0.988656 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp2_cp1_ep1_sp8__node_reversed__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp2_cp1_ep1_sp8 | 0 | node_reversed | 1.86387 | true | 104 | 1.89129 | 1 | false | false | true | false |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__round_robin_nodes__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | round_robin_nodes | 0.916161 | false | 64 | 0.952783 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | contiguous | 1.06241 | true | 64 | 1.09992 | 2 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | contiguous | 2.39268 | true | 208 | 2.43621 | 2 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | round_robin_nodes | 1.07839 | true | 64 | 1.13227 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | round_robin_nodes | 1.96432 | true | 64 | 1.99902 | 4 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | round_robin_nodes | 2.43178 | true | 208 | 2.47338 | 2 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | round_robin_nodes | 4.4568 | true | 208 | 4.50974 | 4 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp2_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp2_cp1_ep8 | 0 | contiguous | 1.12174 | true | 32 | 1.16345 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep8 | 0 | contiguous | 8.17864 | true | 32 | 8.23977 | 8 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp2_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp2_cp1_ep8 | 0 | contiguous | 2.41439 | true | 104 | 2.45721 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep8 | 0 | contiguous | 19.2121 | true | 104 | 19.2722 | 8 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep16 | 0 | contiguous | 6.09844 | true | 64 | 14.9422 | 8 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp8_ep1 | 0 | contiguous | 1.283 | true | 64 | 7.81895 | 1 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep16 | 0 | contiguous | 10.4918 | true | 208 | 10.5484 | 8 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp8_ep1 | 0 | contiguous | 2.03807 | true | 208 | 2.09191 | 1 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | round_robin_nodes | 1.61966 | true | 64 | 1.73092 | 2 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | round_robin_nodes | 3.66056 | true | 208 | 3.69972 | 2 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep16 | 0 | contiguous | 8.2918 | true | 64 | 8.36457 | 16 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep16 | 0 | contiguous | 4.11905 | true | 64 | 4.28354 | 8 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp2_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp2_ep16 | 0 | contiguous | 1.23671 | true | 64 | 14.315 | 2 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep8 | 0 | contiguous | 2.24208 | true | 32 | 7.85945 | 2 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep16 | 0 | contiguous | 19.602 | true | 208 | 19.6953 | 16 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep16 | 0 | contiguous | 9.64543 | true | 208 | 9.70054 | 8 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp2_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp2_ep16 | 0 | contiguous | 2.58957 | true | 208 | 2.62881 | 2 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep8 | 0 | contiguous | 5.15765 | true | 104 | 5.19032 | 2 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp2_cp1_ep8__node_reversed__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp2_cp1_ep8 | 0 | node_reversed | 1.12607 | true | 32 | 1.16611 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp2_cp1_ep8__node_reversed__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp2_cp1_ep8 | 0 | node_reversed | 2.44578 | true | 104 | 2.48045 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep8__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep8 | 0 | shuffled | 3.22844 | true | 32 | 16.1135 | 2 | true | true | true | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep8__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep8 | 0 | shuffled | 5.23427 | true | 104 | 5.25452 | 2 | true | true | true | true |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep8__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep8 | 0 | round_robin_nodes | 2.23905 | true | 32 | 3.1917 | 2 | false | true | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep8__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep8 | 0 | round_robin_nodes | 5.19028 | true | 104 | 5.21257 | 2 | false | true | false | true |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp8_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp2_cp1_ep1 | 1939 | contiguous | 1.14671 | false | 32 | 1.19282 | 1 | false | false | true | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__round_robin_nodes__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 2931 | round_robin_nodes | 1.09675 | false | 64 | 1.14295 | 2 | false | false | false | true |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp8_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp2_cp1_ep1 | 2381 | contiguous | 1.151 | false | 32 | 1.1912 | 1 | false | false | true | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__round_robin_nodes__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 2692 | round_robin_nodes | 1.47047 | false | 64 | 1.51505 | 2 | true | false | false | false |

## manifest.stage_map_vs_977_93_layers (3 rows)

Same in every row: equal=false

| pp |
|---|
| 2 |
| 4 |
| 8 |

## rejected_layouts (15 rows)

Same in every row: result=rejected

| code | fixture | placement | reason | tp_transport | layout.cp | layout.ep | layout.pp | layout.pp_policy | layout.sp | layout.tp |
|---|---|---|---|---|---|---|---|---|---|---|
| tp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [tp_unsupported] tp=3 not in (1, 2, 4, 8) | auto | 1 | 1 | 1 | auto | 1 | 3 |
| tp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [tp_unsupported] tp=16 not in (1, 2, 4, 8) | auto | 1 | 1 | 1 | auto | 1 | 16 |
| ep_unsupported | k31_4layer_kda_dsa_moe | contiguous | [ep_unsupported] ep=64 not in (1, 2, 4, 8, 16, 32) | auto | 1 | 64 | 1 | auto | 1 | 1 |
| ep_unsupported | k31_4layer_kda_dsa_moe | contiguous | [ep_unsupported] ep=3 not in (1, 2, 4, 8, 16, 32) | auto | 1 | 3 | 1 | auto | 1 | 1 |
| cp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [cp_unsupported] cp=16 not in (1, 2, 4, 8) | auto | 16 | 1 | 1 | auto | 1 | 1 |
| cp_unsupported | k31_4layer_kda_dsa_moe | contiguous | [cp_unsupported] cp=3 not in (1, 2, 4, 8) | auto | 3 | 1 | 1 | auto | 1 | 1 |
| pp_exceeds_layers | k31_4layer_kda_dsa_moe | contiguous | [pp_exceeds_layers] pp=8 > 4 layers | auto | 1 | 1 | 8 | auto | 1 | 1 |
| pp_block_aligned_refused | k31_4layer_kda_dsa_moe | contiguous | [pp_block_aligned_refused] K3 has 1 attention-residual blocks, so it cannot be split in... | auto | 1 | 1 | 2 | block_aligned | 1 | 1 |
| ep_spans_pp_stages | k31_4layer_kda_dsa_moe | contiguous | [ep_spans_pp_stages] ep=16 does not divide the 8 ranks of a pipeline stage | auto | 1 | 16 | 2 | auto | 1 | 1 |
| sp_with_routed_experts_not_composed | k31_4layer_kda_dsa_moe | contiguous | [sp_with_routed_experts_not_composed] item 35's SP chain has no routed-expert term; its... | auto | 1 | 1 | 1 | auto | 2 | 2 |
| sp_must_equal_tp | k31_4layer_kda_dsa | contiguous | [sp_must_equal_tp] item 35 runs SP on the TP group (sp = tp) | auto | 1 | 1 | 1 | auto | 2 | 4 |
| sp_with_cp_not_qualified | k31_4layer_kda_dsa | contiguous | [sp_with_cp_not_qualified] item 35 fails SP x CP closed: #976 provides CP kernels, not ... | auto | 2 | 1 | 1 | auto | 2 | 2 |
| ep_without_routed_experts | k31_4layer_kda_dsa | contiguous | [ep_without_routed_experts] fixture k31_4layer_kda_dsa has no routed experts | auto | 1 | 2 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 16 not divisible by tp*pp*cp=32 | auto | 1 | 1 | 4 | auto | 1 | 8 |
| tp_ipc_tree_spans_nodes | k31_4layer_kda_dsa_moe | round_robin_nodes | [tp_ipc_tree_spans_nodes] the CUDA-IPC fixed tree needs every TP rank on one node; use ... | ipc | 1 | 1 | 1 | auto | 1 | 8 |
