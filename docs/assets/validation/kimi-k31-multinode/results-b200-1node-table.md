# results-b200-1node.json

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
| nodes | 1 |
| total_seconds | 511.515 |
| world_size | 8 |

## cells (75 rows)

Same in every row: layout.pp_policy=auto

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | placement | seconds_median | status | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 9.34093 | ran | true | 32 | 17.5595 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 18.5921 | ran | true | 104 | 37.3506 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.0391 | ran | true | 32 | 14.173 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 14.9534 | ran | true | 104 | 30.0187 | 8 | false | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.04218 | ran | true | 32 | 7.08355 | 8 | false | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 14.9484 | ran | true | 104 | 15.0094 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp1_cp1_ep1_sp2 | 0 | contiguous | 4.33899 | ran | true | 32 | 6.70755 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | contiguous | 4.59507 | ran | true | 32 | 7.491 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | contiguous | 8.61751 | ran | true | 32 | 12.1218 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | contiguous | 2.16886 | ran | true | 16 | 2.18743 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp4_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp4_cp1_ep1_sp2 | 0 | contiguous | 4.27195 | ran | true | 8 | 4.29113 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp1_cp1_ep1_sp2 | 0 | contiguous | 7.26438 | ran | true | 104 | 7.31286 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | contiguous | 3.43081 | ran | true | 104 | 3.54464 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | contiguous | 1.8866 | ran | true | 104 | 1.9221 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | contiguous | 3.42158 | ran | true | 52 | 3.4388 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp4_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp4_cp1_ep1_sp2 | 0 | contiguous | 7.27141 | ran | true | 26 | 7.2938 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__reverse_local__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | reverse_local | 0.925443 | ran | true | 32 | 0.96121 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | reverse_local | 2.13574 | ran | true | 16 | 2.16007 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__reverse_local__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | reverse_local | 1.95302 | ran | true | 104 | 2.01234 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | reverse_local | 3.46761 | ran | true | 52 | 3.48733 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__shuffled__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | shuffled | 0.908556 | ran | true | 32 | 0.94306 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__shuffled__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | shuffled | 1.69582 | ran | true | 16 | 1.71533 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__shuffled__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | shuffled | 1.96431 | ran | true | 104 | 1.99761 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__shuffled__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | shuffled | 3.41015 | ran | true | 52 | 3.42773 | 1 | false | false | false |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__contiguous__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | contiguous | 0.925114 | ran | false | 32 | 0.962182 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 | 0 | contiguous | 3.94748 | ran | true | 32 | 4.04149 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | contiguous | 1.96445 | ran | true | 32 | 1.99647 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | contiguous | 1.09381 | ran | true | 32 | 1.13273 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep1 | 0 | contiguous | 9.14782 | ran | true | 104 | 9.19107 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | contiguous | 4.37456 | ran | true | 104 | 4.4136 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | contiguous | 2.39245 | ran | true | 104 | 2.43231 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 0 | contiguous | 7.95661 | ran | true | 16 | 7.98102 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp4_cp1_ep1 | 0 | contiguous | 7.97088 | ran | true | 8 | 7.99857 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep1 | 0 | contiguous | 18.5801 | ran | true | 52 | 18.6026 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp4_cp1_ep1 | 0 | contiguous | 18.6093 | ran | true | 26 | 18.6349 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp8_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp8_cp1_ep1 | 0 | contiguous | 19.5305 | ran | true | 13 | 19.5485 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 0 | contiguous | 4.82507 | ran | true | 32 | 4.86344 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | contiguous | 2.61528 | ran | true | 32 | 2.6501 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | contiguous | 1.55308 | ran | true | 32 | 1.59541 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep1 | 0 | contiguous | 9.97726 | ran | true | 104 | 10.0213 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | contiguous | 5.6694 | ran | true | 104 | 5.709 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | contiguous | 3.53354 | ran | true | 104 | 3.59772 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep2 | 0 | contiguous | 7.98234 | ran | true | 32 | 8.04662 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep4 | 0 | contiguous | 8.01495 | ran | true | 32 | 8.0823 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep8 | 0 | contiguous | 8.06596 | ran | true | 32 | 8.13484 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep2 | 0 | contiguous | 18.6537 | ran | true | 104 | 18.7659 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep4 | 0 | contiguous | 18.7937 | ran | true | 104 | 18.8828 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep8 | 0 | contiguous | 18.9358 | ran | true | 104 | 19.0201 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep4 | 0 | contiguous | 3.97691 | ran | true | 16 | 4.00133 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | contiguous | 2.67887 | ran | true | 32 | 5.57125 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep2 | 0 | contiguous | 2.15073 | ran | true | 16 | 2.17242 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | contiguous | 2.01468 | ran | true | 16 | 2.03925 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep8 | 0 | contiguous | 4.00428 | ran | true | 32 | 4.04666 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp2_ep4 | 0 | contiguous | 4.24944 | ran | true | 16 | 4.27814 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp2_ep8 | 0 | contiguous | 1.10508 | ran | true | 32 | 3.95262 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep4 | 0 | contiguous | 9.19067 | ran | true | 52 | 9.21278 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | contiguous | 5.02214 | ran | true | 104 | 5.06247 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep2 | 0 | contiguous | 4.9905 | ran | true | 52 | 5.01683 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | contiguous | 4.45416 | ran | true | 52 | 4.4707 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep8 | 0 | contiguous | 9.26725 | ran | true | 104 | 9.31934 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp2_ep4 | 0 | contiguous | 10.0527 | ran | true | 52 | 10.1007 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp2_ep8 | 0 | contiguous | 2.55587 | ran | true | 104 | 2.58835 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep2__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep2 | 0 | reverse_local | 2.13769 | ran | true | 16 | 2.15703 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp2_ep8__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp2_ep8 | 0 | reverse_local | 1.10178 | ran | true | 32 | 1.13322 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep2__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep2 | 0 | reverse_local | 4.99339 | ran | true | 52 | 5.01295 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp2_ep8__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp2_ep8 | 0 | reverse_local | 2.53955 | ran | true | 104 | 2.57729 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep2__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep2 | 0 | shuffled | 2.91332 | ran | true | 16 | 4.14132 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp2_ep8__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp2_ep8 | 0 | shuffled | 1.12862 | ran | true | 32 | 1.16474 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep2__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep2 | 0 | shuffled | 5.01199 | ran | true | 52 | 5.03436 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp2_ep8__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp2_ep8 | 0 | shuffled | 2.51716 | ran | true | 104 | 2.55698 | 1 | false | false | false |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 1265 | contiguous | 1.94604 | ran | false | 16 | 1.96654 | 1 | false | false | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 2929 | contiguous | 1.0861 | ran | false | 32 | 1.12312 | 1 | false | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 2381 | contiguous | 8.00489 | ran | false | 16 | 8.0338 | 4 | false | false | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 2147 | contiguous | 4.22202 | ran | false | 32 | 4.25414 | 4 | false | false | false |
|  | nc_layout_disagree | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__nc_layout_disagree | item37 |  | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 |  | contiguous |  | rejected | false |  | 0.00138212 |  |  |  |  |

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
| pp_exceeds_layers | k31_4layer_kda_dsa_moe | contiguous | [pp_exceeds_layers] pp=8 > 4 layers | 1 | 1 | 8 | auto | 1 | 1 |
| pp_block_aligned_refused | k31_4layer_kda_dsa_moe | contiguous | [pp_block_aligned_refused] K3 has 1 attention-residual blocks, so it cannot be split in... | 1 | 1 | 2 | block_aligned | 1 | 1 |
| ep_spans_pp_stages | k31_4layer_kda_dsa_moe | contiguous | [ep_spans_pp_stages] ep=8 does not divide the 4 ranks of a pipeline stage | 1 | 8 | 2 | auto | 1 | 1 |
| sp_with_routed_experts_not_composed | k31_4layer_kda_dsa_moe | contiguous | [sp_with_routed_experts_not_composed] item 35's SP chain has no routed-expert term; its... | 1 | 1 | 1 | auto | 2 | 2 |
| sp_must_equal_tp | k31_4layer_kda_dsa | contiguous | [sp_must_equal_tp] item 35 runs SP on the TP group (sp = tp) | 1 | 1 | 1 | auto | 2 | 4 |
| sp_with_cp_not_qualified | k31_4layer_kda_dsa | contiguous | [sp_with_cp_not_qualified] item 35 fails SP x CP closed: #976 provides CP kernels, not ... | 2 | 1 | 1 | auto | 2 | 2 |
| ep_without_routed_experts | k31_4layer_kda_dsa | contiguous | [ep_without_routed_experts] fixture k31_4layer_kda_dsa has no routed experts | 1 | 2 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 8 not divisible by tp*pp*cp=32 | 1 | 1 | 4 | auto | 1 | 8 |
| placement_needs_nodes | k31_4layer_kda_dsa_moe | round_robin_nodes | [placement_needs_nodes] round_robin_nodes needs >= 2 nodes | 1 | 1 | 1 | auto | 1 | 2 |
