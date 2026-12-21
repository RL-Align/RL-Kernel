# results-h100-ffn3072-2node.json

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
| reference_source | N1 |
| routed_ffn_override | null |
| total_seconds | 93.5917 |
| world_size | 8 |

## cells (45 rows)

Same in every row: info.nodes=2; info.world=8; layout.pp_policy=auto; status=ran

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 4.01767 | true | 32 | 6.62135 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 7.45203 | true | 104 | 15.0652 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 0.561009 | true | 32 | 1.23765 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 1.32219 | true | 104 | 2.8292 | 8 | false | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 58.81 | contiguous | 0.562184 | true | 32 | 0.629574 | 8 | false | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 58.81 | contiguous | 1.31954 | true | 104 | 1.40056 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | 56.65 | contiguous | 0.406693 | true | 32 | 1.066 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | 57.54 | contiguous | 0.684941 | true | 32 | 0.715507 | 1 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep8 | 0 | 58.65 | contiguous | 2.45929 | true | 32 | 2.53823 | 8 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | 56.65 | contiguous | 1.39161 | true | 104 | 1.44138 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | 57.54 | contiguous | 1.78879 | true | 104 | 1.83192 | 1 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep8 | 0 | 58.65 | contiguous | 8.11426 | true | 104 | 8.21266 | 8 | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 56.49 | round_robin_nodes | 0.622984 | true | 32 | 1.0619 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 57.7 | round_robin_nodes | 0.79229 | true | 32 | 0.819438 | 2 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 56.49 | round_robin_nodes | 2.2141 | true | 104 | 2.25645 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 57.7 | round_robin_nodes | 2.52384 | true | 104 | 2.56765 | 2 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 57.06 | contiguous | 2.26225 | true | 16 | 4.33387 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep4 | 0 | 59.4 | contiguous | 2.13677 | true | 16 | 2.22976 | 4 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep8 | 0 | 58.77 | contiguous | 1.21675 | true | 32 | 1.80756 | 4 | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp4_ep1 | 0 | 57.99 | contiguous | 0.551716 | true | 32 | 0.994939 | 1 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 57.81 | contiguous | 2.08612 | true | 52 | 2.11274 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep4 | 0 | 60.15 | contiguous | 7.63965 | true | 52 | 7.69739 | 4 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep8 | 0 | 59.52 | contiguous | 4.32157 | true | 104 | 4.39348 | 4 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp4_ep1 | 0 | 57.99 | contiguous | 1.45216 | true | 104 | 1.49633 | 1 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 58.19 | contiguous | 0.643484 | true | 16 | 1.25742 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 58.19 | contiguous | 2.21219 | true | 52 | 2.24205 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__node_reversed__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 57.81 | node_reversed | 0.59813 | true | 16 | 0.630933 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__node_reversed__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 57.81 | node_reversed | 2.08108 | true | 52 | 2.10916 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 58.94 | shuffled | 0.674916 | true | 16 | 1.01972 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 58.94 | shuffled | 2.20849 | true | 52 | 2.23971 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 58.94 | round_robin_nodes | 0.76238 | true | 16 | 1.16871 | 1 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 58.94 | round_robin_nodes | 2.29478 | true | 52 | 2.31021 | 1 | false | true | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | 58.51 | contiguous | 0.188565 | true | 16 | 0.227561 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | 58.01 | contiguous | 0.130375 | true | 32 | 0.156667 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | 58.51 | contiguous | 0.432538 | true | 52 | 0.457925 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | 58.01 | contiguous | 0.345351 | true | 104 | 0.387947 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 58.51 | round_robin_nodes | 0.185929 | true | 32 | 0.214854 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 58.51 | round_robin_nodes | 0.463877 | true | 104 | 0.50613 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__node_reversed__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | 57.99 | node_reversed | 0.182713 | true | 16 | 0.211358 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__node_reversed__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | 58.2 | node_reversed | 0.422548 | true | 52 | 0.444608 | 1 | false | false | true |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 2039 | 58.56 | contiguous | 0.604891 | false | 16 | 0.644091 | 1 | false | false | true |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 2922 | 58.19 | contiguous | 0.356984 | false | 32 | 0.385814 | 1 | false | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 2385 | 58.56 | contiguous | 0.604219 | false | 16 | 0.643232 | 1 | false | false | true |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 2504 | 59.95 | round_robin_nodes | 0.712993 | false | 32 | 0.744387 | 2 | true | false | false |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 58.51 | round_robin_nodes | 0.188981 | false | 32 | 0.216362 | 2 | false | false | false |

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
| ep_spans_pp_stages | k31_4layer_kda_dsa_moe | contiguous | [ep_spans_pp_stages] ep=8 does not divide the 4 ranks of a pipeline stage | auto | 1 | 8 | 2 | auto | 1 | 1 |
| sp_with_routed_experts_not_composed | k31_4layer_kda_dsa_moe | contiguous | [sp_with_routed_experts_not_composed] item 35's SP chain has no routed-expert term; its... | auto | 1 | 1 | 1 | auto | 2 | 2 |
| sp_must_equal_tp | k31_4layer_kda_dsa | contiguous | [sp_must_equal_tp] item 35 runs SP on the TP group (sp = tp) | auto | 1 | 1 | 1 | auto | 2 | 4 |
| sp_with_cp_not_qualified | k31_4layer_kda_dsa | contiguous | [sp_with_cp_not_qualified] item 35 fails SP x CP closed: #976 provides CP kernels, not ... | auto | 2 | 1 | 1 | auto | 2 | 2 |
| ep_without_routed_experts | k31_4layer_kda_dsa | contiguous | [ep_without_routed_experts] fixture k31_4layer_kda_dsa has no routed experts | auto | 1 | 2 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 8 not divisible by tp*pp*cp=32 | auto | 1 | 1 | 4 | auto | 1 | 8 |
| tp_ipc_tree_spans_nodes | k31_4layer_kda_dsa_moe | round_robin_nodes | [tp_ipc_tree_spans_nodes] the CUDA-IPC fixed tree needs every TP rank on one node; use ... | ipc | 1 | 1 | 1 | auto | 1 | 8 |
