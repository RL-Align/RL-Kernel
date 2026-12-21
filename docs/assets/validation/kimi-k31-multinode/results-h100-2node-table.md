# results-h100-2node.json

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
| nodes | 2 |
| reference_source | M1 |
| routed_ffn_override | 1024 |
| total_seconds | 58.3805 |
| world_size | 8 |

## cells (45 rows)

Same in every row: info.nodes=2; info.world=8; layout.pp_policy=auto; status=ran

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 2.22416 | true | 32 | 3.9989 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 3.61608 | true | 104 | 7.39635 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 0.55665 | true | 32 | 1.22414 | 8 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 21.9 | contiguous | 1.31315 | true | 104 | 2.77148 | 8 | false | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 22.06 | contiguous | 0.560187 | true | 32 | 0.635096 | 8 | false | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 22.06 | contiguous | 1.31026 | true | 104 | 1.39639 | 8 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | 19.9 | contiguous | 0.256905 | true | 32 | 0.910207 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | 20.79 | contiguous | 0.531376 | true | 32 | 0.561241 | 1 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep8 | 0 | 21.9 | contiguous | 1.42774 | true | 32 | 1.50419 | 8 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | 19.9 | contiguous | 0.797022 | true | 104 | 0.847755 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | 20.79 | contiguous | 1.20539 | true | 104 | 1.25986 | 1 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep8 | 0 | 21.9 | contiguous | 4.07939 | true | 104 | 4.17695 | 8 | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 19.74 | round_robin_nodes | 0.35784 | true | 32 | 0.754971 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 20.95 | round_robin_nodes | 0.521218 | true | 32 | 0.552907 | 2 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 19.74 | round_robin_nodes | 1.13932 | true | 104 | 1.18843 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 20.95 | round_robin_nodes | 1.41653 | true | 104 | 1.46133 | 2 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 20.31 | contiguous | 1.98186 | true | 16 | 3.99194 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep4 | 0 | 22.65 | contiguous | 1.16291 | true | 16 | 1.2318 | 4 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep8 | 0 | 22.02 | contiguous | 0.7041 | true | 32 | 1.28772 | 4 | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp4_ep1 | 0 | 21.24 | contiguous | 0.396446 | true | 32 | 0.807512 | 1 | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 21.06 | contiguous | 1.07411 | true | 52 | 1.10125 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep4 | 0 | 23.4 | contiguous | 3.72003 | true | 52 | 3.80322 | 4 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep8 | 0 | 22.77 | contiguous | 2.29081 | true | 104 | 2.36065 | 4 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp4_ep1 | 0 | 21.24 | contiguous | 0.848146 | true | 104 | 0.896533 | 1 | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 21.44 | contiguous | 0.387276 | true | 16 | 1.00475 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 21.44 | contiguous | 1.19208 | true | 52 | 1.22228 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__node_reversed__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 21.06 | node_reversed | 0.343717 | true | 16 | 0.381245 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__node_reversed__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 21.06 | node_reversed | 1.06524 | true | 52 | 1.09297 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 22.19 | shuffled | 0.417411 | true | 16 | 0.754301 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 22.19 | shuffled | 1.18822 | true | 52 | 1.21643 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 22.19 | round_robin_nodes | 0.508179 | true | 16 | 0.984004 | 1 | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 22.19 | round_robin_nodes | 1.28251 | true | 52 | 1.29937 | 1 | false | true | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | 21.76 | contiguous | 0.186003 | true | 16 | 0.225146 | 1 | false | false | true |
| true | strict | k31_4layer_kda_dsa__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp1_cp1_ep1_sp8 | 0 | 21.26 | contiguous | 0.136666 | true | 32 | 0.165493 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | 21.76 | contiguous | 0.425704 | true | 52 | 0.452585 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp8_pp1_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp1_cp1_ep1_sp8 | 0 | 21.26 | contiguous | 0.349991 | true | 104 | 0.392302 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 21.76 | round_robin_nodes | 0.184733 | true | 32 | 0.215983 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 21.76 | round_robin_nodes | 0.462915 | true | 104 | 0.503575 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp2_cp1_ep1_sp4__node_reversed__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp2_cp1_ep1_sp4 | 0 | 21.24 | node_reversed | 0.183636 | true | 16 | 0.212331 | 1 | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp4_pp2_cp1_ep1_sp4__node_reversed__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp2_cp1_ep1_sp4 | 0 | 21.45 | node_reversed | 0.421434 | true | 52 | 0.443104 | 1 | false | false | true |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 240 | 21.81 | contiguous | 0.336605 | false | 16 | 0.375195 | 1 | false | false | true |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 2910 | 21.42 | contiguous | 0.209226 | false | 32 | 0.239344 | 1 | false | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 2375 | 21.81 | contiguous | 0.335818 | false | 16 | 0.373912 | 1 | false | false | true |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 2513 | 23.2 | round_robin_nodes | 0.448606 | false | 32 | 0.477525 | 2 | true | false | false |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__round_robin_nodes__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 21.76 | round_robin_nodes | 0.188678 | false | 32 | 0.215416 | 2 | false | false | false |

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
