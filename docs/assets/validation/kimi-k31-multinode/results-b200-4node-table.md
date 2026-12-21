# results-b200-4node.json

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
| nodes | 4 |
| total_seconds | 341.684 |
| world_size | 32 |

## cells (31 rows)

Same in every row: info.nodes=4; info.world=32; layout.pp_policy=auto; status=ran

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | placement | seconds_median | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp | info.inter_node.tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 9.29041 | true | 128 | 18.3061 | 32 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | contiguous | 18.9027 | true | 416 | 37.9826 | 32 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.18976 | true | 128 | 14.5989 | 32 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 15.2692 | true | 416 | 30.7548 | 32 | false | false | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | contiguous | 7.18813 | true | 128 | 7.25055 | 32 | false | false | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | contiguous | 15.2668 | true | 416 | 15.3604 | 32 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp4_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp4_cp1_ep1_sp8 | 0 | contiguous | 28.8245 | true | 32 | 42.6156 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary__tp8_pp4_cp1_ep1_sp8__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp4_cp1_ep1_sp8 | 0 | contiguous | 2.05843 | true | 104 | 2.09888 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa__tp8_pp2_cp1_ep1_sp8__round_robin_nodes__strict | item35 | null | k31_4layer_kda_dsa | tp8_pp2_cp1_ep1_sp8 | 0 | round_robin_nodes | 1.47113 | true | 64 | 8.35656 | 2 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary__tp8_pp2_cp1_ep1_sp8__round_robin_nodes__strict | item35 | null | k31_13layer_attnres_boundary | tp8_pp2_cp1_ep1_sp8 | 0 | round_robin_nodes | 1.87158 | true | 208 | 1.8878 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa__tp4_pp4_cp1_ep1_sp4__shuffled__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp4_cp1_ep1_sp4 | 0 | shuffled | 2.3066 | true | 32 | 8.16935 | 2 | false | false | true | true |
| true | strict | k31_13layer_attnres_boundary__tp4_pp4_cp1_ep1_sp4__shuffled__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp4_cp1_ep1_sp4 | 0 | shuffled | 3.51558 | true | 104 | 3.53458 | 2 | false | false | true | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep32__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep32 | 0 | contiguous | 11.0778 | true | 128 | 16.011 | 32 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp4_ep32__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp4_ep32 | 0 | contiguous | 1.50813 | true | 128 | 26.763 | 4 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp4_cp1_ep8__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp4_cp1_ep8 | 0 | contiguous | 1.43734 | true | 32 | 1.47774 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp2_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp2_ep16 | 0 | contiguous | 4.6356 | true | 64 | 38.3564 | 2 | false | true | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep32__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep32 | 0 | contiguous | 20.1069 | true | 416 | 20.3132 | 32 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp4_ep32__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp4_ep32 | 0 | contiguous | 3.17354 | true | 416 | 3.21658 | 4 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp4_cp1_ep8__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp4_cp1_ep8 | 0 | contiguous | 2.66088 | true | 104 | 2.70381 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp2_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp2_ep16 | 0 | contiguous | 2.6662 | true | 208 | 2.70775 | 2 | false | true | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp2_cp2_ep16__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp2_cp2_ep16 | 0 | contiguous | 0.831449 | true | 64 | 3.20013 | 1 | true | true | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp2_cp2_ep16__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp2_cp2_ep16 | 0 | contiguous | 1.59953 | true | 208 | 1.64313 | 1 | true | true | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | round_robin_nodes | 1.13719 | true | 128 | 1.16237 | 4 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__round_robin_nodes__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | round_robin_nodes | 1.60838 | true | 128 | 1.64575 | 4 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | round_robin_nodes | 2.51985 | true | 416 | 2.59237 | 4 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__round_robin_nodes__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | round_robin_nodes | 3.65456 | true | 416 | 3.76136 | 4 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp4_cp1_ep8__node_reversed__strict | item37 | null | k31_4layer_kda_dsa_moe | tp8_pp4_cp1_ep8 | 0 | node_reversed | 1.32542 | true | 32 | 1.37186 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp4_cp1_ep8__node_reversed__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp8_pp4_cp1_ep8 | 0 | node_reversed | 2.76392 | true | 104 | 2.82544 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp2_ep16__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp2_ep16 | 0 | shuffled | 3.55805 | true | 64 | 16.8786 | 2 | true | true | true | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp2_ep16__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp2_ep16 | 0 | shuffled | 2.70333 | true | 208 | 2.74017 | 2 | true | true | true | true |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp8_pp4_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp8_pp4_cp1_ep1 | 3 | contiguous | 1.33372 | false | 32 | 1.38119 | 1 | false | false | true | false |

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
| ep_spans_pp_stages | k31_4layer_kda_dsa_moe | contiguous | [ep_spans_pp_stages] ep=32 does not divide the 16 ranks of a pipeline stage | auto | 1 | 32 | 2 | auto | 1 | 1 |
| sp_with_routed_experts_not_composed | k31_4layer_kda_dsa_moe | contiguous | [sp_with_routed_experts_not_composed] item 35's SP chain has no routed-expert term; its... | auto | 1 | 1 | 1 | auto | 2 | 2 |
| sp_must_equal_tp | k31_4layer_kda_dsa | contiguous | [sp_must_equal_tp] item 35 runs SP on the TP group (sp = tp) | auto | 1 | 1 | 1 | auto | 2 | 4 |
| sp_with_cp_not_qualified | k31_4layer_kda_dsa | contiguous | [sp_with_cp_not_qualified] item 35 fails SP x CP closed: #976 provides CP kernels, not ... | auto | 2 | 1 | 1 | auto | 2 | 2 |
| ep_without_routed_experts | k31_4layer_kda_dsa | contiguous | [ep_without_routed_experts] fixture k31_4layer_kda_dsa has no routed experts | auto | 1 | 2 | 1 | auto | 1 | 1 |
| world_not_divisible | k31_4layer_kda_dsa_moe | contiguous | [world_not_divisible] world 32 not divisible by tp*pp*cp=64 | auto | 1 | 1 | 8 | auto | 1 | 8 |
| tp_ipc_tree_spans_nodes | k31_4layer_kda_dsa_moe | round_robin_nodes | [tp_ipc_tree_spans_nodes] the CUDA-IPC fixed tree needs every TP rank on one node; use ... | ipc | 1 | 1 | 1 | auto | 1 | 8 |
