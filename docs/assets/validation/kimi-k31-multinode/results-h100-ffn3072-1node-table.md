# results-h100-ffn3072-1node.json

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
| routed_ffn_override | null |
| total_seconds | 129.511 |
| world_size | 4 |

## cells (54 rows)

Same in every row: layout.pp_policy=auto

| bitwise_equal_all | case | cell_id | chain | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | status | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 4.01811 | ran | true | 16 | 6.38054 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 7.45862 | ran | true | 52 | 15.0764 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 0.563488 | ran | true | 16 | 1.21873 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 58.65 | contiguous | 1.32682 | ran | true | 52 | 2.76202 | 4 | false | false |
| true | item35_tp1_reference | k31_4layer_kda_dsa__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_4layer_kda_dsa | tp1_pp1_cp1_ep1 | 0 | 58.81 | contiguous | 0.565561 | ran | true | 16 | 0.617693 | 4 | false | false |
| true | item35_tp1_reference | k31_13layer_attnres_boundary__tp1_pp1_cp1_ep1__contiguous__item35_tp1_reference | item35 | null | k31_13layer_attnres_boundary | tp1_pp1_cp1_ep1 | 0 | 58.81 | contiguous | 1.32891 | ran | true | 52 | 1.38538 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 | 0 | 57.84 | contiguous | 1.23177 | ran | true | 16 | 1.33411 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 57.81 | contiguous | 1.00844 | ran | true | 16 | 1.16159 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 0 | 60.15 | contiguous | 2.24898 | ran | true | 8 | 2.28107 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp4_cp1_ep1 | 0 | 60.15 | contiguous | 2.29801 | ran | true | 4 | 2.31973 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 0 | 59.52 | contiguous | 1.31157 | ran | true | 16 | 1.34556 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 59.2 | contiguous | 0.771968 | ran | true | 16 | 0.799018 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep2 | 0 | 60.15 | contiguous | 2.26245 | ran | true | 16 | 2.32121 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep4 | 0 | 60.15 | contiguous | 2.97081 | ran | true | 16 | 3.03823 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep1 | 0 | 58.59 | contiguous | 3.91399 | ran | true | 52 | 3.9585 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 57.81 | contiguous | 2.11599 | ran | true | 52 | 2.15893 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep1 | 0 | 60.15 | contiguous | 7.42707 | ran | true | 26 | 7.45056 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp4_cp1_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp4_cp1_ep1 | 0 | 60.15 | contiguous | 7.46325 | ran | true | 13 | 7.49431 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep1 | 0 | 59.52 | contiguous | 4.11013 | ran | true | 52 | 4.16062 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 59.2 | contiguous | 2.41001 | ran | true | 52 | 2.45435 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep2 | 0 | 60.15 | contiguous | 7.53583 | ran | true | 52 | 7.67094 | 4 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep4 | 0 | 60.15 | contiguous | 7.69514 | ran | true | 52 | 7.78109 | 4 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | contiguous | 1.08288 | ran | true | 8 | 1.10716 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | contiguous | 0.90673 | ran | true | 16 | 1.03072 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp2_ep2 | 0 | 59.52 | contiguous | 1.15401 | ran | true | 8 | 1.17923 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep4 | 0 | 58.59 | contiguous | 1.10651 | ran | true | 16 | 1.14144 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | contiguous | 3.88009 | ran | true | 26 | 3.89631 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | contiguous | 2.19949 | ran | true | 52 | 2.24362 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp2_ep2__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp2_ep2 | 0 | 59.52 | contiguous | 4.09004 | ran | true | 26 | 4.10737 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep4__contiguous__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep4 | 0 | 58.59 | contiguous | 3.92824 | ran | true | 52 | 3.98187 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | reverse_local | 0.627045 | ran | true | 16 | 0.65355 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__reverse_local__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | reverse_local | 1.08331 | ran | true | 8 | 1.11196 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | reverse_local | 2.18972 | ran | true | 52 | 2.23199 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__reverse_local__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | reverse_local | 3.8902 | ran | true | 26 | 3.90652 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | shuffled | 0.631643 | ran | true | 16 | 0.657621 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__shuffled__strict | item37 | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | shuffled | 1.08588 | ran | true | 8 | 1.11032 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 58.19 | shuffled | 2.19753 | ran | true | 52 | 2.24131 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__shuffled__strict | item37 | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 58.59 | shuffled | 3.87748 | ran | true | 26 | 3.89377 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp1_cp1_ep1_sp2 | 0 | 58.62 | contiguous | 0.306995 | ran | true | 16 | 0.339346 | 2 | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 57.76 | contiguous | 0.175845 | ran | true | 16 | 0.199609 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp2_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp2_cp1_ep1_sp2 | 0 | 58.62 | contiguous | 0.303794 | ran | true | 8 | 0.327198 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp1_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp1_cp1_ep1_sp2 | 0 | 58.62 | contiguous | 0.72312 | ran | true | 52 | 0.77042 | 2 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 57.76 | contiguous | 0.416948 | ran | true | 52 | 0.457842 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp2_cp1_ep1_sp2__contiguous__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp2_cp1_ep1_sp2 | 0 | 58.62 | contiguous | 0.723392 | ran | true | 26 | 0.737231 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 57.76 | reverse_local | 0.176462 | ran | true | 16 | 0.201096 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp4_pp1_cp1_ep1_sp4__reverse_local__strict | item35 | null | k31_13layer_attnres_boundary | tp4_pp1_cp1_ep1_sp4 | 0 | 57.76 | reverse_local | 0.420537 | ran | true | 52 | 0.46129 | 1 | false | false |
| true | strict | k31_4layer_kda_dsa__tp2_pp2_cp1_ep1_sp2__shuffled__strict | item35 | null | k31_4layer_kda_dsa | tp2_pp2_cp1_ep1_sp2 | 0 | 58.62 | shuffled | 0.303513 | ran | true | 8 | 0.327301 | 1 | false | false |
| true | strict | k31_13layer_attnres_boundary__tp2_pp2_cp1_ep1_sp2__shuffled__strict | item35 | null | k31_13layer_attnres_boundary | tp2_pp2_cp1_ep1_sp2 | 0 | 58.62 | shuffled | 0.722099 | ran | true | 26 | 0.736254 | 1 | false | false |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep1__contiguous__nc_fault_bitflip | item37 |  | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep1 | 2340 | 58.59 | contiguous | 1.09122 | ran | false | 8 | 1.11628 | 1 | false | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__nc_nccl_reduce | item37 |  | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 2927 | 57.81 | contiguous | 0.596989 | ran | false | 16 | 0.623894 | 1 | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__nc_pp_wire_flip | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 2385 | 60.15 | contiguous | 2.09672 | ran | false | 8 | 2.12837 | 2 | false | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__nc_cp_kda_zero_init | item37 |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 2146 | 59.52 | contiguous | 1.16841 | ran | false | 16 | 1.2025 | 2 | false | false |
|  | nc_layout_disagree | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__nc_layout_disagree | item37 |  | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 |  |  | contiguous |  | rejected | false |  | 0.00149758 |  |  |  |
| false | nc_sp_fault_rs_row | k31_4layer_kda_dsa__tp4_pp1_cp1_ep1_sp4__contiguous__nc_sp_fault_rs_row | item35 |  | k31_4layer_kda_dsa | tp4_pp1_cp1_ep1_sp4 | 0 | 57.76 | contiguous | 0.178041 | ran | false | 16 | 0.202182 | 1 | false | false |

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
