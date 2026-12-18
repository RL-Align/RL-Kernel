# results-h100-sm90-1node.json

Data table for the charts `multinode-consistency.png`, `multinode-controls.png`, `multinode-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| kernel_profile.dsa | sm90_strict |
| kernel_profile.experts | sm90mx |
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
| manifest.kernel_profile.dsa | sm90_strict |
| manifest.kernel_profile.experts | sm90mx |
| manifest.kernels.attn_res | rlk_k31_attn_res_cuda_v1 |
| manifest.kernels.cp_topk_merge | rlk_k31_cp_exact_topk_merge |
| manifest.kernels.cp_zigzag_map | rlk_k31_cp_zigzag_index_map |
| manifest.kernels.cublas | native_cublas_linear |
| manifest.kernels.det_gemm_tree | rlk_k31_det_gemm_midpoint_ktree |
| manifest.kernels.dsa | rlk_k31_dsa_sm90_strict(#956 gated_mla + #957 indexer; latent FP32 masked softmax; fuse... |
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
| manifest.kernels.routed_experts | rlk_cuda_strict_p5_sm90_fused_mlp (DSv4 clamp-SwiGLU stand-in) |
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
| total_seconds | 48.246 |
| world_size | 4 |

## cells (40 rows)

Same in every row: chain=item37; layout.pp_policy=auto; layout.sp=1

| bitwise_equal_all | case | cell_id | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | status | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 22.57 | contiguous | 4.87668 | ran | true | 16 | 6.02459 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 19.04 | contiguous | 2.25232 | ran | true | 52 | 4.63384 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 | 0 | 19.02 | contiguous | 0.755254 | ran | true | 16 | 0.86361 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 19.46 | contiguous | 0.88003 | ran | true | 16 | 1.03842 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 0 | 20.54 | contiguous | 0.927575 | ran | true | 8 | 0.952297 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp4_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp4_cp1_ep1 | 0 | 20.54 | contiguous | 1.01496 | ran | true | 4 | 1.03517 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 0 | 20.29 | contiguous | 0.671484 | ran | true | 16 | 0.706265 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 20.22 | contiguous | 0.486251 | ran | true | 16 | 0.517458 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep2__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep2 | 0 | 21.51 | contiguous | 0.943428 | ran | true | 16 | 1.00281 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep4 | 0 | 21.2 | contiguous | 1.58926 | ran | true | 16 | 1.64974 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep1 | 0 | 20.43 | contiguous | 1.28919 | ran | true | 52 | 1.34333 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 20.12 | contiguous | 0.830506 | ran | true | 52 | 0.883149 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep1 | 0 | 21.2 | contiguous | 2.21383 | ran | true | 26 | 2.23629 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp4_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp4_cp1_ep1 | 0 | 21.2 | contiguous | 2.22401 | ran | true | 13 | 2.25649 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep1 | 0 | 20.95 | contiguous | 1.52939 | ran | true | 52 | 1.57336 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 20.87 | contiguous | 1.18986 | ran | true | 52 | 1.23397 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep2__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep2 | 0 | 21.2 | contiguous | 2.21526 | ran | true | 52 | 2.28636 | 4 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep4 | 0 | 21.2 | contiguous | 2.17429 | ran | true | 52 | 2.2482 | 4 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | contiguous | 0.441031 | ran | true | 8 | 0.460711 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 20.32 | contiguous | 0.58382 | ran | true | 16 | 0.711506 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp2_ep2__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp2_ep2 | 0 | 20.94 | contiguous | 0.517704 | ran | true | 8 | 0.537551 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep4 | 0 | 20.43 | contiguous | 0.432952 | ran | true | 16 | 0.467071 | 2 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | contiguous | 1.25065 | ran | true | 26 | 1.26455 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 20.33 | contiguous | 0.891632 | ran | true | 52 | 0.933771 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp2_ep2__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp2_ep2 | 0 | 20.94 | contiguous | 1.49183 | ran | true | 26 | 1.5065 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp1_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp1_ep4 | 0 | 20.43 | contiguous | 1.21658 | ran | true | 52 | 1.26847 | 2 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__reverse_local__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 20.32 | reverse_local | 0.305452 | ran | true | 16 | 0.332187 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__reverse_local__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | reverse_local | 0.443785 | ran | true | 8 | 0.462817 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__reverse_local__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 20.33 | reverse_local | 0.888123 | ran | true | 52 | 0.929479 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__reverse_local__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | reverse_local | 1.24258 | ran | true | 26 | 1.25638 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp2_ep4__shuffled__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp2_ep4 | 0 | 20.32 | shuffled | 0.305072 | ran | true | 16 | 0.335025 | 1 | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep2__shuffled__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | shuffled | 0.439623 | ran | true | 8 | 0.456963 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp2_ep4__shuffled__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp2_ep4 | 0 | 20.33 | shuffled | 0.887433 | ran | true | 52 | 0.932888 | 1 | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp1_ep2__shuffled__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp1_ep2 | 0 | 20.43 | shuffled | 1.24504 | ran | true | 26 | 1.25949 | 1 | false | false | false |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp2_pp2_cp1_ep1__contiguous__nc_fault_bitflip |  | k31_4layer_kda_dsa_moe | tp2_pp2_cp1_ep1 | 2018 | 20.43 | contiguous | 0.454092 | ran | false | 8 | 0.471628 | 1 | false | false | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__contiguous__nc_nccl_reduce |  | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 2917 | 20.12 | contiguous | 0.278837 | ran | false | 16 | 0.3086 | 1 | false | false | false |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep1__contiguous__nc_pp_wire_flip |  | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep1 | 2383 | 21.2 | contiguous | 0.785892 | ran | false | 8 | 0.810052 | 2 | false | false | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep1__contiguous__nc_cp_kda_zero_init |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep1 | 2130 | 20.95 | contiguous | 0.527774 | ran | false | 16 | 0.558352 | 2 | false | false | false |
|  | nc_layout_disagree | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__nc_layout_disagree |  | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 |  |  | contiguous |  | rejected | false |  | 0.00149907 |  |  |  |  |
| false | nc_dsa_oproj_bitflip | k31_4layer_kda_dsa_moe__tp2_pp1_cp1_ep1__contiguous__nc_dsa_oproj_bitflip |  | k31_4layer_kda_dsa_moe | tp2_pp1_cp1_ep1 | 37 | 20.43 | contiguous | 0.449445 | ran | false | 16 | 0.485589 | 2 | false | false | false |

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
