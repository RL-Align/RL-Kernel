# results-h100-sm90-2node.json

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
| nodes | 2 |
| reference_source | S1 |
| routed_ffn_override | null |
| total_seconds | 42.3648 |
| world_size | 8 |

## cells (33 rows)

Same in every row: chain=item37; info.nodes=2; info.routed_ffn=3072; info.sp_rows_per_rank=null; info.world=8; layout.pp_policy=auto; layout.sp=1; provenance_checks.ep_rows_conserved=true; +1 more constant columns

| bitwise_equal_all | case | cell_id | first_drift | fixture | layout_name | max_logp_mismatch | peak_gib_max_rank | placement | seconds_median | strict | trace_events | wall_s | info.dp | info.inter_node.cp | info.inter_node.ep | info.inter_node.pp | info.inter_node.tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep1 | 0 | 22.57 | contiguous | 4.78063 | true | 32 | 6.21502 | 8 | false | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep1 | 0 | 19.04 | contiguous | 2.23844 | true | 104 | 4.63643 | 8 | false | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 0 | 17.81 | contiguous | 0.455564 | true | 32 | 1.13715 | 1 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp8_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp8_ep1 | 0 | 18.68 | contiguous | 0.55709 | true | 32 | 0.595059 | 1 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp1_ep8__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp1_ep8 | 0 | 19.15 | contiguous | 1.04461 | true | 32 | 1.11856 | 8 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp8_pp1_cp1_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp8_pp1_cp1_ep1 | 0 | 17.92 | contiguous | 0.786024 | true | 104 | 0.843441 | 1 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp8_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp8_ep1 | 0 | 18.79 | contiguous | 1.0981 | true | 104 | 1.14299 | 1 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp1_ep8__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp1_ep8 | 0 | 19.15 | contiguous | 2.36785 | true | 104 | 2.44866 | 8 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | null | k31_4layer_kda_dsa_moe | tp4_pp1_cp1_ep1 | 0 | 18.07 | round_robin_nodes | 0.511535 | true | 32 | 0.924798 | 2 | false | false | false | true |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 0 | 18.83 | round_robin_nodes | 0.495717 | true | 32 | 0.523749 | 2 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp1_cp1_ep1__round_robin_nodes__strict | null | k31_13layer_attnres_boundary_moe | tp4_pp1_cp1_ep1 | 0 | 18.07 | round_robin_nodes | 0.953795 | true | 104 | 0.998259 | 2 | false | false | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp4_ep1__round_robin_nodes__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp4_ep1 | 0 | 18.83 | round_robin_nodes | 1.24412 | true | 104 | 1.28808 | 2 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 19.04 | contiguous | 1.93587 | true | 16 | 3.94708 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp2_cp1_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp2_cp1_ep4 | 0 | 20.12 | contiguous | 0.784563 | true | 16 | 0.841196 | 4 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp1_pp1_cp2_ep8__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp1_pp1_cp2_ep8 | 0 | 19.87 | contiguous | 0.531411 | true | 32 | 1.11412 | 4 | false | true | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp1_cp4_ep1__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp1_cp4_ep1 | 0 | 19.93 | contiguous | 0.607863 | true | 32 | 1.05043 | 1 | true | false | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 19.79 | contiguous | 0.753344 | true | 52 | 0.773894 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp2_cp1_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp2_cp1_ep4 | 0 | 20.87 | contiguous | 2.18596 | true | 52 | 2.23349 | 4 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp1_pp1_cp2_ep8__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp1_pp1_cp2_ep8 | 0 | 20.62 | contiguous | 1.5637 | true | 104 | 1.63514 | 4 | false | true | false | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp1_cp4_ep1__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp1_cp4_ep1 | 0 | 19.93 | contiguous | 0.865593 | true | 104 | 0.910601 | 1 | true | false | false | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__contiguous__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 20 | contiguous | 0.315019 | true | 16 | 0.944692 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__contiguous__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 20 | contiguous | 0.885591 | true | 52 | 0.911723 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep4__node_reversed__strict | null | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep4 | 0 | 19.79 | node_reversed | 0.262154 | true | 16 | 0.288918 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp4_pp2_cp1_ep4__node_reversed__strict | null | k31_13layer_attnres_boundary_moe | tp4_pp2_cp1_ep4 | 0 | 19.79 | node_reversed | 0.755977 | true | 52 | 0.774852 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__shuffled__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 20.75 | shuffled | 0.337388 | true | 16 | 0.673598 | 1 | false | false | true | false |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__shuffled__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 20 | shuffled | 0.884109 | true | 52 | 0.911154 | 1 | false | false | true | false |
| true | strict | k31_4layer_kda_dsa_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | null | k31_4layer_kda_dsa_moe | tp2_pp2_cp2_ep4 | 0 | 20.75 | round_robin_nodes | 0.455458 | true | 16 | 0.855837 | 1 | false | true | false | true |
| true | strict | k31_13layer_attnres_boundary_moe__tp2_pp2_cp2_ep4__round_robin_nodes__strict | null | k31_13layer_attnres_boundary_moe | tp2_pp2_cp2_ep4 | 0 | 20.97 | round_robin_nodes | 1.01175 | true | 52 | 1.02607 | 1 | false | true | false | true |
| false | nc_fault_bitflip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_fault_bitflip |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 1358 | 20.76 | contiguous | 0.286539 | false | 16 | 0.315452 | 1 | false | false | true | false |
| false | nc_nccl_reduce | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__nc_nccl_reduce |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 2924 | 20.61 | contiguous | 0.211234 | false | 32 | 0.241793 | 1 | false | false | false | true |
| false | nc_pp_wire_flip | k31_4layer_kda_dsa_moe__tp4_pp2_cp1_ep1__contiguous__nc_pp_wire_flip |  | k31_4layer_kda_dsa_moe | tp4_pp2_cp1_ep1 | 2383 | 20.76 | contiguous | 0.2832 | false | 16 | 0.310492 | 1 | false | false | true | false |
| false | nc_cp_kda_zero_init | k31_4layer_kda_dsa_moe__tp1_pp1_cp4_ep1__round_robin_nodes__nc_cp_kda_zero_init |  | k31_4layer_kda_dsa_moe | tp1_pp1_cp4_ep1 | 2509 | 21.51 | round_robin_nodes | 0.412391 | false | 32 | 0.446366 | 2 | true | false | false | false |
| false | nc_dsa_oproj_bitflip | k31_4layer_kda_dsa_moe__tp8_pp1_cp1_ep1__contiguous__nc_dsa_oproj_bitflip |  | k31_4layer_kda_dsa_moe | tp8_pp1_cp1_ep1 | 32 | 20.6 | contiguous | 0.248596 | false | 32 | 0.273174 | 1 | false | false | false | true |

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
