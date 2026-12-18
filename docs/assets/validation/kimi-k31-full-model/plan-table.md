# plan.json

Data table for the charts in this directory. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| checkpoint.repo | moonshotai/Kimi-K3.1-Pro |
| checkpoint.revision | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| dequant_chunk_experts | 64 |
| hbm_gib | 178.4 |
| routed_expert_bytes | 1446456066048 |
| schema | rlkernel.k31.full_model_cells.v1 |
| sm90_only_kernels | dsa_strict_956_957, mxfp4_expert_p5_sm90, det_gemm_sm90a |
| text_bytes | 1560322659328 |

## cells (33 rows)

Same in every row: layout.pp_policy=auto

| cell_id | code | dp | layout_name | mode | nodes | per_rank_gib | placement | reason | world | layout.cp | layout.ep | layout.pp | layout.sp | layout.tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k31_full93__tp1_pp1_cp1_ep1__contiguous__n2 |  | 1 | tp1_pp1_cp1_ep1 | streamed_reference | 2 | [1470.6] | contiguous |  | 16 | 1 | 1 | 1 | 1 | 1 |
| k31_full93__tp8_pp2_cp1_ep1_sp8__contiguous__n2 | sp_with_routed_experts_not_composed | 1 | tp8_pp2_cp1_ep1_sp8 | rejected | 2 |  | contiguous | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 16 | 1 | 1 | 2 | 8 | 8 |
| k31_full93__tp8_pp1_cp1_ep1_sp8__round_robin_nodes__n2 | sp_with_routed_experts_not_composed | 2 | tp8_pp1_cp1_ep1_sp8 | rejected | 2 |  | round_robin_nodes | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 16 | 1 | 1 | 1 | 8 | 8 |
| k31_full93__tp4_pp2_cp1_ep1_sp4__round_robin_nodes__n2 | sp_with_routed_experts_not_composed | 2 | tp4_pp2_cp1_ep1_sp4 | rejected | 2 |  | round_robin_nodes | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 16 | 1 | 1 | 2 | 4 | 4 |
| k31_full93__tp8_pp2_cp1_ep1_sp8__node_reversed__n2 | sp_with_routed_experts_not_composed | 1 | tp8_pp2_cp1_ep1_sp8 | rejected | 2 |  | node_reversed | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 16 | 1 | 1 | 2 | 8 | 8 |
| k31_full93__tp8_pp1_cp1_ep1__contiguous__n2 | exceeds_hbm | 2 | tp8_pp1_cp1_ep1 | rejected | 2 | [1385.6] | contiguous | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 1 | 1 | 1 | 1 | 8 |
| k31_full93__tp8_pp1_cp1_ep1__round_robin_nodes__n2 | exceeds_hbm | 2 | tp8_pp1_cp1_ep1 | rejected | 2 | [1385.6] | round_robin_nodes | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 1 | 1 | 1 | 1 | 8 |
| k31_full93__tp4_pp1_cp1_ep1__round_robin_nodes__n2 | exceeds_hbm | 4 | tp4_pp1_cp1_ep1 | rejected | 2 | [1397.7] | round_robin_nodes | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 1 | 1 | 1 | 1 | 4 |
| k31_full93__tp8_pp2_cp1_ep8__contiguous__n2 |  | 1 | tp8_pp2_cp1_ep8 | resident | 2 | [112.9, 107.1] | contiguous |  | 16 | 1 | 8 | 2 | 1 | 8 |
| k31_full93__tp1_pp2_cp1_ep8__contiguous__n2 |  | 8 | tp1_pp2_cp1_ep8 | resident | 2 | [154.4, 150.6] | contiguous |  | 16 | 1 | 8 | 2 | 1 | 1 |
| k31_full93__tp1_pp1_cp2_ep16__contiguous__n2 | exceeds_hbm | 8 | tp1_pp1_cp2_ep16 | rejected | 2 | [203.5] | contiguous | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 2 | 16 | 1 | 1 | 1 |
| k31_full93__tp2_pp1_cp8_ep1__contiguous__n2 | exceeds_hbm | 1 | tp2_pp1_cp8_ep1 | rejected | 2 | [1417.5] | contiguous | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 8 | 1 | 1 | 1 | 2 |
| k31_full93__tp1_pp1_cp8_ep1__round_robin_nodes__n2 | exceeds_hbm | 2 | tp1_pp1_cp8_ep1 | rejected | 2 | [1464.1] | round_robin_nodes | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 8 | 1 | 1 | 1 | 1 |
| k31_full93__tp1_pp1_cp1_ep16__contiguous__n2 | exceeds_hbm | 16 | tp1_pp1_cp1_ep16 | rejected | 2 | [207.2] | contiguous | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 16 | 1 | 16 | 1 | 1 | 1 |
| k31_full93__tp2_pp1_cp1_ep16__contiguous__n2 |  | 8 | tp2_pp1_cp1_ep16 | resident | 2 | [158.6] | contiguous |  | 16 | 1 | 16 | 1 | 1 | 2 |
| k31_full93__tp4_pp1_cp2_ep16__contiguous__n2 |  | 2 | tp4_pp1_cp2_ep16 | resident | 2 | [132.3] | contiguous |  | 16 | 2 | 16 | 1 | 1 | 4 |
| k31_full93__tp2_pp2_cp2_ep8__contiguous__n2 |  | 2 | tp2_pp2_cp2_ep8 | resident | 2 | [129.2, 123.1] | contiguous |  | 16 | 2 | 8 | 2 | 1 | 2 |
| k31_full93__tp8_pp2_cp1_ep8__node_reversed__n2 |  | 1 | tp8_pp2_cp1_ep8 | resident | 2 | [112.9, 107.1] | node_reversed |  | 16 | 1 | 8 | 2 | 1 | 8 |
| k31_full93__tp2_pp2_cp2_ep8__shuffled__n2 |  | 2 | tp2_pp2_cp2_ep8 | resident | 2 | [129.2, 123.1] | shuffled |  | 16 | 2 | 8 | 2 | 1 | 2 |
| k31_full93__tp2_pp2_cp2_ep8__round_robin_nodes__n2 |  | 2 | tp2_pp2_cp2_ep8 | resident | 2 | [129.2, 123.1] | round_robin_nodes |  | 16 | 2 | 8 | 2 | 1 | 2 |
| k31_full93__tp1_pp1_cp1_ep1__contiguous__n4 |  | 1 | tp1_pp1_cp1_ep1 | streamed_reference | 4 | [1470.6] | contiguous |  | 32 | 1 | 1 | 1 | 1 | 1 |
| k31_full93__tp8_pp4_cp1_ep1_sp8__contiguous__n4 | sp_with_routed_experts_not_composed | 1 | tp8_pp4_cp1_ep1_sp8 | rejected | 4 |  | contiguous | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 32 | 1 | 1 | 4 | 8 | 8 |
| k31_full93__tp8_pp2_cp1_ep1_sp8__round_robin_nodes__n4 | sp_with_routed_experts_not_composed | 2 | tp8_pp2_cp1_ep1_sp8 | rejected | 4 |  | round_robin_nodes | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 32 | 1 | 1 | 2 | 8 | 8 |
| k31_full93__tp4_pp4_cp1_ep1_sp4__shuffled__n4 | sp_with_routed_experts_not_composed | 2 | tp4_pp4_cp1_ep1_sp4 | rejected | 4 |  | shuffled | item 37's SP cells run item 35's chain without the routed-expert term; the full model h... | 32 | 1 | 1 | 4 | 4 | 4 |
| k31_full93__tp1_pp1_cp1_ep32__contiguous__n4 |  | 32 | tp1_pp1_cp1_ep32 | resident | 4 | [163.4] | contiguous |  | 32 | 1 | 32 | 1 | 1 | 1 |
| k31_full93__tp2_pp1_cp4_ep32__contiguous__n4 |  | 4 | tp2_pp1_cp4_ep32 | resident | 4 | [110.9] | contiguous |  | 32 | 4 | 32 | 1 | 1 | 2 |
| k31_full93__tp8_pp4_cp1_ep8__contiguous__n4 |  | 1 | tp8_pp4_cp1_ep8 | resident | 4 | [63.2, 62.8, 62.8, 57.4] | contiguous |  | 32 | 1 | 8 | 4 | 1 | 8 |
| k31_full93__tp4_pp2_cp2_ep16__contiguous__n4 |  | 2 | tp4_pp2_cp2_ep16 | resident | 4 | [73.8, 69.6] | contiguous |  | 32 | 2 | 16 | 2 | 1 | 4 |
| k31_full93__tp8_pp2_cp2_ep16__contiguous__n4 |  | 1 | tp8_pp2_cp2_ep16 | resident | 4 | [67.9, 63.6] | contiguous |  | 32 | 2 | 16 | 2 | 1 | 8 |
| k31_full93__tp8_pp1_cp1_ep1__round_robin_nodes__n4 | exceeds_hbm | 4 | tp8_pp1_cp1_ep1 | rejected | 4 | [1385.6] | round_robin_nodes | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 32 | 1 | 1 | 1 | 1 | 8 |
| k31_full93__tp1_pp1_cp8_ep1__round_robin_nodes__n4 | exceeds_hbm | 4 | tp1_pp1_cp8_ep1 | rejected | 4 | [1464.1] | round_robin_nodes | the rank's resident share (weights, dequant scratch, activations, reserve) is larger th... | 32 | 8 | 1 | 1 | 1 | 1 |
| k31_full93__tp8_pp4_cp1_ep8__node_reversed__n4 |  | 1 | tp8_pp4_cp1_ep8 | resident | 4 | [63.2, 62.8, 62.8, 57.4] | node_reversed |  | 32 | 1 | 8 | 4 | 1 | 8 |
| k31_full93__tp4_pp2_cp2_ep16__shuffled__n4 |  | 2 | tp4_pp2_cp2_ep16 | resident | 4 | [73.8, 69.6] | shuffled |  | 32 | 2 | 16 | 2 | 1 | 4 |
