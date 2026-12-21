# results-b200-2node.json

Data table for the charts `tp-matrix-consistency-h100.png`, `tp-matrix-consistency.png`, `tp-matrix-latency-h100.png`, `tp-matrix-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| collective_tree_check_all_equal | true |
| collective_tree_check_groups | 30 |
| measured_at | 6baa3aea8 (runner differs only in type annotations; csrc and rl_engine identical) |
| nodes | 2 |
| reference | strict TP1, global rank 0 (node 0) |
| schema | rlkernel.k31.tp_matrix.results.v1 |
| strict_all_bitwise | true |
| strict_cells | 120 |
| world_size | 16 |

## rows (48 rows)

Same in every row: node_indices=[0, 1]

| bitwise_vs_strict_tp1 | case | cells | fixture | tp |
|---|---|---|---|---|
| 0 | nc_cublas_gemm | 16 | k31_13layer_attnres_boundary | 1 |
| 0 | nc_cublas_gemm | 8 | k31_13layer_attnres_boundary | 2 |
| 0 | nc_cublas_gemm | 4 | k31_13layer_attnres_boundary | 4 |
| 0 | nc_cublas_gemm | 2 | k31_13layer_attnres_boundary | 8 |
| 16 | nc_fault_oproj | 16 | k31_13layer_attnres_boundary | 1 |
| 0 | nc_fault_oproj | 8 | k31_13layer_attnres_boundary | 2 |
| 0 | nc_fault_oproj | 4 | k31_13layer_attnres_boundary | 4 |
| 0 | nc_fault_oproj | 2 | k31_13layer_attnres_boundary | 8 |
| 16 | nc_nccl_reduce | 16 | k31_13layer_attnres_boundary | 1 |
| 8 | nc_nccl_reduce | 8 | k31_13layer_attnres_boundary | 2 |
| 0 | nc_nccl_reduce | 4 | k31_13layer_attnres_boundary | 4 |
| 0 | nc_nccl_reduce | 2 | k31_13layer_attnres_boundary | 8 |
| 0 | nc_rank_lse | 16 | k31_13layer_attnres_boundary | 1 |
| 0 | nc_rank_lse | 8 | k31_13layer_attnres_boundary | 2 |
| 0 | nc_rank_lse | 4 | k31_13layer_attnres_boundary | 4 |
| 0 | nc_rank_lse | 2 | k31_13layer_attnres_boundary | 8 |
| 0 | nc_route_switch | 16 | k31_13layer_attnres_boundary | 1 |
| 8 | nc_route_switch | 8 | k31_13layer_attnres_boundary | 2 |
| 4 | nc_route_switch | 4 | k31_13layer_attnres_boundary | 4 |
| 2 | nc_route_switch | 2 | k31_13layer_attnres_boundary | 8 |
| 32 | strict | 32 | k31_13layer_attnres_boundary | 1 |
| 16 | strict | 16 | k31_13layer_attnres_boundary | 2 |
| 8 | strict | 8 | k31_13layer_attnres_boundary | 4 |
| 4 | strict | 4 | k31_13layer_attnres_boundary | 8 |
| 0 | nc_cublas_gemm | 16 | k31_4layer_kda_dsa | 1 |
| 0 | nc_cublas_gemm | 8 | k31_4layer_kda_dsa | 2 |
| 0 | nc_cublas_gemm | 4 | k31_4layer_kda_dsa | 4 |
| 0 | nc_cublas_gemm | 2 | k31_4layer_kda_dsa | 8 |
| 16 | nc_fault_oproj | 16 | k31_4layer_kda_dsa | 1 |
| 0 | nc_fault_oproj | 8 | k31_4layer_kda_dsa | 2 |
| 0 | nc_fault_oproj | 4 | k31_4layer_kda_dsa | 4 |
| 0 | nc_fault_oproj | 2 | k31_4layer_kda_dsa | 8 |
| 16 | nc_nccl_reduce | 16 | k31_4layer_kda_dsa | 1 |
| 8 | nc_nccl_reduce | 8 | k31_4layer_kda_dsa | 2 |
| 0 | nc_nccl_reduce | 4 | k31_4layer_kda_dsa | 4 |
| 0 | nc_nccl_reduce | 2 | k31_4layer_kda_dsa | 8 |
| 0 | nc_rank_lse | 16 | k31_4layer_kda_dsa | 1 |
| 0 | nc_rank_lse | 8 | k31_4layer_kda_dsa | 2 |
| 0 | nc_rank_lse | 4 | k31_4layer_kda_dsa | 4 |
| 0 | nc_rank_lse | 2 | k31_4layer_kda_dsa | 8 |
| 0 | nc_route_switch | 16 | k31_4layer_kda_dsa | 1 |
| 8 | nc_route_switch | 8 | k31_4layer_kda_dsa | 2 |
| 4 | nc_route_switch | 4 | k31_4layer_kda_dsa | 4 |
| 2 | nc_route_switch | 2 | k31_4layer_kda_dsa | 8 |
| 32 | strict | 32 | k31_4layer_kda_dsa | 1 |
| 16 | strict | 16 | k31_4layer_kda_dsa | 2 |
| 8 | strict | 8 | k31_4layer_kda_dsa | 4 |
| 4 | strict | 4 | k31_4layer_kda_dsa | 8 |
