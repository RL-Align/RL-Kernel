# det-gemm-probe-b200.json

Data table for the charts `tp-matrix-consistency-h100.png`, `tp-matrix-consistency.png`, `tp-matrix-latency-h100.png`, `tp-matrix-latency.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| schema | rlkernel.k31.tp_sm90_probe.v1 |
| gpu | NVIDIA B200 |
| capability | [10, 0] |
| det_gemm.det_gemm_tma_compiled | true |

## det_gemm.cells (12 rows)

Same in every row: P4_tma_tree.elements=3670016; P4_tma_tree.mismatched=0; P4_tma_tree.max_abs_diff=0; P4_tma_tree.bitwise_equal=true; P4_vs_unchunked_tp1.elements=3670016

| op | k | tp | tp1_k_chunks | P4_vs_unchunked_tp1.mismatched | P4_vs_unchunked_tp1.max_abs_diff | P4_vs_unchunked_tp1.bitwise_equal |
|---|---|---|---|---|---|---|
| kda.o_proj | 12288 | 2 | 1 | 0 | 0 | true |
| kda.o_proj | 12288 | 4 | 1 | 0 | 0 | true |
| kda.o_proj | 12288 | 8 | 1 | 0 | 0 | true |
| dsa.o_proj | 12288 | 2 | 1 | 0 | 0 | true |
| dsa.o_proj | 12288 | 4 | 1 | 0 | 0 | true |
| dsa.o_proj | 12288 | 8 | 1 | 0 | 0 | true |
| dense.down_proj | 33792 | 2 | 2 | 2755445 | 0.03125 | false |
| dense.down_proj | 33792 | 4 | 2 | 2755445 | 0.03125 | false |
| dense.down_proj | 33792 | 8 | 2 | 2755445 | 0.03125 | false |
| shared.down_proj | 6144 | 2 | 1 | 0 | 0 | true |
| shared.down_proj | 6144 | 4 | 1 | 0 | 0 | true |
| shared.down_proj | 6144 | 8 | 1 | 0 | 0 | true |
