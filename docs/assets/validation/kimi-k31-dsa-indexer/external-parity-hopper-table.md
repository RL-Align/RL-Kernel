# external-parity-hopper.json

Data table for the charts in this directory. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| gpu | NVIDIA H200 |
| torch | 2.14.0+cu130 |
| extension | _C.cpython-312-x86_64-linux-gnu.so |
| symbols | dsa_indexer_layer_norm, dsa_indexer_quantize_k, dsa_indexer_quantize_q, dsa_indexer_scores, dsa_indexer_store_k |
| sglang_commit | 2dbfb2f6abf84e5571003113c3c779315d75f255 |
| bf16_rows_checked | 4352 |
| page_size | 64 |
| page_stride_bytes | 8480 |
| fp8_key_byte_diffs | 0 |
| fp32_key_scale_bit_diffs | 0 |
| paged_upstream_vs_contiguous_score_bit_diffs | 0 |
| fallback_vs_item16_top2048_rank_mismatches | 0 |
| fp8_query_byte_diffs_vs_ieee_reference | 0 |
| fp32_query_scale_bit_diffs_vs_ieee_reference | 0 |
| fp8_query_byte_diffs_vs_upstream_approximate_division | 78 |
| fp32_head_weight_bit_diffs_vs_upstream | 0 |
| scorer_probes.dsa-indexer-bf16-v1.non_fma.fp32 | 7.62939e-06 |
| scorer_probes.dsa-indexer-bf16-v1.non_fma.fp32_int32 | 922746880 |
| scorer_probes.dsa-indexer-bf16-v1.non_fma.fp64 | 7.689e-06 |
| scorer_probes.dsa-indexer-bf16-v1.cancellation.fp32 | 0 |
| scorer_probes.dsa-indexer-bf16-v1.cancellation.fp32_int32 | 0 |
| scorer_probes.dsa-indexer-bf16-v1.cancellation.fp64 | 0.000120163 |
| scorer_probes.dsa-indexer-fp8-cache-v1.non_fma.fp32 | 7.62939e-06 |
| scorer_probes.dsa-indexer-fp8-cache-v1.non_fma.fp32_int32 | 922746880 |
| scorer_probes.dsa-indexer-fp8-cache-v1.non_fma.fp64 | 7.689e-06 |
| scorer_probes.dsa-indexer-fp8-cache-v1.cancellation.fp32 | 0 |
| scorer_probes.dsa-indexer-fp8-cache-v1.cancellation.fp32_int32 | 0 |
| scorer_probes.dsa-indexer-fp8-cache-v1.cancellation.fp64 | 0.000961304 |
