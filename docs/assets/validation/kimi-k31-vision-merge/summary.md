# Kimi-K3.1 vision soft-token merge (RFC #924 item 59)

Device: NVIDIA H20; H=7168, BF16; features are synthetic (MoonViT encoder = item 58, not implemented). Contract: docs/contracts/vision_merge_mask.md.

## Consistency rows

| row | label | expectation | result | checks |
|---|---|---|---|---|
| A0 | Strict everywhere | bitwise_zero | PASS | embeddings_bitwise_vs_rollout, position_ids_identical, attention_mask_identical, chunked_prefill_bitwise, prefix_cache_hit_bitwise, hf_padded_batch_vs_packed |
| A1 | Feature order | drift | PASS | masked_scatter_in_order_equals_kernel, wrong_order_detected |
| A2 | Soft-token count rounding | drift | PASS | count_differs_from_contract, feature_count_mismatch_fails_closed |
| A3 | Position rule | drift | PASS | restart_rule_differs_from_contract, contract_rule_equals_rollout |
| A4 | Feature cast | drift | PASS | fp32_injection_differs, mixed_dtype_rejected |
| C0 | Batch composition | bitwise_zero | PASS | packed_vs_solo_bitwise |
| C1 | Request reorder | bitwise_zero | PASS | reordered_bitwise |
| C2 | Run-to-run | bitwise_zero | PASS | forward_5x_bitwise, backward_3x_bitwise, kernel_equals_golden |

## Performance (median ms, byte-equal outputs asserted before timing)

| T | image frac | soft tokens | kernel fwd | masked_scatter fwd | index_copy fwd | kernel bwd | kernel bwd + inverse | masked_scatter bwd | fwd speedup vs masked_scatter | bwd speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 0.0 | 0 | 0.039 | 0.421 | 0.041 | 0.039 | 0.123 | 0.823 | 10.81x | 21.02x |
| 4096 | 0.25 | 1024 | 0.039 | 0.426 | 0.081 | 0.046 | 0.121 | 1.070 | 10.87x | 23.01x |
| 4096 | 0.5 | 2048 | 0.040 | 0.429 | 0.117 | 0.051 | 0.127 | 1.303 | 10.86x | 25.58x |
| 4096 | 0.9 | 3584 | 0.039 | 0.435 | 0.170 | 0.056 | 0.131 | 1.649 | 11.16x | 29.31x |
| 16384 | 0.0 | 0 | 0.139 | 1.616 | 0.145 | 0.139 | 0.218 | 3.149 | 11.63x | 22.65x |
| 16384 | 0.25 | 4096 | 0.139 | 1.632 | 0.291 | 0.161 | 0.240 | 4.089 | 11.71x | 25.48x |
| 16384 | 0.5 | 8192 | 0.139 | 1.648 | 0.433 | 0.177 | 0.256 | 5.009 | 11.84x | 28.27x |
| 16384 | 0.9 | 14592 | 0.139 | 1.673 | 0.654 | 0.199 | 0.280 | 6.443 | 12.02x | 32.44x |
| 65536 | 0.0 | 0 | 0.533 | 6.395 | 0.563 | 0.534 | 0.614 | 12.393 | 12.00x | 23.21x |
| 65536 | 0.25 | 16384 | 0.534 | 6.460 | 1.132 | 0.605 | 0.688 | 16.092 | 12.11x | 26.61x |
| 65536 | 0.5 | 32768 | 0.534 | 6.527 | 1.699 | 0.672 | 0.755 | 19.780 | 12.22x | 29.45x |
| 65536 | 0.9 | 58880 | 0.533 | 6.619 | 2.600 | 0.760 | 0.845 | 25.641 | 12.41x | 33.72x |

## Roofline

Datasheet HBM 4.00 TB/s; measured device copy 3.35 TB/s. Traffic model: forward reads T rows and writes T rows (2 T row-bytes); backward reads T rows and writes T text-grad rows plus F feature-grad rows ((2 T + F) row-bytes), row = 14336 B. The kernel is memory bound; 'FLOP' is one element moved.

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| fwd T=65536 img=0.0 | 0.5 | 1762.8 | 3525.7 | memory | 88.1% | 105.1% |
| bwd T=65536 img=0.0 | 0.5 | 1759.6 | 3519.1 | memory | 88.0% | 104.9% |
| fwd T=65536 img=0.5 | 0.5 | 1759.3 | 3518.6 | memory | 88.0% | 104.9% |
| bwd T=65536 img=0.5 | 0.5 | 1748.6 | 3497.3 | memory | 87.4% | 104.3% |
| fwd T=65536 img=0.9 | 0.5 | 1761.6 | 3523.3 | memory | 88.1% | 105.1% |
| bwd T=65536 img=0.9 | 0.5 | 1790.7 | 3581.4 | memory | 89.5% | 106.8% |
