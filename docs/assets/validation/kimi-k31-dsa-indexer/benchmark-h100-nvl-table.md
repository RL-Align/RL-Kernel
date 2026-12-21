# benchmark-h100-nvl.json

Data table for the charts in this directory. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| gpu | NVIDIA H100 NVL |
| compute_capability | [9, 0] |
| torch | 2.14.0+cu130 |
| cuda | 13.0 |
| backend | rlkernel.cuda.sm90.dsa_indexer.v1 |
| seed | 92415 |
| rows | 17 |
| graph_replays_per_sample | 20 |
| peak_hbm_gbps | 3900 |
| deepgemm | deep_gemm is not installed; install the pinned build with `pip install --no-build-isola... |
| lossless_fp8_head_gate_rounding.profile_a | 0.015625 |
| lossless_fp8_head_gate_rounding.profile_b | 0.0156233 |
| lossless_fp8_head_gate_rounding.abs_delta | 1.66893e-06 |
| lossless_fp8_head_gate_rounding.q_scale | 1 |
| lossless_fp8_head_gate_rounding.k_scale | 1 |
| non_fma_probe.dsa-indexer-bf16-v1 | 7.62939e-06 |
| non_fma_probe.dsa-indexer-fp8-cache-v1 | 7.62939e-06 |

## measurements (5 rows)

Same in every row: profiles.dsa-indexer-bf16-v1.strict_prefill_vs_paged_decode.max_abs=0; profiles.dsa-indexer-bf16-v1.strict_prefill_vs_paged_decode.rmse=0; profiles.dsa-indexer-bf16-v1.strict_prefill_vs_paged_decode.raw_bit_diffs=0; profiles.dsa-indexer-bf16-v1.strict_prefill_vs_paged_decode.top2048_rank_mismatches=0; profiles.dsa-indexer-bf16-v1.strict_prefill_vs_paged_decode.top2048_set_overlap=1; profiles.dsa-indexer-bf16-v1.native_pytorch_flat_vs_batched.max_abs=0; profiles.dsa-indexer-bf16-v1.native_pytorch_flat_vs_batched.rmse=0; profiles.dsa-indexer-bf16-v1.native_pytorch_flat_vs_batched.raw_bit_diffs=0; +12 more constant columns

| key_count | profiles.dsa-indexer-bf16-v1.strict_prefill_us | profiles.dsa-indexer-bf16-v1.strict_paged_decode_us | profiles.dsa-indexer-bf16-v1.native_pytorch_prefill_us | profiles.dsa-indexer-bf16-v1.native_pytorch_batched_us | profiles.dsa-indexer-bf16-v1.min_io_bytes | profiles.dsa-indexer-bf16-v1.min_io_bandwidth_gbps | profiles.dsa-indexer-bf16-v1.peak_hbm_floor_us | profiles.dsa-indexer-fp8-cache-v1.strict_prefill_us | profiles.dsa-indexer-fp8-cache-v1.strict_paged_decode_us | profiles.dsa-indexer-fp8-cache-v1.native_pytorch_prefill_us | profiles.dsa-indexer-fp8-cache-v1.native_pytorch_batched_us | profiles.dsa-indexer-fp8-cache-v1.min_io_bytes | profiles.dsa-indexer-fp8-cache-v1.min_io_bandwidth_gbps | profiles.dsa-indexer-fp8-cache-v1.peak_hbm_floor_us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 22.8704 | 23.2976 | 26.656 | 26.7792 | 307464 | 13.4438 | 0.0788369 | 23.208 | 23.4528 | 28.7744 | 28.744 | 174344 | 7.51224 | 0.0447036 |
| 2048 | 52.536 | 53.0112 | 37.7856 | 40.4432 | 805128 | 15.3253 | 0.206443 | 51.9792 | 53.008 | 40.0592 | 42.512 | 481544 | 9.26417 | 0.123473 |
| 4096 | 86.8384 | 87.4848 | 54.6704 | 67.712 | 1468680 | 16.9128 | 0.376585 | 87.6768 | 88.2432 | 57.6176 | 70.224 | 891144 | 10.164 | 0.228498 |
| 16384 | 294.587 | 298.97 | 153.438 | 220.654 | 5449992 | 18.5004 | 1.39743 | 294.435 | 299.389 | 156.25 | 223.373 | 3348744 | 11.3735 | 0.858652 |
| 32768 | 564.765 | 570.872 | 301.037 | 327.838 | 10758408 | 19.0494 | 2.75857 | 562.47 | 570.619 | 305.168 | 332.118 | 6625544 | 11.7794 | 1.69886 |
