# summary.json

Data table for the README in this directory. Generated mechanically from the measurement json; the raw file is not committed.

| key | value |
| --- | --- |
| gpu | NVIDIA H100 NVL |
| seed | 92422 |
| torch | 2.14.0+cu130 |
| cuda | 13.0 |
| triton | 3.8.0 |
| route_weight_placement | situ_glu |
| v2_kernel | k31-mxfp4-tile16x128-sm90-v2 |
| v3_kernel | k31-mxfp4-triton-sm90-v3 |
| v3_profiles | {"W4A16": "k31-mxfp4-w4a16-grouped-v2", "W4A8": "k31-mxfp4-w4a8-grouped-v2"} |
| tile_mnk | [128, 256, 64] |
| warps | 8 |
| stages | 3 |
| decode_window | 16 |

## fixed_16_experts

| key | value |
| --- | --- |
| warmups | 3 |
| samples | 7 |
| tokens | [1, 8, 64, 512, 2048, 4096] |
| output_width | 3584 |
| paired_inputs_match | True |

### paired

| profile | tokens | v2_forward_median_ms | v3_forward_median_ms | v2_vjp_median_ms | v3_vjp_median_ms | changed_bf16 | max_abs_change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W4A16 | 1 | 1.0184 | 1.417952 | 1.396256 | 1.142624 | 66 | 7.629395e-06 |
| W4A16 | 8 | 1.523712 | 1.440672 | 2.222272 | 1.190976 | 298 | 7.629395e-06 |
| W4A16 | 64 | 4.961216 | 1.498976 | 5.018976 | 1.213024 | 3932 | 1.525879e-05 |
| W4A16 | 512 | 33.024033 | 2.492576 | 32.857632 | 2.126688 | 34310 | 1.525879e-05 |
| W4A16 | 2048 | 129.445724 | 6.511264 | 128.496094 | 5.857504 | 143604 | 1.525879e-05 |
| W4A16 | 4096 | 257.926025 | 11.612096 | 255.806244 | 10.873248 | 281253 | 1.525879e-05 |
| W4A8 | 1 | 1.179648 | 1.625088 | 1.394176 | 1.229984 | 1 | 9.536743e-07 |
| W4A8 | 8 | 1.687648 | 1.58 | 2.232384 | 1.193536 | 6 | 3.814697e-06 |
| W4A8 | 64 | 5.24784 | 1.630976 | 5.010528 | 1.215808 | 518 | 7.629395e-06 |
| W4A8 | 512 | 35.097824 | 2.610016 | 32.866142 | 2.105984 | 2653 | 1.525879e-05 |
| W4A8 | 2048 | 137.525635 | 6.73984 | 128.509247 | 5.875776 | 13447 | 1.525879e-05 |
| W4A8 | 4096 | 274.159729 | 12.226336 | 256.270721 | 10.958432 | 22795 | 1.525879e-05 |

### bmm_comparison

| profile | tokens | eager_median_ms | graph_median_ms | bmm_median_ms | vjp_median_ms | eager_peak_mib | bmm_peak_mib | vjp_peak_mib | bmm_bit_differences | graph_bit_differences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W4A16 | 1 | 1.411168 | 0.957056 | 0.93632 | 1.148832 | 672.188965 | 672.1875 | 672.297363 | 0 | 0 |
| W4A16 | 8 | 1.439328 | 0.964832 | 0.945568 | 1.190912 | 673.501465 | 673.5 | 674.375488 | 0 | 0 |
| W4A16 | 64 | 1.5024 | 1.023808 | 0.986144 | 1.215168 | 684.004883 | 684.0 | 691.003906 | 0 | 0 |
| W4A16 | 512 | 2.495456 | 2.142944 | 1.864256 | 2.225856 | 768.033203 | 768.0 | 824.03125 | 0 | 0 |
| W4A16 | 2048 | 6.4736 | 6.140832 | 5.183456 | 5.991424 | 1056.128906 | 1136.0 | 1280.125 | 0 | 0 |
| W4A16 | 4096 | 11.667904 | 11.617248 | 9.797056 | 12.365088 | 1440.256836 | 1936.0 | 1888.25 | 0 | 0 |
| W4A8 | 1 | 1.823936 | 1.074112 | 1.164128 | 1.164608 | 672.29834 | 672.296875 | 672.297363 | 0 | 0 |
| W4A8 | 8 | 1.592064 | 0.996416 | 1.082112 | 1.19968 | 674.376465 | 674.375 | 674.375488 | 0 | 0 |
| W4A8 | 64 | 1.640608 | 1.059328 | 1.130336 | 1.223296 | 691.004883 | 691.0 | 691.003906 | 0 | 0 |
| W4A8 | 512 | 2.636576 | 2.173952 | 1.944 | 2.233216 | 824.033203 | 824.0 | 824.03125 | 0 | 0 |
| W4A8 | 2048 | 6.788544 | 6.462752 | 5.523744 | 5.897792 | 1280.128906 | 1328.0 | 1280.125 | 0 | 0 |
| W4A8 | 4096 | 12.286368 | 13.418624 | 10.270912 | 12.03696 | 1888.256836 | 2320.0 | 1888.25 | 0 | 0 |

## full_owner

| key | value |
| --- | --- |
| scope | W4A16 EP=1 synthetic weights, precomputed dispatch, autograd forward and VJP |
| tokens | 4096 |
| active_experts | 896 |
| min_rows | 48 |
| max_rows | 101 |
| warmups | 2 |
| samples | 5 |

| run | adapters | forward_median_ms | vjp_median_ms | forward_peak_mib | vjp_peak_mib | bitwise_repeatable_gradients | bitwise_split_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| initial | base | 58.590782 | 55.898815 | 1936.269531 | 1888.25 | 2 |  |
| initial | rank8 | 67.746048 | 85.966782 | 2501.269531 | 5085.25 | 6 |  |
| with_split_check | base | 58.247425 | 55.416702 | 1936.269531 | 1888.25 | 2 |  |
| with_split_check | rank8 | 66.749123 | 85.58989 | 2501.269531 | 5085.25 | 6 | [1, 2048, 2047] |

## qualification

| key | value |
| --- | --- |
| checkpoint | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| scope | single GPU, sequential owner simulation |
| physical_nccl | unverified |
| layer | 1 |
| expert | 0 |
| real_expert_elements | 33030144 |
| bf16_bit_differences | 0 |
| fp32_bit_differences | 0 |
| bank_hashes_unchanged | True |
| dispatcher_bit_differences | 0 |
| singleton_tokens | [17, 64, 512, 2048] |
| ep_vs_1 | [2, 4, 8, 16, 32] |

| profile | route_elements | route_tree_bit_differences | route_fp32_violations | route_fp32_max_abs | route_fp64_violations | route_fp64_max_abs | singleton_bit_differences | ep_bit_differences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W4A16 | 65536 | 0 | 0 | 9.155273e-05 | 0 | 7.212998e-05 | [0, 0, 0, 0] | [0, 0, 0, 0, 0] |
| W4A8 | 65536 | 0 | 0 | 8.392334e-05 | 0 | 7.875943e-05 | [0, 0, 0, 0] | [0, 0, 0, 0, 0] |
