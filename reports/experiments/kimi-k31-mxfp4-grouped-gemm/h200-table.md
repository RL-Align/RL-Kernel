# h200.json

Data table for the README in this directory. Generated mechanically from the measurement json; the raw file is not committed.

## environment

| key | value |
| --- | --- |
| date | 2026-12-21 |
| tested_commit | 68f4493f107059c15a16e86ef153e94a19afc2f8 |
| scalar_commit | 3c9f2c6eca9ebc0cbf8b7fbff18a77771d98831c |
| gpu | NVIDIA H200 |
| gpu_count | 1 |
| driver | 580.105.08 |
| python | 3.12.16 |
| seed | 92422 |
| scalar_kernel | k31-mxfp4-tile16x128-sm90-v2 |
| requested_kernel | k31-mxfp4-triton-sm90-v3 |
| actual_kernel | k31-mxfp4-triton-sm90-v3 |
| fallback | false |
| arch | sm90 |
| cuda | 13.0 |
| torch | 2.14.0+cu130 |
| triton | 3.8.0 |
| tile_mnk | [128, 256, 64] |
| launch | [8, 3] |
| decode_window | 16 |
| route_weight_placement | situ_glu |

## profiles

| key | value |
| --- | --- |
| W4A16 | k31-mxfp4-w4a16-grouped-v2 |
| W4A8 | k31-mxfp4-w4a8-grouped-v2 |

## tests

| key | value |
| --- | --- |
| regression.passed | 759 |
| regression.skipped | 13 |
| regression.grouped_operator_passed | 92 |
| regression.benchmark_checks_passed | 3 |
| regression.skipped_by_dependency.deep_gemm | 9 |
| regression.skipped_by_dependency.RLK_KIMI_K31_SHARD_PATH | 2 |
| regression.skipped_by_dependency.torchao | 1 |
| regression.skipped_by_dependency.triton_kernels | 1 |
| layout.passed | 41 |
| layout.skipped | 0 |
| cpu.passed | 32 |
| cpu.skipped | 63 |
| cpu.grouped_operator_passed | 29 |
| cpu.benchmark_checks_passed | 3 |

## ep32_rank0

| key | value |
| --- | --- |
| warmups | 3 |
| samples | 7 |
| tokens | [1, 8, 64, 512, 2048, 4096] |
| active_experts | 16 |
| local_experts | 28 |
| paired_sha256_inputs_match | true |
| paired.W4A16.scalar_forward_median_ms | [0.75536, 1.196928, 4.307104, 29.645569, 116.445183, 232.266174] |
| paired.W4A16.scalar_backward_median_ms | [1.203904, 1.932928, 4.389024, 29.840384, 116.070595, 231.069763] |
| paired.W4A16.scalar_forward_peak_mib | [0.657, 5.5, 42.004, 336.031, 1344.125, 2688.25] |
| paired.W4A16.wgmma_forward_median_ms | [1.166336, 1.181888, 1.228864, 1.856256, 4.359776, 7.834688] |
| paired.W4A16.wgmma_backward_median_ms | [0.910432, 0.958592, 0.967968, 1.51344, 4.039936, 7.49392] |
| paired.W4A16.wgmma_forward_peak_mib | [672.189, 673.626, 684.005, 768.033, 1056.129, 1440.257] |
| paired.W4A16.changed_bf16 | [66, 298, 3932, 34310, 143604, 281253] |
| paired.W4A16.max_abs_change | [7.62939453125e-06, 7.62939453125e-06, 1.52587890625e-05, 1.52587890625e-05, 1.52587890625e-05, 1.52587890625e-05] |
| paired.W4A16.endpoint_samples_ms.1.scalar_forward | [0.867968, 0.784672, 0.765664, 0.749696, 0.746016, 0.75536, 0.747808] |
| paired.W4A16.endpoint_samples_ms.1.scalar_backward | [1.217984, 1.21536, 1.203904, 1.198432, 1.197536, 1.209952, 1.20144] |
| paired.W4A16.endpoint_samples_ms.1.wgmma_forward | [1.26752, 1.176512, 1.160864, 1.166336, 1.167136, 1.15456, 1.143552] |
| paired.W4A16.endpoint_samples_ms.1.wgmma_backward | [0.944192, 0.935808, 0.912192, 0.910432, 0.90784, 0.904256, 0.908512] |
| paired.W4A16.endpoint_samples_ms.4096.scalar_forward | [232.185471, 232.293625, 232.401093, 232.201309, 232.262756, 232.266174, 232.27594] |
| paired.W4A16.endpoint_samples_ms.4096.scalar_backward | [231.143555, 231.249084, 230.951645, 231.03447, 231.097824, 231.069763, 230.970917] |
| paired.W4A16.endpoint_samples_ms.4096.wgmma_forward | [7.744608, 7.81584, 7.832096, 7.835008, 7.834688, 7.837408, 7.877248] |
| paired.W4A16.endpoint_samples_ms.4096.wgmma_backward | [7.451392, 7.430432, 7.487648, 7.49392, 7.743936, 7.764704, 7.786304] |
| paired.W4A8.scalar_forward_median_ms | [0.878336, 1.32944, 4.553536, 31.51936, 123.8424, 246.891068] |
| paired.W4A8.scalar_backward_median_ms | [1.210784, 1.932256, 4.387712, 29.801952, 116.093536, 230.998856] |
| paired.W4A8.scalar_forward_peak_mib | [0.657, 5.5, 42.004, 336.031, 1344.125, 2688.25] |
| paired.W4A8.wgmma_forward_median_ms | [1.324704, 1.286592, 1.346816, 1.996768, 4.681248, 8.700032] |
| paired.W4A8.wgmma_backward_median_ms | [0.950528, 0.964544, 0.973184, 1.520992, 4.024096, 7.63072] |
| paired.W4A8.wgmma_forward_peak_mib | [672.298, 674.501, 691.005, 824.033, 1280.129, 1888.257] |
| paired.W4A8.changed_bf16 | [1, 6, 518, 2653, 13447, 22795] |
| paired.W4A8.max_abs_change | [9.5367431640625e-07, 3.814697265625e-06, 7.62939453125e-06, 1.52587890625e-05, 1.52587890625e-05, 1.52587890625e-05] |
| paired.W4A8.endpoint_samples_ms.1.scalar_forward | [0.95536, 0.893632, 0.878336, 0.875552, 0.880736, 0.86656, 0.863904] |
| paired.W4A8.endpoint_samples_ms.1.scalar_backward | [1.218752, 1.256064, 1.215168, 1.204096, 1.210784, 1.200608, 1.205824] |
| paired.W4A8.endpoint_samples_ms.1.wgmma_forward | [1.38032, 1.324704, 1.326432, 1.309152, 1.303072, 1.32816, 1.304864] |
| paired.W4A8.endpoint_samples_ms.1.wgmma_backward | [0.970528, 0.957376, 0.953152, 0.942304, 0.937504, 0.950528, 0.941184] |
| paired.W4A8.endpoint_samples_ms.4096.scalar_forward | [246.817062, 246.874268, 246.891068, 246.70842, 246.913498, 247.048004, 247.028381] |
| paired.W4A8.endpoint_samples_ms.4096.scalar_backward | [230.991165, 230.998856, 230.998138, 231.021881, 231.090118, 230.913116, 231.16243] |
| paired.W4A8.endpoint_samples_ms.4096.wgmma_forward | [8.434112, 8.552416, 8.545856, 8.727264, 8.700032, 8.704832, 8.708064] |
| paired.W4A8.endpoint_samples_ms.4096.wgmma_backward | [7.388544, 7.362208, 7.319904, 7.63072, 7.632224, 7.724032, 7.881856] |
| separate_bmm_run.W4A16.packed_median_ms | [1.154432, 1.177728, 1.225824, 1.853152, 4.36384, 8.23632] |
| separate_bmm_run.W4A16.graph_replay_median_ms | [0.829376, 0.838528, 0.88768, 1.55056, 4.212352, 8.001792] |
| separate_bmm_run.W4A16.active_dequant_bmm_median_ms | [0.795488, 0.799616, 0.840896, 1.351008, 3.655424, 7.088608] |
| separate_bmm_run.W4A16.packed_backward_median_ms | [0.917632, 0.957152, 0.97776, 1.517216, 4.15616, 7.740704] |
| separate_bmm_run.W4A16.packed_peak_mib | [672.189, 673.501, 684.005, 768.033, 1056.129, 1440.257] |
| separate_bmm_run.W4A16.active_dequant_bmm_peak_mib | [672.188, 673.5, 684.0, 768.0, 1136.0, 1936.0] |
| separate_bmm_run.W4A16.graph_different_bf16 | [0, 0, 0, 0, 0, 0] |
| separate_bmm_run.W4A16.bmm_different_bf16 | [0, 0, 0, 0, 0, 0] |
| separate_bmm_run.W4A8.packed_median_ms | [1.316288, 1.293696, 1.349056, 1.991136, 4.744512, 8.746048] |
| separate_bmm_run.W4A8.graph_replay_median_ms | [0.9112, 0.865952, 0.918336, 1.652224, 4.499616, 8.561088] |
| separate_bmm_run.W4A8.active_dequant_bmm_median_ms | [0.927616, 0.925984, 0.953312, 1.486304, 3.896704, 7.438752] |
| separate_bmm_run.W4A8.packed_backward_median_ms | [0.92768, 0.959456, 0.974496, 1.523776, 4.200896, 7.769952] |
| separate_bmm_run.W4A8.packed_peak_mib | [672.298, 674.376, 691.005, 824.033, 1280.129, 1888.257] |
| separate_bmm_run.W4A8.active_dequant_bmm_peak_mib | [672.297, 674.375, 691.0, 824.0, 1328.0, 2320.0] |
| separate_bmm_run.W4A8.graph_different_bf16 | [0, 0, 0, 0, 0, 0] |
| separate_bmm_run.W4A8.bmm_different_bf16 | [0, 0, 0, 0, 0, 0] |

## w4a16_ep1_training

| key | value |
| --- | --- |
| warmups | 2 |
| samples | 5 |
| tokens | 4096 |
| active_experts | 896 |
| min_rows | 48 |
| max_rows | 101 |
| base.forward_samples_ms | [47.302593, 47.269695, 47.224033, 47.325153, 47.344578] |
| base.backward_samples_ms | [42.704639, 42.689087, 42.750305, 42.797855, 42.76416] |
| base.forward_peak_mib | 1936.27 |
| base.backward_peak_mib | 1888.25 |
| base.bitwise_repeatable_gradients | 2 |
| rank8.forward_samples_ms | [52.527294, 52.500351, 52.513889, 52.45763, 52.409504] |
| rank8.backward_samples_ms | [69.856285, 69.731102, 69.816605, 69.872963, 69.838333] |
| rank8.forward_peak_mib | 2501.27 |
| rank8.backward_peak_mib | 5085.25 |
| rank8.bitwise_repeatable_gradients | 6 |
| rank8.bitwise_split_tokens | [1, 2048, 2047] |

## checkpoint_audit

| key | value |
| --- | --- |
| checkpoint | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| active | [0, 52, 110, 168, 225, 281, 338, 398, 447, 448, 560, 612, 700, 777, 818, 895] |
| physical_nccl | unverified |
| dispatcher.y | 0 |
| dispatcher.dx | 0 |
| dispatcher.dp | 0 |
| expert_0.w1.elements | 11010048 |
| expert_0.w1.bf16_bit_diff | 0 |
| expert_0.w1.fp32_bit_diff | 0 |
| expert_0.w3.elements | 11010048 |
| expert_0.w3.bf16_bit_diff | 0 |
| expert_0.w3.fp32_bit_diff | 0 |
| expert_0.w2.elements | 11010048 |
| expert_0.w2.bf16_bit_diff | 0 |
| expert_0.w2.fp32_bit_diff | 0 |
| bank_sha256_unchanged | true |
| W4A16.route.tree_bit_diff | 0 |
| W4A16.route.accuracy.torch.float32.elements | 65536 |
| W4A16.route.accuracy.torch.float32.violations | 0 |
| W4A16.route.accuracy.torch.float32.max_abs | 9.1552734375e-05 |
| W4A16.route.accuracy.torch.float64.elements | 65536 |
| W4A16.route.accuracy.torch.float64.violations | 0 |
| W4A16.route.accuracy.torch.float64.max_abs | 7.212998036720819e-05 |
| W4A16.singleton_different_elements.17 | 0 |
| W4A16.singleton_different_elements.64 | 0 |
| W4A16.singleton_different_elements.512 | 0 |
| W4A16.singleton_different_elements.2048 | 0 |
| W4A16.owner_different_elements_by_ep.2 | 0 |
| W4A16.owner_different_elements_by_ep.4 | 0 |
| W4A16.owner_different_elements_by_ep.8 | 0 |
| W4A16.owner_different_elements_by_ep.16 | 0 |
| W4A16.owner_different_elements_by_ep.32 | 0 |
| W4A8.route.tree_bit_diff | 0 |
| W4A8.route.accuracy.torch.float32.elements | 65536 |
| W4A8.route.accuracy.torch.float32.violations | 0 |
| W4A8.route.accuracy.torch.float32.max_abs | 8.392333984375e-05 |
| W4A8.route.accuracy.torch.float64.elements | 65536 |
| W4A8.route.accuracy.torch.float64.violations | 0 |
| W4A8.route.accuracy.torch.float64.max_abs | 7.87594253779389e-05 |
| W4A8.singleton_different_elements.17 | 0 |
| W4A8.singleton_different_elements.64 | 0 |
| W4A8.singleton_different_elements.512 | 0 |
| W4A8.singleton_different_elements.2048 | 0 |
| W4A8.owner_different_elements_by_ep.2 | 0 |
| W4A8.owner_different_elements_by_ep.4 | 0 |
| W4A8.owner_different_elements_by_ep.8 | 0 |
| W4A8.owner_different_elements_by_ep.16 | 0 |
| W4A8.owner_different_elements_by_ep.32 | 0 |

## synthetic_block

| key | value |
| --- | --- |
| T | 4096 |
| ep_size | 1 |
| active_experts | 896 |
| tokens_per_split | [1, 32, 2048, 2015] |
| different_elements.W4A16.y | 0 |
| different_elements.W4A16.dx | 0 |
| different_elements.W4A16.dp | 0 |
| different_elements.W4A16.d_down | 0 |
| different_elements.W4A16.d_norm | 0 |
| different_elements.W4A16.d_up | 0 |
| different_elements.W4A16.d_gate_shared | 0 |
| different_elements.W4A16.d_up_shared | 0 |
| different_elements.W4A16.d_down_shared | 0 |
| different_elements.W4A16.d_A13 | 0 |
| different_elements.W4A16.d_B13 | 0 |
| different_elements.W4A16.d_A2 | 0 |
| different_elements.W4A16.d_B2 | 0 |
| different_elements.W4A16.no_grad_y | 0 |
| different_elements.W4A8.y | 0 |
| different_elements.W4A8.dx | 0 |
| different_elements.W4A8.dp | 0 |
| different_elements.W4A8.d_down | 0 |
| different_elements.W4A8.d_norm | 0 |
| different_elements.W4A8.d_up | 0 |
| different_elements.W4A8.d_gate_shared | 0 |
| different_elements.W4A8.d_up_shared | 0 |
| different_elements.W4A8.d_down_shared | 0 |
| different_elements.W4A8.d_A13 | 0 |
| different_elements.W4A8.d_B13 | 0 |
| different_elements.W4A8.d_A2 | 0 |
| different_elements.W4A8.d_B2 | 0 |
| different_elements.W4A8.no_grad_y | 0 |
