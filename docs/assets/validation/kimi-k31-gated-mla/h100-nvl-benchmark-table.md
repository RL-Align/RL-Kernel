# h100-nvl-benchmark.json

Data table for the charts in this directory. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| timestamp_utc | 2026-12-06T08:34:57.359704+00:00 |
| gpu | NVIDIA H100 NVL |
| capability | [9, 0] |
| shared_gpu | false |
| torch | 2.14.0+cu130 |
| cuda | 13.0 |
| triton | 3.8.0 |
| geometry.hidden_size | 7168 |
| geometry.num_attention_heads | 96 |
| geometry.q_lora_rank | 1536 |
| geometry.kv_lora_rank | 512 |
| geometry.qk_nope_head_dim | 128 |
| geometry.qk_rope_head_dim | 64 |
| geometry.v_head_dim | 128 |
| geometry.rms_norm_eps | 1e-05 |
| geometry.mla_use_nope | true |
| geometry.mla_use_output_gate | true |
| geometry.cast_profile | kimi_k31_bf16_fp32_accum_v1 |
| strict_profile.operator | gated_mla_projection_rope |
| strict_profile.backend | cuda_sm90 |
| strict_profile.linear | triton_sm90_fixed_tile |
| strict_profile.head_matmul | triton_sm90_fixed_tile |
| strict_profile.rmsnorm | cuda_rmsnorm |
| strict_profile.cast_profile | kimi_k31_bf16_fp32_accum_v1 |
| strict_profile.precision_profile | ws1-c1-v2 |
| strict_profile.mla_use_nope | true |
| strict_profile.split_k | false |
| method | Eager inference forward through both projections with supplied latent_out. CUDA events ... |
| warmup | 5 |
| samples | 20 |

## cases (6 rows)

| tokens | workload | strict.median_ms | strict.min_ms | strict.max_ms | strict.samples_ms | strict.baseline_allocated_bytes | strict.peak_allocated_bytes | strict.incremental_peak_allocated_bytes | native.median_ms | native.min_ms | native.max_ms | native.samples_ms | native.baseline_allocated_bytes | native.peak_allocated_bytes | native.incremental_peak_allocated_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | decode | 0.533104 | 0.529536 | 0.762848 | n=20 min=0.529536 max=0.762848 mean=0.54853 | 465553408 | 465889792 | 336384 | 0.33848 | 0.323456 | 0.46288 | n=20 min=0.323456 max=0.46288 mean=0.345453 | 499107840 | 499360768 | 252928 |
| 8 | decode | 0.553936 | 0.543872 | 1.01158 | n=20 min=0.543872 max=1.01158 mean=0.584118 | 499896320 | 502584320 | 2688000 | 0.354624 | 0.34528 | 0.668256 | n=20 min=0.34528 max=0.668256 mean=0.374994 | 499896320 | 501913600 | 2017280 |
| 64 | decode | 0.60928 | 0.606784 | 1.10758 | n=20 min=0.606784 max=1.10758 mean=0.636474 | 506204160 | 527839232 | 21635072 | 0.34768 | 0.336736 | 0.801952 | n=20 min=0.336736 max=0.801952 mean=0.377675 | 506204160 | 522342400 | 16138240 |
| 512 | prefill | 2.64773 | 2.45978 | 2.74672 | n=20 min=2.45978 max=2.74672 mean=2.62598 | 556666880 | 729747456 | 173080576 | 0.78464 | 0.760032 | 1.2863 | n=20 min=0.760032 max=1.2863 mean=0.808795 | 556666880 | 685903872 | 129236992 |
| 2048 | prefill | 12.1406 | 12.0668 | 12.2259 | n=20 min=12.0668 max=12.2259 mean=12.1488 | 729681920 | 1417940992 | 688259072 | 2.77091 | 2.75808 | 3.09731 | n=20 min=2.75808 max=3.09731 mean=2.78607 | 729681920 | 1246236672 | 516554752 |
| 4096 | prefill | 27.0326 | 24.6156 | 28.5209 | n=20 min=24.6156 max=28.5209 mean=26.4382 | 960368640 | 2336624640 | 1376256000 | 5.83088 | 5.77997 | 6.25149 | n=20 min=5.77997 max=6.25149 mean=5.86037 | 960368640 | 1993216000 | 1032847360 |
