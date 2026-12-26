# H100 selected-token projection: latency, throughput and memory

Data table for the charts `reports/kimi-k31-h100/performance/h100.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| scope | single-device selected-token projection forward, generated BF16 inputs |
| gpu | NVIDIA H100 80GB HBM3 |
| torch | 2.8.0+cu129 |
| cuda | 12.9 |
| triton | 3.4.0 |
| driver | 595.112.07 |
| base_revision | 8990c226ddc7a0d906a0defd41d5bd9566f8fd05 |
| dtype | bfloat16 |
| seed | 924 |
| warmup | 8 |
| repeats | 30 |
| clock | synchronized CUDA events |
| memory | PyTorch allocator peak after cache reset |

## rows (6 rows)

Same in every row: batch_size=1

| backend | shape | latency_ms | baseline_allocated_bytes | peak_allocated_bytes | peak_reserved_bytes |
|---|---|---|---|---|---|
| Native | [32, 1024, 32768] | n=30 min=0.063744 median=0.064896 max=0.072352 mean=0.0653536 | 100729344 | 111215104 | 136314880 |
| Triton | [32, 1024, 32768] | n=30 min=3.58774 median=3.60078 max=3.76845 mean=3.63683 | 100729344 | 100730880 | 136314880 |
| Native | [128, 1024, 32768] | n=30 min=0.07712 median=0.080048 max=0.086272 mean=0.0802123 | 100926464 | 142869504 | 153092096 |
| Triton | [128, 1024, 32768] | n=30 min=3.56854 median=3.57765 max=3.59981 mean=3.57875 | 100926464 | 100928000 | 136314880 |
| Native | [128, 1024, 163840] | n=30 min=0.360032 median=0.36232 max=0.379456 mean=0.36321 | 369361920 | 579077120 | 614465536 |
| Triton | [128, 1024, 163840] | n=30 min=17.4062 median=17.418 max=17.868 mean=17.4398 | 369361920 | 369363456 | 404750336 |
