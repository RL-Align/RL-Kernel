# raw.json

Data table for the chart `h100.png`. Generated mechanically from the measurement json; the raw file is not committed.

| key | value |
| --- | --- |
| scope | single-device selected-token projection forward, generated BF16 inputs |
| gpu | NVIDIA H100 80GB HBM3 |
| torch | 2.8.0+cu129 |
| cuda | 12.9 |
| triton | 3.4.0 |
| binary_extension | false |
| driver | 595.112.07 |
| base_revision | 8990c226ddc7a0d906a0defd41d5bd9566f8fd05 |
| dtype | bfloat16 |
| seed | 924 |
| warmup | 8 |
| repeats | 30 |
| clock | synchronized CUDA events |
| memory | PyTorch allocator peak after cache reset |

## rows

Latency over the 30 timed calls, in ms.

| backend | shape | batch_size | baseline_allocated_bytes | peak_allocated_bytes | peak_reserved_bytes | median | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Native | 32 x 1024 x 32768 | 1 | 100729344 | 111215104 | 136314880 | 0.064896 | 0.063744 | 0.072352 |
| Triton | 32 x 1024 x 32768 | 1 | 100729344 | 100730880 | 136314880 | 3.600784 | 3.587744 | 3.768448 |
| Native | 128 x 1024 x 32768 | 1 | 100926464 | 142869504 | 153092096 | 0.080048 | 0.077120 | 0.086272 |
| Triton | 128 x 1024 x 32768 | 1 | 100926464 | 100928000 | 136314880 | 3.577648 | 3.568544 | 3.599808 |
| Native | 128 x 1024 x 163840 | 1 | 369361920 | 579077120 | 614465536 | 0.362320 | 0.360032 | 0.379456 |
| Triton | 128 x 1024 x 163840 | 1 | 369361920 | 369363456 | 404750336 | 17.418048 | 17.406240 | 17.868000 |
