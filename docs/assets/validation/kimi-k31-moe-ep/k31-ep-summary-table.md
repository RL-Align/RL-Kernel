# k31-ep-summary.json

Data table for the charts `k31-ep-controls.png`, `k31-ep-load.png`, `k31-ep-timing.png`. Generated mechanically from the measurement json; the raw file is not committed.

`vs EP1`: elements compared bitwise with the EP1 run; `equal` covers all five tensors.

| EP | nodes | case | global tokens | tokens per rank | vs EP1: out | vs EP1: logp | vs EP1: dx | vs EP1: ids | vs EP1: latent_combine_fp32 | equal | trace vs EP1 | run to run | R3 same EP | R3 EP to EP1 | R3 perturbed detected | pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | prefill | 2048 | 1024 on every rank | 14680064 | 2048 | 14680064 | 32768 | 7340032 | yes | yes | yes | yes | yes | yes | yes |
| 2 | 1 | uneven | 103 | 103 / 0 | 738304 | 103 | 738304 | 1648 | 369152 | yes | yes | yes | yes | yes | yes | yes |
| 2 | 1 | decode | 2 | 1 on every rank | 14336 | 2 | 14336 | 32 | 7168 | yes | yes | yes | yes | yes | yes | yes |
| 2 | 1 | one-rank | 128 | 0 / 128 | 917504 | 128 | 917504 | 2048 | 458752 | yes | yes | yes | yes | yes | yes | yes |
| 2 | 1 | empty-first | 32 | 0 / 32 | 229376 | 32 | 229376 | 512 | 114688 | yes | yes | yes | yes | yes | yes | yes |
| 4 | 1 | prefill | 2048 | 512 on every rank | 14680064 | 2048 | 14680064 | 32768 | 7340032 | yes | yes | yes | yes | yes | yes | yes |
| 4 | 1 | uneven | 82 | 2 / 11 / 0 / 69 | 587776 | 82 | 587776 | 1312 | 293888 | yes | yes | yes | yes | yes | yes | yes |
| 4 | 1 | decode | 4 | 1 on every rank | 28672 | 4 | 28672 | 64 | 14336 | yes | yes | yes | yes | yes | yes | yes |
| 4 | 1 | one-rank | 128 | 0 / 0 / 0 / 128 | 917504 | 128 | 917504 | 2048 | 458752 | yes | yes | yes | yes | yes | yes | yes |
| 4 | 1 | empty-first | 96 | 0 / 32 / 32 / 32 | 688128 | 96 | 688128 | 1536 | 344064 | yes | yes | yes | yes | yes | yes | yes |
| 8 | 1 | prefill | 2048 | 256 on every rank | 14680064 | 2048 | 14680064 | 32768 | 7340032 | yes | yes | yes | yes | yes | yes | yes |
| 8 | 1 | uneven | 289 | 24 / 105 / 17 / 67 / 0 / 20 / 0 / 56 | 2071552 | 289 | 2071552 | 4624 | 1035776 | yes | yes | yes | yes | yes | yes | yes |
| 8 | 1 | decode | 8 | 1 on every rank | 57344 | 8 | 57344 | 128 | 28672 | yes | yes | yes | yes | yes | yes | yes |
| 8 | 1 | one-rank | 128 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 128 | 917504 | 128 | 917504 | 2048 | 458752 | yes | yes | yes | yes | yes | yes | yes |
| 8 | 1 | empty-first | 224 | 0 / 32 / 32 / 32 / 32 / 32 / 32 / 32 | 1605632 | 224 | 1605632 | 3584 | 802816 | yes | yes | yes | yes | yes | yes | yes |
| 16 | 2 | prefill | 2048 | 128 on every rank | 14680064 | 2048 | 14680064 | 32768 | 7340032 | yes | yes | yes | yes | yes | yes | yes |
| 16 | 2 | uneven | 511 | 52 / 1 / 11 / 45 / 0 / 63 / 49 / 7 / 0 / 20 / 62 / 59 / 37 / 43 / 18 / 44 | 3662848 | 511 | 3662848 | 8176 | 1831424 | yes | yes | yes | yes | yes | yes | yes |
| 16 | 2 | decode | 16 | 1 on every rank | 114688 | 16 | 114688 | 256 | 57344 | yes | yes | yes | yes | yes | yes | yes |
| 16 | 2 | one-rank | 128 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 128 | 917504 | 128 | 917504 | 2048 | 458752 | yes | yes | yes | yes | yes | yes | yes |
| 16 | 2 | empty-first | 480 | 0 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 | 3440640 | 480 | 3440640 | 7680 | 1720320 | yes | yes | yes | yes | yes | yes | yes |
| 32 | 4 | prefill | 2048 | 64 on every rank | 14680064 | 2048 | 14680064 | 32768 | 7340032 | yes | yes | yes | yes | yes | yes | yes |
| 32 | 4 | uneven | 579 | 24 / 26 / 23 / 29 / 30 / 10 / 1 / 8 / 19 / 20 / 16 / 26 / 25 / 19 / 15 / 23 / 0 / 2 / 23 / 9 / 17 / 15 / 3 / 28 / 17 / 29 / 13 / 11 / 30 / 29 / 15 / 24 | 4150272 | 579 | 4150272 | 9264 | 2075136 | yes | yes | yes | yes | yes | yes | yes |
| 32 | 4 | decode | 32 | 1 on every rank | 229376 | 32 | 229376 | 512 | 114688 | yes | yes | yes | yes | yes | yes | yes |
| 32 | 4 | one-rank | 128 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 128 | 917504 | 128 | 917504 | 2048 | 458752 | yes | yes | yes | yes | yes | yes | yes |
| 32 | 4 | empty-first | 992 | 0 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 / 32 | 7110656 | 992 | 7110656 | 15872 | 3555328 | yes | yes | yes | yes | yes | yes | yes |

## Non-strict combine orders (elements changed)

| EP | case | expert_id_asc_fp32: FP32 latent | expert_id_asc_fp32: BF16 out | expert_id_asc_fp32: detected | ep_rank_partials_fp32: FP32 latent | ep_rank_partials_fp32: BF16 out | ep_rank_partials_fp32: detected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | prefill | 101 | 0 | yes | 2293 | 0 | yes |
| 2 | uneven | 3 | 0 | yes | 104 | 0 | yes |
| 2 | decode | 0 | 0 | yes | 4 | 0 | yes |
| 2 | one-rank | 6 | 0 | yes | 121 | 0 | yes |
| 2 | empty-first | 0 | 0 | yes | 35 | 0 | yes |
| 4 | prefill | 101 | 0 | yes | 2298 | 0 | yes |
| 4 | uneven | 1 | 0 | yes | 84 | 0 | yes |
| 4 | decode | 0 | 0 | yes | 6 | 0 | yes |
| 4 | one-rank | 6 | 0 | yes | 121 | 0 | yes |
| 4 | empty-first | 2 | 0 | yes | 93 | 0 | yes |
| 8 | prefill | 101 | 0 | yes | 2288 | 0 | yes |
| 8 | uneven | 16 | 0 | yes | 325 | 0 | yes |
| 8 | decode | 0 | 0 | yes | 10 | 0 | yes |
| 8 | one-rank | 6 | 0 | yes | 123 | 0 | yes |
| 8 | empty-first | 10 | 0 | yes | 249 | 0 | yes |
| 16 | prefill | 101 | 0 | yes | 2283 | 0 | yes |
| 16 | uneven | 28 | 0 | yes | 605 | 0 | yes |
| 16 | decode | 0 | 0 | yes | 20 | 0 | yes |
| 16 | one-rank | 6 | 0 | yes | 122 | 0 | yes |
| 16 | empty-first | 26 | 0 | yes | 551 | 0 | yes |
| 32 | prefill | 101 | 0 | yes | 2284 | 0 | yes |
| 32 | uneven | 29 | 0 | yes | 682 | 0 | yes |
| 32 | decode | 0 | 0 | yes | 35 | 0 | yes |
| 32 | one-rank | 6 | 0 | yes | 122 | 0 | yes |
| 32 | empty-first | 47 | 0 | yes | 1117 | 0 | yes |
