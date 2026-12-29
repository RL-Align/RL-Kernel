# full93_stage_maps.json

Data table for the charts `k31pp-consistency.png`, `k31pp-footprint.png`, `k31pp-timing.png`, `k31pp-wire.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| pp2_block_aligned.contract | k31-pipeline-v1 |
| pp2_block_aligned.num_layers | 93 |
| pp2_block_aligned.block_size | 12 |
| pp2_block_aligned.policy | block_aligned |
| pp2_block_aligned.pp | 2 |
| pp2_block_aligned.cuts | [48] |
| pp2_block_aligned.block_start_cuts | [48] |
| pp2_block_aligned.checkpoint_keys_total | 497172 |
| pp2_block_aligned.wire_bytes_per_token | [71680] |
| pp4_block_aligned.contract | k31-pipeline-v1 |
| pp4_block_aligned.num_layers | 93 |
| pp4_block_aligned.block_size | 12 |
| pp4_block_aligned.policy | block_aligned |
| pp4_block_aligned.pp | 4 |
| pp4_block_aligned.cuts | [24, 48, 72] |
| pp4_block_aligned.block_start_cuts | [24, 48, 72] |
| pp4_block_aligned.checkpoint_keys_total | 497172 |
| pp4_block_aligned.wire_bytes_per_token | [43008, 71680, 100352] |
| pp8_block_aligned.contract | k31-pipeline-v1 |
| pp8_block_aligned.num_layers | 93 |
| pp8_block_aligned.block_size | 12 |
| pp8_block_aligned.policy | block_aligned |
| pp8_block_aligned.pp | 8 |
| pp8_block_aligned.cuts | [12, 24, 36, 48, 60, 72, 84] |
| pp8_block_aligned.block_start_cuts | [12, 24, 36, 48, 60, 72, 84] |
| pp8_block_aligned.checkpoint_keys_total | 497172 |
| pp8_block_aligned.wire_bytes_per_token | [28672, 43008, 57344, 71680, 86016, 100352, 114688] |
| pp16_even_layers.contract | k31-pipeline-v1 |
| pp16_even_layers.num_layers | 93 |
| pp16_even_layers.block_size | 12 |
| pp16_even_layers.policy | even_layers |
| pp16_even_layers.pp | 16 |
| pp16_even_layers.cuts | n=15 min=6 max=88 mean=47.8 |
| pp16_even_layers.mid_block_cuts | [6, 18, 30, 42, 54, 66, 78, 83, 88] |
| pp16_even_layers.block_start_cuts | [12, 24, 36, 48, 60, 72] |
| pp16_even_layers.checkpoint_keys_total | 497172 |
| pp16_even_layers.wire_bytes_per_token | n=15 min=28672 max=129024 mean=75502.9 |

## pp2_block_aligned.stages (2 rows)

| pp_rank | lo | hi | entries_in | entries_out | first | last |
|---|---|---|---|---|---|---|
| 0 | 0 | 48 | 0 | 4 | true | false |
| 1 | 48 | 93 | 4 | 8 | false | true |

## pp2_block_aligned.boundaries (1 rows)

| layer | src | dst | entries | mid_block | receiver_pushes |
|---|---|---|---|---|---|
| 48 | 0 | 1 | 4 | false | true |

## pp2_block_aligned.per_stage (2 rows)

| pp_rank | kda_layers | dsa_layers | dense_layers | attn_res_blocks | checkpoint_keys |
|---|---|---|---|---|---|
| 0 | n=36 min=0 max=46 mean=23 | [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] | [0] | [0, 1, 2, 3] | 254000 |
| 1 | n=33 min=48 max=90 mean=69 | [51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92] |  | [4, 5, 6, 7] | 243172 |

## pp2_block_aligned.footprint (2 rows)

| pp_rank | attention_bytes | mlp_bytes | norm_attnres_bytes | embedding_bytes | head_bytes | total_bytes |
|---|---|---|---|---|---|---|
| 0 | 44366181888 | 758256584960 | 4128768 | 2348810240 | 0 | 804975705856 |
| 1 | 41194402176 | 724598864640 | 3870720 | 0 | 2348853248 | 768145990784 |

## pp4_block_aligned.stages (4 rows)

| pp_rank | lo | hi | entries_in | entries_out | first | last |
|---|---|---|---|---|---|---|
| 0 | 0 | 24 | 0 | 2 | true | false |
| 1 | 24 | 48 | 2 | 4 | false | false |
| 2 | 48 | 72 | 4 | 6 | false | false |
| 3 | 72 | 93 | 6 | 8 | false | true |

## pp4_block_aligned.boundaries (3 rows)

Same in every row: mid_block=false; receiver_pushes=true

| layer | src | dst | entries |
|---|---|---|---|
| 24 | 0 | 1 | 2 |
| 48 | 1 | 2 | 4 |
| 72 | 2 | 3 | 6 |

## pp4_block_aligned.per_stage (4 rows)

| pp_rank | kda_layers | dsa_layers | attn_res_blocks | checkpoint_keys |
|---|---|---|---|---|
| 0 | n=18 min=0 max=22 mean=11 | [3, 7, 11, 15, 19, 23] | [0, 1] | 124310 |
| 1 | n=18 min=24 max=46 mean=35 | [27, 31, 35, 39, 43, 47] | [2, 3] | 129690 |
| 2 | n=18 min=48 max=70 mean=59 | [51, 55, 59, 63, 67, 71] | [4, 5] | 129690 |
| 3 | n=15 min=72 max=90 mean=81 | [75, 79, 83, 87, 91, 92] | [6, 7] | 113482 |

## pp4_block_aligned.footprint (4 rows)

| pp_rank | attention_bytes | mlp_bytes | norm_attnres_bytes | embedding_bytes | head_bytes | total_bytes |
|---|---|---|---|---|---|---|
| 0 | 22183090944 | 371803857152 | 2064384 | 2348810240 | 0 | 396337822720 |
| 1 | 22183090944 | 386452727808 | 2064384 | 0 | 0 | 408637883136 |
| 2 | 22183090944 | 386452727808 | 2064384 | 0 | 0 | 408637883136 |
| 3 | 19011311232 | 338146136832 | 1806336 | 0 | 2348853248 | 359508107648 |

## pp8_block_aligned.stages (8 rows)

| pp_rank | lo | hi | entries_in | entries_out | first | last |
|---|---|---|---|---|---|---|
| 0 | 0 | 12 | 0 | 1 | true | false |
| 1 | 12 | 24 | 1 | 2 | false | false |
| 2 | 24 | 36 | 2 | 3 | false | false |
| 3 | 36 | 48 | 3 | 4 | false | false |
| 4 | 48 | 60 | 4 | 5 | false | false |
| 5 | 60 | 72 | 5 | 6 | false | false |
| 6 | 72 | 84 | 6 | 7 | false | false |
| 7 | 84 | 93 | 7 | 8 | false | true |

## pp8_block_aligned.boundaries (7 rows)

Same in every row: mid_block=false; receiver_pushes=true

| layer | src | dst | entries |
|---|---|---|---|
| 12 | 0 | 1 | 1 |
| 24 | 1 | 2 | 2 |
| 36 | 2 | 3 | 3 |
| 48 | 3 | 4 | 4 |
| 60 | 4 | 5 | 5 |
| 72 | 5 | 6 | 6 |
| 84 | 6 | 7 | 7 |

## pp8_block_aligned.per_stage (8 rows)

| pp_rank | kda_layers | dsa_layers | attn_res_blocks | checkpoint_keys |
|---|---|---|---|---|
| 0 | [0, 1, 2, 4, 5, 6, 8, 9, 10] | [3, 7, 11] | [0] | 59465 |
| 1 | [12, 13, 14, 16, 17, 18, 20, 21, 22] | [15, 19, 23] | [1] | 64845 |
| 2 | [24, 25, 26, 28, 29, 30, 32, 33, 34] | [27, 31, 35] | [2] | 64845 |
| 3 | [36, 37, 38, 40, 41, 42, 44, 45, 46] | [39, 43, 47] | [3] | 64845 |
| 4 | [48, 49, 50, 52, 53, 54, 56, 57, 58] | [51, 55, 59] | [4] | 64845 |
| 5 | [60, 61, 62, 64, 65, 66, 68, 69, 70] | [63, 67, 71] | [5] | 64845 |
| 6 | [72, 73, 74, 76, 77, 78, 80, 81, 82] | [75, 79, 83] | [6] | 64845 |
| 7 | [84, 85, 86, 88, 89, 90] | [87, 91, 92] | [7] | 48637 |

## pp8_block_aligned.footprint (8 rows)

| pp_rank | attention_bytes | mlp_bytes | norm_attnres_bytes | embedding_bytes | head_bytes | total_bytes |
|---|---|---|---|---|---|---|
| 0 | 11091545472 | 178577493248 | 1032192 | 2348810240 | 0 | 192018881152 |
| 1 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 2 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 3 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 4 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 5 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 6 | 11091545472 | 193226363904 | 1032192 | 0 | 0 | 204318941568 |
| 7 | 7919765760 | 144919772928 | 774144 | 0 | 2348853248 | 155189166080 |

## pp16_even_layers.stages (16 rows)

| pp_rank | lo | hi | entries_in | entries_out | first | last |
|---|---|---|---|---|---|---|
| 0 | 0 | 6 | 0 | 1 | true | false |
| 1 | 6 | 12 | 1 | 1 | false | false |
| 2 | 12 | 18 | 1 | 2 | false | false |
| 3 | 18 | 24 | 2 | 2 | false | false |
| 4 | 24 | 30 | 2 | 3 | false | false |
| 5 | 30 | 36 | 3 | 3 | false | false |
| 6 | 36 | 42 | 3 | 4 | false | false |
| 7 | 42 | 48 | 4 | 4 | false | false |
| 8 | 48 | 54 | 4 | 5 | false | false |
| 9 | 54 | 60 | 5 | 5 | false | false |
| 10 | 60 | 66 | 5 | 6 | false | false |
| 11 | 66 | 72 | 6 | 6 | false | false |
| 12 | 72 | 78 | 6 | 7 | false | false |
| 13 | 78 | 83 | 7 | 7 | false | false |
| 14 | 83 | 88 | 7 | 8 | false | false |
| 15 | 88 | 93 | 8 | 8 | false | true |

## pp16_even_layers.boundaries (15 rows)

| layer | src | dst | entries | mid_block | receiver_pushes |
|---|---|---|---|---|---|
| 6 | 0 | 1 | 1 | true | false |
| 12 | 1 | 2 | 1 | false | true |
| 18 | 2 | 3 | 2 | true | false |
| 24 | 3 | 4 | 2 | false | true |
| 30 | 4 | 5 | 3 | true | false |
| 36 | 5 | 6 | 3 | false | true |
| 42 | 6 | 7 | 4 | true | false |
| 48 | 7 | 8 | 4 | false | true |
| 54 | 8 | 9 | 5 | true | false |
| 60 | 9 | 10 | 5 | false | true |
| 66 | 10 | 11 | 6 | true | false |
| 72 | 11 | 12 | 6 | false | true |
| 78 | 12 | 13 | 7 | true | false |
| 83 | 13 | 14 | 7 | true | false |
| 88 | 14 | 15 | 8 | true | false |

## pp16_even_layers.per_stage (16 rows)

| pp_rank | kda_layers | dsa_layers | attn_res_blocks | checkpoint_keys |
|---|---|---|---|---|
| 0 | [0, 1, 2, 4, 5] | [3] | [0] | 27043 |
| 1 | [6, 8, 9, 10] | [7, 11] | [0] | 32422 |
| 2 | [12, 13, 14, 16, 17] | [15] | [1] | 32423 |
| 3 | [18, 20, 21, 22] | [19, 23] | [1] | 32422 |
| 4 | [24, 25, 26, 28, 29] | [27] | [2] | 32423 |
| 5 | [30, 32, 33, 34] | [31, 35] | [2] | 32422 |
| 6 | [36, 37, 38, 40, 41] | [39] | [3] | 32423 |
| 7 | [42, 44, 45, 46] | [43, 47] | [3] | 32422 |
| 8 | [48, 49, 50, 52, 53] | [51] | [4] | 32423 |
| 9 | [54, 56, 57, 58] | [55, 59] | [4] | 32422 |
| 10 | [60, 61, 62, 64, 65] | [63] | [5] | 32423 |
| 11 | [66, 68, 69, 70] | [67, 71] | [5] | 32422 |
| 12 | [72, 73, 74, 76, 77] | [75] | [6] | 32423 |
| 13 | [78, 80, 81, 82] | [79] | [6] | 27019 |
| 14 | [84, 85, 86] | [83, 87] | [6, 7] | 27018 |
| 15 | [88, 89, 90] | [91, 92] | [7] | 27022 |

## pp16_even_layers.footprint (16 rows)

| pp_rank | attention_bytes | mlp_bytes | norm_attnres_bytes | embedding_bytes | head_bytes | total_bytes |
|---|---|---|---|---|---|---|
| 0 | 5811701632 | 81964311296 | 516096 | 2348810240 | 0 | 90125339264 |
| 1 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 2 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 3 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 4 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 5 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 6 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 7 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 8 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 9 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 10 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 11 | 5279843840 | 96613181952 | 516096 | 0 | 0 | 101893541888 |
| 12 | 5811701632 | 96613181952 | 516096 | 0 | 0 | 102425399680 |
| 13 | 4754441728 | 80510984960 | 430080 | 0 | 0 | 85265856768 |
| 14 | 4222583936 | 80510984960 | 430080 | 0 | 0 | 84733998976 |
| 15 | 4222583936 | 80510984960 | 430080 | 0 | 2348853248 | 87082852224 |
