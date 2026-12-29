# Kimi-K3.1 full 93-layer text chain (RFC #924 item 29)

Checkpoint: `moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, full: 96/96 shards byte-verified locally. 16 x NVIDIA B200 (2 nodes), one contiguous layer range per rank. Fixture: tokens_file, requests [2304, 416, 128] (2848 tokens); rollout chunk 512, 16 decode tokens per request. Code `ab07be5f530f`.

Train NLL (mean -logp over 2848 next tokens): 0.4500; logp SHA-256 `bd4e99c7c166fda9`.

| cell | comparison | boundaries compared | identical | logp rows differing | result | first drift |
|---|---|---|---|---|---|---|
| S1_train_vs_rollout | strict train vs this run | 2820 | 2820 | 0 | bitwise | - |
| S2_train_reordered | strict train vs this run | 2820 | 2820 | 0 | bitwise | - |
| S3_train_subset [0+2] | strict train vs this run | 2820 | 2820 | 0 | bitwise | - |
| S3_train_subset [1] | strict train vs this run | 2820 | 2820 | 0 | bitwise | - |
| S4_rollout_other_schedule | strict train vs this run | 2820 | 2820 | 0 | bitwise | - |
| C1_cublas_gemm | strict train vs this run | 2820 | 15 | 2657 | detected, localized | L0 attention/q_proj (req 0) |
| C2_arrival_combine | strict train vs this run | 2820 | 60 | 2618 | detected, localized | L1 moe_mlp/moe_combine (req 0) |
| C3_stale_expert | strict train vs this run | 2820 | 1414 | 2139 | detected, localized | L46 moe_mlp/expert_out (req 0) |

| rank | layers | load s | resident GiB | peak GiB |
|---|---|---|---|---|
| 0 | 0-5 | 71.4 | 83.1 | 88.4 |
| 1 | 6-11 | 80.8 | 94.2 | 99.5 |
| 2 | 12-17 | 80.8 | 94.6 | 99.8 |
| 3 | 18-23 | 80.9 | 94.2 | 99.5 |
| 4 | 24-29 | 82.0 | 94.6 | 99.8 |
| 5 | 30-35 | 81.9 | 94.2 | 99.5 |
| 6 | 36-41 | 81.8 | 94.6 | 99.8 |
| 7 | 42-47 | 82.3 | 94.2 | 99.5 |
| 8 | 48-53 | 81.1 | 94.6 | 99.9 |
| 9 | 54-59 | 81.2 | 94.2 | 99.5 |
| 10 | 60-65 | 81.4 | 94.6 | 99.9 |
| 11 | 66-71 | 81.4 | 94.2 | 99.5 |
| 12 | 72-77 | 81.4 | 94.6 | 99.9 |
| 13 | 78-83 | 81.2 | 94.2 | 99.5 |
| 14 | 84-89 | 81.4 | 94.6 | 99.9 |
| 15 | 90-92 | 44.5 | 48.9 | 54.1 |

Timing (seconds, whole pipeline):

- C1_cublas_gemm: 390.1
- C2_arrival_combine: 621.7
- C3_stale_expert: 621.0
- S0_train: 335.7
- S1_train_vs_rollout: 635.5
- S2_train_reordered: 291.0
- S4_rollout_other_schedule: 790.6
