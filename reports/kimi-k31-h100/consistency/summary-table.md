# H100 projection consistency: summary

Data table for the charts `reports/kimi-k31-h100/consistency/h100.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| scope | projection-only CUDA SGD and local tensor copy; no model or RL loop |
| gpu | NVIDIA H100 80GB HBM3 |
| torch | 2.8.0+cu129 |
| cuda | 12.9 |
| triton | 3.4.0 |
| seed | 924 |
| dtype | bfloat16 |
| base_revision | 8990c226ddc7a0d906a0defd41d5bd9566f8fd05 |
| shape | [16, 128, 4096] |
| rank | 8 |
| train_rows | 16 |
| rollout_rows_per_call | [5, 5, 5, 1] |
| strict.schema | kimi-k31.multiupdate-report.v1 |
| strict.run_id | h100-projection |
| strict.updates | 3 |
| strict.tokens | 64 |
| strict.mismatched_tokens | 0 |
| strict.pass | true |
| strict.scope | provided token captures and policy-update evidence |

## strict.rollouts (4 rows)

Same in every row: tokens=16; mismatched_tokens=0; mean_abs_diff=0; max_abs_diff=0; first_mismatch=null

| step | policy_digest |
|---|---|
| 0 | fa43239bcee7b97ca62f007cc68487560a39e19f74f3dde7486db3f98df8e471 |
| 1 | e26b6367f5eea1bb6b2c201d7b4f301b94eba4afc199b2a5d1ab33fee88abf74 |
| 2 | 9084e9b240ed08559813dd5b87334f4671f8f17f293460510c0c3578dd0b921c |
| 3 | 9160ba07f0a43d015ad439db66e8c40b3417fae1d7e6463e22130a3f955111e9 |

## native_vs_strict (4 rows)

Same in every row: tokens=16; mismatched_tokens=16

| mean_abs_diff | max_abs_diff |
|---|---|
| 0.000919968 | 0.00200653 |
| 0.00156128 | 0.00498772 |
| 0.00162038 | 0.00404882 |
| 0.00165963 | 0.00345945 |
