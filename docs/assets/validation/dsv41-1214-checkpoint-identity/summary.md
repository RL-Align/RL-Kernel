# DeepSeek-V4.1-Flash-1214 Checkpoint Identity Gate (#1125 Task 01)

## Multi-Revision Provenance Registry (`0909` / `1017` / `1214`)

| rev | release | HF SHA | `config.json` SHA-256 | `index.json` SHA-256 | `model-00001` | Engram L1 / L14 SHA-256 | vision blocks | prompt |
|---|---|---|---|---|---|---|---|---|
| `0909` | 2026-09-09 | `314113f8a7da` | `8be45ce04760` | `74b0686a3d28` | 970.5 MB | `824db48813` / `976330f495` | `single_shard_00001` | `tokenizer_encode` |
| `1017` | 2026-10-17 | `08c8657f0229` | `8be45ce04760` | `74b0686a3d28` | 970.5 MB | `76a05106ec` / `9dc51433e1` | `single_shard_00001` | `tokenizer_encode` |
| `1214` | 2026-12-14 | `8108c1f477ea` | `8be45ce04760` | `defec104573a` | 148.0 MB | `d2f2b00b19` / `56f2a0e34e` | `multishard_00003_00034` | `prompt_boundary_v1` |

## Fail-Closed Verification Probes

| probe | expected | result |
|---|---|---|
| `release_config_sha256_0909` | pass | PASS |
| `release_config_sha256_1017` | pass | PASS |
| `release_config_sha256_1214` | pass | PASS |
| `tampered_config_rejected` | reject | PASS |
| `missing_tokenizer_rejected` | reject | PASS |
| `real_1214_metadata_verified` | pass | PASS |
| `cross_revision_1214_as_1017_rejected` | reject | PASS |
