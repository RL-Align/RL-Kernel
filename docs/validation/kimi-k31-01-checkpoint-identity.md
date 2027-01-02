# Kimi-K3.1 checkpoint identity report

Verification report of `rl_engine/models/kimi_k31/checkpoint_identity.py`. Generated mechanically from the report json; the raw file is not committed.

| key | value |
| --- | --- |
| schema_version | kimi_k31.checkpoint_verification_report.v1 |
| mode | partial_shards |
| checkpoint_dir | `<KIMI_K31_CHECKPOINT_DIR>` |
| manifest_digest | 28ba3c02780a72d305f4c9fa0c2290ac74b8a80832438f98481e23ddc2bc621b |
| expected_identity.repo_id | moonshotai/Kimi-K3.1-Pro |
| expected_identity.commit_sha | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| declared_identity.repo_id.value | moonshotai/Kimi-K3.1-Pro |
| declared_identity.repo_id.status | matched |
| declared_identity.commit_sha.value | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| declared_identity.commit_sha.status | matched |
| verified_files_count | 15 |
| missing_optional_files | [] |
| index_verified | true |
| index_summary_checked.filename | model.safetensors.index.json |
| index_summary_checked.total_weight_bytes | 1561217377280 |
| index_summary_checked.num_tensors | 497340 |
| index_summary_checked.num_shards | 96 |
| index_summary_checked.per_shard_tensor_counts_matched | 96 |
| index_summary_checked.prefix_tensor_counts.language_model | 497172 |
| index_summary_checked.prefix_tensor_counts.mm_projector | 3 |
| index_summary_checked.prefix_tensor_counts.vision_tower | 165 |
| all_shards_verified_locally | false |
| verification_scope_summary | partial_shards: 1/96 shards byte-verified locally by SHA-256; 95/96 shards unverified locally (pinned via HF LFS metadata) |
| shard_digests_verified | true |
| verified_shards_count | 1 |
| verified_shards | ["model-00095-of-000096.safetensors"] |
| structure_checked_shards_count | 0 |
| structure_checked_shards | [] |
| unverified_shards_count | 95 |
| total_shards | 96 |
| shard_details | [{"path": "model-00095-of-000096.safetensors", "shard_index": 95, "size_bytes": 92289328, "header_bytes": 296, "num_tensors": 3, "expected_sha256": "db95f23534af1cb3b09d321d632b87f2103865fda2e96734c83379d80c114cfe", "actual_sha256": "db95f23534af1cb3b09d321d632b87f2103865fda2e96734c83379d80c114cfe", "sha256_verified": true, "tensor_names_verified": true}] |
| hf_tree_audit.status | passed |
| hf_tree_audit.repo_id | moonshotai/Kimi-K3.1-Pro |
| hf_tree_audit.commit_sha | 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 |
| hf_tree_audit.shards_matched | 96 |
| hf_tree_audit.shards_total | 96 |
| hf_tree_audit.artifacts_matched | 15 |
| hf_tree_audit.artifacts_total | 15 |
| hf_tree_audit.excluded_matched | 1 |
| hf_tree_audit.total_repo_files_matched | 112 |

Verified files: `.gitattributes`, `LICENSE`, `README.md`, `config.json`, `configuration_kimi_k3.py`, `encoding_k3.py`, `generation_config.json`, `kimi_k3_processor.py`, `kimi_k3_vision_processing.py`, `media_utils.py`, `model.safetensors.index.json`, `preprocessor_config.json`, `tiktoken.model`, `tokenization_kimi.py`, `tokenizer_config.json`.

Unverified shards: 95, `model-00001-of-000096.safetensors` to `model-00096-of-000096.safetensors`, without the verified shard above.
