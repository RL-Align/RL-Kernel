# Qwen3.8-27B pinned identity

This directory pins the foundation inputs for RFC #954 rows 01 and 02.

| File | Purpose |
| --- | --- |
| `checkpoint_manifest.json` | Row 01: HuggingFace revision, 10 non-weight artifacts, the safetensors index, and all 18 weight shards with size and SHA-256 |
| `arch_fingerprint.json` | Row 02: machine-checkable architecture, RoPE, norm, GDN layout and 1,199-key weight schema |
| `release_config.json` | Byte-identical copy of the pinned upstream `config.json` (4312 bytes, no BOM, no trailing newline, SHA-256 `191e0af2…`) used by the offline tests |
| `weight_keys.json` | Known-answer list of the 1,199 tensor names, used to recompute `keyset_sha256` independently of the index |

## Provenance

- Model: `Qwen/Qwen3.8-27B`
- Revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- License: Apache-2.0
- Weight index: 1,199 tensors, 18 shards, 55,562,855,904 bytes
- `config.json` SHA-256: `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab`
- `transformers_version`: `5.8.0.dev0` (the released Qwen3.6-27B config uses `4.57.1`)

The shard digests are the HuggingFace LFS SHA-256 values for the pinned revision.
They are not recomputed from tensor data at import time.

## Reproduce the offline checks

```bash
python -m pytest tests/models/qwen3_8 -q
```

## Authoritative real-checkpoint verification

These commands fail non-zero if any pinned artifact or shard digest drifts:

```bash
python -m rl_engine.models.qwen3_8.checkpoint_identity \
  --checkpoint-dir "$QWEN38_CHECKPOINT_DIR" --verify-shards all --json
python -m rl_engine.models.qwen3_8.arch_fingerprint \
  --manifest configs/models/qwen3_8_27b/checkpoint_manifest.json \
  --index "$QWEN38_CHECKPOINT_DIR/model.safetensors.index.json" --json
RLK_QWEN38_CHECKPOINT_DIR="$QWEN38_CHECKPOINT_DIR" RLK_QWEN38_REQUIRE_REAL=1 \
  python -m pytest tests/models/qwen3_8 -m real_checkpoint -q
```

The verifier hashes all 18 shards by default. `--verify-shards none` is an
explicit opt-out that still checks every shard exists with the pinned size but
skips streaming 55.6 GB of SHA-256. The `real_checkpoint` tests skip when
`RLK_QWEN38_CHECKPOINT_DIR` is unset unless `RLK_QWEN38_REQUIRE_REAL=1` is set,
which makes them fail instead.

The four JSON entries in this directory are symlinks to the packaged copies
under `rl_engine/models/qwen3_8/`, which are the single source. A checkout that
materializes symlinks as plain files still works as long as the copies are
byte-identical; `default_model_dir()` fails closed on mirror drift, and text
stubs that fail to parse as JSON fall back to the packaged copy.
