# Qwen3.8-27B fixtures (RFC #954 row 07)

**These fixtures never count as full-model evidence.** A result on 4 or 8 layers says nothing
about the 64-layer released checkpoint (RFC #954 section 4 item 6).

| File | Content |
| --- | --- |
| `fixture_slices.json` | The slicing record: source revision, and for every tensor its source shard, dtype, shape, size and SHA-256 |
| `length_set.json` | L0 / L1 (prompt, response) lengths and the SHA-256 of each case's token IDs |
| `test_fixtures.py` | Fail-closed checks of both, plus `real_checkpoint` checks on the real weights |

No weights are committed. transformers calls the model family `qwen3_5`.

## Slicing

Source: `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (Apache-2.0),
the checkpoint pinned by rows 01 / 02 under `configs/models/qwen3_8_27b/`.

| Fixture | Decoder layers | Layer types | Tensors | Tensor bytes |
| --- | --- | --- | --- | --- |
| `l4` | 0-3 | 3 GDN, 1 gated attention | 56 | 8,129,753,408 |
| `l8` | 0-7 | (3 GDN, 1 gated attention) x 2 | 109 | 11,173,902,976 |

Both also keep `embed_tokens`, the final `norm` and the untied `lm_head`. Only the number of
layers changes: every tensor keeps its full shape, its stored BF16 dtype and its checkpoint
name. The vision tower and MTP (Phase B) are left out. `config.json` of a fixture is the pinned
one with `num_hidden_layers` and `layer_types` cut.

Building a fixture needs only the shards that hold those tensors (1, 2, 3, 16 and 18):

```bash
python -m rl_engine.validation.fixtures.qwen3_8_slices materialize \
  --checkpoint-dir "$QWEN38_CHECKPOINT_DIR" --fixture l4 --out-dir "$FIXTURE_DIR"
python -m rl_engine.validation.fixtures.qwen3_8_slices verify --fixture-dir "$FIXTURE_DIR"
```

`materialize` hashes each tensor as it copies it and writes nothing on a mismatch.
`build-manifest` regenerates `fixture_slices.json`. It runs the row 01 verifier first, which
checks the SHA-256 of the shards it reads and needs all 18 shards and the non-weight files to be
present.

## Length set

Token IDs come from SHA-256 in counter mode (`rl_engine/validation/fixtures/qwen3_8_lengths.py`)
and stay below the first special token (248044). Positions are text-only. Cases with one
`sequence_id` are prefixes of one stream, so the same tokens can be split into prompt and
response at different points.

- L0, at most 1,024 tokens: around the conv width (4), around powers of two, and 1,024 tokens
  split at three points.
- L1, more than 1,024 and at most 8,192 tokens (prompt at most 1,024, response at most 7,168;
  anything shorter is L0): the #377 workload
  `1024 + 7168` on two streams, and shorter prompts or responses to batch with it.

A shorter length never certifies a longer one.

## Checks

```bash
python -m pytest tests/models/qwen3_8/test_fixtures.py -q
RLK_QWEN38_CHECKPOINT_DIR="$QWEN38_CHECKPOINT_DIR" RLK_QWEN38_REQUIRE_REAL=1 \
  python -m pytest tests/models/qwen3_8/test_fixtures.py -m real_checkpoint -q
```

The second command re-hashes all 109 tensors and loads the `l4` and `l8` slices into
transformers' `Qwen3_5ForCausalLM` on a GPU. That load shows a slice is complete; it is not strict or
native-parity evidence (reference goldens are row 63).

## Operator trace (RFC #954 row 04)

`rl_engine/runtime/provenance/operator_trace.py` defines the record (requested and actual
backend, kernel ID, dtype, accumulator, split policy, fallback, GDN state slot, KV page, rank)
and the check; `rl_engine/models/qwen3_8/operator_sites.py` lists what must appear for the first
`n` layers, for train (forward, backward) and rollout (prefill, decode; chunked prefill is
checked when recorded). With `RL_KERNEL_MODE=strict` a missing operator or field raises; `audit`
reports; `auto` and `off` skip.
The captures record a backward operator when a gradient reaches its forward output. That does not
show which backward kernel ran, so those records carry no kernel ID and strict reports it missing.
The `operator_sites` command below always checks: it raises under strict, otherwise audits, and
exits 1 on any problem.

```bash
python -m rl_engine.models.qwen3_8.operator_sites --num-layers 4 train.json rollout.json
python -m rl_engine.models.qwen3_8.reference_trace \
  --fixture-dir "$FIXTURE_DIR" --out-dir "$TRACE_DIR"
```

`reference_trace` captures a run of transformers' `Qwen3_5ForCausalLM`; it is not an engine
trace.

### Engine traces

`megatron_trace` runs one VIME `train_one_step` (the model and kernel flags of VIME's
Qwen3.8-27B recipe, one rank) and `vllm_trace` runs prefill, a later prompt chunk and decode
on vLLM. Both load a row 07 fixture and need the engine's own environment; the versions are
the ones pinned by the VIME image of the row 03 gate.

```bash
python -m rl_engine.models.qwen3_8.megatron_trace \
  --fixture-dir "$FIXTURE_DIR" --out-dir "$TRACE_DIR"
python -m rl_engine.models.qwen3_8.vllm_trace \
  --fixture-dir "$FIXTURE_DIR" --work-dir "$WORK_DIR" --out-dir "$TRACE_DIR"
python -m rl_engine.models.qwen3_8.operator_sites --num-layers 4 \
  "$TRACE_DIR/train.json" "$TRACE_DIR/rollout.json" --mode audit
```

RL-Kernel kernels do not emit these records yet; the engine bindings (rows 38 / 39) have to
call `OperatorTrace.record`. Native execution (transformers, Megatron, vLLM) declares no
accumulator or split policy, so strict rejects all three traces.
