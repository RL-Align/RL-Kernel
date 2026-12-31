# Zero-context independent implementation review · Round 4

Reviewed target: commit 2f32f9cf (base 8d2aaa3d, 4 commits), GLM-5.4 RFC #1388 work item 04 implementation.
Scope statement: read only task-specified inputs: frozen design
`docs/architecture/glm54-capacity-fixture-design.md`,
`glm54-capacity-fixture-onepager.md`, `docs/assets/rfc/glm54/capacity-fixture-onepager.svg`;
implementation diff (`git log/diff --stat 8d2aaa3d..HEAD`, 13 files):
`rl_engine/models/glm_loop/{__init__.py,fixture.py,capacity.py,tiny_reference.py,fixture_manifest.json}`,
`tools/weights/build_glm54_fixture.py`,
`tests/models/glm_loop/{__init__.py,test_fixture_schema.py,test_fixture_remap.py,test_fixture_roundtrip.py,test_tiny_reference.py,test_capacity.py}`,
`tests/fixtures/glm_loop/tiny_golden_hashes.json`. Ran lightweight CPU checks:
`python3 --version`, `python3 -m pytest tests/models/glm_loop -q --durations=10` (75
passed, 1 skipped, skip is explicit slow 15-layer generation), and temporary `python3`
probes in `/tmp` (capacity values/config and malformed report inputs, extra shard tensor,
nonzero gates, alias expansion, tiny hooks, ValidationReport boundaries; no repository
writes). Did not read historical review records
(`docs/architecture/glm54-capacity-fixture-review.md`,
`reports/experiments/glm54-capacity-fixture/reviews/`), other repository implementation
files, or unrelated git history; did not run 15-layer large-file generation; modified no
code/tests/design docs/manifest/git state; only wrote this review file. Cross-checking
A1–A8, design §4.2–§4.7 and R1–R13 found no blocking issues.

## Blocking issues

None.

## Non-blocking suggestions

1. **NB-1** `rl_engine/models/glm_loop/fixture.py:781`: `schema_stats()` fills
   `e4m3_bytes` with `q_params * 2` (BF16 weight bytes) when `format == "bf16"`, but BF16
   fixtures have no E4M3 tensors; `SchemaStats.to_dict()` would emit misleading nonzero
   `e4m3_bytes` (manifest `_format_summary` and tests do not currently expose it). Set BF16
   branch to `0`, or name a separate field if BF16 quantizable weight bytes are needed.
2. **NB-2** `rl_engine/models/glm_loop/fixture.py:414-418`, `3649`, `3736`, `3508-3513`:
   malformed JSON types (still fail-closed, not silent pass) raise raw `TypeError`/
   `ValueError` instead of `FixtureError`: e.g. `config.json` `text_config.hidden_size:
   null` at `int(tc.get(...))`; build report `payload_bytes: null`/`shards.*.bytes: null`
   at `int(...)`; sliced manifest `source.layer_map: 5` at `list(...)`. These also bypass
   the clean error path in `tools/weights/build_glm54_fixture.py:195-198` `except
   FixtureError` (CLI still exits nonzero with traceback). Wrap conversions in
   `FixtureError` with section context.
3. **NB-3** `rl_engine/models/glm_loop/tiny_reference.py:363-366`: non-tensor `input_ids`
   sequence goes directly to `torch.tensor(list(input_ids), dtype=torch.long)` without
   element type checks; observed `tiny_reference_forward([0.9, 1.2])` gives `(0, 1)` and
   `[True, False]` gives `(1, 0)` (silent truncation/bool-to-int), while tensor path
   correctly rejects float dtype. Validate each sequence element is int and non-bool before
   constructing tensor.
4. **NB-4** `rl_engine/models/glm_loop/capacity.py:419-428` (also `364-365`):
   `analyze_capacity` accepts arbitrary `provenance` strings; observed `provenance="bogus"`
   written verbatim to `fixture.provenance` with `seed` None; `scenario.seq_len` also lacks
   type/integer validation. Capacity model is an analytic report and fixture manifest/
   validator enforce provenance, not a silent validation pass, but constrain `provenance ∈
   {synthetic, sliced}` (and synthetic seed int) to avoid report values outside design
   vocabulary.
5. **NB-5** `rl_engine/models/glm_loop/fixture.py:919-924`: `remap_plan(config, *,
   source_layout=..., source_experts=...)` makes `source_layout`/`source_experts`
   keyword-only, while design §4.4 suggested signature allows positional arguments
   (`remap_plan(config, source_layout=(...), source_experts=256)`); literal design call
   `remap_plan(cfg, (26,28,2,24), 256)` raises `TypeError`. Relax to positional-or-keyword
   (or mark keyword-only explicitly in interface docs); internal/tests use keywords, no
   current behavior impact.
6. **NB-6** `tools/weights/build_glm54_fixture.py:84-103` and
   `fixture.py:2344-2355`: `build --formats both --slice-source PATH` necessarily fails on
   one format (sliced mode does not requantize and requires source format to match target by
   design), and may leave an empty output directory before failure; reject this combination
   at CLI entry, or state `--slice-source` only pairs with a single matching format. Also
   `build_glm54_fixture.py:191-198` catches only `FixtureError`, so invalid
   `--measured-json` (`JSONDecodeError`) or capacity `ValueError` (e.g. `--device-gb 0`)
   prints traceback instead of structured error; catch and return nonzero code.
7. **NB-7** `tests/models/glm_loop/test_fixture_roundtrip.py:1213-1216`: slow 15-layer
   test skip hint says "needs ~40GB disk", but test keeps bf16/mxfp8 source directories
   and both round-trip copies under the same `tmp_path`, peak ~25.6×2 + 15.1×2 ≈ 81.4 GB
   (consistent with design §4.3.4 ≥100 GB recommendation); enabling
   `RLK_RUN_GLM54_FULL_FIXTURE=1` on a 40–60 GB disk may fill it mid-run. Update
   hint/documentation, or delete intermediate directories after each format round-trip.
8. **NB-8** Optional test coverage enhancements (non-blocking; code paths implemented or
   fail-closed by probes): a) `fixture.py:1935-1937` "multiple scales/unknown weight
   `_scale_inv`" branch lacks a direct counterexample (current `unq_scale` case hits the
   "unquantized" branch); b) shard extra/renamed tensor causing shard/index name mismatch
   is not explicitly constructed in tests (probe confirms `OriginalCheckpointSource`
   rejects with `checkpoint shard/index tensor names disagree`); c) `build_glm54_fixture.py`
   `roundtrip` subcommand is not separately tested (indirectly covered by `validate
   --roundtrip`); d) "15-layer missing `fixture_build_report.json` fails by default" is
   covered only with tiny samples (same code path); could note in slow or metadata tests.
9. **NB-9** Small cleanups: `fixture.py:2417-2419` and `3539-3541` are never-effective
   `pass` guards; `fixture.py:144-145` `_GATE_MODULE_RE`/`_CONFIG_GATE_RE` and `1825`
   `tensor_bytes` are unused; `fixture.py:823-834` in `expand_modules_to_not_convert`
   computes `candidates` then immediately `matched` (duplicate logic). Also
   `validate_fixture` actual check order (README/shard metadata before remap/slots, shard
   SHA after per-tensor hashes) is not fully identical to design §4.4 listed order, but all
   checks exist and fail closed; align optionally or add explanatory comment.

## Conclusion

Pass
