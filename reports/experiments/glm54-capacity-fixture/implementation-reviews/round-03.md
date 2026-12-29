# Zero-context independent implementation review · Round 3

Reviewed target: commit 9c0095f9 (base 8d2aaa3d, 3 commits), GLM-5.4 RFC #1388 work item 04 implementation.

Scope statement: read task requirements, frozen design documents
(`docs/architecture/glm54-capacity-fixture-design.md`,
`docs/architecture/glm54-capacity-fixture-onepager.md`), onepager SVG
(`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`), and all files in this branch's
diff: `rl_engine/models/glm_loop/{__init__.py,fixture.py,capacity.py,tiny_reference.py,fixture_manifest.json}`,
`tools/weights/build_glm54_fixture.py`,
`tests/models/glm_loop/{__init__.py,test_fixture_schema.py,test_fixture_remap.py,test_fixture_roundtrip.py,test_tiny_reference.py,test_capacity.py}`,
`tests/fixtures/glm_loop/tiny_golden_hashes.json`. Ran `git diff --stat/--name-only
8d2aaa3d 9c0095f9`, `git status`, lightweight CPU tests (schema/remap/tiny_reference/
capacity 40 passed; roundtrip 34 passed, 1 slow skipped), and a few read-only CPU probes
using temporary directories; did not run full 15-layer generation/roundtrip. Confirmed
no historical review records
(`docs/architecture/glm54-capacity-fixture-review.md`,
`reports/experiments/glm54-capacity-fixture/reviews/`) or other unrelated repository
files/git history were read; modified no implementation code, tests, design docs, manifest,
or git state; the only intentional repository write is this review record.

## Blocking issues

1. **`rl_engine/models/glm_loop/fixture.py:3630`, `fixture.py:3497-3501`,
   `fixture.py:3710` (and CLI `tools/weights/build_glm54_fixture.py:110-114`): sliced
   fixture validation necessarily fails under `validate_fixture(..., check_weights=False)`.**
   - Problem: `tensor_hashes: dict[str, str] | None = {} if require_hashes else None` is
     initialized as an empty dict when `require_hashes=True`, but when `check_weights=False`
     the loop that reads and fills hashes is skipped; then `_validate_sliced_source_block`
     compares `manifest["source"]["sliced_source_hashes"]` entries via
     `info.get("slice_sha256") != tensor_hashes.get(name)`. In sliced mode router
     `mlp.gate.weight` and `mlp.gate.e_score_correction_bias` row slicing necessarily
     creates `sliced_source_hashes` entries, so 64-hex `slice_sha256` always differs from
     `tensor_hashes.get(name)` (`None`).
   - Trigger: calling `fixture.validate_fixture(root, check_weights=False)` on any sliced
     fixture (default `require_hashes=True`), or running
     `python tools/weights/build_glm54_fixture.py validate <sliced_root> --no-check-weights`.
     Reproduced on tiny sliced bf16 and mxfp8 fixtures:
     `FixtureError: sliced source slice hash mismatch for model.language_model.layers.10.mlp.gate.e_score_correction_bias`.
     This is a deterministic false rejection of valid fixtures for a public API/CLI
     parameter combination; existing tests cover only synthetic `check_weights=False` and
     sliced default validation, not this combination.
   - Recommendation: when `check_weights=False`, use `None` to mean "per-tensor hashes not
     computed" (or do not pass it to `_validate_sliced_source_block` for per-item
     comparison), and add sliced both-format + `check_weights=False` (and
     `require_hashes=False`) regression tests.

2. **`rl_engine/models/glm_loop/fixture.py:1403-1411`: row 03 `verify_weights` mapping
   return handling is fail-open and may silently swallow real failures after the
   dependency merges.**
   - Problem: `verify_weights_records` treats only `result is False` and Mapping `ok is
     False` as failure; any other Mapping (including `{}`, `{"verified": false}`,
     `{"valid": false}`, `{"missing": [...]}`, `{"errors": [...]}`, etc.) returns as pass.
     Verified with a row03-style fake `_arch_fp`: when `verify_weights` returns
     `{"verified": False}`, `validate_fixture` still succeeds. `_verify_status_reason`
     (`fixture.py:2438-2482`) already handles these common failure keys for row01
     `verify_files`, showing the row03 adapter missed equivalent semantics.
   - Trigger/impact: #1407 is not merged on this base so current tests do not trigger it;
     A8/R10 require automatic switch to real `build_slot_records`/`verify_weights` once
     merged. If row03 reports failure via a Mapping (not `ok: False`) or returns unknown
     mapping, row04 validation silently passes, masking row03 rejection/interface
     mismatch and violating dependency handoff and "failures must not silently pass".
   - Recommendation: interpret row03 `verify_weights` return values fail-closed (only
     `None`/explicit success markers pass, or reuse `_verify_status_reason` and raise
     `FixtureError` on unknown mapping/types), and add unit tests for fake row03 success,
     `False`, `ok: False`, `verified: False`, `errors`, etc.

## Non-blocking suggestions

1. **`rl_engine/models/glm_loop/fixture.py:3633-3661`, `3724` (build report field
   completeness)**: if `fixture_build_report.json` lacks both `tensors` and
   `payload_sha256`, `validate_fixture` does not error and returns `report_verified=True`
   (reviewer observed validation passing after deleting both keys). Although shard
   SHA-256/size are still verified, design §4.3.3 report includes summary `payload_sha256`
   (per-tensor hashes optional); require `tensors`/`payload_sha256` to match explicit
   report schema, or do not set `report_verified=True` without summary.
2. **`rl_engine/models/glm_loop/fixture.py:3562-3570`, `3582-3584`, `3630-3695`, `3724`
   (check flag accuracy)**: with `check_weights=False`, `verify_weights_records` still
   runs and appends `"weights"` check; `report_verified` is `False` when shard hashes are
   verified but `check_weights=False`; when row03 is not imported `"row03_cross_check"` is
   unconditionally appended (actually compat mirror vs reference cross-check), misleading
   about executed checks. Distinguish `slot_records_compat_cross_check`/`row03_cross_check`,
   record `active_slot_record_source()`, and align `checks`/`report_verified` with actual
   executed checks.
3. **`rl_engine/models/glm_loop/fixture.py:3120-3122`, `3471-3476`, `3502-3504` (sliced
   manifest strictness and dead code)**: `_load_manifest_checked` only checks required
   manifest keys, not rejecting extra top-level/source keys (`load_fixture` allows, while
   `validate_fixture` rejects extra keys for synthetic);
   `_validate_sliced_source_block` calls `list(...)` directly on
   `source["layer_map"]`/`expert_map`/`source_slot_map`, raising `TypeError` not
   `FixtureError` for non-iterable values (e.g. `5`); `3502-3504` is dead code with
   unused `root`. Reuse `_m_int_list` for the three maps, unify unknown-key policy, clean
   dead code.
4. **`rl_engine/models/glm_loop/fixture.py:414-418`, `174`, `3312-3315`, `3612-3616`,
   `3699-3701`; `tools/weights/build_glm54_fixture.py:191-198` (corrupted metadata
   exception consistency)**: corrupted fields such as
   `config.text_config.hidden_size="abc"`, `index.metadata.total_size="abc"`, report
   `payload_bytes="abc"` raise native `ValueError` (not `FixtureError`);
   `_load_json_unique` raises `UnicodeDecodeError` on non-UTF-8; CLI `main` catches only
   `FixtureError`, so `validate` on such corrupted input prints traceback instead of clean
   error (still nonzero exit); `budget --measured-json` `JSONDecodeError` may also leak
   (`capacity.py:832`). Wrap uniformly as `FixtureError` and catch `ValueError`/parse
   errors in CLI.
5. **`tests/models/glm_loop/test_fixture_remap.py:68-71`,
   `tests/models/glm_loop/test_fixture_roundtrip.py:1003-1117` (dependency auto-switch and
   full scale tests)**: on current base #1401/#1407 are absent; tests lack coverage of
   fake `_arch_fp.build_slot_records`/`verify_weights` paths and full
   `fixture.map_scales` through fake `_ckpt_id.map_scales`; row03 mapping failure (blocking
   2) and row01 `verify_files` returning `{"files": {name: ...}}`
   (`fixture.py:2515-2524` rejects) shapes are uncovered. Add fake module interface shape
   matrix; optionally add a metadata-only 15-layer mxfp8 root (config/index only)
   directly asserting `map_scales` returns 708 pairs (currently full 708 only asserted via
   schema count).
6. **`rl_engine/models/glm_loop/fixture.py:2307-2318`, `2273-2305` (sliced source
   validation hardening)**: `_check_source_format` decides mxfp8 only by whether
   `quantization_config` is a Mapping, without checking `quant_method=="mxfp8"`,
   `fmt=="e4m3"`, `scale_fmt=="ue8m0"`, `weight_block_size==[1,32]`; `_check_source_roles`
   dims check misses semantic fields such as `n_shared_experts`, `rope_parameters`,
   `index_topk`, `loop_swa_window`. Validate source quantization config and remaining
   semantic fields against frozen config to avoid mislabeling slice origins.
7. **`rl_engine/models/glm_loop/fixture.py:2805-2807`, `2898-2900`, `3749-3751` (empty
   index metadata format)**: `_write_sharded_fixture` writes
   `index_doc["metadata"]["format"] = metadata.get("format", "")`, while callers pass
   metadata containing only `rlk_fixture`, so generated `model.safetensors.index.json`
   always has `metadata.format == ""`. Pass target format in metadata or remove the field
   to avoid misleading artifact metadata.
8. **`rl_engine/models/glm_loop/tiny_reference.py:363-376`, `105-125` (tiny input/weight
   validation)**: `tiny_reference_forward` Python sequence input uses
   `torch.tensor(list(input_ids), dtype=torch.long)`, silently truncating/converting;
   observed `[1.9, True]` accepted and becomes `(1, 1)`, while tensor input rejects
   float/bool dtype (lines 369-376); validate each sequence element is int and non-bool
   before conversion. Also `TinyWeights.validate` checks finiteness only for
   `embed`/`lm_head`/`final_norm`, not layers/gates finite/rank/dtype (`make_tiny_weights`
   checks, externally constructed `TinyWeights` may slip through); complete validation.
9. **`rl_engine/models/glm_loop/fixture.py:3034-3045` (`get_slice` dtype)**:
   `FixtureArchive.get_slice` checks shape only, not dtype; `PySafeSlice` provides
   `get_dtype()`; compare `spec.dtype` and add mxfp8 `get_slice` test so slice-only
   callers do not silently get wrong dtype.
10. **`rl_engine/models/glm_loop/fixture.py:2357-2364`, `2380-2382`;
    `tests/models/glm_loop/test_fixture_roundtrip.py:1163-1176`;
    `tools/weights/build_glm54_fixture.py:84-101`, `135-138` (performance/slow test/CLI
    combination)**: `_SourceSlicer.unit` computes `raw_sha` then `tensor_sha256(sliced)`
    for all tensors; non-router hashes are identical, so full 25GB sliced double-hashes;
    reuse `raw_sha` for non-router and remove meaningless branch at `2380-2382`. Slow
    15-layer test skip text says ~40GB, but writes bf16+mxfp8 (~40.7GB) then roundtrip
    copies (~40.7GB); design recommends ≥85–100GB. `build --formats both --slice-source`
    necessarily fails on the second format because one source matches one format, leaving
    partial output; `roundtrip` subcommand does not accept `--formats both` root; reject
    explicitly/document or reuse `_format_roots`.
11. **`rl_engine/models/glm_loop/fixture.py:2028-2059` and committed
    `rl_engine/models/glm_loop/fixture_manifest.json` (committed provenance marking)**:
    committed golden manifest lacks `provenance`/`synthetic` fields (generated per-fixture
    manifests, README, shard metadata have them); the standalone artifact cannot directly
    confirm synthetic marking and shares filename with per-fixture manifests. Add
    `"provenance": "synthetic"`/`"synthetic": true` in `golden_manifest_data()` (or mark
    golden-only explicitly) and sync golden file.
12. **`rl_engine/models/glm_loop/capacity.py:635-642`, `369-380`, `832` (small capacity
    parameter hardening)**: `analyze_capacity` does not validate `provenance` is
    `synthetic|sliced`; arbitrary strings still keep seed output; `_parse_device`
    implicitly converts bool inputs to float (e.g. `nominal_gb=True`); `run_budget_cli`
    directly `json.loads(args.measured_json)` without parsing error handling. Validate
    provenance, reject bool numerics, and return clear CLI parse errors.

## Conclusion

Needs changes
