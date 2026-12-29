# Zero-context independent implementation review · Round 1

Reviewed target: commit 54985930 (base 8d2aaa3d), GLM-5.4 RFC #1388 work item 04 implementation.
Scope statement: read only the task-required frozen design documents
`docs/architecture/glm54-capacity-fixture-design.md`,
`docs/architecture/glm54-capacity-fixture-onepager.md`,
`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`, and the 13 changed files in this
commit (`__init__.py`, `fixture.py`, `capacity.py`, `tiny_reference.py`,
`fixture_manifest.json`, `tools/weights/build_glm54_fixture.py`, 5 test files,
`tiny_golden_hashes.json`); ran `git diff --stat 8d2aaa3d 54985930`,
`python3 -m pytest tests/models/glm_loop -q` (70 passed, 1 skipped: slow 15-layer needs
`RLK_RUN_GLM54_FULL_FIXTURE=1`), and a few read-only in-memory boundary probes that wrote
no repository files. Did not read historical review records
(`glm54-capacity-fixture-review.md`, `reports/experiments/glm54-capacity-fixture/reviews/`)
or unrelated repository files/git history; modified no code, tests, design docs, manifest,
or git state; only wrote this review file.

## Blocking issues

1. **`rl_engine/models/glm_loop/fixture.py:2365-2405` (`_verify_source_files`) ignores row
   01 `verify_files` failure return values and hardcodes `verified: True`.**
   - Problem: `_verify_source_files` only treats `_ckpt_id.verify_files(...)` raising an
     exception as failure; whether the return is `False`, `{"verified": False, ...}`, or
     an entry list containing `ok: False`, the function always returns `"verified": True`
     at line 2403 (`verified_files` even falls back to all `names`). `_SourceSlicer.__init__`
     lines 2185-2197 then only check this always-true field, and
     `_validate_sliced_source_block` (3055-3059) also lets it pass.
   - Trigger: replacing `_ckpt_id` with a row 01 `verify_files` returning `False` or
     `{"verified": False, "errors": [...]}` (reproduced with a read-only memory probe)
     makes a generated sliced fixture carry `manifest.source.verified=true` and pass
     `validate_fixture`; this violates R1/A8 "sliced is optional and requires row 01
     `verify_files` verification" and silently accepts source that failed verification.
     Explicitly treat failure return values as failure and raise `FixtureError` (reject
     `False`, `verified/ok is False`, failure entries; support only explicit success forms
     or documented exception-means-success convention), and add fake-dependency failure
     regression tests.

2. **`rl_engine/models/glm_loop/capacity.py:718-743` (`build_validation_report`) does not
   propagate analytic `blocked` / `blocking_issues` to `ValidationReport.status`, allowing
   `status="pass"` with a blocked embedded analytic report.**
   - Problem: `blocking` is built only from `checks`, `oom`, `swap`, and measured peak
     HBM (718-736), and `missing` only from `hardware/software/fixture_hashes/checks/
     measured.*` (702-716); it never reads `analytic_dict["verdict"]`, `blocking_issues`,
     or `missing_inputs`. Lines 738-743 can therefore return `status="pass"` when
     `analytic` is already blocked.
   - Trigger: `bad = capacity.analyze_capacity({"kv_tokens": 8192})` (missing required
     scenario fields, `verdict="blocked"`, non-empty `blocking_issues`, `missing_inputs`
     containing `scenario.base_copies missing`, etc.), then call
     `build_validation_report(analytic=bad, ...)` with complete
     `hardware/software/fixture_hashes/checks` and all `measured` (peak below safety
     limit); observed `status="pass"`, `missing_inputs=[]`, while `analytic.verdict` is
     `blocked` with 10 missing inputs. This directly violates §4.7.4 "`status` is `pass`
     only when all validation and measurements pass" and "over-budget/missing inputs must
     be explicitly blocked, never silently pass". Merge analytic blocked verdict/
     blocking_issues (and non-empty scenario missing inputs) into blocking reasons or
     pending basis and add this counterexample test.

3. **`rl_engine/models/glm_loop/capacity.py:487-499` (`analyze_capacity`) does not cover
   `activation_workspace_gib` in `requires_measurement` / `missing_inputs`, allowing
   "no measurement needed" while activation remains an analytic assumption.**
   - Problem: `MEASURED_CAPACITY_KEYS` (130-136) lists `activation_workspace_gib` as a
     measured override, and `scenario.activation.measured` (572-580) and
     `dimensions.hbm.components_gib.activation_workspace_reserve` (469) preserve its
     analytic/measured state; but `missing_measurements` checks only `hbm_peak_gib`,
     `host_ram_peak_gib`, `sync_ms`, `sync_bandwidth_gbs`, omitting unmeasured
     `activation_workspace_gib` from `missing_inputs`/`requires_measurement`.
   - Trigger: `analyze_capacity("S3", measured={"hbm_peak_gib": 50, "host_ram_peak_gib":
     30, "sync_ms": 1.2, "sync_bandwidth_gbs": 40})` returns `requires_measurement=False`,
     `missing_inputs=[]`, while `scenario.activation.measured=False`, `assumption` still
     says `PENDING H20 measurement`, and HBM components still use the 8.0 GiB analytic
     value. Downstream consumers using `requires_measurement` would silently accept an
     unmeasured activation/workspace assumption, violating §4.7.4 and `capacity.py`'s
     "every unmeasured input is reported through `requires_measurement` / `missing_inputs`".
     Include unmeasured activation state (or explicitly document/test that measured HBM
     fully replaces activation and update `activation.measured`/assumption semantics) and
     add a test where only activation override is missing.

## Non-blocking suggestions

1. **`rl_engine/models/glm_loop/fixture.py:3048-3100` (`_validate_sliced_source_block`)**:
   only checks that some of `repo/release/revision/verified_files` exist, without requiring
   `repo/release/revision` or non-empty `verified_files` covering source index shards; the
   sliced manifest `source` block is excluded from deterministic manifest comparison at
   3133-3146. At least require `verified_files` non-empty string list and record/verify
   `release`/`revision` when available, and add source-block tampering counterexample tests.
2. **`rl_engine/models/glm_loop/fixture.py:2788-2902` (`_load_manifest_checked`)**:
   `required` omits `layout`, `seed_policy` value is unchecked, and
   `bool(data["synthetic"])` treats string `"false"` as truthy; `validate_fixture`'s full
   deterministic manifest comparison catches most cases, but standalone `load_fixture`
   accepts these inconsistencies. Reuse/complete full schema validation in manifest loader.
3. **`rl_engine/models/glm_loop/fixture.py:2841-2879, 2939-2945` and
   `tools/weights/build_glm54_fixture.py:194-198`**: corrupted manifest/index field types
   (e.g. `source_experts: null`, `metadata.total_size: "abc"`/`NaN`) raise unwrapped
   `TypeError`/`ValueError` instead of `FixtureError`; CLI `main` catches only
   `FixtureError` and exits with a traceback. Wrap conversions in loader and add corrupted
   type counterexamples.
4. **`rl_engine/models/glm_loop/fixture.py:1845-1889` (`_compat_map_scales`)**: checks
   missing/extra scales and missing q-weights, but does not reject extra unknown non-scale
   weights in index or missing unquantized tensors (e.g. adding `bogus.weight` still
   returns 708 mappings); `validate_fixture` catches via index schema check, but direct
   `map_scales(fixture_root)` does not. Add `extra_weights`/missing-unquantized checks and
   tests.
5. **`rl_engine/models/glm_loop/fixture.py:3252-3266, 3320`**: when
   `fixture_build_report.json` has only `shards` and neither `tensors` nor
   `payload_sha256`, validation skips both, still adds `"hashes"` to checks and sets
   `report_verified=True`; shard hashes are still checked, but the §4.3.3 report summary is
   not substantively verified. Require 15-layer report to provide at least `payload_sha256`
   or per-tensor `tensors`, or do not mark this state as complete hashes verification.
6. **`rl_engine/models/glm_loop/fixture.py:2007-2038` (`golden_manifest_data` / committed
   `fixture_manifest.json`)**: committed golden manifest lacks explicit `provenance`/
   `synthetic` fields (per-fixture manifests in generated roots have `provenance`,
   `synthetic`, `seed`); §4.3.3 lists `synthetic` flag as a `fixture_manifest.json` field.
   Add explicit markers or document/test the field boundary between golden and fixture-root
   manifests.
7. **`rl_engine/models/glm_loop/fixture.py:2178-2197, 2365-2392` (sliced source init/
   verification order)**: `_SourceSlicer` reads source `config.json`/index and opens
   `OriginalCheckpointSource` before calling `_verify_source_files`, and `verify_files`
   `names` contain only shard files (`self.source_files`), not `config.json`/index; if
   `_verify_source_files` raises, `self.stack` is not closed (only the verified-check
   failure branch closes at 2194), and `write_fixture` leaves a created empty output
   directory. Verify first then parse/read source metadata (or include source metadata in
   `names`), and use `try/except` to close `ExitStack` on all exception paths.
8. **`rl_engine/models/glm_loop/fixture.py:2351-2353`**: `if is_router and scale_sha !=
   raw_sha: pass` is a no-op branch (router has no scale); `_slice_router_rows`'s `spec`
   parameter (2309) is unused. Remove or assert router has no scale.
9. **`rl_engine/models/glm_loop/fixture.py:1746-1764` (`dequantize_mxfp8_rows`)**: direct
   calls do not reject E8M0 code 255 or non-finite E4M3 codes and may return NaN; although
   later `archive.tensor`/`quantize_mxfp8_rows` reject them, add the same finite/255 checks
   at dequant entry to keep public API contract consistent.
10. **`rl_engine/models/glm_loop/fixture.py:3111-3180, 3267-3290` (`validate_fixture`
    order)**: actual check order (remap/modules → verify_weights → report/tensor hashes →
    map_scales) differs from design §4.4 fixed order (slots → verify_weights →
    map_scales/modules → remap → loader); all checks execute and current tests pass, but
    multi-defect corrupted samples may report different errors than design. Align order or
    document equivalence.
11. **`rl_engine/models/glm_loop/tiny_reference.py:391-393, 489-493, 743-758`**:
    `routing_streams` is keyed by `layer` (visit1 keys 7-10 correspond to slots 11-14; coda
    keys 11-14 correspond to slots 15-18), while design §4.2.4 specifies replay streams
    keyed by slot with independent visit 0/1; `SlotTrace.expert_ids` is keyed by slot.
    Consider keying `routing_streams` by slot (or keep mapping plus contract note) to avoid
    row 24/25 consumer misuse.
12. **`rl_engine/models/glm_loop/tiny_reference.py:81-125, 720-727, 709-710, 770`**:
    `TinyWeights.validate` checks finiteness only for `embed/lm_head/final_norm`, not per-
    layer `attn/norm/mlp/shared/router/experts` and gate dtype/finite; `validate_tiny_trace`
    only checks per-slot `input_hash`/`output_hash` are 64-char strings, without
    recomputing/validating the chain; `routing_streams_expected_visits` is just a
    `set(range(cycles))` wrapper, and `del h, prelude, coda, first_visit_slot_by_layer`
    cleans unused locals. Strengthen weight validation/hash verification and clean
    redundant code.
13. **`rl_engine/models/glm_loop/capacity.py:62, 792-825` and
    `tools/weights/build_glm54_fixture.py:194-198`**: `METADATA_SCALE_GB` is unused; when
    `budget --measured-json` receives invalid JSON (or unknown key causes `ValueError`),
    `capacity.run_budget_cli`'s `json.loads`/call exception is not caught by `tools`
    `main` (catches only `FixtureError`), producing a CLI traceback. Catch and emit
    structured/readable errors and add invalid CLI input tests.
14. **Test coverage additions (non-blocking)**:
    `tests/models/glm_loop/test_fixture_roundtrip.py:996-1008` slow 15-layer full
    generation/roundtrip is skipped by `RLK_RUN_GLM54_FULL_FIXTURE` by default, so default
    CI only validates tiny 276 `map_scales` pairs; real 15-layer 708-pair path runs only in
    slow test; `:506-528` missing `fixture_build_report.json` failure test uses tiny
    fixture (same code path, but not literally 15-layer per A6); `:883-907` sliced tests
    mock only success paths, not the above `verify_files` failure returns;
    `tests/models/glm_loop/test_capacity.py:270-311, 366-419` lacks "only activation
    override missing" and "analytic blocked passed to ValidationReport". Add lightweight
    counterexample/regression tests (metadata-only or fake row01/row03 modules without
    generating large 15-layer files).

## Conclusion

Needs changes
