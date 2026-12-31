# Zero-context independent implementation review · Round 2

Reviewed target: commit 01925204 (base 8d2aaa3d, 2 commits), GLM-5.4 RFC #1388 work item 04 implementation.
Scope statement: read only task requirements, frozen design
`docs/architecture/glm54-capacity-fixture-design.md`,
`docs/architecture/glm54-capacity-fixture-onepager.md`,
`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`, and the 13 files listed for this
implementation (`rl_engine/models/glm_loop/{__init__,fixture,capacity,tiny_reference}.py`,
`fixture_manifest.json`, `tools/weights/build_glm54_fixture.py`, 5 test files,
`tests/fixtures/glm_loop/tiny_golden_hashes.json`); checked commit range base `8d2aaa3d` to
`01925204` with `git log`/`git diff --stat`/`git show`. Ran
`python3 -m pytest tests/models/glm_loop -q` (72 passed, 1 skipped, skip is explicit slow
full 15-layer test) and a few CPU probes in temporary directories (loader manifest
validation, verify_files result interpretation, schema sorting/peak estimate). Did not
read `docs/architecture/glm54-capacity-fixture-review.md`,
`reports/experiments/glm54-capacity-fixture/reviews/`, or historical review records, nor
unrelated repository files/git history; modified no code, tests, design docs, manifest, or
git state.

## Blocking issues

1. **Sliced source verification can silently pass partial/pseudo-success results and does
   not guarantee coverage of all source files** — `rl_engine/models/glm_loop/fixture.py:2369-2549`
   (`_VERIFY_STATUS_KEYS`, `_verify_status_reason`, `_interpret_verify_files_result`,
   `_verify_source_files`), `fixture.py:2172-2193` (`_SourceSlicer` `names`),
   `fixture.py:3192-3213` (`_validate_sliced_source_block`).
   Problem: `_verify_source_files` only checks `verified_files` non-empty
   (`fixture.py:2541-2542`), not whether returned file list covers passed `names`;
   `_interpret_verify_files_result` only type/non-empty checks explicit
   `files`/`verified_files` lists (`fixture.py:2464-2473`, `2479-2504`) and per-file
   mapping keys (`2474-2477`), without requiring all requested files. `_VERIFY_STATUS_KEYS`
   (`2369-2385`) lacks `"status"`, `_verify_status_reason` does not recognize `"status"`,
   so `{"status": "ok"}` is treated by `_interpret_verify_files_result` as filename list
   `["status"]` success; unknown state `"passed"` also takes the same path and is accepted.
   `_SourceSlicer` passes only `weight_map.values()` shard filenames to `verify_files`
   (`2172`, `2187-2193`), not source `config.json`/`model.safetensors.index.json`;
   `_validate_sliced_source_block` only checks `verified_files` non-empty (`3207-3213`),
   not whether `repo`/`release`/`revision` exist or are non-empty.
   Trigger: with a 2-shard source, row 01 `verify_files` returning `{"verified": True,
   "files": ["model-00000-of-00002.safetensors"]}` makes `_verify_source_files` return
   `verified=True`; manifest records only the first shard in `verified_files`;
   `validate_fixture` passes while the second shard was never verified; returning
   `{"status": "passed"}` records `verified_files: ["status"]` and passes validation. Thus
   sliced provenance can silently pass without complete source verification or with forged
   source metadata, violating R1/A8/§4.3.3 "sliced only after `verify_files` verification,
   recording verified files and source info".

2. **`load_fixture` does not fully validate manifest; corrupted or forged provenance
   manifest can load silently** — `rl_engine/models/glm_loop/fixture.py:2814-2834`
   (`FixtureArchive.__init__`) and `fixture.py:2919-3046` (`_load_manifest_checked`).
   Problem: `_load_manifest_checked` required list (`fixture.py:2932-2960`) omits `layout`
   and does not verify `layout == list(_slot_layout(config))`, `seed_policy == SEED_POLICY`,
   synthetic manifest must not contain `source`, and sliced manifest must contain
   non-empty/valid `source` block; these checks occur only in `validate_fixture`'s
   deterministic manifest comparison and `_validate_sliced_source_block`. `load_fixture`
   docs/A6 require "lazily read and validate manifest/config/index", but direct consumers
   receive unvalidated manifest.
   Trigger (confirmed on temporary fixtures): changing `fixture_manifest.json` `layout` to
   `[7,4,1,4]` and `seed_policy` to `"tampered"` still lets `load_fixture(root)` succeed;
   changing `provenance` to `"sliced"`, `synthetic=false`, `seed=null` and deleting
   `source` still lets `load_fixture(root)` succeed with
   `archive.manifest.provenance == "sliced"` and no source info. Only subsequent
   `validate_fixture` fails. Violates A6/§4.4 step 2 "load_fixture lazily validates
   manifest, sliced requires source info" and exposes tampered layout/provenance through
   bare loader.

3. **Full 15-layer synthetic generator peak host RAM exceeds design ≤8 GiB budget;
   `CapacityReport` host_ram budget is inaccurate** — `rl_engine/models/glm_loop/fixture.py:1692-1723`
   (`generate_logical_fp32`), `fixture.py:2601-2620` (`_write_sharded_fixture`),
   `rl_engine/models/glm_loop/capacity.py:36,528-536`.
   Problem: `generate_logical_fp32` first allocates full FP32 tensor via `torch.randn`,
   then applies out-of-place `x = x * scale` (`fixture.py:1702-1707`), so two full FP32
   tensors coexist during scaling; `_write_sharded_fixture` also calls `provider(name)`
   before deciding to flush current shard (`2602` before `2616-2617`). First two sorted
   schema units are `lm_head.weight` and `model.language_model.embed_tokens.weight`, each
   `[154880, 6144]` (3.545 GiB FP32 / 1.772 GiB BF16); generating the second unit while
   `current` still holds the first shard's 1.772 GiB BF16 gives peak ≈ `1.772 + 2 × 3.545
   = 8.86 GiB` (excluding PyTorch process/allocator overhead), above design §4.7.1/S1
   generator `host <8 GiB` budget; `CapacityReport` `host_ram.generator_peak_gib` always
   reports 8.0 with note "shard<=2GiB streaming". Full `build --formats bf16/mxfp8` may OOM
   on low-memory nodes and budget underreports peak.
   Recommendation: use in-place `x.mul_(...)` or flush/chunk by reservation before large
   unit generation; make `capacity.py` host RAM budget reflect actual streaming peak (or
   update notes/tests for generation strategy).

## Non-blocking suggestions

1. **Committed golden manifest lacks explicit synthetic/provenance markers** —
   `rl_engine/models/glm_loop/fixture.py:2007-2038` and
   `rl_engine/models/glm_loop/fixture_manifest.json`. Design §4.3.3 lists `synthetic` flag
   in manifest fields, but committed golden `fixture_manifest.json` only has top-level
   `seed`/`seed_policy` and per-`formats.*` entries, without top-level `provenance`/
   `synthetic` (`config_sha256`/`schema_sha256` are also only under `formats.*`);
   per-fixture manifests from `write_fixture` have these fields. Add `"provenance":
   "synthetic"`, `"synthetic": true` to committed golden and clarify multi-format golden
   schema to avoid non-synthetic misreading or design field mismatch.
2. **Optional per-tensor hash report rejected** — `fixture.py:3403-3408`. Design §4.3.3
   says build report per-tensor sha256 is optional, but `validate_fixture` raises directly
   when report has no `tensors` but has `payload_sha256`; with `check_weights=True` actual
   `tensor_hashes` already exist, so it could recompute and compare `payload_sha256`, or
   docs/validation should explicitly require `payload_sha256` accompanied by per-tensor
   hashes.
3. **`roundtrip_fixture` requires source build report** — `fixture.py:3549-3553`.
   `validate_fixture(require_hashes=False)` allows missing `fixture_build_report.json`, but
   `validate --allow-missing-hashes --roundtrip` passes validate then fails roundtrip due
   to missing report; could recompute payload digest from source tensors or have CLI reject
   that combination explicitly.
4. **`_normalize_scale_map` too permissive for non-string/non-tensor values** —
   `fixture.py:1816-1837`. Mapping values `None` or other objects fall into "tensor value"
   branch and return `{weight: f"{weight}_scale_inv"}`; if row 01 `map_scales` uses `None`
   for missing scale, fixture adapter masks the error. Require value is string or
   `torch.Tensor` and error on `None`. Also `_compat_map_scales`
   (`fixture.py:1864-1889`) does not reject extra non-scale weight names in `weight_map`
   (`validate_fixture` index check catches, direct `map_scales` does not).
5. **`tiny_reference_forward` silently converts float/bool sequence `input_ids`** —
   `rl_engine/models/glm_loop/tiny_reference.py:363-365`. Non-Tensor input directly uses
   `torch.tensor(list(input_ids), dtype=torch.long)`, e.g. `[0.9, 1.1]` truncates to `[0,
   1]`, `[True, False]` accepted as `[1, 0]`; Tensor path rejects non-integer dtype.
   Validate each sequence element is non-bool int before constructing tensor.
6. **Sliced source structural checks omit `repo`/`release`/`revision`, and
   `_verify_source_files` discards returned repo/revision** — `fixture.py:2508-2549`,
   `3192-3251`. Generation `source_info.repo` depends on optional `--source-repo`; row01
   `verify_files` returned `repo`/`revision` are not extracted (revision only from
   `RELEASES[release]`); `_validate_sliced_source_block` does not require these keys or
   non-empty values. Fill uniformly from verify result/`RELEASES` and require source
   identity fields in validate.
7. **Dead code/metadata nits** — `fixture.py:2355-2357`, `fixture.py:3249-3251` are no-op
   `pass`/dead branches; `fixture.py:2648` index metadata writes `"format":
   metadata.get("format", "")`, while `write_fixture` passes only `rlk_fixture`, so on-disk
   value is `"format": ""`; remove dead branches and remove or correctly populate field.
8. **CLI robustness** — `tools/weights/build_glm54_fixture.py:37-45` `_format_roots`
   silently validates only one format subdirectory when a `--formats both` output directory
   has only one remaining; `tools/weights/build_glm54_fixture.py:191-198` `main` catches
   only `FixtureError`, so `budget` path `ValueError`/`JSONDecodeError` (invalid
   `--device-gb` or `--measured-json`) prints traceback. Check existence for expected-both
   layout (or warn explicitly) and catch conversion errors uniformly.
9. **Corrupted manifest field types may raise non-`FixtureError`** —
   `fixture.py:2985-3031` calls `list(...)`/`int(...)` directly on
   `source_layout`/`layer_map`/`expert_map`; e.g. `layer_map: 5` raises `TypeError` not
   `FixtureError`, escaping CLI `FixtureError` catch. Type/structure validate before
   converting.
10. **Small performance optimization** — `fixture.py:2333-2339` computes
    `raw_sha = tensor_sha256(raw)` for non-router tensors too, then computes
    `tensor_sha256(sliced)` (identical for non-router), hashing large weights twice in full
    sliced mode; compute raw hash only in router branch.

## Conclusion

Needs changes
