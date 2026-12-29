# GLM-5.4 `capacity_and_fixture` implementation review record and summary (RFC #1388 work item 04)

This document summarizes the implementation-phase zero-context independent code review loop.
Raw per-round records are stored in this directory
[`round-01.md`](round-01.md) – [`round-04.md`](round-04.md). The frozen design documents and
design-phase review summary are in
`docs/architecture/glm54-capacity-fixture-design.md`, `glm54-capacity-fixture-onepager.md`,
and `glm54-capacity-fixture-review.md` (design Round 2 frozen; not modified in that phase).

## Review protocol

- **Reviewer**: independent worker, model `deepseek-flash` (`--model deepseek,deepseek-flash`),
  reasoning effort `max`; fresh worker with no history context each round.
- **Input scope**: original task requirements (RFC #1388 work item 04 acceptance points
  A1–A8, frozen design constraints, and §5 R1–R13 open items), the three frozen design
  files, the current implementation commit diff and 13 changed files. Historical review
  records, unrelated repository files/git history were forbidden; modifying code, tests,
  design docs, manifest, or git state was forbidden; only the current round review record
  could be written.
- **Output format**: `## Blocking issues` / `## Non-blocking suggestions` / `## Conclusion`
  (`Pass` or `Needs changes`); any blocking issue means `Needs changes`, 0 blocking must be
  `Pass`.
- **Loop rule**: up to 5 rounds; each round fixes only blocking/important issues and checks
  consistency; once a round concludes `Pass` (0 blocking), freeze immediately and stop
  applying non-blocking suggestions.

## Round summary

| Round | Reviewed commit | Reviewer worker (dispatch / task) | Blocking | Non-blocking | Conclusion | Record |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | `54985930` | `ctx_14c525297aba` / `task_43566643eb62` | 3 | 14 | Needs changes | [`round-01.md`](round-01.md) |
| Round 2 | `01925204` | `ctx_38f1296df6cb` / `task_6e3d5612cd8e` | 3 | 10 | Needs changes | [`round-02.md`](round-02.md) |
| Round 3 | `9c0095f9` | `ctx_d97beb1a5842` / `task_3086e7022ddb` | 2 | 12 | Needs changes | [`round-03.md`](round-03.md) |
| Round 4 | `2f32f9cf` | `ctx_6a18215120b5` / `task_ad7ef2e6faab` | 0 | 9 | **Pass** | [`round-04.md`](round-04.md) |

**Implementation review loop result**: **4 rounds** (within the 5-round limit); Round 4
concluded **Pass (0 blocking)**, implementation frozen from commit `2f32f9cf` (HEAD at that
time); the 9 Round 4 non-blocking suggestions were not applied under the frozen rule.

## Blocking issues and fix summary by round

### Round 1 (commit `54985930` → fix commit `01925204`)

1. **Sliced `verify_files` failure return values ignored**: `_verify_source_files` originally
   treated only exceptions as failure and hardcoded `verified=True` for `False` /
   `{"verified": False}` / `{"ok": False}` returns.
   Fix: explicitly interpret success/failure return conventions fail-closed; add fake row
   01 failure/success regression tests; close source stack on failure.
2. **`ValidationReport` did not propagate analytic `blocked`**: `build_validation_report`
   could return `status="pass"` while embedded `CapacityReport` was `blocked` or had
   missing scenario inputs.
   Fix: merge analytic `verdict == "blocked"`, `blocking_issues`, and `scenario.*` missing
   inputs into `blocking_reasons` / `missing_inputs`; add counterexample tests.
3. **Activation unmeasured state excluded from `requires_measurement`**: providing other
   measured overrides without `activation_workspace_gib` returned
   `requires_measurement=false`, `missing_inputs=[]`.
   Fix: when measured HBM peak is provided but activation remains assumed, report
   `h20_measured_activation` and keep `requires_measurement=true`; only an activation
   override clears it. S3 with no measurements still matches design example
   (`h20_measured_hbm`, `h20_measured_host_ram`, `sync_timing`).

### Round 2 (commit `01925204` → fix commit `9c0095f9`)

1. **Sliced source verification could pass partial/pseudo-success results**:
   `verify_files` returned file list did not require coverage of all requested files;
   `{"status": "ok"}` status fields were mistaken for filenames; source
   `config.json`/index were not included in verification; source identity fields were not
   validated.
   Fix: requested files include all shards + `config.json` + `model.safetensors.index.json`,
   enforce coverage; recognize `status`/`state` fields and fail closed on unknown states;
   manifest records `requested_files`; validate `repo`/`release`/`revision` non-empty and
   `verified_files` covering `requested_files`; add partial-coverage/status
   counterexamples.
2. **`load_fixture` manifest validation incomplete**: tampering `layout`, `seed_policy`,
   provenance, or missing `source` block could load silently; corrupted field types could
   raise `TypeError`.
   Fix: `_load_manifest_checked` adds `layout`, `seed_policy`, synthetic/source mutual
   exclusion, complete sliced source validation, field type checks (uniform `FixtureError`),
   and strict slot row types; add load counterexample tests.
3. **Full 15-layer synthetic generator peak host RAM exceeded 8 GiB budget**: out-of-place
   FP32 scaling stacked on previous shard's ~1.8 GiB BF16 tensor gave ~8.86 GiB peak.
   Fix: in-place scaling in `generate_logical_fp32`; `_write_sharded_fixture` pre-flushes
   by predicted output bytes before large units; new conservative peak estimator
   `estimated_synthetic_peak_bytes/gib` (full bf16/mxfp8 both < 6.5 GiB tensor-level, 8 GiB
   budget includes process overhead) reflected in capacity report notes and tests; tiny
   golden byte-identical.

### Round 3 (commit `9c0095f9` → fix commit `2f32f9cf`)

1. **Sliced `validate_fixture(check_weights=False)` necessarily false-failed**:
   `tensor_hashes` initialized as empty dict when `require_hashes=True` but not filled when
   `check_weights=False`, so comparison against `sliced_source_hashes` always differed.
   Fix: only initialize and fill hash map when `require_hashes and check_weights`; otherwise
   pass `None` to skip per-item comparison; add sliced both-format + `check_weights=False` /
   `require_hashes=False` regression tests.
2. **Row 03 `verify_weights` mapping return fail-open**: `{}`, `{"verified": false}`,
   `{"errors": [...]}` were accepted as pass.
   Fix: fail-closed interpretation (accept `None`/`True`/explicit success or known status
   success mapping/empty list; reject `False`, non-success status fields, failure
   diagnostics, empty/unknown mapping, other types); add fake row03 result matrix tests.

### Round 4 (commit `2f32f9cf`)

- **Blocking issues: none.**
- Conclusion: **Pass**, implementation frozen. The 9 non-blocking suggestions (including
  `SchemaStats.e4m3_bytes` BF16 semantics, malformed JSON not `FixtureError`, tiny sequence
  `input_ids` silent cast, capacity provenance vocabulary, `remap_plan` positional
  compatibility, CLI combinations/exception messages, slow test disk hint, optional
  coverage, cleanups) were not applied under the frozen rule; see
  [`round-04.md`](round-04.md).

## Final validation at commit `2f32f9cf`

- `python3 -m pytest tests/models/glm_loop -q` → **75 passed, 1 skipped** (skip is explicit
  `RLK_RUN_GLM54_FULL_FIXTURE=1` full 15-layer slow test; needs ~80+ GB disk).
- `python3 -m pytest tests/runtime/test_layout_compatibility.py tests/build -q` → **40
  passed, 1 skipped**.
- `python3 ci/run.py layout` → exit code 0 (40 passed, 1 skipped).
- `ruff check` → All checks passed; `ruff format --check` → 11 files already formatted.
- Tiny CLI smoke: `build --tiny --formats both`, `validate --roundtrip` (bf16/mxfp8
  roundtrip bitwise equal), `budget --format bf16 --device-gb 96 --json` (S3 verdict `fits`,
  37.597 GiB) all passed (also covered by `test_cli_tiny_build_validate_roundtrip`).
- Not executed: full 15-layer fixture generation/roundtrip (no ≥100 GB temporary disk, not
  faked); H20 measurements (no GPU); `pre-commit`/`mypy`/`black`/`isort` (not installed and
  no network at that time); integration with real row 01/03 dependencies (PRs #1401/#1407
  unmerged; base uses auto-detected compat fallback aligned with frozen design).

## Post-review follow-up (2026-12-29, PR #1437)

After the 2026-12-29 PR review (maxiaosong1124 review at 2026-12-29T08:44:22Z and
Flink-ddd review at 2026-12-29T09:55:13Z), a follow-up revision landed on PR #1437
(`feat/rfc1388-04-capacity-fixture`):

- Fixed all 12 reported/verified mypy errors (capacity 3 + fixture 9); mypy over model,
  validation fixtures, entrypoint, and tools reports clean.
- Tightened `build_validation_report` checks: `REQUIRED_VALIDATION_CHECKS =
  ("cpu_tests", "fixture_validate")`, strict bool values (non-bool raises `ValueError`),
  missing required keys enter `missing_inputs` as `checks.<name>`, explicit `False` enters
  `blocking_reasons` as `check_failed:<name>` with blocked priority; added positive/negative
  tests.
- `run_budget_cli` rejects `--scenario all` combined with `--measured-json` via
  `parser.error` (covers both CLIs) and converts invalid JSON / bad values into clean
  parser errors; added CLI tests including the `{"hbm_peak_gib": 50}` S5 override
  reproduction.
- **Major 4 Option A (owner-selected)**: replaced the `torch.randn`/`ndtri`-dependent
  RNG with a deterministic CPU-dispatch-independent generator **v2** (`generate_normal_fp32`:
  chunked `torch.rand` uniforms, clamp to `[1e-7, 1-1e-7]`, `torch.erfinv(2u-1)*sqrt(2)`;
  chunk size 8,000,000 and byte-invariant). `GENERATOR_VERSION` is now
  `glm54-fixture-generator.v2`; `tiny_reference._randn` reuses the same helper.
  `rl_engine/models/glm_loop/fixture_manifest.json` and
  `tests/fixtures/glm_loop/tiny_golden_hashes.json` were regenerated by the v2 generator
  (payload bytes/sizes unchanged: tiny bf16 1,217,028 B, mxfp8 650,580 B; payload/manifest
  hashes changed; bf16 payload `f60568a0…`, mxfp8 `c907f732…`). Manifest, README,
  build report, and code record only generator v2 metadata; environment-specific
  constraints are not recorded or checked.
- **Cross-dispatch regression test**: a subprocess test runs tiny golden generation and a
  normal sample under `ATEN_CPU_CAPABILITY=default`, `avx2`, and `avx512` (host-supported
  combinations; all three on this host) and asserts identical golden dicts, sample
  hashes, and chunk invariance, plus equality with the committed golden. Result:
  `DEFAULT`, `AVX2`, and `AVX512` produce identical tiny golden/manifest/shard hashes
  (`bf16` payload `f60568a0…`, `mxfp8` payload `c907f732…`), and the committed golden
  matches under all three.
- Minor 5: `cmd_build` pre-checks fresh output layout and rejects mixed layouts before
  writing; `_format_roots` rejects root manifest + subdirectory mixtures; added CLI tests.
- Minor 6: `tiny_reference` validates non-bool integer token IDs before tensor
  construction and validates routing stream rows with `validate_expert_ids` before
  comparison; fractional/boolean/out-of-range counterexamples tested.
- Minor 7: full 15-layer slow test skip hint updated to ≥100 GB (original ~40.7 GB +
  round-trip copies ~40.7 GB = ≥81.4 GB payload) plus programmatic `shutil.disk_usage`
  guard; guard tests added.
- Additional cleanup: writer releases previous unit `pairs/filtered/tensor` references
  before next provider; `_parse_device` rejects bool/non-numeric values;
  `analyze_capacity` validates provenance and seed; human budget output shows measured
  peak beside analytic total; `json.loads` errors handled.
- **#497 layout split**: model package `rl_engine/models/glm_loop/` now keeps only frozen
  model specification (`spec.py`), slot topology contract (`topology.py`), committed golden
  manifest, and thin compatibility aliases; fixture generation/validation/remap/capacity/
  tiny reference live under `rl_engine/validation/fixtures/glm_loop/`; CLI implementation
  lives in `rl_engine/entrypoints/glm54_fixture.py`; `tools/weights/build_glm54_fixture.py`
  is a thin launcher. Alias modules re-export the same canonical module objects (no
  duplicated implementation).
- **Documentation**: design docs, onepager text/SVG, design review records, implementation
  review records, and this summary translated to English; technical data/evidence/
  conclusions preserved and updated for the new layout and Option A deterministic v2 generator.
- **Validation after follow-up (local CPU)**:
  - `python3 -m pytest tests/models/glm_loop -q` → **89 passed, 1 skipped** (skip is the
    opt-in full 15-layer slow test; slow suite not run).
  - `python3 -m pytest tests/runtime/test_layout_compatibility.py tests/build -q` →
    **40 passed, 1 skipped**.
  - `python3 ci/run.py layout` → exit 0 (40 passed, 1 skipped).
  - `ruff check` / `ruff format --check` on changed paths → clean (19 files formatted);
    `pre-commit run --files` on changed code and docs → all hooks passed.
  - `mypy --ignore-missing-imports` on `rl_engine/models/glm_loop`,
    `rl_engine/validation/fixtures/glm_loop`, `rl_engine/entrypoints/glm54_fixture.py`,
    `tools/weights/build_glm54_fixture.py` → **0 errors** (13 files); full `rl_engine/`
    still reports 71 pre-existing errors in 20 unrelated files (baseline was 83/22; the
    12 PR errors are gone).
  - Tiny CLI smoke: `build --tiny --formats both`, `validate --roundtrip` (bf16/mxfp8
    round-trip bitwise equal), `budget --json` (`S3` `fits`, 37.597 GiB; `--scenario all`
    gives S2/S3/S4 `fits`, S5 `tight`).
  - Cross-`ATEN_CPU_CAPABILITY`: `default`/`avx2`/`avx512` tiny golden payload/manifest/
    shard hashes identical and equal to committed v2 golden; `generate_normal_fp32`
    chunk-invariance (64/997/8,000,000) verified.
- Still **pending**: full 15-layer fixture regeneration/round-trip with generator v2 and
  H20 measurements (current environment has no GPU and no ≥100 GB disk budget); the
  earlier v1 full-fixture result is historical and must be regenerated with v2.

## Owner/maintainer open items (design §5 R1–R13, implemented with design defaults)

- **R1** default synthetic weights (manifest/README/shard metadata explicitly marked
  `synthetic-v1`, never official); sliced mode requires row 01 `verify_files` and rejects
  unverified/uncovered sources by default.
- **R2** layer map `0–6→0–6`, `7–10→27–30`, `11–14→55–58`; **R3** indexer full
  0,1,2,6,10,14; **R4** expert `floor(e×256/16)=16e`; **R5** text-only,
  `num_nextn_predict_layers=0`, no vision.
- **R6** storage ~40.7 GB, recommend ≥100 GB; **R7** gate config `loop_damp_gates.*` ↔
  shard `loop_region_gate_1_*`, `_scale_inv` naming; **R8** tiny reference only
  topology/remap/loader/scale + stand-in attention/router (numerical oracle reserved for
  rows 08/24/25).
- **R9** unquantized all modeled BF16 first (FP32 router is compute precision assumption;
  official header exceptions per pin); **R10** after #1401/#1407 merge rerun tests/recompute
  manifest per final interfaces (compat layer auto-switches to real modules); **R11**
  synthetic MXFP8 uses `mx_format` frozen block-32 rules, no claim of identical official
  release codes.
- **R12** H20 single-card 96GB not measured: S2/S3/S4 analytic fits, S5 analytic tight
  (~80.45 GiB, headroom ~0.016 GiB), native smoke topology/actual RAM/disk require H20/row
  05; **R13** synthetic loop gate nonzero small weights/zero bias.
- **R14** CPU dispatch independence: Option A deterministic generator v2 (chunked
  `torch.rand` + clamp + `erfinv`); bytes identical across `default`/`avx2`/`avx512`;
  manifest/tiny golden recomputed with v2; full 15-layer regeneration and H20 acceptance
  pending.
- Remaining open items in design §5; implementation review has no outstanding blocking
  issues.
