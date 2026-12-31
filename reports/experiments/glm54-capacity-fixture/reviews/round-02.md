# Zero-context independent review · Round 2

Reviewed files: the three GLM-5.4 RFC #1388 work item 04 (`capacity_and_fixture`) design files:
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/architecture/glm54-capacity-fixture-design.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/architecture/glm54-capacity-fixture-onepager.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/assets/rfc/glm54/capacity-fixture-onepager.svg`

Scope statement: this round read only task requirements and the design files above; it did
not read repository code, tests, git history, or other files, and did not modify design
files.

## Blocking issues

None.

Cross-checking task requirements and issue row 04 acceptance points, 15-layer parameter/
tensor counts (817 / 708 / 109, 12,816,331,970 params, BF16 25,632,663,940 B, MXFP8
15,063,054,724 B and its E4M3/scale/BF16 split), LoRA targets and params, 19-slot table,
layer/expert/source-slot remap, indexer full/shared pattern and inheritance, KV/top-k/
replay/sync/storage/HBM formulas, S2–S5 scenario totals and thresholds, and H20 validation
basis found no blocking self-contradiction, arithmetic/count error, missing acceptance
point, conflict with given facts, or false-pass gap.

## Non-blocking suggestions

1. **§4.7.2 KV/top-k table 8,192 row and §4.3.1 GiB column rounding display**: at 8,192
   tokens exact components are KV 0.166992 GiB + top-k 1.1875 GiB = 1.354492 GiB (total
   1.354 GiB correct), but 3-decimal 0.167 + 1.188 sums to 1.355; §4.3.1 GiB components
   at 3 decimals sum to 23.873 while total says 23.872 (exact 25,632,663,940 B = 23.8723
   GiB, total correct). Add table notes that totals use unrounded values or show 4
   decimals; `test_capacity.py`/`test_fixture_schema.py` sum assertions should use exact
   values or explicit tolerance.
2. **§4.7.3 vs §4.7.4 `blocked` triggers and `missing_inputs` semantics**: §4.7.3 lists
   "missing required inputs" as a `blocked` trigger while §4.7.4 defines `missing_inputs`
   as pending measurements, and S3 example JSON shows `verdict: "fits"`,
   `requires_measurement: true` with 3 `missing_inputs`. Clarify: missing required
   scenario inputs (device nominal, format, tokens, base_copies, replay placement) →
   `blocked`; pending measurements (in `missing_inputs` + `requires_measurement=true`, not
   `blocked`), and fix this distinction in `test_capacity.py`.
3. **§4.1 / §4.4 / §4.3.3 `--formats both --out` directory layout vs single-format API**:
   §4.4 `write_fixture(root, ...)` / `validate_fixture(root, ...)` are single-format root
   APIs (checking `config.json`, `fixture_manifest.json`, `model.safetensors.index.json`
   under root), while CLI example `build --formats both --out /tmp/glm54-tiny` then
   `validate /tmp/glm54-tiny`, and §4.1 only implies subdirectories via
   `/scratch/glm54-fixture/{bf16,mxfp8}`. State explicitly: `--out DIR` creates
   `DIR/bf16` and `DIR/mxfp8` roots (each with config/manifest/build report), CLI
   `validate DIR` traverses subdirectories, and `validate_fixture(root)` still accepts
   only one format root to avoid BF16/MXFP8 config/tensor entry conflicts.
4. **§4.7.1 / §4.7.4 host RAM replay and single-tensor peak**: S3/S4 with
   `replay_placement: host_or_disk` have `host_ram.replay_buffer_gib: null`, yet the
   document gives 16×4096 indexer replay = 9.5 GiB and routing replay = 32 MiB. Consider
   filling these as placement-conditional analytic values and including them in the
   `recommended_min_gib=64` derivation (e.g. 23.872 + 9.5 + process/framework overhead).
   Also `shard ≤2 GiB` does not bound single-tensor FP32 source peak: `embed_tokens`/
   `lm_head` each have 951,582,720 params, ~3.81 GB (3.55 GiB) FP32 source, ~5.7 GB
   transient while generating BF16 copy; state row-chunked generation or include that
   transient in "generator peak ≤8 GiB" derivation and verify peak RSS on H20/large-disk
   node.
5. **§4.2.4 / §4.6.1 `sliced` numeric-level slice verification**: A4/A6 cover map
   uniqueness/range, name-level bidirectional round-trip, source tensor hash records, but
   do not explicitly require "fixture tensor contents equal source slice at
   `layer_map`/`expert_map`/`source_slot_map` positions" (especially router rows,
   `e_score_correction_bias`, `mlp.experts.{e}.*`, copied MXFP8 codes/`_scale_inv`).
   Synthetic default is unaffected; if implementing `--slice-source`, add per-tensor
   source-slice comparison (or SHA-256 equality assertions) so slice misalignment cannot
   pass count/range/name checks.
6. **§4.4 steps 4/5/7 bitwise comparison and E8M0 checks**: step 7 says "bitwise
   `torch.equal`", but some PyTorch versions/backends do not support `torch.equal` for
   `float8_e4m3fn` etc., and `torch.equal` compares values (not bytes) for `+0/-0`;
   explicitly compare E4M3/U8/BF16 via `view(torch.uint8)` (or raw bytes) byte-by-byte.
   Also §4.3.2 says reject E8M0 code 255 (NaN), but `validate_fixture` step 5 lists only
   shape/dtype/set checks; explicitly assert no scale E8M0 code 255 and add corrupted
   counterexample (U8 finite check would not catch it).
7. **§4.2.4 / §4.7.1 routing replay basis**: `16 MoE slots × top-8 × 4 B = 512 B/token`
   covers int32 expert IDs only; state whether top-k weights are excluded (if FP32 weights
   are saved, add 16×8×4 = 512 B/token, 32 MiB → 64 MiB) or align with row 24/25 replay
   schema and update formulas and S5 detail.
8. **§1 / §4.3.2 / R9 "FP32 sigmoid router" vs unquantized dtype**: given facts state
   MoE uses FP32 sigmoid router while §4.3.2 models all unquantized tensors (including
   router weight/bias) as BF16 first. R9 already provides official-header correction
   mechanism, but clarify whether "FP32" means forward compute precision or checkpoint
   storage dtype and inspect official BF16/MXFP8 headers for `mlp.gate.weight`,
   `mlp.gate.e_score_correction_bias` (and other biases) before generation; if FP32
   storage exceptions exist, recompute BF16/MXFP8 payload bytes and manifest hash with
   exact parameters (unquantized is only 3.8 GB; single-tensor dtype differences are
   small but should close the loop).
9. **§4.4 / §4.6.1 / A7 capacity.py interface and terminology**: add `capacity.py` public
   function signatures (fixture spec/scenario/measured → `CapacityReport`) and CLI scenario
   parameters (`--scenario`, `--tokens`, `--base-copies`, `--replay-placement`,
   `--measured`), and define measured override input/output schema (§4.7.4 example only
   shows `requires_measurement`/`missing_inputs`, not the `measured` block or overridable
   fields). Also unify A7 "six dimensions" with §4.6.1 "four dimensions" wording: four
   structured report dimensions (hbm/host_ram/storage/sync) + six budget quantities
   (HBM, host RAM, storage, KV, replay, sync).
10. **§4.3.4 / §4.4 storage and temp space basis**: 40.746 GB already includes 0.05 GB
    metadata (state in field name/footnote that `total_payload_gb` includes metadata, or
    split `payload_gb` + `metadata_gb`). Break down recommended ≥100 GB: if
    `validate --roundtrip` retains both BF16 and MXFP8 round-trip output copies (~40.7 GB
    more), plus original payload 40.7 GB, row 05 replay store 16 GB, LoRA <1 GB and temp
    shards, usage may approach/exceed 100 GB; also unify CLI comment "full 15-layer needs
    ≥50GB temporary space" with "recommended ≥100 GB" (single-format sequential cleanup /
    dual-format coexistence).
11. **Onepager SVG long-line overflow risk**: in column 3 (x=992, panel right edge 1376,
    viewBox width 1440), single line at y=736 `• nominal 96GB=89.41 GiB; 90% safety
    ≈80.47 GiB; activation/workspace pending` is estimated by common CJK/Latin font widths
    to exceed panel width and cross viewBox right edge; the key caveat `activation/
    workspace pending` may be clipped; warning line at y=856 and some long lines in column
    2 also approach/exceed panel width. Split with `<tspan>` or shorten text and verify
    with renderer; text onepager.md preserves full content.
12. **Other small items (non-blocking)**:
    - §4.1 committed `rl_engine/models/glm_loop/fixture_manifest.json` shares its filename
      with per-root `fixture_manifest.json`; document the relationship (whether the latter
      uses the former as a template; one combined vs two per-format files) and consider
      publishing synthetic 15-layer shard digest / `payload_sha256` as a committable
      manifest field/file or PR-accessible location so "published hashes" are
      self-contained rather than only in `/scratch` build report;
    - §4.5 "only first-visit/full or coda full slot is True" slash can be rephrased as
      "first-visit full slot or coda full slot" to avoid implying visit1 full;
    - §4.5 tiny dimension table omits scalars (`first_k_dense_replace=3`,
      `routed_scaling_factor=2.5`, `scoring_func=sigmoid`, `topk_method=noaux_tc`,
      `n_shared_experts=1`, etc.); note "remaining same as 15-layer" for direct tiny
      config implementation;
    - §1 / §2.1 can add an explicit RFC evidence-contract statement: row 04 makes no
      full-model parity claim and does not treat policy v0/v1 as parity; this round only
      delivers fixture, tiny CPU reference, validation, and budget.

## Conclusion

Pass
