# Zero-context independent review · Round 1

Reviewed files:
- `docs/architecture/glm54-capacity-fixture-design.md`
- `docs/architecture/glm54-capacity-fixture-onepager.md`
- `docs/assets/rfc/glm54/capacity-fixture-onepager.svg`

Scope statement: this round read only the task requirements `/tmp/glm54_review_requirements.md`
and the three design files above; it did not read repository implementation code, tests, git
history, other documents, or prior review records, and did not modify design files.

## Blocking issues

### B1. `CapacityReport` example double-counts KV cache and indexer top-k

- Location: design §4.7.4 `components_gib` (`"kv_cache": 1.354` and `"indexer_topk":
  1.188`), compared with the 8,192-token row in §4.7.2 and S3/S4 scenarios in §4.7.3.
- Problem: §4.7.2 gives `KV cache = 0.167 GiB`, `indexer top-k = 1.188 GiB`, total `1.354
  GiB` at 8,192 tokens; §4.7.4 instead puts the total `1.354` in `kv_cache` while also
  listing `indexer_topk: 1.188` separately. The sum is `2.542 GiB`, contradicting §4.7.2's
  `1.354 GiB`; summing S3/S4 KV/top-k from this example exceeds §4.7.3's `1.35 GiB` by
  about `1.19 GiB`. The example also mixes 8,192-token KV with 16×4,096
  `indexer_replay: 9.5` without labeling each component's scenario/token basis.
- Why blocking: this is an explicit arithmetic/field error in the capacity output
  contract; `test_capacity.py` asserting both §4.7 table values and JSON fields will
  conflict, or solidify double counting into a wrong golden and affect headroom/
  `blocked`/`tight` decisions.
- Suggested fix: change `kv_cache` to `0.167` for 8,192 tokens (or change schema to
  `kv_topk_total: 1.354` and remove `indexer_topk` from the same sum), ensuring
  `components_gib` fields do not overlap; explicitly record `tokens`, `responses`,
  `replay_tokens`, etc. scenario bases in reports; add unit tests asserting per-scenario
  component sums match §4.7.2/§4.7.3 tables.

### B2. Tiny CPU reference expert ID range `[0,16)` contradicts tiny config `n_routed_experts=4`

- Location: design §4.5 tiny dimension table (`n_routed_experts / top_k / shared = 4 / 2
  / 1`) and §4.5 independent invariant 5 ("each MoE slot (16) outputs unique top-k
  fixture IDs in `[0,16)`").
- Problem: tiny fixture has only 4 routed experts, so valid expert IDs are `[0,4)`, but
  the assertion says 15-layer's `[0,16)`; "16" here means 16 MoE slots, not 16 experts.
  The assertion would accept out-of-range IDs 4–15 and fail to truly verify tiny
  reference expert-ID routing. Also "source map unique/in-range after mapping" does not
  define tiny source expert count or mapping formula.
- Why blocking: the core acceptance point "Validate expert IDs" has a self-contradictory
  assertion and false-pass risk in the tiny reference; a misaligned expert mapping could
  still pass the `[0,16)` check.
- Suggested fix: assert `0 <= id < n_routed_experts`, explicitly stating 15-layer
  `[0,16)` and tiny `[0,4)`; add counterexample tests (tiny ID=4 or 15 must fail); define
  tiny source-expert mapping (e.g. reuse generic `floor(e * source_experts /
  fixture_experts)` and state `source_experts`, or explicitly say tiny does not validate
  source mapping); and clarify the difference between "16 MoE slots" and expert count.

### B3. Deterministic seed formula omits `BASE_SEED` / `--seed`, and format participation consequences are undefined

- Location: design §4.3.3 step 1 (`BASE_SEED=20261224` and `generator seed =
  sha256(f"{schema_version}:{format}:{tensor_name}")`); §4.4 `write_fixture(..., seed: int
  = 20261224)`; §4.6.1 CLI `--seed 20261224`.
- Problem: the seed derivation formula does not include `BASE_SEED` or the `seed`
  parameter. Implemented literally, `write_fixture(seed=...)` and CLI `--seed` would not
  change generated weights at all, contradicting "seed policy", `BASE_SEED`, and CLI
  parameter semantics. Meanwhile the formula includes `{format}`, meaning `bf16` and
  `mxfp8` derive different logical weights from different random sources; the document
  does not say whether formats should share one logical weight set or intentionally be
  independent.
- Why blocking: direct formula/public API contradiction would make random seeds
  ineffective and prevent verifying manifest/golden seed record vs outputs; if later
  BF16/MXFP8 fixtures are expected to support same-weight comparison/dequant checks,
  format-dependent seeds make them incomparable.
- Suggested fix: include seed in hash input (e.g. `sha256(f"{seed}:{schema_version}:{format}:{tensor_name}")`)
  and record actual seed and seed policy in manifest; add tests for same seed across
  different shard order/parallelism agreeing and different seed differing. Clarify format
  policy: if both formats represent the same logical fixture, derive from shared seed/
  shared FP32 source then quantize (seed excludes format); if intentionally independent,
  state explicitly in docs and tests so they are not mistaken for same-weight comparison.

### B4. Indexer tensor schema shape list disagrees with counts/params and omits the fifth tensor

- Location: design §4.3.1 table row `indexer (6 full) | 30 | 12 | 18 | 56,231,424` and
  the shape paragraph in the same section (listing only `indexer.wq_b`, `indexer.wk`,
  `indexer.weights_proj`, `indexer.k_norm [128]`); also §4.2.1 "18 indexer unquantized"
  and §4.3.3 "`k_norm` bias is `0.1 * N(0,1)`".
- Problem: 30 indexer tensors / 6 full layers = 5 tensors per full layer; 56,231,424 / 6
  = 9,371,904 params, while the four shapes sum to 8,388,608 + 786,432 + 196,608 + 128 =
  9,371,776, short by exactly 128; also 18 unquantized / 6 = 3 per layer, but the shape
  paragraph lists only `weights_proj` and `k_norm` as unquantized names. §4.3.3 already
  mentions `k_norm` bias, implying the fifth tensor should be something like
  `indexer.k_norm.bias [128]`, but the schema list omits it.
- Why blocking: core fixture schema count/shape contradiction; an implementer following
  the shape paragraph would produce only 4 indexer tensors per layer (24 total), unable
  to reach the table's 30, 12 q-weight, 18 unquantized, 817/1,525 entries, and
  12,816,331,970 params, or correctly generate the 109 `modules_to_not_convert` entries.
- Suggested fix: complete the fifth tensor's exact name/shape/dtype in the shape paragraph
  (confirm `indexer.k_norm.bias [128]` or actual name from official headers); state each
  full layer has 2 q-weight + 3 unquantized (`weights_proj`, `k_norm.weight`,
  `k_norm.bias`); add group count/param assertions in schema tests and include that bias
  in the 109 unquantized/modules_to_not_convert list.

### B5. LoRA adapter target module set undefined; existing numbers correspond to an unspecified subset

- Location: design §4.7.1 LoRA formula ("rank 16, alpha 32, attention + dense/shared MLP"
  and `210 tensors / 20,782,080 params / 41,564,160 B`), §4.6.2 sync measurement, §3.1
  external Miles LoRA target reference.
- Problem: `210 tensors` implies 105 target modules (two A/B tensors each). Reverse-engineering
  from the config, only target set "per-layer attention `q_a`, `q_b`, `kv_a`, `o`
  (excluding `kv_b`) ×15 layers + dense MLP `gate/up/down` (3 layers) + shared expert
  `gate/up/down` (12 layers)" yields 60+9+36=105 modules / 210 tensors / 20,782,080 params;
  including `kv_b` in attention would give 120 modules / 240 tensors / 27,786,240 params.
  The document only says "attention + dense/shared MLP" and references external
  `test_glm_loop_15layer_lora.py`, without listing target modules, excluded projections,
  or per-target LoRA A/B shapes in this design.
- Why blocking: this definition is shared by capacity model, sync budget, and later row 05
  LoRA configuration; different implementers would get different tensor counts/params/
  bytes and cannot reproduce `210 / 20,782,080 / 41,564,160`, possibly disagreeing with
  Miles LoRA targets.
- Suggested fix: explicitly list LoRA target module suffixes and counts (stating whether
  `kv_b` is excluded and why), give rank/alpha and A/B shape formulas per target; add a
  unit test deriving 105 modules/210 tensors/20,782,080 params/41,564,160 B from config;
  freeze the target set in manifest or capacity report and row 05 interface agreement.

### B6. Budget output contract omits host RAM / storage / sync and status vocabulary conflicts with H20 report

- Location: design §4.6.2 item 3 (fixed fields `hardware, software, fixture hashes,
  config, measured/analytic, headroom, pass/pending/blocked`) and item 4; §4.7.1/§4.3.4
  prose budgets; §4.7.4 `CapacityReport` JSON example; §2 A7 acceptance point/evidence.
- Problem: issue explicitly requires "Budget HBM, host RAM, storage, KV, replay and
  sync", but §4.7.4 `CapacityReport` field spec has only HBM-related `components_gib`
  (base, LoRA, KV/top-k, replay, activation, CUDA/NCCL margin), with no structured host
  RAM, storage, or sync fields; §4.4 `capacity.py` capability list also omits host RAM/
  storage; A7's "formula tests matching §4.7 tables" only covers KV/top-k and H20
  scenarios, while host RAM/storage/sync exist only as prose numbers and H20 measurement
  plan. Meanwhile §4.6.2 requires fixed fields/result `pass/pending/blocked` while §4.7.4
  defines `status` values `fits|tight|blocked|pending` and "must not be written as pass",
  and `tight` thresholds are undefined.
- Why blocking: gap between explicit acceptance points and verifiable output contract —
  an implementation could pass only HBM formula tests while leaving host RAM/storage/sync
  in prose/measurements, creating false passes; two status vocabularies would make
  `capacity_report.json` schema/tests incompatible or even falsely report pass.
- Suggested fix: complete all six budget dimensions' fields and formulas/tests in
  `CapacityReport` (or clearly define a separate H20 report schema): host RAM (generator
  peak, base+buffer needed by `--lora-base-cpu-backup`, recommended RAM), storage (BF16,
  MXFP8, total payload, recommended free disk), sync (LoRA payload bytes, FP32 staging
  bytes, measured time/bandwidth fields); define token/replay scenario bases per field.
  Unify `fits/tight/blocked/pending` thresholds and give decidable `tight` conditions, or
  clearly separate H20 report `pass/pending/blocked` from capacity `status`, forbidding
  undefined `pass` for machine status.

## Non-blocking suggestions

1. **Explicitly align the 19-slot indexer top-k assumption with "visit 1 does not redo
   top-k / shared inheritance"**: per the design's own slot table, only 6 first-visit/coda
   full slots (layers 0,1,2,6,10,14) produce new top-k, while §4.7 formulas charge top-k
   cache/replay for 19 slots (155,648 B/token). If this is a conservative convention for
   independent per-slot buffers (matching the cited upstream comment), state it in formula
   assumptions; otherwise charging only 6 producer slots would cut S5 top-k and replay to
   about 3/19 (S5 estimate drops significantly from ~80.2 GiB). Report both conservative
   and inheritance-reuse sensitivity, since S5 is only ~0.3 GiB from the safety limit.
2. **Activation/workspace reserve of 8 GiB constant across S2–S5 needs basis or
   sensitivity**: S3/S4 use 8,192 tokens, S5 uses 65,536 tokens / 16×4,096 replay, yet all
   use 8 GiB reserve. State assumptions in `capacity.py` (tokens/batch/microbatch,
   gradient checkpointing, logits chunking) or parameterize and report "if activation/
   workspace exceeds X GiB, S5 becomes blocked" sensitivity; also state whether S2
   trainer-only excludes KV/top-k while S3 includes them.
3. **Whether S3/S4 include trainer optimizer/grad state**: S2 explicitly includes
   `adapter/opt/grad ≈0.3`, S3/S4 only `adapters 0.04/0.08`. If S3/S4 are trainer+rollout
   colocated, add ~0.3 GiB and update totals/headroom; if only rollout/inference
   residency, label explicitly to avoid implying training state coverage.
4. **Define `modules_to_not_convert` entry semantics and exact list**: current text says
   "109 unquantized module/tensor prefixes", but module prefixes and tensor prefixes
   count differently (e.g. `loop_damp_gates.0` covers weight+bias, `k_norm` covers
   weight+bias, router gate may cover weight and correction bias). State whether entries
   are module name prefixes or tensor name prefixes, give exact generation rules/list, and
   test that expansion equals exactly 109 unquantized tensors and `map_scales` returns
   exactly 708 pairs.
5. **Clarify MXFP8 `_scale_inv` handling in `verify_weights(records, index_names)`**:
   MXFP8 `model.safetensors.index.json` contains 1,525 entries (including 708
   `_scale_inv`), while §4.4 validation passes `index_names` directly to row 03
   `verify_weights`. Confirm whether row 03 accepts/ignores scale names or only weight
   names; if filtering is needed, state it in interface docs and tests to avoid relying on
   unknown post-merge behavior.
6. **Explicitly add NaN/Inf rejection and full-fixture hash source requirements in
   `validate_fixture`**: generation says no NaN/Inf, but validation steps omit finite
   checks; per RFC evidence contract "reject duplicates/missing/NaN", add finiteness
   assertions for every read tensor and corrupted NaN counterexample. Also
   `validate_fixture` byte/hash verification relies on `fixture_build_report.json` or tiny
   golden; when a full 15-layer fixture is copied without report, manifest currently only
   records schema digest, so either write payload/shard digests into manifest or require
   validate to fail without report.
7. **Confirm tiny CPU reference boundary with task owner**: §4.5 explicitly uses stand-in
   attention/router for topology/contract trace while numerical attention/router stay with
   rows 08/24. Confirm in A2/§4.5 with issue maintainers whether this satisfies "tiny CPU
   reference"; if a minimal numerical forward is expected, specify row 08 hook attachment
   and minimal non-attention numerical path to avoid rework.
8. **Small onepager/design alignment**: onepager open item says `~41GB disk` while design
   recommends `≥100 GB` free disk; unify to "~41 GB payload / recommended ≥100 GB free
   space"; §4.7.3 S4 "about 19 GiB headroom (about 19.3 GiB under safety limit)" should
   keep only the safety-limit basis and note nominal 96GB ≈ 89.4 GiB to avoid readers
   computing headroom against 96GB; SVG has an empty `height="0"` panel at `y="896"` that
   can be removed.

## Conclusion

Needs changes
