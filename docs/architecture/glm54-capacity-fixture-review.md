# GLM-5.4 `capacity_and_fixture` design review record and summary (RFC #1388 work item 04)

This document summarizes the design-phase zero-context independent review loop. Raw
per-round records are stored under
[`reports/experiments/glm54-capacity-fixture/reviews/`](../../reports/experiments/glm54-capacity-fixture/reviews/).

## Review protocol

- **Reviewer**: independent worker, model `deepseek-flash` (`--model deepseek,deepseek-flash`), reasoning effort `max` (`--effort max`); each round is a fresh worker with no history context.
- **Input scope**: only the original task requirements (`/tmp/glm54_review_requirements.md`: RFC #1388 row 04 acceptance points, 15-layer spec and GLM-5.4 public structure facts, required design coverage, review output format/rules) and three design files:
  - [`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md)
  - [`docs/architecture/glm54-capacity-fixture-onepager.md`](glm54-capacity-fixture-onepager.md)
  - [`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg)
  The reviewer was explicitly instructed not to read repository implementation code, tests, git history, or other files, not to modify design files, and only to write the review output file.
- **Output format**: `## Blocking issues` / `## Non-blocking suggestions` / `## Conclusion` (`Pass` or `Needs changes`); any blocking issue means `Needs changes`, 0 blocking means `Pass`.
- **Loop rule**: up to 5 rounds; each round fixes only blocking/important issues and checks consistency across the full document; once a round returns `Pass` (0 blocking), freeze immediately and stop absorbing non-blocking suggestions into the main design.

## Round summary

| Round | Time (CST) | Reviewer worker (dispatch / task) | Blocking | Non-blocking | Conclusion | Record |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | 2026-12-24 18:27 | `ctx_ca4b27ba5e59` / `task_a8daaddf3a4b` | 6 | 8 | Needs changes | [`round-01.md`](../../reports/experiments/glm54-capacity-fixture/reviews/round-01.md) |
| Round 2 | 2026-12-24 18:38 | `ctx_d72ca2ed9058` / `task_33b8278fe2ce` | 0 | 12 | **Pass** | [`round-02.md`](../../reports/experiments/glm54-capacity-fixture/reviews/round-02.md) |

**Review loop result**: **2 rounds** (within the 5-round limit); Round 2 concluded **Pass
(0 blocking)** and the main design was frozen from Round 2 onward. The 12 remaining
non-blocking suggestions were not applied to the main design under the frozen rule and
were left for implementation reference.

## Round 1 blocking issues and fixes (all included in the Round 2 frozen design)

1. **B1 `CapacityReport` example double-counted KV/top-k**: the original example put the
   8,192-token KV+top-k total `1.354` into `kv_cache` while also listing
   `indexer_topk: 1.188`, and mixed 8,192-token KV with 16×4,096 replay accounting.
   - Fix: §4.7.4 split into `kv_cache: 0.167` and `indexer_topk: 1.188` (disjoint);
     scenarios explicitly record `kv_tokens`, `replay.responses/replay_tokens/placement`,
     `base_copies`, and `trainer_present`; component sums match §4.7.3 and are asserted in
     `test_capacity.py`.
2. **B2 Tiny CPU reference expert ID range `[0,16)` contradicted tiny config**: tiny has
   `n_routed_experts=4`, so valid expert IDs are `[0,4)`, while the assertion said
   `[0,16)`; "16" here meant 16 MoE slots, not 16 experts.
   - Fix: §4.5/A2 changed to the generic assertion `0 <= id < n_routed_experts` (15-layer
     `[0,16)`; tiny `[0,4)`), explicitly requiring tiny counterexamples ID=4/15 to fail;
     source expert mapping uses the generic formula
     `floor(e × source_experts / fixture_experts)` and tiny independently tests
     `(8,4)→[0,2,4,6]`.
3. **B3 Deterministic seed formula omitted `seed` / `BASE_SEED` and did not define
   format participation**: the original formula had no seed parameter, and bf16/mxfp8
   used different random sources.
   - Fix: §4.3.3 formula is `sha256(f"{seed}:{schema_version}:{tensor_name}")`, with public
     parameter `seed: int = BASE_SEED = 20261224` and CLI `--seed`; seed excludes `format`
     so bf16/mxfp8 derive from the same logical FP32 source (BF16 RNE cast / MXFP8
     quantization of the same source); manifest records `seed` and `seed_policy`; tests
     cover same-seed/order independence, different-seed difference, and shared logical
     source.
4. **B4 Indexer schema list omitted `k_norm.bias` and counts/params disagreed with shapes**:
   the table listed 5 tensors and 56,231,424 params per full layer, but the shape section
   listed only 4 names.
   - Fix: §4.3.1 explicitly defines 5 indexer tensors per full layer = 2 q-weights
     (`wq_b`, `wk`) + 3 unquantized (`weights_proj`, `k_norm.weight`,
     `k_norm.bias [128]`), 6 full layers total 30/12/18, params
     `6×9,371,904=56,231,424`; `k_norm.bias` joins the 109 unquantized tensors and
     `modules_to_not_convert`; schema tests assert group counts and params.
5. **B5 LoRA adapter target module set was undefined**: `210 tensors / 20,782,080 params /
   41,564,160 B` only described an unspecified target subset.
   - Fix: §4.7.1 lists 105 modules/210 tensors explicitly: per-layer attention
     `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj` (excluding `kv_b_proj`;
     15×4=60), dense MLP `gate/up/down` (3×3=9), shared expert `gate/up/down` (12×3=36);
     gives A/B shapes and parameter derivation per category (total 20,782,080 params /
     41,564,160 B); routed experts, `kv_b_proj`, indexer, router, gates frozen;
     `test_capacity.py` derives from config/target set and asserts.
6. **B6 Budget output contract lacked host RAM/storage/sync and status words conflicted**:
   `CapacityReport` only had HBM fields, and §4.6.2 `pass/pending/blocked` conflicted with
   §4.7.4 `fits/tight/blocked/pending`.
   - Fix: §4.7.4 expands `CapacityReport` into four structured dimensions
     (`hbm`/`host_ram`/`storage`/`sync`); HBM splits disjoint components for KV/top-k/
     replay/activation; defines `verdict ∈ {fits, tight, blocked}` with explicit
     thresholds (`fits ≤ safety_limit − 1 GiB`, `tight` up to 95% nominal, `blocked`
     beyond/explicit or missing required inputs), `requires_measurement`/`missing_inputs`
     distinguishing estimates; H20 measurements use separate `ValidationReport` `status ∈
     {pass, pending, blocked}`. H20 scenario table recalculated with unified components:
     S2 36.17, S3 37.60, S4 61.47, S5 80.45 GiB (S5 `tight` under 1 GiB margin); documents
     `topk_slots=19` conservative convention and `producer_slots=6` sensitivity,
     activation reserve assumption and thresholds.

Round 1 non-blocking suggestions absorbed with the blocking fixes: 19-slot top-k scope;
activation/workspace assumption and sensitivity; trainer optimizer/grad in S3/S4;
`modules_to_not_convert` module prefix + full bias name semantics and 109 expansion;
filtering `_scale_inv` before `verify_weights`; `validate_fixture` finite/NaN and missing
build report failure; onepager disk/SVG text and empty panel cleanup.

## Round 2 result and follow-up

Round 2 concluded **Pass (0 blocking)**. The reviewer listed 12 non-blocking suggestions
covering: table rounding sum explanation and test tolerance; distinguishing `blocked`
missing required inputs from `missing_inputs` pending measurements; `--formats both`
`DIR/bf16`/`DIR/mxfp8` layout interop with single-format `validate_fixture(root)`; host
RAM replay buffer/single-tensor FP32 peak (embed/lm_head ~3.81 GB) derivation; sliced mode
per-tensor content comparison; byte-level E4M3/U8 comparison and E8M0 code 255 rejection
counterexample; routing replay scope if weights are included; confirming whether FP32
router means compute precision or storage dtype in official headers; `capacity.py` public
signature/CLI scenario/measured override schema and "four structured dimensions / six
budget quantities" wording; separating storage `total_payload_gb` metadata from
round-trip temporary space; SVG long-line overflow risk; and small items such as manifest
same-name relationships, how `fixture_manifest.json` vs `fixture_build_report.json`
hashes are published, tiny dimension table "remaining fields same as 15-layer", and the
statement that row 04 makes no full-model parity claim.

Under the task rule, **the main design was frozen immediately after Round 2 Pass and
non-blocking suggestions were not applied**; those suggestions remained for implementation
reference.

## Current conclusion

- The design covers all RFC #1388 work item 04 acceptance points and deliverables and
  completed 2 rounds of zero-context independent review (`deepseek-flash` / effort `max`):
  Round 1 "Needs changes" (6 blocking / 8 non-blocking) → Round 2 **"Pass" (0 blocking /
  12 non-blocking)**.
- The main design has been frozen since Round 2; open items (requiring owner/maintainer
  confirmation) are in design §5 (synthetic weights, 15-layer source layer/indexer
  pattern, expert selection, vision/NextN, disk/weight source, 01/03 field and merge
  cadence, H20 topology, and the 2026-12-29 Option A CPU-dispatch-independent generator
  v2 R14).
- The original design round produced no implementation code and no commits; implementation
  landed on PR #1437, and the 2026-12-29 revision addresses PR review comments (mypy,
  strict validation checks, `--scenario all` + `--measured-json` rejection, CPU dispatch
  Option A deterministic generator v2, mixed-layout rejection, strict integer ID
  validation, disk guard, #497 layout split, and English documentation).
