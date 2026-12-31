# GLM-5.4 15-layer fixture and capacity budget design (RFC #1388 work item 04)

| Field | Value |
| --- | --- |
| Issue | [RL-Kernel #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) row 04 `capacity_and_fixture` |
| Owner | CUDA @Xingkai98 |
| Branch / base | `feat/rfc1388-04-capacity-fixture`, base `test-glm-54` (PR #1437; originally drafted against `origin/main` @ `8d2aaa3d`) |
| Target hardware | 1× NVIDIA H20 96GB (CUDA, SM90); CPU-only CI/reference |
| Dependencies | row 01 `checkpoint_identity` (#1401), row 03 `architecture_fingerprint` (#1407), read-only reference |
| Status | **Implemented and revised on 2026-12-29 for PR #1437 review (RFC #1388 row 04)**; original design frozen 2026-12-24 |
| Related assets | This document: [`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md) · One-pager: [`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg) · One-pager text: [`glm54-capacity-fixture-onepager.md`](glm54-capacity-fixture-onepager.md) · Review summary: [`glm54-capacity-fixture-review.md`](glm54-capacity-fixture-review.md) |

> Note: the 15-layer structure in this document comes from upstream Miles' public spec
> and tests, but the 15-layer checkpoint itself is **unpublished**; the source
> layer/expert remap, synthetic weights, dtype details, and capacity numbers below are
> **design proposals**, not measured conclusions. External repositories/commits are
> cited inline. Capacity numbers are analytic budget values, not H20 measurements; see
> §4.6 for the H20 validation plan.

## 1. Background

GLM-5.4 (`GlmLoopForConditionalGeneration`, 754B) is a loop transformer: the text
decoder stores **78 physical layers** and executes **106 execution slots**, consisting of
26 prelude layers, 28 core layers executed twice (visit 0 / visit 1), and 24 coda
layers. The two core visits share weights and LoRA adapters but own independent execution
state and KV caches; each complete pass ends with a per-token damp gate
(`loop_region_gate_1_0` / `loop_region_gate_1_1`). Attention uses MLA (`q_lora_rank=2048`,
`kv_lora_rank=512`, `qk_nope=192 + qk_rope=64`, `v=256`) and DSA: a 32×128 indexer with
`index_topk=2048`, where indexer types inherit `full` / `shared`; visit 1 does not redo
top-k and instead reads both the visit-0 sparse KV bank (the paired visit-0 selected
positions) and its own 128-token local window in the **same softmax**, with overlapping
positions appearing twice. MoE uses an FP32 sigmoid router, 256 routed experts, top-8,
one shared expert, and scaling 2.5; the first 3 layers are dense. The original
`zai-org/GLM-5.4` weights are MXFP8: E4M3 + UE8M0 `_scale_inv` with 1×32 blocks (one scale
per row per 32 columns).

The Week 1 reduced CUDA path does not run the full 754B model directly; it uses a
**15-layer cut**: 7 prelude + 4 loop×2 + 4 coda = **19 slots** with 16 routed experts (see
§3 for the upstream spec and tests). The checkpoint for this cut is **not published** in
Miles; RFC §3.1 requires row 04 to reconstruct and publish conversion code, deterministic
layer/expert mappings, and hashes; synthetic weights must be explicitly marked
`synthetic`. Without this fixture, row 05 (native Miles smoke), row 10 (week-one report),
row 12/13 (operator qualification), and row 32 (reduced strict chain) cannot compare
reproducibly on the same input.

Row 04 is **foundation P0 / CUDA**; its value is:

1. **A single trustworthy reduced fixture**: freeze the 15-layer config, weight layout,
   layer/expert/index-source remap, scale map, and loader contract so later rows do not
   copy constants or slice weights independently and create "looks the same, is different"
   false comparisons.
2. **Validate remap before GPU work**: loop-model bugs concentrate in visit 0/1 cache and
   index-source confusion, coda entries using the visit-1 top-k, expert IDs shifted after
   the 256→16 remap, and MXFP8 scales not matching weights. Row 04 catches these on CPU CI
   with a tiny CPU reference plus schema/round-trip tests.
3. **Capacity decisions**: upstream 15-layer uses 8×H200 while the current target is
   1×H20 96GB. We must compute BF16/MXFP8 weights, LoRA sync, KV, indexer top-k replay,
   routing replay, host RAM, and storage to decide what fits on one H20, what must shrink
   token counts or live on host/disk, and whether multiple GPUs are needed; otherwise row
   05 repeats OOMs without a budget basis.
4. **Dependency handoff**: row 01 fixes release identity and scale maps; row 03 provides
   106 (and reduced 19) `SlotRecord` rows. Row 04's fixture manifest, remap, and
   validation entry points consume those fields directly and form the shared interface
   for later rows.

**This work item does not change production kernels**: row 04 delivers the fixture,
reference, validation harness, and capacity model; it leaves production kernels and later
rows (#1438/#1439 and rows 01/03) untouched.

## 2. Tasks and acceptance points (issue row 04)

Issue row 04 text:

> **04 · capacity_and_fixture** — Build the 15-layer fixture and a tiny CPU reference.
> Validate index sources after remapping, expert IDs, scales and loader round-trip.
> Budget HBM, host RAM, storage, KV, replay and sync. Depends on 01, 03. Foundation P0 /
> CUDA / New.

| # | Acceptance point | Design coverage | Validation evidence |
| --- | --- | --- | --- |
| A1 | Build the 15-layer fixture | `rl_engine/models/glm_loop/spec.py` owns the frozen config/schema contract; `rl_engine/validation/fixtures/glm_loop/fixture.py` generates config/tensor schema/manifest and archives; `rl_engine/entrypoints/glm54_fixture.py` (launched by thin `tools/weights/build_glm54_fixture.py`) supports `bf16` and `mxfp8`; 15 physical layers / 19 slots / 16 experts; explicit `synthetic` or `sliced` provenance | Schema tests, tiny fixture golden hashes, 15-layer metadata tests; H20/large-disk host generates the full fixture and records shard SHA-256 |
| A2 | Build a tiny CPU reference | `rl_engine/validation/fixtures/glm_loop/tiny_reference.py`: same 7+4×2+4 / 19-slot topology as 15-layer, tiny dimensions (H=64, `n_routed_experts=4`, etc.); stand-in attention/router execution and trace for independent slot/cache/index-source/expert-ID/gate checks; does not duplicate row 08's numerical attention oracle | CPU tests: 19 slots, shared weight identity, independent visit state, index-source use, expert IDs in `[0,n_routed_experts)`, gate triggers, deterministic repeat; tiny counterexamples ID=4/15 rejected |
| A3 | Validate index sources after remapping | Define full 78/106 → fixture 15/19 `layer_map` and `index_source` remap rules; cross-check an independent recomputation with row 03 `build_slot_records`; assert visit 1 reuses paired visit 0, coda entry uses the first-visit source, full coda source points to itself | 19-row slot table golden; correct/incorrect source counterexamples (loop entry, loop exit, coda entry, visit1 self-reference) |
| A4 | Validate expert IDs | Deterministic 256→16 expert map (`source = floor(e × 256 / 16) = 16e`); slice router gate/bias rows and expert weights through the map; router/replay/logs use fixture IDs 0..15 while manifest retains source ID mapping; routing replay keeps an independent stream per visit | Mapping tests (unique, sorted, in-range, forward/inverse round-trip); router top-8 range/uniqueness; swapped visit stream / out-of-range / duplicate map counterexamples |
| A5 | Validate scales | MXFP8 uses E4M3 `weight` + U8 `weight_scale_inv` with shape `[N, ceil(K/32)]` (1×32 block); reuse `rl_engine/moe/mx_format.py` e4m3/e8m0 codec; `map_scales` returns exactly 708 weight→scale pairs; 109 unquantized tensors exactly match `modules_to_not_convert` | `map_scales(fixture_root)` golden, scale shape/dtype/dequant tests; missing scale / extra scale / wrong shape / unquantized-with-scale counterexamples |
| A6 | Validate loader round-trip | `load_fixture(root)` lazily validates manifest/config/index; reuse `SafetensorsDir` / `OriginalCheckpointSource`; name-level source↔fixture round-trip; save→load→save bitwise tensor equality | Tiny fixture full round-trip; 15-layer schema plus optional large-file round-trip; corrupted shard/index/name/shape/dtype/manifest counterexamples |
| A7 | Budget HBM, host RAM, storage, KV, replay and sync | `rl_engine/validation/fixtures/glm_loop/capacity.py` provides pure-function budget model and CLI; analytic numbers for 15-layer fixture and 1×H20 96GB scenarios; `CapacityReport` covers HBM / host RAM / storage / sync dimensions (KV/top-k/replay inside HBM), separating analytic/measured and `verdict`/`requires_measurement`; H20 validation uses separate `ValidationReport` status `pass/pending/blocked` | Formula tests matching §4.7 tables and component sums across six budget items; `test_capacity.py` verifies verdict thresholds, scenario bases, missing inputs, and measured overrides; over-budget must be explicitly `blocked`, never silently pass |
| A8 | Integrate with 01/03 and H20 validation plan | Document read-only reuse of #1401 `RELEASES` / `verify_files` / `map_scales` and #1407 `SlotRecord` / `build_slot_records` / `verify_weights`; define boundaries between fixture manifest and release pins; give H20 measurement steps and pass criteria | Interface table cross-checked with dependency PRs; H20 validation record (pending until executed) |

### 2.1 Out of scope (not row 04)

- **No numerical attention oracle**: row 08 (`two_bank_reference`) owns two-bank
  attention, overlapping positions, padding, packed sequences, and 2,047/2,048/2,049 key
  boundaries. Row 04's tiny CPU reference only provides topology/remap/loader/scale
  reference and plumbing traces; numerical attention plugs in through the reserved hook,
  without a parallel implementation.
- **No runtime index-source checks**: row 17 owns runtime full/shared inheritance checks
  and negative controls; row 04 only validates static post-remap `SlotRecord` rows and the
  tiny reference trace.
- **No router/replay operators**: rows 24/25 own the router and visit routing replay;
  row 04 only validates fixture expert-ID mapping, replay stream placeholders, and budget.
- **No native Miles smoke**: row 05 runs real BF16 GRPO, LoRA updates, and fresh rollout
  on the reduced fixture; row 04 delivers its input fixture, mapping, and capacity budget.
- **No MXFP8 release loader**: row 46 owns original shards, UE8M0, exceptions, and kernel
  support; row 04's MXFP8 fixture is for scale/loader/remap self-checks only and makes no
  bitwise-identical claim against official release quantization.
- **No full 754B baseline**: rows 11/33 own that; row 04 cites full scale only for
  background and budget comparison.
- **Do not modify row 01/03 PR files**: reuse their interfaces only; record any
  insufficiency and adapt minimally after confirmation without editing their branches.

## 3. Existing code baseline, GLM-5.4 structure, and 15-layer spec

### 3.1 Reusable assets on main (source-level, still require GLM runtime validation)

**Baseline snapshot**: `origin/main` @ `8d2aaa3d`. `main` has **no**
`rl_engine/models/glm_loop/`; that package is introduced by dependency PRs #1401/#1407
(currently Open, unmerged). This design only references their public interfaces read-only.

| Existing asset / precedent | Reusable content | How row 04 uses it |
| --- | --- | --- |
| `rl_engine/moe/mx_format.py` | Frozen P5 MX codec: `mx_quantize("e4m3")`, `mx_dequantize`, `e8m0_decode`, `MXTensor`; block 32 along last dim, E8M0 bias 127, E4M3 satfinite | Reuse e4m3/e8m0 codec rules to generate/decode fixture MXFP8 scales; **do not modify** it; GLM scales are per row per 32 columns, matching `mx_format`'s `[..., K/32]` shape; synthetic quantization is frozen to this contract |
| `rl_engine/models/deepseek_v4/loader.py` · `SafetensorsDir` | Lazy sharded safetensors loading, `weight_map` index, `name -> Tensor` mapping | Reuse or wrap `SafetensorsDir` for fixture archive reads; do not copy another safetensors parser |
| `rl_engine/integrations/common/original_checkpoint.py` · `OriginalCheckpointSource` | Native-dtype per-tensor reads, duplicate index-key rejection, shard/index name consistency checks, `get_slice` | Use for source checkpoint slice reads and fixture read cross-checks; no write support, writes use `safetensors.torch.save_file` |
| `rl_engine/models/deepseek_v41/loader.py` · `checkpoint_spec` / `random_checkpoint` / `mxfpv8_dequant` pattern | "derive full tensor schema from config → random/deterministic checkpoint → test schema equals release" pattern; `mxfp8_dequant` 32×32 does not apply to GLM 1×32 | Borrow schema/random checkpoint structure; **do not** reuse 32×32 dequant; GLM uses `mx_format` per-row block-32 |
| `rl_engine/validation/fixtures/cpu_cross_config.py` · `SyntheticCpuCausalLM` | CPU-only synthetic model/adapter pattern, explicitly not implying CUDA/distributed support | Tiny CPU reference stays CPU-only and explicitly non-production runtime |
| `rl_engine/moe/fixtures.py` + `tests/fixtures/moe/golden_hashes.json` | Seed derivation (`sha256(name)`), golden hash manifest tests to catch silent RNG/libm drift | Fixture generation uses the same per-tensor seed derivation plus tiny golden hashes; full 15-layer records payload SHA-256 in a manifest sidecar |
| `rl_engine/config/workload.py` / `rl_engine/models/qwen3/spec.py` | Canonical JSON hash (`sort_keys=True, separators=(",",":")`), manifest identity style | Fixture manifest `spec_sha256` / config hash / mapping hash use canonical JSON |
| PR #1401 `rl_engine/models/glm_loop/checkpoint_identity.py` | `RELEASES` (two release revisions with 290 file pins), `verify_files(root, release, names=())`, `map_scales(root)` (`weight_scale_inv` naming, config `modules_to_not_convert` loop gate rename) | For release slicing, first verify source files with `verify_files`; MXFP8 fixture calls `map_scales` directly to check scale mapping; fixture does not masquerade as a release snapshot |
| PR #1407 `rl_engine/models/glm_loop/architecture_fingerprint.py` | `SlotRecord(layer, visit, caches, index_source, dense, gate)`, `build_slot_records(config)`, `verify_weights(records, names)` | Fixture config must satisfy `build_slot_records`; tests compare against independent recomputation; fixture index calls `verify_weights`; do not modify its implementation |

> External repositories (read-only reference, no dependency introduced): Miles
> `radixark/miles` @ `96842d30a508c2afd5846a1f8bc94f969e3c0eac`, including
> `scripts/models/glm5.4-754B_15layer.py` / `glm5.4-754B.py`,
> `miles_plugins/models/glm_loop/{glm_loop,layers,loop_region,attention,reference}.py`,
> `tests/e2e/torchtitan/test_glm_loop_15layer_ep.py`,
> `tests/e2e/torchtitan/test_glm_loop_15layer_lora.py`,
> `tests/fast-gpu/test_glm_loop_megatron.py`, and `docs/models/glm/glm5-4.md`; SGLang
> `sgl-project/sglang` @ `9f36269954fe`,
> `python/sglang/srt/configs/glm_loop.py`. HF releases `zai-org/GLM-5.4` @
> `e123c583d8cea643b7fec941d9b4b925a4ca4c2b` and `zai-org/GLM-5.4-BF16` @
> `a546af7b525aac32187222e5fcff6a67ed960a08` config/header observations are reference
> only (2026-12-24); authoritative pins come from row 01 #1401.

### 3.2 GLM-5.4 structure: full vs 15-layer fixture

| Dimension | Official full `zai-org/GLM-5.4` (config observation) | 15-layer fixture (Miles spec + this design) |
| --- | --- | --- |
| Physical layers | 78 (prelude 26 + loop 28 + coda 24) | **15** (prelude **7** + loop **4** + coda **4**) |
| Execution slots | 106 (26 + 2×28 + 24) | **19** (7 + 2×4 + 4) |
| Routed experts | 256, top-8, shared 1 | **16**, top-8, shared 1 (from spec override) |
| Dense prefix | 3 layers (`first_k_dense_replace=3`) | 3 layers (0–2) |
| Hidden / vocab | 6144 / 154880 | 6144 / 154880 (same as full) |
| MLA | q_lora 2048, kv_lora 512, qk_nope 192 + qk_rope 64, v 256, 64 heads | Same as full |
| DSA | 32×128 indexer, `index_topk=2048`; `indexer_types` 21 full / 57 shared | Same parameters; 15-layer pattern in §4.2 (6 full / 9 shared) |
| Loop | 2 cycles, `loop_swa_window=128`, 2 damp gates | Same (2 cycles, window 128, 2 gates) |
| MoE FFN | dense 12288; routed/shared 2048 | Same as full |
| Weights / params | 754B; BF16 release ~1.5 TB (RFC §3.1) | **12,816,331,970 params**; BF16 payload **25.633 GB**; MXFP8 payload **15.063 GB** |
| Tensor entries | MXFP8 release: 59,044 E4M3 weights + 59,044 scales + 892 unquantized = 118,980 | BF16: **817** logical tensors (708 q-weight + 109 unquantized); MXFP8: **1,525** entries (708 weights + 708 `_scale_inv` + 109 unquantized) |

The upstream Miles 15-layer spec (`scripts/models/glm5.4-754B_15layer.py` @
`96842d30a508`) only covers:

```python
# Upstream excerpt (external repository code)
load_sibling_model_args(__file__, "glm5.4-754B",
                        prelude_layers=7, loop_layers=4, coda_layers=4, num_experts=16)
```

It does not provide the 15-layer checkpoint `config.json`, weights, or layer/expert
selection. Upstream test `test_glm_loop_15layer_ep.py` notes that the checkpoint is
unpublished and must be converted from an FP8 cut to BF16; `test_glm_loop_15layer_lora.py`
defines the LoRA targets. These two facts require row 04 to make config generation, remap,
and provenance reproducible for the 15-layer fixture (see §4).

### 3.3 Interface handoff with dependencies 01 / 03

| Dependency | Current interface (read-only) | Row 04 usage and boundary |
| --- | --- | --- |
| row 01 `checkpoint_identity` (#1401) | `checkpoint.json` pins `GLM-5.4` / `GLM-5.4-BF16` revisions and 290 file sizes/SHA-256; `verify_files(root, release, names=())`; `map_scales(root) -> {weight: scale}`; gate config name `model.language_model.loop_damp_gates.{cycle}` and shard name `loop_region_gate_1_{cycle}` | Fixture carries its own `fixture_manifest.json` and is **not** a release snapshot; do not call `verify_files` on the fixture. In `sliced` mode, verify source release files with `verify_files` before slicing. MXFP8 fixture top-level `quantization_config.modules_to_not_convert` uses row 01-compatible names; fixture tests call `map_scales(fixture_root)` directly. Manifest records source release revision references without copying the large pin table |
| row 03 `architecture_fingerprint` (#1407) | `SlotRecord(layer, visit, caches, index_source, dense, gate)`, `build_slot_records(config)`, `verify_weights(records, names)`; 15-layer 19-slot support needs no extra code | Fixture config satisfies `architectures == ["GlmLoopForConditionalGeneration"]`, `text_config` `loop_*` fields, and `indexer_types` / `mlp_layer_types` contracts; tests compare `build_slot_records(fixture_config)` row-by-row with the independent §4.2 table; BF16/MXFP8 fixture index calls `verify_weights(records, weight_names)` with `_scale_inv` filtered out first; do not modify row 03 files; adapt to the locked commit/interface if fields change before #1407 merges |
| row 01/03 naming risk | `indexer_types` / `mlp_layer_types` lengths must equal physical layers; visit 1 `caches` use `(layer, slot)` (fixture prelude=7, so layer equals first-visit slot); gate names use shard naming `loop_region_gate_1_*` | Fixture manifest records both config and shard name maps; tests resolve both directions. If maintainers unify on `loop_damp_gates.*`, the generator only changes the alias map and recomputes manifest hashes (see §5 R10) |

## 4. Design

### 4.1 File layout and deliverables (revised 2026-12-29 per #497)

Fixture generation, validation, and CLI logic are separated from the model package per
repository layout #497: the model package keeps only frozen model identity, tensor schema
contracts, slot topology, and the golden manifest; the validation harness lives under
`rl_engine/validation/fixtures/glm_loop/`; CLI implementation lives in
`rl_engine/entrypoints/`; the model package retains thin compatibility aliases that
re-export the canonical module objects (no duplicated implementation).

| Path | Responsibility |
| --- | --- |
| `rl_engine/models/glm_loop/spec.py` | Frozen model/fixture specification: dimensions, loop layout, indexer/MLP patterns, gate aliases, BF16/MXFP8 `tensor_schema`, `SchemaStats`, and config validation (`fixture_config`, `validate_fixture_config`, `tensor_schema`); no fixture generation or I/O |
| `rl_engine/models/glm_loop/topology.py` | Frozen 19-slot `SlotRecord` contract, independent reference table, compatibility mirror of row 03 `build_slot_records`; no archive I/O |
| `rl_engine/models/glm_loop/fixture_manifest.json` | Small committed artifact: schema version, fixture config canonical sha256, 15-layer tensor schema digest, layer/expert/slot remap golden, dtype/format specs, and generator version (v2 deterministic CPU-dispatch-independent generator); **no weights** |
| `rl_engine/models/glm_loop/{fixture,capacity,tiny_reference}.py` | Thin compatibility aliases replacing `sys.modules` with the canonical validation-harness modules so existing imports keep working with the same module objects |
| `rl_engine/validation/fixtures/glm_loop/fixture.py` | Fixture generation, loader, validation, and round-trip harness: `write_fixture(...)`, `load_fixture(...)`, `validate_fixture(...)`, `roundtrip_fixture(...)`, scale maps, build report, README, deterministic normal generator, golden helpers; CPU-only, no CUDA import |
| `rl_engine/validation/fixtures/glm_loop/remap.py` | Deterministic full→fixture layer/expert/source-slot remap plan, name-level forward/inverse mapping, and remap validation |
| `rl_engine/validation/fixtures/glm_loop/capacity.py` | Pure-Python budget model: weights/LoRA/KV/top-k/replay/activation/HBM, host RAM, storage, sync estimates, `CapacityReport` (`fits/tight/blocked`, `requires_measurement`), measured overrides, and sensitivity reports |
| `rl_engine/validation/fixtures/glm_loop/tiny_reference.py` | Tiny CPU reference: same 15/19 topology at tiny dimensions; slot/cache/index-source/expert-ID/gate trace and loader/scale self-checks; reserved row 08 attention oracle hook |
| `rl_engine/entrypoints/glm54_fixture.py` | CLI implementation: `build` (bf16/mxfp8/both, `--tiny` / `--slice-source`), `validate`, `roundtrip`, `budget`; streaming shards and `fixture_build_report.json`; rejects mixed fixture layouts and `--scenario all` + `--measured-json` |
| `tools/weights/build_glm54_fixture.py` | Thin checkout launcher delegating to `rl_engine.entrypoints.glm54_fixture:main` |
| `tests/models/glm_loop/test_fixture_schema.py` · `test_fixture_remap.py` · `test_fixture_roundtrip.py` · `test_tiny_reference.py` · `test_capacity.py` | CPU-only tests and counterexamples; 15-layer metadata-only tests; tiny full round-trip; optional large-file slow test |
| `tests/fixtures/glm_loop/tiny_golden_hashes.json` | Tiny fixture golden byte/manifest summaries recomputed for generator v2; verified byte-identical across `ATEN_CPU_CAPABILITY=default/avx2/avx512` in subprocess regression tests |
| `docs/architecture/glm54-capacity-fixture*.md` · `docs/assets/rfc/glm54/capacity-fixture-onepager.svg` · `reports/experiments/glm54-capacity-fixture/` | Design document, one-pager, and zero-context review records (English) |

Conventions: weight files (`.safetensors`) are **never committed**; the CLI takes an
explicit output path (e.g. `/scratch/glm54-fixture/{bf16,mxfp8}`); `fixture_manifest.json`
and optional `fixture_build_report.json` contain only config/schema/mapping/hash metadata.

### 4.2 15-layer fixture config and remap rules

#### 4.2.1 Config proposal

Trim the official `config.json` (`zai-org/GLM-5.4` @ `e123c583...`) by keeping full-size
fields and changing only layer/loop/expert fields; text-only, no vision, no NextN
prediction layers (`num_nextn_predict_layers=0`, see §5 R5).

```json
{
  "architectures": ["GlmLoopForConditionalGeneration"],
  "model_type": "glm_loop",
  "text_config": {
    "model_type": "glm_loop_text",
    "vocab_size": 154880,
    "hidden_size": 6144,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 15,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "n_routed_experts": 16,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "first_k_dense_replace": 3,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
      "mrope_section": [8, 12, 12],
      "partial_rotary_factor": 1.0,
      "rope_theta": 8000000,
      "rope_type": "default"
    },
    "max_position_embeddings": 1048576,
    "index_topk": 2048,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "indexer_rope_interleave": true,
    "loop_prelude_layers": 7,
    "loop_layers": 4,
    "loop_cycles": 2,
    "loop_coda_layers": 4,
    "loop_swa_window": 128,
    "indexer_types": [
      "full", "full", "full", "shared", "shared", "shared",
      "full", "shared", "shared", "shared",
      "full", "shared", "shared", "shared", "full"
    ],
    "mlp_layer_types": [
      "dense", "dense", "dense",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"
    ],
    "num_nextn_predict_layers": 0
  },
  "tie_word_embeddings": false
}
```

- `indexer_types` takes the **first 15 entries** of the official 78-layer list (full at
  0,1,2,6,10,14; 6 full / 9 shared); `mlp_layer_types` is 3 dense + 12 sparse.
- **MXFP8 variant** adds top-level `quantization_config` copied from the official fields:
  `{"quant_method":"mxfp8","fmt":"e4m3","scale_fmt":"ue8m0","weight_block_size":[1,32],"activation_scheme":"dynamic"}`;
  `modules_to_not_convert` is generated as the fixture's **109** unquantized
  module/tensor prefixes (7 global/gate + 60 norms + 18 indexer unquantized + 24
  router = 109) and keeps row 01 gate config names `model.language_model.loop_damp_gates.{c}` /
  `.bias` so `map_scales` works directly. The BF16 variant omits `quantization_config`;
  all tensors are BF16.
- **Gate field checks**: `build_slot_records` requires `architectures` and the
  `text_config` `loop_*`, `indexer_types`, and `mlp_layer_types` fields; the first
  `indexer_types` layer must be full (this config satisfies it).
  `num_nextn_predict_layers=0` is this design's proposal; see §5 R5.

#### 4.2.2 Layer remap (full 78 → fixture 15)

The 15-layer spec fixes only 7/4/4; this design selects source physical layers while
preserving each region's full/shared indexer role:

| Fixture physical | Source full physical | Indexer type (source matches fixture) | Role | Notes |
| --- | --- | --- | --- | --- |
| 0–2 | 0–2 | full | prelude dense | Direct match to full dense prefix |
| 3–5 | 3–5 | shared | prelude sparse | Uses fixture full 2 |
| 6 | 6 | full | prelude sparse | New full indexer |
| 7–9 | 27–29 | shared | loop visit0 sparse | Source inherited from pruned full 26; **remapped to fixture 6** (nearest retained full) |
| 10 | 30 | full | loop visit0 sparse | New full indexer |
| 11–13 | 55–57 | shared | coda sparse | Source inherited from pruned full 54; **remapped to fixture 10** (nearest retained full) |
| 14 | 58 | full | coda sparse | New full indexer |

A key property of this map: source layers 27–29 / 55–57 were already `shared` in the full
checkpoint (no indexer weights), and fixture layers remain `shared` (no indexer weights);
only inheritance from the pruned full layers 26 / 54 is remapped. Thus fixture
`indexer_types` exactly equals the first 15 full-list entries, and indexer weight presence
matches the source.

The corresponding **source slot map** (fixture slot → full 106-slot number; provenance /
remap validation only, not replacing fixture cache keys): fixture slots 0–6 → full slots
0–6 (source layers 0–6 visit0); slots 7–10 → full slots 27–30 (source layers 27–30
visit0); slots 11–14 → full slots 55–58 (source layers 27–30 visit1,
`54 + (source_layer - 26)`); slots 15–17 → full slots 83–85 (source layers 55–57 coda,
`82 + (source_layer - 54)`); slot 18 → full slot 86 (source layer 58 coda). Note that
fixture coda physical layers 11–14 map to source layers 55–58 while source slots are
83–86; tests distinguish these explicitly.

**Index-source remap rule**: for a shared physical layer whose source full layer was
pruned, point to the nearest **retained full** slot preceding it in fixture execution
order (first-visit chain); otherwise keep unchanged. This produces the 19-slot table
below. Equivalently, row 03 `build_slot_records` on the fixture config must produce the
same result; tests cross-check both implementations.

#### 4.2.3 Golden 19-slot table (row 03 `SlotRecord` semantics)

| slot | layer | visit | caches | index_source | dense | gate | config indexer |
| ---: | ---: | ---: | --- | ---: | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | True | | full |
| 1 | 1 | 0 | 1 | 1 | True | | full |
| 2 | 2 | 0 | 2 | 2 | True | | full |
| 3 | 3 | 0 | 3 | 2 | False | | shared |
| 4 | 4 | 0 | 4 | 2 | False | | shared |
| 5 | 5 | 0 | 5 | 2 | False | | shared |
| 6 | 6 | 0 | 6 | 6 | False | | full |
| 7 | 7 | 0 | 7 | 6 | False | | shared |
| 8 | 8 | 0 | 8 | 6 | False | | shared |
| 9 | 9 | 0 | 9 | 6 | False | | shared |
| 10 | 10 | 0 | 10 | 10 | False | `loop_region_gate_1_0` | full |
| 11 | 7 | 1 | 7,11 | 6 | False | | shared |
| 12 | 8 | 1 | 8,12 | 6 | False | | shared |
| 13 | 9 | 1 | 9,13 | 6 | False | | shared |
| 14 | 10 | 1 | 10,14 | 10 | False | `loop_region_gate_1_1` | full |
| 15 | 11 | 0 | 15 | 10 | False | | shared |
| 16 | 12 | 0 | 16 | 10 | False | | shared |
| 17 | 13 | 0 | 17 | 10 | False | | shared |
| 18 | 14 | 0 | 18 | 18 | False | | full |

Key points:
- Visit 1 slots 11–14 **do not rerun the indexer**; `index_source` reuses the paired
  visit 0 (layer 7–9 → 6; layer 10 → 10) even though layer 10's config type is `full`;
  `caches=(7,11)` etc. means reading both the first-bank slot 7 and its own slot 11.
- Coda slots 15–17 (layers 11–13, shared) use `index_source=10`, the **first-visit slot
  10**, not visit-1 slot 14; this is the easiest coda-entry boundary to get wrong. Coda
  slot 18 (layer 14, full) produces its own top-k with `index_source=18`.
- Gates appear only after layer 10 visit 0 / visit 1: slot 10
  `loop_region_gate_1_0`, slot 14 `loop_region_gate_1_1`; coda has no gate.
- Implementation asserts three-way agreement between (a) independent reference
  recomputation, (b) row 03 `build_slot_records(fixture_config)`, and (c)
  `fixture_manifest.json` golden rows.

#### 4.2.4 Expert remap (full 256 → fixture 16)

- Proposed formula: `source_expert(e) = floor(e * 256 / 16) = 16 * e`, mapping fixture
  experts `0..15` to source experts `0, 16, 32, …, 240`; generalized to
  `floor(e * source_experts / fixture_experts)` with strict monotonicity, uniqueness, and
  in-range checks.
- Slicing: `mlp.gate.weight` takes source rows `[source_expert(e)]` (shape `[16, 6144]`);
  `mlp.gate.e_score_correction_bias` takes the corresponding 16 elements; each
  `mlp.experts.{e}.*` takes the mapped source expert; shared experts are not remapped;
  attention/indexer/norm/global follow the layer map.
- Runtime/logs/replay always use fixture expert IDs 0..15; manifest records `expert_map`
  (fixture→source) and reverse lookup; replay streams remain keyed by slot (16 MoE slots:
  slots 3–18 excluding dense 0–2), with independent visit 0/1 streams.
- Verification: router top-8 IDs in `[0,16)`, unique per token; weight normalization and
  scale 2.5 remain row 24; mapping uniqueness and round-trip; counterexamples include
  duplicate source IDs, out-of-range source IDs, negative IDs, non-increasing/unsorted
  maps.

### 4.3 Fixture format, generation, determinism, and storage

#### 4.3.1 Tensor schema (15-layer, text-only)

| Group | Logical tensors | q-weight | unquantized | Params | BF16 size (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| attention projections (`q_a/q_b/kv_a/kv_b/o`, 15 layers) | 75 | 75 | 0 | 2,475,294,720 | 4.611 |
| norms (`input/post_attn/q_a/kv_a`, 15 layers) | 60 | 0 | 60 | 222,720 | 0.0004 |
| dense MLP (layers 0–2) | 9 | 9 | 0 | 679,477,248 | 1.266 |
| routed experts (12 sparse ×16) | 576 | 576 | 0 | 7,247,757,312 | 13.500 |
| shared expert (12 sparse) | 36 | 36 | 0 | 452,984,832 | 0.844 |
| indexer (6 full) | 30 | 12 | 18 | 56,231,424 | 0.105 |
| router (`mlp.gate` + bias, 12 sparse) | 24 | 0 | 24 | 1,179,840 | 0.002 |
| global (`embed_tokens`, `norm`, `lm_head`) | 3 | 0 | 3 | 1,903,171,584 | 3.545 |
| loop gates (2 cycles × weight/bias) | 4 | 0 | 4 | 12,290 | <0.001 |
| **Total** | **817** | **708** | **109** | **12,816,331,970** | **23.872** |

(Group sum checks: 75 + 60 + 9 + 576 + 36 + 30 + 24 + 3 + 4 = 817; q = 75 + 9 + 576 +
36 + 12 = 708; unquantized = 60 + 18 + 24 + 3 + 4 = 109; total params 12,816,331,970,
BF16 payload 25,632,663,940 B = 23.872 GiB.)

Shapes come from official release header observations and Miles bridge confirmation:
`q_a_proj [2048,6144]`, `q_b_proj [16384,2048]`, `kv_a_proj_with_mqa [576,6144]`,
`kv_b_proj [28672,512]`, `o_proj [6144,16384]`; **each full-indexer physical layer has 5
indexer tensors**: 2 q-weights (`self_attn.indexer.wq_b.weight [4096,2048]`,
`self_attn.indexer.wk.weight [128,6144]`) + 3 unquantized tensors
(`self_attn.indexer.weights_proj.weight [32,6144]`,
`self_attn.indexer.k_norm.weight [128]`, `self_attn.indexer.k_norm.bias [128]`). Thus 6
full layers have 30 indexer tensors (12 q + 18 unquantized), params
`6 × (4096×2048 + 128×6144 + 32×6144 + 128 + 128) = 6 × 9,371,904 = 56,231,424`; the 6
`k_norm.bias` entries must appear in both `modules_to_not_convert` and the 109
unquantized count. Remaining shapes: dense MLP `gate/up [12288,6144]`, `down
[6144,12288]`; routed/shared `gate/up [2048,6144]`, `down [6144,2048]`; router
`mlp.gate.weight [16,6144]` + `mlp.gate.e_score_correction_bias [16]`; embed/head
`[154880,6144]`; loop gate `[1,6144]` + `[1]`. Each MXFP8 q-weight `[N,K]` has
`weight_scale_inv` shape `[N, ceil(K/32)]`, matching observed official headers (e.g.
`q_b_proj` scale `[16384,64]`, `kv_b_proj [28672,16]`).

#### 4.3.2 Two formats

| Format | Content | Tensor entries | Payload bytes | Use |
| --- | --- | ---: | ---: | --- |
| `bf16` | All 817 logical tensors stored as BF16; no scales | 817 | **25,632,663,940 B** (23.872 GiB / 25.633 GB) | Row 05 native Miles BF16 smoke, single-GPU capacity/loading baseline |
| `mxfp8` | 708 q-weights E4M3 + 708 `weight_scale_inv` U8 (E8M0 code) + 109 unquantized BF16 | 1,525 | **15,063,054,724 B** (14.029 GiB / 15.063 GB; E4M3 weights 10,910,564,352 B, scales 340,955,136 B, BF16 3,811,535,236 B) | Validate `map_scales`, scale shape/dtype, dequant, loader round-trip, and row 46 interface |

- `bf16` dtype convention: all unquantized tensors (norms, router weight/bias, indexer
  k_norm/weights_proj, gates, embed/norm/lm_head) use BF16, matching sampled BF16 release
  headers; if row 01/03 or official headers show FP32 text-only exceptions (e.g.
  prediction layers/special biases), the fixture schema follows the pin and recomputes
  manifest (§5 R9).
- `mxfp8` unquantized dtypes are likewise modeled as BF16 first; E4M3 codes and U8 scales
  use `rl_engine.moe.mx_format.mx_quantize(..., "e4m3")`, with E8M0 scales (bias 127,
  reject code 255 NaN); `weight_scale_inv` shape `[N, ceil(K/32)]` with per-row 1×32 block
  scales. With `provenance=sliced`, **do not requantize**: copy source E4M3 codes and U8
  `_scale_inv` directly and validate with `map_scales`/shape checks.
- **Official release 1×32 scale semantics** belong to row 01 pins and the row 46 loader;
  synthetic quantization uses the repository's frozen `mx_format` rules and **does not
  claim** identical codes for the same logical weights as the official release (§5 R11).

#### 4.3.3 Deterministic generation algorithm

1. **Seed derivation**: public parameter `seed: int = BASE_SEED = 20261224` (CLI `--seed`
   same value); each tensor's generator seed is
   `int.from_bytes(sha256(f"{seed}:{schema_version}:{tensor_name}".encode()).digest()[:8], "little")`.
   The formula **does not include format**: `bf16` and `mxfp8` derive from the same
   logical FP32 source values (`bf16` does RNE cast; `mxfp8` calls `mx_quantize` on the
   same FP32 source) so formats are comparable/recomputable; results are independent of
   shard order, parallelism, and process count. Manifest records actual `seed`,
   `seed_policy`, and `schema_version`; same seed in different order agrees, different
   seed differs.
   - **Normal draw (generator v2)**: `generate_normal_fp32()` draws chunked `torch.rand`
     uniforms (serial MT19937 stream, invariant across CPU dispatch; default chunk size
     8,000,000 elements, byte-invariant to chunk boundaries), clamps to
     `[1e-7, 1 - 1e-7]`, and maps with `torch.erfinv(2u - 1) * sqrt(2)`. It avoids
     `torch.randn` and `torch.special.ndtri`, whose CPU kernels differ between
     `ATEN_CPU_CAPABILITY=default` and AVX2/AVX512. `tiny_reference._randn` reuses the
     same helper so stand-in weights are dispatch-independent too.
2. **Numerical initialization** (logical FP32 source first, then format-specific storage):
   - 2D linear weights: `N(0, 1) / sqrt(K_out_in)` (i.e. `scale = 1/sqrt(in_features)`),
     converted to target dtype: BF16 RNE cast; MXFP8 FP32 quantization (`mx_quantize`)
     saving codes/scales.
   - norm / k_norm: `weight = 1 + 0.1 * N(0,1)`; `k_norm.bias = 0.1 * N(0,1)`.
   - router `mlp.gate.weight`: `N(0, 1/sqrt(H))`; `e_score_correction_bias`:
     `0.01 * N(0,1)` (finite, non-zero).
   - loop gates: to produce non-trivial gate behavior, synthetic fixtures use
     `weight ~ N(0, 1/sqrt(H))`, `bias = 0`, marked `synthetic` in manifest; if reference
     initialization is required (`weight=0, bias=-log(cycles-1)`), zero weights/bias can
     be used while the trace still verifies gate invocation (§5 R13).
   - embed/lm_head: `N(0, 1/sqrt(H))`; all generation asserts finiteness before/after
     storage (reject NaN/Inf).
3. **Writing**: generate tensor by tensor and stream into shards; each shard target
   payload ≤ 2 GiB (host RAM peak control); `safetensors.torch.save_file` writes a temp
   file then atomically renames; `model.safetensors.index.json` is written after all
   shards, with `weight_map` and `metadata.total_size`.
4. **Golden / manifest**:
   - `fixture_manifest.json` (small, committable) contains `schema_version`,
     `fixture_id`, canonical config sha256, tensor schema digest, layer/expert/slot/
     index-source golden, format counts/bytes, generator version, `synthetic` flag,
     `seed`, and `seed_policy`; **no weights**. The committed multi-format golden
     manifest records `generator_version` (v2; stale v1 fixtures are rejected by the
     manifest check).
   - Full generation also writes `fixture_build_report.json` (not required in version
     control; can live under `/scratch`, referenced by PR body): per-shard size/SHA-256,
     optional per-tensor sha256 (~100 KB for 817 entries), and summary `payload_sha256`.
     Rows 05/10 archive the report with the fixture. `validate_fixture` requires the
     report for 15-layer (or manifest-embedded shard digests); missing report without an
     explicit `require_hashes=False` fails, never treating "no report" as validated.
   - Tiny fixture golden bytes/hashes are committed in
     `tests/fixtures/glm_loop/tiny_golden_hashes.json` (recomputed for generator v2);
     generation algorithm or torch RNG changes fail tests immediately rather than
     silently drifting.
   - `provenance`: `"synthetic"` or `"sliced"`; synthetic manifests, generated `README`,
     and safetensors `__metadata__["rlk_fixture"]="synthetic-v1"` are explicitly marked;
     sliced records source repo/revision, `verify_files`-verified file list, mappings,
     and source tensor hashes.
   - **CPU dispatch independence (Option A, 2026-12-29)**: synthetic generation uses
     `GENERATOR_VERSION = "glm54-fixture-generator.v2"` and the deterministic normal
     generator above, so identical fixture IDs, seeds, and generator version produce
     **identical bytes regardless of `ATEN_CPU_CAPABILITY` / CPU kernel dispatch**
     (`default`, `avx2`, `avx512` verified). The committed
     `rl_engine/models/glm_loop/fixture_manifest.json` and
     `tests/fixtures/glm_loop/tiny_golden_hashes.json` were regenerated with v2; payload
     bytes/sizes are unchanged, while payload/manifest hashes changed. Generated fixture
     metadata (manifest, build report, README) records only generator v2 metadata. A
     subprocess regression test runs tiny golden generation under each host-supported
     capability and asserts identical hashes and equality with the committed golden. **Full 15-layer fixtures generated with v1 must be regenerated
     with v2; that regeneration and H20 acceptance remain pending** in this CPU-only
     environment.

#### 4.3.4 Storage budget

- BF16 fixture payload 25.633 GB; MXFP8 15.063 GB; generating both is about **40.70 GB**;
  shard headers, index, manifest, and build report add < 50 MB; recommend reserving
  **≥ 100 GB** free disk (including temporary shards, round-trip validation copies, row 05
  replay output store 16 GB, LoRA checkpoint < 1 GB, logs). The full 15-layer slow test
  checks `shutil.disk_usage` and skips with an explicit ≥100 GB reason if free space is
  insufficient; original plus round-trip copies total ≈81.4 GB payload.
- The repository holds only manifest/schema/tiny golden (< 500 KB expected); no weights
  are committed.
- `sliced` mode additionally stores the source full release (`GLM-5.4` ~? MXFP8 /
  `GLM-5.4-BF16` ~1.5 TB, per row 01 release sizes); row 04 defaults to synthetic and
  sliced is only an owner option (§5 R1).

### 4.4 Validation entry points and public API

Minimal interface (implemented in `rl_engine/validation/fixtures/glm_loop/`; model
identity in `rl_engine/models/glm_loop/spec.py` and `topology.py`; compatibility aliases
under `rl_engine/models/glm_loop/` re-export the canonical modules):

```python
# rl_engine/validation/fixtures/glm_loop/fixture.py (canonical)
def fixture_config(*, layout=(7, 4, 2, 4), experts=16, format="bf16") -> dict: ...
def tensor_schema(config: dict, format: str) -> dict[str, TensorSpec]: ...
def remap_plan(config: dict, source_layout=(26, 28, 2, 24), source_experts=256) -> RemapPlan: ...
def write_fixture(root: Path, config: dict, format: str, *, seed: int = 20261224,
                  source: Path | None = None) -> FixtureManifest: ...
def load_fixture(root: Path) -> FixtureArchive: ...  # lazy, validates config/index/manifest
def validate_fixture(root: Path, *, check_weights: bool = True,
                     require_hashes: bool = True) -> FixtureReport: ...
def roundtrip_fixture(root: Path, out: Path) -> RoundtripReport: ...
```

`FixtureArchive` exposes `config`, `manifest`, `keys()`, `__getitem__(name)`,
`get_slice(name)`, and `shape(name)`, compatible with `SafetensorsDir` /
`OriginalCheckpointSource`; `tensor(name)` returns native dtype (E4M3/F8_E4M3 or BF16),
and `dequantized_bf16(name)` explicitly dequantizes MXFP8 q-weights using
`mx_format.e8m0_decode` + `e4m3_decode` per-row block-32 logic (BF16/FP32 output), never
silently casting.

`validate_fixture` fixed check order (fail immediately; never fall back to lax loading;
`modules_to_not_convert` is a list of module prefixes plus full bias tensor names that must
expand to exactly 109 unquantized tensors, and `map_scales` must return 708 pairs):

1. `config.json`, `fixture_manifest.json`, `model.safetensors.index.json` parse and
   canonical `spec_sha256` match;
2. format/provenance/config match manifest (synthetic flag required; sliced requires
   source info);
3. `build_slot_records(config)` exactly equals independent reference golden (19
   `SlotRecord` rows including `caches`/`index_source`/`dense`/`gate`);
4. `verify_weights(records, index_names)` (row 03 interface) passes with `_scale_inv`
   explicitly filtered out before the call (only weight names, avoiding reliance on row
   03 scale-name filtering); additional complete schema check: every tensor
   name/shape/dtype/quantized flag equals `tensor_schema(config, format)`, no missing/
   extra/duplicate names; every read tensor is finite (reject NaN/Inf);
5. MXFP8: `map_scales(root)` (row 01 interface) mapping equals schema exactly (708
   entries); scale shape must be `[N, ceil(K/32)]`, dtype U8; unquantized set equals the
   109 tensors expanded from `modules_to_not_convert` — semantics are module prefixes
   (e.g. `...input_layernorm`, `...k_norm`, `...weights_proj`, `...mlp.gate`) plus
   standalone bias tensor names (`...k_norm.bias`, `...mlp.gate.e_score_correction_bias`,
   `loop_damp_gates.*.bias`), expanding to exactly 109; BF16 confirms no `_scale_inv`;
6. remap: `layer_map` / `expert_map` / `source_slot_map` unique, in-range, round-trip;
   indexer presence matches `indexer_types`; shared layers have no indexer weights;
7. loader: every shard reads successfully; tensor bytes/hashes match build report or tiny
   golden (15-layer missing report fails unless `require_hashes=False` explicitly);
   `roundtrip` re-saves and compares every tensor (bitwise `torch.equal` + dtype/shape +
   name mapping);
8. any failure raises an error with concrete tensor/section/actual vs expected values; no
   "partial pass".

CLI (implementation delegates from thin checkout script):

```bash
# Runs on CPU for tiny fixtures; full 15-layer needs >=100 GB free storage
python tools/weights/build_glm54_fixture.py build --tiny --formats both --out /tmp/glm54-tiny
python tools/weights/build_glm54_fixture.py validate /tmp/glm54-tiny --roundtrip
python tools/weights/build_glm54_fixture.py build --formats both --seed 20261224 --out /scratch/glm54-fixture
python tools/weights/build_glm54_fixture.py validate /scratch/glm54-fixture --roundtrip
python tools/weights/build_glm54_fixture.py budget --format bf16 --device-gb 96 --json
```

`--tiny` uses §4.5 tiny dimensions while preserving 15/19 topology; `--formats both`
builds bf16 and mxfp8 (rejecting a directory that already has a root manifest or
conflicting subdirectories); `--slice-source PATH` enables optional sliced mode (source
release must pass row 01 `verify_files`); `budget` outputs `CapacityReport` (four
dimensions: HBM/host RAM/storage/sync, see §4.7.4) and rejects `--scenario all` combined
with `--measured-json` (single-scenario measurements cannot be applied to every scenario).

### 4.5 Tiny CPU reference

**Role**: row 04's tiny CPU reference is a **CPU reference implementation independent of
CUDA and the production loader**, used to validate fixture/remap/index-source/expert-ID/
scale/loader contracts; it does not implement the numerical attention oracle (row 08) or
numerical router reference (row 24) and is not a production runtime path. It uses the
**same loop topology (7/4/2/4 → 19 slots)** as 15-layer at tiny dimensions:

| Field | Tiny proposal |
| --- | --- |
| physical / slots | 15 / 19 (prelude 7, loop 4, cycles 2, coda 4) |
| `hidden_size` | 64 |
| `vocab_size` | 128 |
| `intermediate_size` / `moe_intermediate_size` | 128 / 32 |
| `n_routed_experts` / `top_k` / shared | 4 / 2 / 1 |
| `q_lora_rank` / `kv_lora_rank` | 32 / 16 |
| `num_attention_heads` / `qk_nope` / `qk_rope` / `v` | 4 / 8 / 8 / 8 |
| `index_n_heads` / `index_head_dim` / `index_topk` | 2 / 16 / 8 |
| `indexer_types` / `mlp_layer_types` | Same as 15-layer (full 0,1,2,6,10,14; dense 0–2) |
| `loop_swa_window` | 4 |
| `rope_parameters.mrope_section` | `[1, 1, 2]` (`sum×2 = qk_rope_head_dim = 8`) |

**Tiny reference responsibilities and trace**
(`tiny_reference_forward(input_ids, weights, *, attention=None, router=None) -> TinyTrace`):
- Uses deterministic CPU weights (from a tiny fixture or an independently generated tiny
  map); executes 19 slots and records per slot: `slot`, `layer`, `visit`, `cache_keys`
  (new/read caches), `index_source_slot`, `indexer_ran` (True only for first-visit/full
  or coda full slots), `expert_ids` (MoE slots; independent per visit 0/1), `gate` (when
  ending a cycle), `input_hash`/`output_hash` (localization).
- **Stand-in attention**: minimal deterministic default op (e.g. read cache banks for
  weighted/projected output of the same shape) solely to exercise slot order, cache
  read/write records, and index-source selection; it does not check attention numerics,
  overlapping positions, or softmax. The `attention` hook accepts row 08's
  `two_bank_reference` for later numerical checks (row 08 scope).
- **Stand-in router**: default deterministic function of slot/hidden producing top-2
  expert IDs (or simplified top-k over fixture router weights) to check ID range/
  uniqueness/visit independence/replay streams; numerical router is validated by rows
  24/25.
- **Independent invariants**:
  1. Weight sharing: visit 0 and visit 1 slots of the same physical layer reference the
     same weight object/name; cache/state dicts are keyed by slot, so 19 slots are
     independent;
  2. Slot order: strictly `[0..18]`; slots 7–10 are layers 7–10 visit0, slots 11–14 are
     layers 7–10 visit1, slots 15–18 are layers 11–14 coda;
  3. Index source: visit1 slots 11–14 read paired visit0 top-k (6/6/6/10) without
     rerunning the indexer; coda slots 15–17 read slot 10's first-visit selection, not
     slot 14; coda slot 18 runs its own indexer;
  4. Gates: slots 10 / 14 each trigger `loop_region_gate_1_0` / `_1` once in fixed order,
     no duplicates;
  5. Expert IDs: **15-layer fixture** `n_routed_experts=16` → each of the 16 MoE slots
     emits unique top-k fixture IDs in `[0,16)`; **tiny reference** `n_routed_experts=4`
     → unique IDs in `[0,4)` (general assertion `0 <= id < config.n_routed_experts`; "16
     MoE slots" and "16 experts" are distinct concepts, and tiny has different values for
     them). Tiny counterexamples must verify ID=4 and ID=15 are rejected. Source map uses
     the generic `source = floor(e * source_experts / fixture_experts)`: 15-layer checks
     `(256,16) → [0,16,32,…,240]`, tiny has an independent case `(8,4) → [0,2,4,6]`
     (tiny weights do not claim to come from a full release; only generic map uniqueness/
     in-range/round-trip is checked); visit0/visit1 streams are independent;
  6. Determinism: identical input and seed produce bitwise-equal trace/logits across two
     runs;
  7. Loader/scale: tiny bf16 and mxfp8 fixtures save→load→roundtrip bitwise-equal per
     tensor; `map_scales` is exact.
- **Counterexamples**: manually corrupting config (e.g. coda first `indexer_types` full,
  removing a full layer, pointing visit1 source to the wrong slot, swapping visit
  streams) must fail reference assertions or fixture validation; never silently pass.
  Stored token/routing IDs are validated as strict non-boolean integers before casting,
  so fractional values such as `[-0.5, 1.9]` or `e+0.5` and boolean values are rejected.

### 4.6 CPU/GPU test design and H20 validation plan

#### 4.6.1 CPU / CI tests

| Test file | Coverage | Expected scale |
| --- | --- | --- |
| `test_fixture_schema.py` | 15-layer schema tensor names/shapes/dtypes/quantized flags/counts (817 / 1525); **indexer 5 tensors per full layer (2 q + 3 unquantized including `k_norm.bias [128]`), 6 full layers total 30/12/18, params 56,231,424**; alignment with sampled official release headers; MXFP8 `scale_inv` shape `[N, ceil(K/32)]`; config↔schema consistency; `modules_to_not_convert` expansion semantics and 109-entry list; BF16 no scales; committed golden manifest equals `golden_manifest_data()` with generator v2 and no dispatch-lock metadata; model-package alias identity | Metadata-only, seconds, no large allocations |
| `test_fixture_remap.py` | 19-row slot/index-source golden; independent recomputation vs row 03 `build_slot_records`; layer_map/expert_map/index-source/source-slot remap; bidirectional name mapping; bad remap counterexamples (loop entry, coda entry, visit self-reference, duplicates/out-of-range, tiny expert ID=4/15) | Seconds |
| `test_fixture_roundtrip.py` | tiny fixtures (bf16 + mxfp8) generation→`validate_fixture`→`roundtrip_fixture` bitwise equality; `map_scales`; `verify_weights` (filtering `_scale_inv`); `SafetensorsDir`/`OriginalCheckpointSource` compatibility reads; corrupted shard/index/manifest/name/shape/dtype/NaN/Inf counterexamples; missing `fixture_build_report.json` fails 15-layer `validate_fixture` by default; deterministic seed hashing (same seed across shard order/parallelism, different seed differs, bf16/mxfp8 share logical source); tiny golden matches recomputed v2 hashes; cross-`ATEN_CPU_CAPABILITY` subprocess regression test (default/avx2/avx512 where supported) asserts identical tiny fixture bytes/golden and chunk invariance; deterministic normal generator chunk-invariance test; generated metadata records only generator v2; mixed-layout CLI rejection; `--scenario all` + `--measured-json` CLI rejection; writer releases previous unit references; optional `slow` 15-layer full generation/round-trip (requiring explicit `RLK_RUN_GLM54_FULL_FIXTURE=1` and ≥100 GB free disk) | Tiny seconds; full 15-layer marked slow |
| `test_tiny_reference.py` | tiny reference 19-slot trace, shared weight identity, cache/index-source/expert-ID (`[0,4)`) and gate assertions, determinism, swapped visit counterexamples, generic expert map `(8,4)→[0,2,4,6]`, stand-in scope, strict integer sequence/routing-stream ID validation (fractional/boolean/out-of-range rejected) | Seconds |
| `test_capacity.py` | §4.7 table values, component sums (`kv_cache` and `indexer_topk` disjoint), HBM/host RAM/storage/sync dimensions, LoRA target derivation (105 modules/210 tensors/20,782,080 params/41,564,160 B), verdict thresholds (fits/tight/blocked), `requires_measurement`/`missing_inputs`, measured overrides, required boolean validation checks (`REQUIRED_VALIDATION_CHECKS = ("cpu_tests", "fixture_validate")`), device/provenance validation, CLI JSON errors and `--scenario all` + `--measured-json` rejection, stable JSON fields | Seconds |

Fixed commands:

```bash
python -m pytest tests/models/glm_loop -q
python -m pytest tests/models/glm_loop/test_fixture_schema.py tests/models/glm_loop/test_fixture_remap.py \
  tests/models/glm_loop/test_tiny_reference.py tests/models/glm_loop/test_capacity.py -q
python -m pytest tests/runtime/test_layout_compatibility.py tests/build -q
python ci/run.py layout
pre-commit run --all-files
mypy rl_engine/models/glm_loop rl_engine/validation/fixtures/glm_loop \
  rl_engine/entrypoints/glm54_fixture.py tools/weights/build_glm54_fixture.py
```

Tiny CLI smoke (CPU, no GPU):

```bash
python tools/weights/build_glm54_fixture.py build --tiny --formats both --out /tmp/glm54-tiny
python tools/weights/build_glm54_fixture.py validate /tmp/glm54-tiny --roundtrip
```

#### 4.6.2 Target H20 (1× NVIDIA H20 96GB, SM90) validation plan

H20 is unavailable in this execution environment (current status: no GPU; **pending**), so
the following is the validation plan; unexecuted items are marked `pending` in PR/reports
and must not be written as pass.

1. **Environment record**: H20 GPU model/memory, driver/CUDA, PyTorch, safetensors, Miles/
   SGLang image digest and commit (aligned with row 02 framework_snapshot), host RAM,
   free disk, filesystem. If a compatible Miles/SGLang image is unavailable, complete CPU
   fixture and budget report first and mark native smoke blocked (RFC §6).
2. **Fixture generation and self-check (H20 host or equivalent CPU node)**:
   - `build --formats both --out /scratch/glm54-fixture` (synthetic, seed 20261224);
     record duration, peak host RAM, disk usage, `fixture_build_report.json` shard
     SHA-256;
   - regenerate to another directory (at least sample shards, or full if time permits) to
     verify determinism; run `validate --roundtrip` and `map_scales`; confirm manifest
     marks `synthetic` and records generator v2 metadata (full 15-layer v2 regeneration is
     pending);
3. **Capacity measurements (compare with §4.7 analytic values)**:
   - Load BF16 fixture on H20 through actual training/rollout paths (prefer row 05
     launcher; if unavailable, use `SafetensorsDir`/target framework model build for load
     and forward smoke), recording `torch.cuda.max_memory_allocated/reserved`,
     `nvidia-smi --query-gpu=memory.used`, host peak RSS, OOM/swap;
   - at minimum measure §4.7 S2 (trainer-only BF16 LoRA, seq 4096), S3 (colocated single
     base + max_total_tokens 8192), S4 (colocated double base + 8192); S5 (65536 tokens +
     16×4096 replay in HBM) only if needed and must record whether safety headroom is
     exceeded;
   - measure one LoRA adapter sync: 210 tensors / 20,782,080 params / 41,564,160 B payload
     transfer time and verification overhead; measure KV/top-k allocation across token
     counts (4096/8192/65536); measure replay storage placement (HBM vs host/disk);
   - output **H20 `ValidationReport`** (separate from `CapacityReport`): fields include
     `schema`, `hardware`, `software`, `fixture_hashes`, `scenario` (tokens/responses/
     replay placement/topology), `measured` (peak HBM allocated/reserved, host peak RSS,
     storage used, sync ms/bandwidth), `analytic` (corresponding `CapacityReport`),
     `headroom_gb`, `status: pass|pending|blocked`, `missing_inputs`; `status` is `pass`
     only when all validation and measurements pass, `pending` when unexecuted/missing
     hardware, `blocked` when executed and failed/OOM/exceeded safety limit.
4. **Pass criteria**:
   - all CPU tests pass (no skipped critical cases; list hardware-related skips);
   - fixture manifest/schema/remap/scales/roundtrip all pass;
   - H20 measured peak HBM ≤ 90% of nominal 96GB safety limit (~86.4 GB ≈ 80.47 GiB,
     subject to actual H20 usable memory) with no OOM/swap; otherwise record `blocked` and
     recommend reducing `max_total_tokens`, placing replay/frozen base on host/disk, or
     adjusting topology;
   - synthetic/sliced provenance, hashes, commands, versions, and unexecuted items are
     explicitly listed in report/PR body.

### 4.7 Capacity budget (HBM / host RAM / storage / KV / replay / sync)

The following are **analytic estimates**, giving both GiB (2^30) and GB (10^9) units;
assumptions: BF16 weights 2 bytes; MLA KV cache stores `kv_lora_rank 512 + qk_rope_head_dim
64 = 576` BF16 elements per slot per token; 19 slots each have independent KV cache;
indexer top-k stores `2048` int32 values per token per slot; replay and cache are
single-engine-rank (single GPU) accounting; attention/workspace requires H20 measurement,
and the table gives conservative reserves rather than claiming measurements.

Scenario bases must explicitly record `tokens` (KV/top-k length), `responses` /
`replay_tokens` (replay scale), `base_copies`, `trainer_present`, and `replay_placement`.
**Indexer top-k uses the conservative 19-slot convention** (upstream 15-layer test comment
"19 slots × 2048 int32 = 156 KB per KV token per rank", matching the engine pinning top-k
buffers for 19 slots); logically only 6 full first/coda slots produce new top-k, so an
implementation storing/replaying only 6 slots could shrink top-k and indexer replay to
6/19 (~31.6%). `capacity.py` defaults to `topk_slots=19` and also reports the
`producer_slots=6` sensitivity (without changing the conservative budget table below).

#### 4.7.1 Formulas

- **Weights**: `W_bf16 = 12,816,331,970 × 2 = 25,632,663,940 B`; `W_mxfp8 = 15,063,054,724 B`
  (see §4.3.2).
- **LoRA adapter**: fixed target set (rank 16, alpha 32; A `[r, in]`, B `[out, r]`):
  - attention: 4 targets per physical layer `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`,
    `o_proj` (**excluding `kv_b_proj`**; matching upstream Miles
    `test_glm_loop_15layer_lora.py` LoRA targets); 15 layers ×4 = 60 modules;
  - dense MLP (layers 0–2): `mlp.gate_proj/up_proj/down_proj`; 3 layers ×3 = 9 modules;
  - sparse MLP shared expert (layers 3–14):
    `mlp.shared_experts.gate_proj/up_proj/down_proj`; 12 layers ×3 = 36 modules;
  - total **105 modules / 210 tensors**; per-target A/B params = `r × (in + out)`:
    - attention/layer: q_a `16×(6144+2048)=131,072`, q_b `16×(2048+16384)=294,912`, kv_a
      `16×(6144+576)=107,520`, o `16×(16384+6144)=360,448` → 893,952; ×15 = 13,409,280;
    - dense/layer: 3×294,912 = 884,736; ×3 = 2,654,208;
    - shared/layer: 3×131,072 = 393,216; ×12 = 4,718,592;
    - total **20,782,080 params / 41,564,160 B BF16 (39.64 MiB / 0.0387096 GiB)**; routed
      experts, `kv_b_proj`, indexer, router, and damp gates remain frozen.
- **KV cache**: `KV(tokens) = slots × (512 + 64) × 2 × tokens = 19 × 1,152 × tokens =
  21,888 × tokens` bytes.
- **Indexer top-k cache/replay**: `TOPK(tokens) = topk_slots × 2,048 × 4 × tokens =
  19 × 8,192 × tokens = 155,648 × tokens` bytes (conservative `topk_slots=19`; producer
  sensitivity `topk_slots=6` gives 49,152 × tokens).
- **Indexer replay output**: `R_index = responses × replay_tokens × TOPK(1)`; 16
  responses × 4096 tokens = `16 × 4096 × 155,648 = 10,200,547,328 B` (9.50 GiB / 10.20
  GB); with `topk_slots=6` it is 3.0 GiB.
- **Routing replay**: 16 MoE slots × top-8 × 4 B = `512 B/token`; 16×4096 tokens =
  **33,554,432 B (32 MiB / 0.03125 GiB)** (int64 storage would be 64 MiB).
- **Sync**: each sync sends only the LoRA adapter **41,564,160 B** (BF16) plus 210 tensor
  metadata/verification; transient FP32 staging ~2× = **83,128,320 B (79.3 MiB)**;
  initial base BF16 load is 23.87 GiB per copy; transfer time uses measured PCIe/NVLink
  bandwidth (`measured_ms` / `measured_bandwidth_gbs`, null when unmeasured).
- **Storage**: BF16 25.633 GB + MXFP8 15.063 GB + metadata/temp ≈ **40.746 GB payload**;
  recommend ≥100 GB free (including temp/round-trip/row 05 replay store 16 GB/LoRA
  checkpoint).
- **Host RAM**: generator streams shards ≤2 GiB, peak target **≤8 GiB** (tiny tests <1
  GiB); if native smoke uses `--lora-base-cpu-backup`, host stores one BF16 base
  **23.872 GiB** plus process/cache/replay buffer (`replay_buffer_gib` TBD, recorded by
  actual storage placement), recommend ≥64 GiB; H20 host RAM pending confirmation (§5
  R12).
- **Activation/workspace assumption and sensitivity**: S2–S5
  `activation_workspace_reserve=8.0 GiB` is conservative assuming microbatch 1, full
  activation recompute, chunked logits, and attention/MoE temporaries plus CUDA graph/
  allocator under this value; not measured, `requires_measurement=true`. Sensitivity
  (against 80.466 GiB safety limit): S3 fits activation ≤ 50.87 GiB, S4 ≤ 27.00 GiB, S5
  only ≤ 8.016 GiB (if S5 activation/workspace > 8.016 GiB it exceeds the safety limit);
  H20 must replace this assumption with measured peaks.

#### 4.7.2 KV / top-k table (19 slots, BF16 KV, int32 top-k)

| tokens | KV cache | indexer top-k | Total | Total (GB) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0.083 GiB | 0.594 GiB | 0.677 GiB | 0.727 GB |
| 8,192 | 0.167 GiB | 1.188 GiB | 1.354 GiB | 1.454 GB |
| 32,768 | 0.668 GiB | 4.750 GiB | 5.418 GiB | 5.817 GB |
| 65,536 | 1.336 GiB | 9.500 GiB | 10.836 GiB | 11.635 GB |

#### 4.7.3 H20 96GB scenario budget (analytic estimate, not measured)

Safety assumption: nominal 96 GB = `96×10^9 B / 2^30 = 89.407 GiB`; `safety_fraction=0.90`
→ **80.466 GiB**; `fits` requires `total ≤ safety_limit - 1.0 GiB = 79.466 GiB` (at least
1 GiB measurement headroom); `tight` is `79.466 < total ≤ 0.95×nominal = 84.937 GiB`
(requires H20 measurement, not a default pass); `blocked` is `total > 84.937 GiB`,
missing required inputs, or explicit over-limit. The `activation/workspace` reserve is
conservative; attention/MoE temporaries, CUDA graph/allocator/NCCL margins require
measurement; the table is for design decisions and H20 comparison only.

`trainer opt/grad = 0.30 GiB` includes trainer LoRA adapter + gradients + Adam/FP32 state
and miscellaneous items (conservative); `rollout adapter = 0.039 GiB` is one rollout
engine's LoRA payload; S2 trainer-only excludes rollout adapter and KV/rollout replay.

| Scenario | Components (GiB, zeros omitted) | Estimated total | Relative to 80.466 GiB safety limit | Conclusion/recommendation |
| --- | --- | ---: | --- | --- |
| S1 CPU generation/validation/tiny tests | GPU 0; host <8 GiB (streaming shards); storage 40.746 GB payload (both formats); recommended disk ≥100 GB | — | host/storage | No GPU needed; requires adequate temp/round-trip disk |
| S2 H20 trainer-only BF16 LoRA, seq 4096 | base 23.872 + trainer opt/grad 0.30 + activation 8 + margin 4 | **36.17 GiB** | Ample headroom (fits) | First single-H20 validation target |
| S3 H20 colocated single base + max_total_tokens 8192, replay on host/disk | base 23.872 + trainer 0.30 + rollout adapter 0.039 + KV 0.167 + topk 1.188 + routing 0.031 + activation 8 + margin 4 | **37.60 GiB** | Ample headroom (fits) | Recommended default capacity configuration |
| S4 H20 colocated double base (trainer+rollout) + 8192 tokens, replay on host/disk | 2×base 47.745 + trainer 0.30 + rollout adapter 0.039 + KV 0.167 + topk 1.188 + routing 0.031 + activation 8 + margin 4 | **61.47 GiB** | 19.0 GiB headroom (fits) | Viable; confirm with measurement |
| S5 H20 double base + 65536 tokens + 16×4096 indexer replay resident in HBM | 2×base 47.745 + trainer 0.30 + rollout adapter 0.039 + KV 1.336 + topk 9.500 + indexer replay 9.500 + routing 0.031 + activation 8 + margin 4 | **80.45 GiB** | Only ~0.016 GiB below safety limit (**tight** under 1 GiB margin rule) | **Not recommended by default**; measure and reduce max_total_tokens/concurrency or move replay to host/disk |

> Note: S5 shows that upstream 8×H200 `max_total_tokens=65536` and 16×4096 replay are very
> tight on one H20; S5's `80.45 GiB` is only `0.016 GiB` below the `80.466 GiB` safety
> limit (and activation assumes 8 GiB unmeasured), judged `tight` by the 1 GiB margin
> rule. Row 04's capacity conclusion is that fixture weights (23.9 GiB) and single-card
> LoRA/short context fit, while native 16-response/65k-token full configuration needs H20
> measurement and may require reduced configuration or multiple GPUs. This is input for
> the owner/row 05 topology decision, not an implementation blocker.

#### 4.7.4 Budget output contract

`CapacityReport` and H20 `ValidationReport` are separate schemas with separate status
vocabularies:

- **`CapacityReport` (analytic/estimate)**: `verdict ∈ {fits, tight, blocked}`; no
  `pass/pending`; `requires_measurement` indicates remaining estimates (true until all
  `measured` fields are supplied); `missing_inputs` lists pending measurements.
  `tight`/`blocked` thresholds in §4.7.3.
- **H20 `ValidationReport` (measured)**: `status ∈ {pass, pending, blocked}`; `pending` =
  unexecuted/missing hardware or software; `pass` = all tests/checks pass and measured
  peak HBM ≤ `0.90 × nominal`, no OOM/swap; `blocked` = executed with failure/OOM/exceeded
  safety limit or missing required dependency (also records `missing_inputs`). Required
  validation checks are `("cpu_tests", "fixture_validate")`; every supplied check value
  must be a strict bool (non-bool raises `ValueError`), missing required keys enter
  `missing_inputs` (`checks.<name>`), and explicit `False` enters `blocking_reasons`
  (`check_failed:<name>`) with blocked status taking priority.

`CapacityReport` example (S3; components disjoint and sum matches §4.7.3):
```json
{
  "schema": "rlkernel.glm54_fixture_capacity.v1",
  "fixture": {"id": "glm54-15layer-e16", "format": "bf16", "provenance": "synthetic", "seed": 20261224},
  "scenario": {
    "device": {"name": "H20-96GB", "nominal_gb": 96, "nominal_gib": 89.407, "safety_fraction": 0.9, "safety_limit_gib": 80.466},
    "base_copies": 1, "trainer_present": true, "replay_placement": "host_or_disk",
    "kv_tokens": 8192, "replay": {"responses": 16, "replay_tokens": 4096, "topk_slots": 19, "placement": "host_or_disk"},
    "activation": {"reserve_gib": 8.0, "assumption": "seq>=8192, microbatch 1, full recompute, chunked logits; PENDING H20 measurement"},
    "lora": {"rank": 16, "alpha": 32, "modules": 105, "tensors": 210, "params": 20782080,
             "targets": ["q_a_proj","q_b_proj","kv_a_proj_with_mqa","o_proj","dense/shared gate_proj/up_proj/down_proj"]}
  },
  "dimensions": {
    "hbm": {
      "components_gib": {
        "base_weights": 23.872, "trainer_opt_grad": 0.30, "rollout_adapter": 0.039,
        "kv_cache": 0.167, "indexer_topk": 1.188, "indexer_replay": 0.0,
        "routing_replay": 0.031, "activation_workspace_reserve": 8.0, "cuda_nccl_margin": 4.0
      },
      "total_gib": 37.597, "safety_limit_gib": 80.466, "verdict": "fits", "requires_measurement": true,
      "topk_producer_sensitivity_gib": {"topk_slots_6": {"indexer_topk": 0.375, "indexer_replay": 0.0}}
    },
    "host_ram": {
      "generator_peak_gib": 8.0, "cpu_base_backup_gib": 23.872, "replay_buffer_gib": null,
      "process_overhead_gib": null, "recommended_min_gib": 64.0, "requires_measurement": true,
      "basis": "shard<=2GiB streaming; native smoke may use --lora-base-cpu-backup"
    },
    "storage": {
      "bf16_payload_gb": 25.633, "mxfp8_payload_gb": 15.063, "metadata_gb": 0.05,
      "total_payload_gb": 40.746, "recommended_free_gb": 100.0
    },
    "sync": {
      "lora_tensors": 210, "lora_modules": 105, "lora_params": 20782080,
      "lora_payload_bytes": 41564160, "fp32_staging_bytes": 83128320,
      "measured_ms": null, "measured_bandwidth_gbs": null, "requires_measurement": true
    }
  },
  "verdict": "fits",
  "requires_measurement": true,
  "missing_inputs": ["h20_measured_hbm", "h20_measured_host_ram", "sync_timing"],
  "notes": ["analytic values; not H20 measurements; S3 replay is on host_or_disk so HBM indexer_replay=0; see §4.7.3 for S2-S5"]
}
```
`tests/models/glm_loop/test_capacity.py` asserts: per-scenario `components_gib` sum
equals `total_gib`; `kv_cache` and `indexer_topk` are disjoint; `storage`/`host_ram`/`sync`
fields complete; `verdict` boundary correctness for `fits/tight/blocked`; missing
`measured` keeps `requires_measurement=true`; H20 `ValidationReport` is `pass` only for
complete explicit measured success and `pending` when hardware is missing.

### 4.8 PR plan (historical design-phase plan; implemented on PR #1437)

- **Base / branch**: originally `main` @ `8d2aaa3d`; PR #1437 targets `test-glm-54` with
  branch `feat/rfc1388-04-capacity-fixture`. Dependencies #1401/#1407 remain Open; rebase
  after they merge or declare stacking in PR body without modifying dependency files.
- **Delivered files** (revised layout per #497):
  - `rl_engine/models/glm_loop/spec.py`
  - `rl_engine/models/glm_loop/topology.py`
  - `rl_engine/models/glm_loop/fixture_manifest.json`
  - `rl_engine/models/glm_loop/fixture.py` / `capacity.py` / `tiny_reference.py` (thin
    compatibility aliases)
  - `rl_engine/validation/fixtures/glm_loop/{__init__,fixture,remap,capacity,tiny_reference}.py`
  - `rl_engine/entrypoints/glm54_fixture.py`
  - `tools/weights/build_glm54_fixture.py` (thin launcher)
  - `tests/models/glm_loop/test_fixture_schema.py` / `test_fixture_remap.py` /
    `test_fixture_roundtrip.py` / `test_tiny_reference.py` / `test_capacity.py`
  - `tests/fixtures/glm_loop/tiny_golden_hashes.json`
  - `docs/architecture/glm54-capacity-fixture*.md`, `docs/assets/rfc/glm54/capacity-fixture-onepager.svg`,
    and `reports/experiments/glm54-capacity-fixture/` (English).
- **PR evidence**:
  1. Behavior change summary (new fixture/tiny reference/validation entry points/capacity
     model; synthetic marking; no production kernel changes);
  2. validation commands and results: `pytest tests/models/glm_loop -q`, tiny CLI
     build/validate/roundtrip, `python ci/run.py layout`, pre-commit/mypy;
  3. full 15-layer fixture generation command, duration, shard SHA-256/report path (if
     hardware cannot run it, explicitly mark pending and missing conditions per RFC §6);
  4. H20 measured results or pending note (fixed JSON schema and commands);
  5. unexecuted/skipped items, hardware/software versions, external reference commits.
- **Pending in this revision**: full 15-layer fixture regeneration with generator v2 and
  H20 measurements are still **pending** (no GPU / ≥100 GB disk budget / H20 host in the
  current environment); no fake pass is claimed.

## 5. Risks, unknowns, and questions requiring owner/maintainer confirmation

| # | Question | Design proposal | Who confirms / impact |
| --- | --- | --- | --- |
| R1 | **Are synthetic weights allowed?** | Default synthetic (explicit label + manifest + `rlk_fixture` metadata), never masquerading as official weights; `--slice-source` deterministically slices official BF16 release (requires source verification and ~1.5 TB source storage) | Owner/maintainers; if row 05 requires real weights, release storage/image and slicing policy must be provided |
| R2 | **15-layer source layer mapping** | `[0..6] → 0..6`, `[7..10] → 27..30`, `[11..14] → 55..58` (preserves each region's full/shared indexer role; inheritance from pruned full 26/54 remapped to fixture 6/10); fixture `indexer_types` = first 15 full-list entries | Confirm with @abinzzz (row 03), @Flink-ddd, row 05 owner; align if upstream hidden 15-layer config uses different layers |
| R3 | **15-layer config indexer/dense pattern** | Use full 78-layer `indexer_types[:15]` (full 0,1,2,6,10,14) and `mlp_layer_types` 3 dense + 12 sparse; PR #1407 test example once used `[0,1,2,6,10]` (without 14); confirm whether 14 should be full | Maintainers/@abinzzz; affects indexer weight count (6 vs 5 full layers) and schema 817/1525 counts |
| R4 | **Expert subset mapping** | `source = floor(e*256/16)=16e`; slice source router rows/bias/expert weights accordingly; synthetic mode records mapping rules only | Maintainers/row 05/25; confirm if specific experts (e.g. max-bias or specific IDs) are required |
| R5 | **Vision / NextN scope** | Fixture defaults to text-only, no vision, no prediction layers, `num_nextn_predict_layers=0`; upstream 15-layer checkpoint may retain vision tower (~656M params/1.31GB BF16) and default NextN config that row 05 SGLang/Miles loader may need | Owner/row 05/SGLang+Miles validators; if loader requires vision/NextN, provide optional generation or source slice with schema/budget extension |
| R6 | **Storage and disk** | Both formats total ~40.7 GB; recommend ≥100 GB free; repository stores no weights | Owner confirms H20 host/shared disk space; if insufficient, generate BF16 + tiny MXFP8 checks only and generate full MXFP8 on demand |
| R7 | **Loader interface and field naming** | Fixture archive reuses `SafetensorsDir`/`OriginalCheckpointSource` style; `weight_scale_inv` uses `_scale_inv`; gate shard names `loop_region_gate_1_*` and config names `loop_damp_gates.*` use alias map; manifest schema versioned | Confirm with row 01/03/12/13/46 owners; avoid later loader redefinition |
| R8 | **Tiny CPU reference scope** | topology/remap/loader/scale + stand-in attention/router trace; numerical attention oracle belongs to row 08, numerical router to rows 24/25; no parallel numerical implementation | Owner/row 08/17/24 owners; if tiny reference must run numerical attention, merge/reference row 08 oracle |
| R9 | **Unquantized dtype details** | Fixture models all as BF16 first; if row 01 pin/official headers have text-only FP32 exceptions (specific biases/prediction parameters), mirror release schema and update manifest/hash during implementation | row 01/@abinzzz; sampled headers do not cover every text-only tensor; verify before implementation |
| R10 | **Merge cadence with 01/03 / field changes** | Read-only dependency on current PR interfaces; if #1401/#1407 change fields/function names before merge, adapt to final main interface and recompute manifest golden | Owner/@abinzzz; PR plan defaults to rebase after dependencies merge |
| R11 | **synthetic MXFP8 scale semantics** | Synthetic uses `mx_format` frozen block-32 rules; no claim of matching official release codes; sliced copies original codes/scales and validates with `map_scales`; official MXFP8 numerical semantics belong to row 46 | Owner/maintainers; identical codes require sliced data or HF quantization rules (recommend row 46) |
| R12 | **H20 single-card vs 8×H200 and native smoke topology** | Row 04 owns budget and fixture; S2–S4 analytic estimates fit; S5 near safety limit requires measurement/config reduction; native Miles smoke (row 05) topology is owner-decided; if multi-GPU is needed record blocked/pending | Owner/@Xingkai98/row 05; confirm H20 host RAM/disk/software image and token/replay configuration |
| R13 | **Gate initialization semantics** | Synthetic fixture loop gates use nonzero small weights/zero bias to observe gate behavior; if row 05 requires reference init (`weight=0, bias=-log(cycles-1)=0`), zero weights can be used while keeping trace invocation checks | Owner/row 05/22; does not affect gate existence or slot table |
| R14 | **CPU dispatch independence of synthetic generation (2026-12-29)** | **Option A (owner-selected)**: generator v2 uses chunked `torch.rand` + clamp + `erfinv` (no `torch.randn`/`ndtri`) and produces byte-identical tensors across `ATEN_CPU_CAPABILITY=default/avx2/avx512`; `fixture_manifest.json` and `tiny_golden_hashes.json` were recomputed with v2 (payload bytes unchanged); a subprocess cross-capability regression test enforces equality; full 15-layer fixture regeneration with v2 and H20 acceptance remain **pending** | Owner/reviewers; full 15-layer fixture must be regenerated with v2 before H20/row 05 use |

## 6. Review loop

After the design and one-pager were completed, an independent zero-context reviewer
(model `deepseek-flash`, reasoning effort `max`, fresh session per round, reading only the
task requirements and design files, not repository implementation/tests/git/prior review
records) reviewed under "Blocking issues / Non-blocking suggestions / Conclusion"; any
blocking issue was fixed before the next round, and a pass (0 blocking) froze the design,
up to 5 rounds. Raw round records live under
`reports/experiments/glm54-capacity-fixture/reviews/round-NN.md`; summary and final state
in `docs/architecture/glm54-capacity-fixture-review.md`. Implementation review rounds
live under `reports/experiments/glm54-capacity-fixture/implementation-reviews/`.
