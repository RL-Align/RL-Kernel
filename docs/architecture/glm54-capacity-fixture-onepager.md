# GLM-5.4 15-layer fixture and capacity budget · One-pager (text version)

> SVG: [`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg)
> Design: [`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md) · RFC #1388 work item 04

## Background

- GLM-5.4 is a loop transformer: **78 physical layers → 106 execution slots** (26 prelude + 28 core × 2 visits + 24 coda); the two core visits share weights/adapters but have independent KV caches and 128-token windows; each pass ends with a per-token damp gate.
- Structure: MLA (H=6144, q_lora 2048, kv_lora 512, 192+64 RoPE, v 256) + DSA (32×128 indexer, top-2048, full/shared inheritance) + MoE (256 experts, top-8, 1 shared, first 3 layers dense) + MXFP8 (E4M3, 1×32 UE8M0 scales).
- The Week 1 reduced CUDA model is a **15-layer cut**: 7 prelude + 4 loop×2 + 4 coda = **19 slots**, 16 routed experts. The upstream checkpoint is **unpublished**; row 04 must reconstruct the fixture/mapping/hashes and budget **1× H20 96GB** capacity.
- Row 04 is foundation P0 and depends on row 01 `checkpoint_identity` (#1401) and row 03 `architecture_fingerprint` (#1407), providing a common input for rows 05/10/12/13/32.

## Tasks

1. **15-layer fixture**: config + BF16 / MXFP8 formats + manifest/hashes; weights are never committed.
2. **Tiny CPU reference**: same 15/19 topology at tiny dimensions; validate slot/cache/index-source/expert-ID/gate and loader/scale; numerical attention oracle stays with row 08.
3. **Validate 4 things**: post-remap index sources (19-slot golden), expert IDs (256→16), scales (`map_scales`, 708 pairs), loader round-trip (bitwise).
4. **Budget 6 items**: HBM, host RAM, storage, KV, replay, sync.
5. **Interface and H20 validation plan**: align 01/03 fields; provide executable H20 validation steps that record pending honestly.

Key scale:

| Item | Value |
| --- | --- |
| Params / logical tensors | 12,816,331,970 / 817 (BF16) |
| BF16 payload | 25,632,663,940 B (23.872 GiB / 25.633 GB) |
| MXFP8 payload | 15,063,054,724 B (14.029 GiB / 15.063 GB) |
| MXFP8 entries | 1,525 (708 weights + 708 `_scale_inv` + 109 unquantized) |
| LoRA (rank 16) | 105 modules / 210 tensors / 20,782,080 params / 41,564,160 B |

## Design

- **Fixture / remap**: 15 physical layers = prelude 0–6, loop 7–10, coda 11–14; fixture `indexer_types` takes the first 15 full-list entries (full at 0,1,2,6,10,14). Source map proposal: `0–6→0–6`, `7–10→27–30`, `11–14→55–58`; source expert `floor(e×256/16)=16e`.
- **19-slot key points**: visit1 slots 11–14 read paired first banks (cache `7,11`, etc.) and reuse visit0 index sources (6/6/6/10); coda slots 15–17 use **slot 10 (first visit), not slot 14**; coda slot 18 selects itself; gates at slots 10 / 14. Expert IDs assert `0 <= id < n_routed_experts` (15-layer `[0,16)`; tiny `[0,4)`). Stored token/routing IDs are strict integers (fractional/boolean values rejected before casting).
- **LoRA targets**: per-layer attention `q_a/q_b/kv_a/o` (excluding `kv_b`) + dense/shared `gate/up/down`; routed experts, indexer, router, gates frozen.
- **Validation order**: config/schema → `build_slot_records` vs independent golden → `verify_weights` (filtering `_scale_inv`) → `map_scales` (708) → remap bidirectional round-trip → loader save/load/save bitwise → tiny CPU trace / capacity formulas (including finite/NaN and missing report failures).
- **H20 96GB analytic budget** (nominal 96GB = 89.41 GiB; 90% safety ≈ 80.47 GiB; `fits` reserves ≥1 GiB headroom, `tight` requires measurement):
  - KV: 19 slots × 576 × 2 B = **21,888 B/token**; indexer top-k: 19 × 2048 × 4 = **155,648 B/token** (conservative 19-slot convention; 6/19 for 6 producers); total 177,536 B/token (4096 tokens ≈ 0.677 GiB; 65536 tokens ≈ 10.84 GiB).
  - Replay: 16×4096 tokens indexer replay = **9.50 GiB**; routing replay (16 MoE slots × top8 × int32) = 32 MiB.
  - Scenario estimates: S2 trainer-only ≈ 36.17 GiB; S3 colocated single base + 8192 tokens ≈ 37.60 GiB; S4 double base + 8192 ≈ 61.47 GiB; S5 double base + 65536 + resident replay ≈ 80.45 GiB (judged **tight** under the 1 GiB margin; not recommended by default; requires H20 measurement/config reduction/topology decision).
- **CPU-dispatch independence (Option A)**: synthetic generation uses deterministic generator **v2** (`torch.rand` + clamp + `erfinv`, no `torch.randn`/`ndtri`) in `generate_normal_fp32`, whose output bytes are identical across `ATEN_CPU_CAPABILITY=default/avx2/avx512`; `tiny_reference` reuses the same generator. `fixture_manifest.json` and `tiny_golden_hashes.json` were recomputed with v2 (payload bytes unchanged; hashes changed), and a subprocess cross-capability test enforces identical bytes/golden. Full 15-layer fixture regeneration with v2 and H20 acceptance remain pending.
- **Layout (#497)**: model package (`rl_engine/models/glm_loop/`) keeps only frozen spec/topology contracts and the golden manifest; fixture generation/validation/remap/tiny reference/capacity live under `rl_engine/validation/fixtures/glm_loop/`; CLI implementation lives in `rl_engine/entrypoints/glm54_fixture.py`; `tools/weights/build_glm54_fixture.py` is a thin launcher; model-package compatibility aliases re-export canonical modules.
- **Pending**: full 15-layer fixture regeneration/round-trip with generator v2 and H20 measurements remain pending (no GPU and no ≥100 GB disk budget in the current environment).
