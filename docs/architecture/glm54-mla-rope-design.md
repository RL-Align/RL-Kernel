# GLM-5.4 MLA + Interleaved RoPE: Strict Reference Design (RFC #1388 row 14)

Row 14 of [RFC #1388](https://github.com/RL-Align/RL-Kernel/issues/1388):
check the low-rank Q/KV norms, the 192+64 QK split, interleaving, position
offsets and cached versus reconstructed KV, and keep the DSA indexer rotation
separate from the attention rotation. This page is the design of record for
the strict reference path under `rl_engine/models/glm_loop/`.

- Target branch: `test-glm-54`
- Track: WS1 P1 (CUDA first, ROCm next)
- Depends on: row 12 (`embedding_norm_residual`) and row 13
  (`projection_gemm`) for the eventual qualified-kernel integration; the
  reference path below is deliberately independent so the rows develop in
  parallel.
- Hardware evidence: `reports/experiments/glm54-mla-rope/h100-2026-12-29.md`

Contents:

1. Scope and contract
2. Pinned configuration
3. Module map
4. Decisions
5. Numerical profile and the FP32 angle-reduction envelope
6. Integration with rows 12/13
7. Validation
8. Known limitations

## 1. Scope and contract

For one decoder layer visit, the MLA front end must produce, per logical
token:

- `q_nope [T, 64, 192]`, `q_rope [T, 64, 64]` (rotated),
- `k_nope [T, 64, 192]`, `v [T, 64, 256]` (not rotated),
- `k_rope [T, 1, 64]` (rotated, shared across heads),

with the cached-versus-reconstructed KV bitwise identical per token for
matching shapes, the packed-prefill and cached-decode values agreeing at
identical positions (bitwise per token; cross-batch at FP32 tolerance
because GEMM tiling may reorder rows), and the DSA indexer rotation
unreachable from the attention rotation (separate table, separate entry
point).

The row qualifies *behavior*, not a specific kernel: any candidate kernel
that honors the same contract can be checked against the reference path here.

## 2. Pinned configuration

Values come from the released `zai-org/GLM-5.4` `config.json` (rows 01/03 pin
the revision and the slot map). The defaults in
`rl_engine/models/glm_loop/config.py` assert these exact values:

| Field | Value | Source key |
| --- | --- | --- |
| hidden size | 6,144 | `hidden_size` |
| attention heads | 64 | `num_attention_heads` |
| Q LoRA rank | 2,048 | `q_lora_rank` |
| KV LoRA rank | 512 | `kv_lora_rank` |
| QK nope / rope dims | 192 / 64 | `qk_nope_head_dim` / `qk_rope_head_dim` |
| V head dim | 256 | `v_head_dim` |
| RMSNorm eps | 1e-5 | `rms_norm_eps` |
| RoPE theta | 8,000,000 | `rope_parameters.rope_theta` |
| RoPE type | interleaved, no scaling | `rope_interleave=True`, `rope_type="default"` |
| partial rotary factor | 1.0 over the 64 rope channels | `rope_parameters.partial_rotary_factor` |
| indexer heads / head dim | 32 / 128 | `index_n_heads` / `index_head_dim` |

Two release facts are easy to get wrong and are guarded by tests:

- **theta is 8,000,000, not the 10,000 LLaMA default.** A table built with
  10,000 fails the dedicated negative control by orders of magnitude.
- **`mrope_section=[8, 12, 12]` is vision-only.** The text decoder uses the
  plain interleaved rotation; the multimodal sectioning is out of scope for
  WS1 text and is not modelled.

## 3. Module map

```text
rl_engine/models/glm_loop/
  config.py   GlmMlaConfig / GlmMlaWeights / IndexerRoPEConfig (pinned values)
  rope.py     build_rope_cos_sin_table (FP32), apply_interleaved_rope
              (autograd.Function), build_indexer_rope_table / apply_indexer_rope
  mla.py      strict_linear / strict_rmsnorm hooks, mla_q_rope, mla_kv_rope,
              mla_qkv_rope, build_mla_kv_cache, reconstruct_mla_kv
```

Data flow per token:

```text
hidden [T, 6144]
  |- q_a_proj  -> q_latent [T, 2048] -> RMSNorm(eps 1e-5) -> q_norm
  |     -> q_b_proj -> [T, 64, 256] -> nope [.., :192] | rope-in [.., 192:]
  |                                   -> interleaved RoPE(pos) -> q_rope
  |- kv_a_proj -> [T, 512+64]
        |- latent [T, 512] -> RMSNorm -> kv_b_proj -> [T, 64, 192+256]
        |     -> k_nope | v
        |- k_rope_raw [T, 64] -> interleaved RoPE(pos) -> k_rope [T, 1, 64]
```

The KV cache stores the *normed latent* `[T, 512]` and the *pre-rotation*
`k_rope_raw [T, 64]` (optionally the expanded tensors); reconstruction with
the same positions is bitwise identical to the direct call (section 5) for
matching shapes. An expanded cache snapshots the explicit table rows it
used and the `kv_b_proj` tensor identity/version, so in-place table updates
or projection updates force recomputation instead of serving stale KV.
Attention and indexer default tables use separate cache namespaces even
when dimensions and theta coincide.

## 4. Decisions

**Strict FP32 reference, one final cast.** Every stage computes in FP32 and
rounds once at the operator boundary, matching the repository's strict
contract. `strict_linear` and `strict_rmsnorm` are the explicit row 13/12
hooks: they never silently switch kernels, they validate shapes/devices, and
they are what the qualified kernels get compared against once rows 12/13
land.

**FP32 cos/sin table, FP32 rotation.** The table holds FP32 values
(`cos | sin` in GPT-J pair order); the rotation runs in FP32 and rounds once
to the output dtype. A BF16 table or BF16 intermediate arithmetic is a
contract violation and has a dedicated negative control.

**GPT-J interleaved pairing.** Pair `i` covers `(x[2i], x[2i+1])` with
frequency `theta^(-2i/64)`. The rotate-half (GPT-NeoX) convention is a
different operator; a negative control proves they differ by O(1).

**k_rope shared across heads.** GLM MLA rotates a single `[T, 64]` key
component and broadcasts it over the 64 heads; it is *not* rotated per head.
V is never rotated. Both have negative controls.

**Indexer rotation is a separate entry point.** `apply_indexer_rope` takes
its own `IndexerRoPEConfig` and builds its own table. The released config
sets `indexer_rope_interleave=True` with no separate indexer theta, so the
configs share `rope_theta` while never sharing a table object unless the
caller passes one explicitly. Swapping tables is a negative control.

**Cache stores latent + pre-rotation key.** Storing `[T, 512] + [T, 64]`
per token instead of the expanded `[T, 64, 448]` keeps the cache small and
makes reconstruction a pure function of (latent, position, weights).

## 5. Numerical profile and the FP32 angle-reduction envelope

Two error classes show up when the FP32 path is compared against an FP64
oracle at the released shapes.

**GEMM / norm accumulation.** Measured on H100 (SM90, torch 2.13.0+cu130)
against the FP64 CPU oracle over seeds 0/1/2 and positions
{0, 1, 63, 64, 127, 128, 2047, 4095}: worst element diff is 0.166 of the
`2e-5 + 2e-5*|ref|` tolerance (max abs diff ~4.3e-6). Tight tolerance is the
pass gate.

**FP32 RoPE table at large positions.** The table computes
`inv_freq = theta ** (-2i/64)` in FP32. The `pow` implementation is not
unique across platforms: CPU and CUDA disagree by up to **1.82 ULP on 4 of
32 pairs** (pairs 4, 6, 17, 26; measured, theta 8e6). The angle
`pos * inv_freq` then carries an error that grows **linearly with
position**: the measured CPU-vs-CUDA table deviation is **4.5e-5 at pos
4,095** (pair 4) and reaches **1.56e-2 at the 1,048,576-position config
limit**. The trig evaluation itself is correctly rounded on both platforms —
pair 0, whose `inv_freq` is exactly 1, agrees with the FP64 exact cosine to
2.7e-9 even at pos 4,095 — so the divergence lives entirely in the
frequency, not the trig. This is intrinsic to the declared contract (FP32
table + FP32 rotation), affects every FP32 implementation including the
upstream one, and is exactly the kind of cross-engine table difference row
14 must record rather than hide. A chain-level cure is known (build
`inv_freq` and the angles in FP64, round the table once), but adopting it is
a cross-engine decision owned by the chain rows, not by this reference.

The qualification therefore uses a two-tier rope check:

- the FP64 oracle shares the module's FP32 table (contract exact) and the
  rotation is compared with the envelope
  `2e-5 + 2e-5*|ref| + pos * 2^-22 * row_max(|ref|)`,
  where `row_max` bounds `|x0| + |x1|` of a rotation pair. Worst measured
  ratio: 0.150 of the envelope (H100, 3 seeds).
- tight 1e-5 checks live at small positions, where FP32 trig is correctly
  rounded, and in the bitwise cache tests, which compare candidate against
  candidate.

Real defects — wrong theta, wrong pairing, rotated nope or V, off-by-one
positions, cache aliasing — shift outputs by O(row max), three orders of
magnitude above the envelope, so the envelope cannot pass a broken path.

## 6. Integration with rows 12/13

Row 14 lands in parallel: `strict_linear` / `strict_rmsnorm` are the
independent reference, so this row does not import the candidates from
#1438/#1439. After rows 12/13 merge, a follow-up wires the qualified
RMSNorm/GEMM behind the same function boundaries and this reference remains
the comparison oracle. The projection ranks (2,048 / 512) are independent of
the fine-tuning adapter rank; adapter numerics are row 27.

## 7. Validation

```bash
python -m pytest tests/models/test_glm54_mla_rope.py -q
```

41 tests on CUDA (37 passed and 4 skipped on CPU: the two WS1 real-shape
tests and the two cross-device validation tests skip without a GPU).
Coverage maps to the row-14 acceptance:

| Acceptance | Tests |
| --- | --- |
| Low-rank Q/KV norms (full latent width, eps) | `test_mla_qkv_matches_fp64_reference`, `test_per_head_norm_and_wrong_eps_negative_controls` |
| 192+64 QK split | shape assertions + rotated-nope negative control |
| Interleaving (not rotate-half) | `test_interleaved_rope_differs_from_rotate_half_negative_control` |
| Position offsets, packed resets | `test_rope_position_offset_and_packed_reset` |
| Cached vs reconstructed KV | `test_cached_vs_reconstructed_kv_bitwise`, `test_chunked_cache_matches_direct` |
| Packed prefill vs cached decode at identical positions | `test_packed_prefill_vs_cached_decode_identical_positions` |
| Indexer separate from attention | `test_indexer_rope_is_separate_from_attention_rope` |
| Pinned release values | `test_glm54_config_pins_release_values`, theta negative control |
| Real GLM shapes on CUDA, multi-seed | `TestGlm54MlaRopeRealShapes` (ws1) |
| Environment hardening (autocast / TF32 pinning) | `test_strict_linear_ignores_autocast_and_tf32` |
| out_dtype propagation and cache-form consistency | `test_out_dtype_propagates_to_all_outputs_and_cache_forms` |
| positions device / dtype validation | `test_empty_float_positions_rejected`, `test_positions_device_validation` |
| MLA entry points reject non-integer positions | `test_mla_rejects_non_integer_positions` |
| Expanded cache records its RoPE table | `test_expanded_cache_table_identity_keeps_forms_consistent` |
| Malformed cache widths fail closed | `test_reconstruct_rejects_wrong_cache_widths` |
| Expanded cache device / dtype checks | `test_reconstruct_rejects_malformed_expanded_cache_and_validates_types_first`, `test_reconstruct_rejects_wrong_device_expanded_cache_and_table` |
| Thread-safe precision pinning and default table reuse | `test_strict_linear_thread_safe_precision_restore`, `test_default_rope_table_cache_grows_and_slices` |
| Bounded default table, cache storage, weight dtype, cache theta | `test_default_rope_table_bounds_positions_before_allocation`, `test_latent_cache_does_not_pin_full_kv_a_storage`, `test_validate_weights_rejects_integer_dtype`, `test_expanded_default_cache_theta_mismatch_recomputes` |
| Explicit-table escape hatch, negative positions, cache floating dtype | `test_explicit_table_unblocks_long_positions_in_mla_and_reconstruct`, `test_reconstruct_reuses_pre_expanded_cache_beyond_current_config_bound`, `test_negative_positions_rejected_on_all_mla_paths`, `test_reconstruct_rejects_non_floating_latent_cache` |
| Stale expanded-cache invalidation and separate default tables | `test_inplace_rope_table_update_invalidates_expanded_cache`, `test_projection_update_invalidates_expanded_cache`, `test_attention_and_indexer_default_tables_never_alias` |

## 8. Known limitations

- PyTorch strict reference only; no CUDA kernel in this row. Kernel
  qualification against this reference is a downstream integration step.
- Validated on SM90 (H100). ROCm evidence is pending per the RFC order.
- The `mrope_section` vision sectioning, MTP layer and long-context paths
  are out of scope (RFC §2 "Optional paths").
- The FP64 oracle runs on CPU for independence from the table/trig
  implementation under test; large-scale WS2 sweeps that need GPU-side FP64
  are out of scope here.
- At the 1,048,576-position config limit the measured CPU-vs-CUDA table
  deviation reaches 1.56e-2 (pair 4), so long-context cross-engine parity
  requires the chain rows to standardize table construction (FP64
  frequencies/angles, one final rounding).
- `GlmMlaConfig.max_position` defaults to 1,048,576 and bounds default
  table construction; longer contexts must pass an explicit `cos_sin_cache`
  (positions are then validated against that table's length instead).
  The process-wide default-table cache is LRU-bounded to 4 entries and
  512 MiB total, and `strict_linear` documents its process-global precision
  side effect (it serializes its own callers only).
