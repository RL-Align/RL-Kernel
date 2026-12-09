# Kimi-K3.1-Pro Operator Trace Contract (`k31_operator_trace`)

- **RFC / Issue:** [#924](https://github.com/RL-Align/RL-Kernel/issues/924) — Work Item `06` (`foundation P0`)
- **Schema Version:** `k31-operator-trace-v1`
- **Target Architecture:** `moonshotai/Kimi-K3.1-Pro` (93 layers: 69 KDA / 24 Gated DSA, layer-0 dense + 92 MoE layers with 896 routed experts / top-16 / 2 shared experts, 32-head DSA indexer top-2048, AttnRes block-of-12, hidden 7168, vocab 160K)

## 1. Purpose and Scope

`k31_operator_trace` provides an auditable per-layer, per-token runtime trace envelope for comparing training and rollout execution of Kimi-K3.1-Pro:

1. **Implementation and Numeric Profile Provenance:** Records `impl_id`, `numeric_profile`, `requested_impl`, `actual_impl`, and optional stable operator paths (`rl_engine.runtime.provenance.identity.stable_operator_path`).
2. **Quantization / Cast / Reduction Contract:** Records `QuantProvenance` (MXFP4 weight / MXFP8 activation / FP32 accumulation / BF16 epilogue / UE8M0 group-32 scale) and `split_order`.
3. **Routing and Sparse Indexer Provenance:** Captures exact selected expert IDs (top-16 of 896) and Gated DSA top-2048 key IDs, including tie-break policy (`score_desc_id_asc`), R3 replay state, and per-token index hashes.
4. **Cache Provenance:** Captures KDA recurrent state and DSA FP8 index / latent KV cache layout, hit/miss state, prefix hit length, and state digest.
5. **Fail-Closed Strict Guards:**
   - `validate_k31_layer_schedule` rejects stale K3 or malformed schedules with `StaleArchitectureError`.
   - `FallbackProvenance.validate` raises `StrictFallbackViolationError` whenever `strict_mode=True` and `fallback_occurred` or `requested_impl != actual_impl`.

## 2. Bit-Exact GPU Row Fingerprint (`k31_row_fingerprint`)

Computing host SHA-256 on `[T, 7168]` tensors across 93 layers requires copying gigabytes over PCIe. Instead, `csrc/cuda/utils/k31_row_fingerprint.cu` computes a bit-exact 64-bit fingerprint per row directly on the GPU:

- **One warp per row:** Lane `l in 0..31` folds 64-bit raw byte words at offsets `8*l + 256*k` through a SplitMix64 mixer. Remaining `0..7` tail bytes fold into lane 0.
- **Deterministic fixed-order merge:** Lanes `0..31` fold in ascending order via `__shfl_sync` into a seed mixed with canonical `(dtype_tag, row_bytes)`.
- **Properties:**
  - Exact bit parity with the pure-Python reference `k31_row_fingerprint_reference` across all supported dtypes.
  - Batch-size and row-permutation invariant (`fp(x[perm]) == fp(x)[perm]`).
  - Sensitive to single-bit flips, `-0.0` vs `+0.0`, and dtype mismatches.
- **Fast First-Divergence Locator:** `k31_row_fingerprint_diff` returns `int64[2] = [mismatch_count, first_mismatch_row]` on device without copying row tensors to the host.

## 3. Divergence Taxonomy

`compare_k31_traces(train, rollout)` classifies the earliest boundary mismatch into:

| Category | Meaning |
| --- | --- |
| `boundary_alignment_mismatch` | Layer index, `#872` op group, or op name order diverged |
| `fallback_violation` | An operator fell back in either trace |
| `impl_id_mismatch` | Training and rollout dispatched different implementations or numeric profiles |
| `dtype_or_shape_mismatch` | Tensor dtype or shape diverged |
| `quant_contract_mismatch` | Weight/activation/accum/scale quantization contract diverged |
| `split_order_mismatch` | Reduction or split ordering diverged |
| `routing_expert_divergence` | Selected MoE top-16 experts diverged (with exact first token index) |
| `dsa_key_divergence` | Selected Gated DSA top-2048 keys diverged (with exact first token index) |
| `cache_state_mismatch` | KDA recurrent or DSA KV/index cache layout or state digest diverged |
| `numerical_bit_drift` | Identical provenance but tensor bytes differ (with exact first token index) |
