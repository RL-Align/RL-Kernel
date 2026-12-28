# Kimi-K3.1 CP2/CP4/CP8 DSA Global Indices & KDA State Handoff Contract (RFC #924 Item 34)

## Scope

This contract specifies the deterministic context-parallel (CP) index mapping,
cross-CP exact top-2048 DSA merge, and KDA recurrent state partition handoff
for `moonshotai/Kimi-K3.1-Pro` (`index_topk=2048`, `69` KDA layers with
`num_attention_heads=96`, `kda_head_dim=128`, `24` Gated DSA layers).

> **Validation Scope Note**: All kernels, coordinate maps, and multi-CP numerical
> equivalence (`CP1 == CP2 == CP4 == CP8` on sequences with `>2048` valid keys) are
> validated bit-for-bit on a single NVIDIA H20 96GB (SM90) GPU. Real multi-GPU NCCL
> collective transport across physical CP ranks is tracked as a cluster follow-up
> under items `37`/`38`.

## CUDA Kernels (`csrc/cuda/distributed/k31_cp_dsa_indices.cu`)

1. `k31_cp_zigzag_index_map(cu_seqlens, cp_world, cp_rank)`:
   - Maps packed multi-sequence varlen batches into load-balanced zigzag CP shards
     matching `rl_engine.distributed.algorithms.canonical_cp.packed_gather_indices`.
   - Returns `(global_token_ids, seq_ids, pos_in_seq, canonical_gather_idx)` with `-1`
     padding sentinels on unaligned sequence tails.
2. `k31_cp_exact_topk_merge(cand_scores, cand_global_ids, top_k, valid_min_id, valid_max_id)`:
   - Zero-atomic streaming CUB `BlockRadixSort<uint64_t, 256, 16>` (`32 KB` unioned
     static SMEM) packing `(~float_order_u32(score) << 32) | global_key_id`.
   - Enforces exact total order `(score desc, global_key_id asc)`, rejects NaN/`-inf`/
     out-of-causal-window keys fail-closed, and handles arbitrary `M` (single pass for
     `CP2 x 2048 = 4096`; streaming tournament passes for `CP4 = 8192`, `CP8 = 16384`).
3. `k31_cp_kda_state_handoff(chunk_decay, chunk_state, init_state)`:
   - Exact FP32 associative prefix composition `S_{r+1} = alpha_r * S_r + B_r` across
     CP shards with compile-time unrolled `float4` streaming (`__ldg` + `__stcs`) for
     `CP in {2, 4, 8}` and generic fallback.

## Parity Guarantees

- `CP1 == CP2 == CP4 == CP8`: **0 bit diff** for both `top_k=2048` DSA scores and
  global key IDs on sequences with `>2048` valid keys and dense score ties.
- `k31_cp_zigzag_index_map`: **0 bit diff** round-trip against `canonical_cp.packed_gather_indices`.
- `k31_cp_kda_state_handoff`: **0 bit diff** vs FP32 sequential handoff reference.
