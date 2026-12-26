# Kimi-K3.1-Pro Capacity Plan and Deterministic Fixtures (RFC #924 Item 07)

## Scope

This contract covers Foundation P0 work item `07` (`capacity_and_fixture`):

1. **Exact ~1.56 TB Checkpoint & Cluster Capacity Planner** (`rl_engine/validation/k31_capacity_fixture/capacity.py`):
   - Models the pinned `moonshotai/Kimi-K3.1-Pro` 93-layer architecture (`69` KDA + `24` Gated DSA at 1-based layers `4, 8, ..., 88, 92, 93`, layer-0 dense MLP `[33792, 7168]`, 92 latent MXFP4 MoE layers with `896` routed experts `[3584, 3072]` at `group_size=32`, `2` shared experts, `163,840` vocab, and MoonViT-V2 401M vision tower).
   - Computes exact per-GPU HBM and per-node host offload budgets across `(TP, EP, PP, CP)`, LoRA rank, AdamW FP32 optimizer states, KDA+DSA state cache, activation working set, and per-update adapter-only sync traffic.
   - Fails closed on non-divisible `EP`/`TP` mappings, insufficient HBM safety headroom (`< 8 GiB`), or host RAM oversubscription.

2. **Deterministic 4-Layer KDA+DSA and 13-Layer AttnRes-Boundary Fixtures** (`rl_engine/validation/k31_capacity_fixture/fixtures.py`):
   - **4-layer KDA+DSA fixture**: 1-based layers `1..4` (`[KDA+Dense, KDA+MoE, KDA+MoE, DSA+MoE]`) using original K3.1 tensor dimensions (`hidden=7168`, `dense_inter=33792`, `routed_hidden=3584`, `moe_inter=3072`, `q_lora_rank=1536`, `kv_lora_rank=512`, `indexer_dim=4096`) and packed sequences with `>2048` tokens to trigger real DSA sparse eviction.
   - **13-layer AttnRes-boundary fixture**: 1-based layers `1..13` (`10` KDA + `3` DSA at layers `4, 8, 12`), crossing the exact `attn_res_block_size = 12` boundary from block 0 (layers `1..12`) to block 1 (layer `13`).

3. **Shard-Invariant GPU Fixture Synthesis & Checksum Kernels** (`csrc/cuda/utils/k31_fixture_synth.cu`):
   - `k31_fixture_synth_bf16`: 2D-grid zero-division counter-based synthesis with 128-bit (`uint4`, 8 BF16 elements) coalesced stores and IEEE-754 `__fmul_rn` + `__float2bfloat16_rn` conversion (0-bit diff vs Python golden; invariant under arbitrary row/column/TP/PP splits).
   - `k31_fixture_synth_mxfp4`: 2D-grid block-32 MXFP4 packed nibble (`uint4` = 16 bytes) + UE8M0 scale synthesis (0-bit diff vs Python golden; invariant under EP expert sharding).
   - `k31_fixture_checksum_u64`: 128-bit `uint4` 4x-unrolled 4-lane IMAD + 5-step balanced binary-tree warp fold per-row 64-bit digest (zero atomics, 0-bit diff vs Python golden, detects single-bit corruption).
