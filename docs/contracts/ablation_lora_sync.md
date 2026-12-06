# Kimi-K3.1-Pro LoRA Adapter Sync & Staleness Ablation (RFC #924 Item 50)

## Scope

This contract defines Ablation P1 work item `50` (`ablation_lora_sync`): isolating **adapter synchronization lag** (stale policy versions, partially streamed 896-expert slices, or in-transit slice corruption) from **kernel numerical mismatch** before and after real optimizer updates.

## CUDA Kernels (`csrc/cuda/lora/k31_lora_sync.cu`)

1. **`k31_lora_pack_expert_slice`**:
   - Fused single-pass 128-bit (`uint4`, 8 BF16 elements) vectorized pack of selected routed-expert `(lora_a, lora_b)` slices into a contiguous transport buffer plus per-expert deterministic 64-bit integrity digest (`block_digest_u64`, zero reread on aligned K3.1 shapes, 2-level balanced warp/block tree, zero atomics).
2. **`k31_lora_unpack_verify_expert_slice`**:
   - Verifies each received expert slice's 64-bit digest BEFORE writing to rollout adapter pools (`dst_a`, `dst_b`).
   - Fails closed per slice: any single-bit corruption leaves rollout weights unmodified and flags the exact `(chunk, expert_id)` in `mismatch_mask`.
3. **`k31_lora_delta_diff_stats`**:
   - Single-launch 128-bit vectorized per-row bitwise mismatch count, `max_abs_diff`, and `sum_abs_diff` with fast XOR-zero skip on bit-identical 8-element BF16 vectors.

## Orthogonal Attribution Matrix (`rl_engine/validation/ablation/k31_lora_sync.py`)

For every ablation arm (before update `step 0` and after 3 real AdamW updates `steps 1..3`), the harness evaluates two orthogonal controls:
- **Lag component**: `diff(strict(trainer_weights), strict(rollout_weights))`
- **Kernel component**: `diff(strict(trainer_weights), rollout_kernel(trainer_weights))`

This cleanly classifies every divergence into one of six root causes:
- `aligned`: same-version strict sync (0 bit diff before and after all optimizer steps)
- `sync_lag`: stale adapter lag (`version_delta > 0`, `kernel_component == 0`)
- `partial_slice_lag`: incomplete 896-expert slice stream (`synced_experts < 896`, `kernel_component == 0`)
- `slice_corruption`: in-transit bit flip caught fail-closed by 64-bit digest verification
- `kernel_mismatch`: same-version synced weights (`lag_component == 0`), divergent numerical kernel
- `combined_lag_and_kernel`: both components nonzero and quantified separately
