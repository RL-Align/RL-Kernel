# Kimi-K3.1 Miles Adapter-Only Weight Sync Audit Contract (RFC #924 Item 41)

## Ownership Principle

Miles remains the sole owner of RL scheduling, `WeightUpdateSession` orchestration
(`miles/backends/training_utils/weight_update/session.py`), and SGLang rollout RPC
transport (`miles/backends/sglang_utils/sglang_api_client.py`). RL-Kernel attaches
strictly non-intrusive pre-send (trainer) and post-receive (rollout) audit hooks.

## Fail-Closed Guarantees

`MilesK31WeightSyncAuditor` enforces five invariants:
1. **Adapter-only streaming**: Rejects any non-LoRA or base-weight key (`weight_packed`,
   `weight_scale`, `mxfp4`, `embed_tokens.weight`, `lm_head.weight`).
2. **Frozen base-weight guard**: Verifies MXFP4 and BF16 base weights remain `0-bit`
   unchanged across all optimizer steps and adapter sync cycles.
3. **896-expert EP shard completeness**: Verifies every EP rank `0..ep_world-1` receives
   its exact `[e_lo, e_hi)` slice for the target `policy_version` with zero partial lag.
4. **Bitwise wire integrity**: Compares trainer pre-send and rollout post-receive
   64-bit order-sensitive shard digests; catches any 1-bit flip fail-closed.
5. **Post-update refresh**: Enforces monotonic `policy_version` and non-zero parameter
   delta (`changed_elements > 0`, `non_finite_count == 0`) after every real optimizer step.

## CUDA Kernels (`csrc/cuda/integration/k31_miles_weight_sync_audit.cu`)

1. `k31_miles_adapter_shard_audit(cur_shard, prev_shard, salt)`:
   - Single-pass 4x-unrolled `uint4` (`__ldg`) streaming kernel fusing order-sensitive
     64-bit hashing, SWAR non-finite detection, bitwise delta count, `max_abs_delta`,
     and `sum_sq_delta` with a parallel 256-thread Stage-2 binary-tree fold.
2. `k31_miles_base_weight_freeze_guard(base_weight, salt)`:
   - Single-stream 4x-unrolled `uint4` (`__ldg`) digest + SWAR non-finite guard for
     frozen MXFP4 (`uint8`) and `BF16` base weights.
