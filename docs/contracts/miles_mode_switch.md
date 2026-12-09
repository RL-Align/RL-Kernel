# Kimi-K3.1 Miles Runtime Mode Switch Contract (RFC #924 Item 42)

## Mode Policy

`MilesK31ModeSwitch` integrates with `rl_engine.runtime.policy.RLKernelMode` and
provides three explicit opt-in operating modes:

| Mode | Opt-in Behavior | Fallback Policy | Independent Logp Gate |
| --- | --- | --- | --- |
| `off` / `native` (default) | Complete passthrough (`miles_native_passthrough`) | Unchanged native | Disabled |
| `audit` | Active only for Kimi-K3.1 models; emits provenance | Recorded, non-blocking | Reports drift & first bad token |
| `strict` | Active only for Kimi-K3.1 models; strict dispatch | **Fail-closed** (`MilesModeSwitchError`) | **Fail-closed** on alias or any drift |

## Zero-Regression Guarantee

For any non-Kimi-K3.1 model (e.g., Qwen3, DeepSeek-V3, Llama), `is_k31_model_family`
evaluates `False` and `MilesK31ModeSwitch.passthrough` remains `True` even if
`RL_KERNEL_MODE=strict`, guaranteeing zero behavioral regression on existing paths.

## CUDA Kernels (`csrc/cuda/integration/k31_miles_mode_switch.cu`)

1. `k31_miles_independent_selected_logp(logits, token_ids)`:
   - Single-pass 4x-unrolled 128-bit (`uint4` BF16x8 / `float4` FP32x4) deterministic
     online-softmax selected-token log-probability recompute kernel over Kimi-K3.1
     vocab (`163840`, or TP-sharded `20480`/`40960`/`81920`).
   - 100% batch-size and row-order invariant (`B=1 == B=64`, `0 bit diff`).
2. `k31_miles_logp_audit_compare(trainer_logp, rollout_logp, active_mask)`:
   - Single-pass GPU drift comparator computing `(active_tokens, bitwise_mismatches,
     first_bad_token, max_abs_diff, sum_abs_diff, max_kl_proxy, non_finite_count)`
     while Python enforces `trainer_logp.data_ptr() != rollout_logp.data_ptr()` so
     reused rollout logprobs can never masquerade as independent recomputation.
