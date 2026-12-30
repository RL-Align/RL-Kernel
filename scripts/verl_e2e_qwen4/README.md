# Qwen4-35B-A3B CUDA BF16 E2E Acceptance (`QW4-61`)

Paired `verl` Native (`VeOmni + vLLM`, Path A) vs `verl + RL-Kernel` strict (Path B)
evaluation harness for `Qwen/Qwen4-35B-A3B` on SM90 CUDA GPUs.

## Scope & Alignment with RFC #923

- **Pinned `verl` revision:** `73b8661` (aligned with `#1120` / `QW4-65`). Hydra overrides use
  engine-scoped `actor_rollout_ref.actor.{veomni,rlkernel}.*`,
  `+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype={nvfp4,auto}`,
  `actor_rollout_ref.rollout.disable_log_stats=false` (so `#1120` captures rollout timings), and
  explicit GRPO batch/group defaults (`data.train_batch_size=64`,
  `actor_rollout_ref.actor.ppo_mini_batch_size=64`, `actor_rollout_ref.rollout.n=8`, avoiding
  singleton `rollout.n=1` GRPO behavior).
- **Path A (`model_engine=veomni`):** BF16 weights, frozen PLE table at 0-based `layers.1`
  (`ple_layer_ids: [2]`), `actor_rollout_ref.actor.veomni.router_replay.mode=R3`,
  `enable_rollout_routing_replay=True`, raw selected-token logprob drift reported separately from
  any rollout-correction terms.
- **Path B (`model_engine=rlkernel`):** identical GRPO config, parallelism (`SP/EP/PLE`),
  checkpoint revision, teacher-forced tokens, and `QW4-05` precision profile (`BF16_KV_FP4`
  release gate vs `BF16_KV_FP4_OFF` diagnostic profile). Sets `RL_KERNEL_QWEN4_ROLLOUT=strict`
  (`#1121`), which is separate from vLLM's `VLLM_BATCH_INVARIANT=1`. Target: **0 FP32 bit
  mismatches** and >= 90% of Path A throughput (initial planning threshold).

## Hardware Sizing

- **Reference target (RFC #923):** 1 × 8 H200 (141 GB) / B200 (192 GB).
- **Measured bring-up host (`n01`):** 8 × H20 (96 GB HBM3, SM90).
  - Full 40-layer BF16 vLLM rollout (`quantization=None`, no MXFP4/MXFP8 experts): fits on
    **TP=2** across 2 idle H20 GPUs (~35 GB weights/GPU + KV/activations).
  - Full 40-layer GRPO training (35B trainable + 20B frozen PLE + optimizer): use FSDP2 full
    shard + param/optimizer offload on 1 × 8 or 2 × 8 H20 (matches upstream `verl` Qwen3.8 recipe).

## Commands

```bash
# 1. Verify official QW4-01 checkpoint fingerprint and collect runtime provenance
STAGE=preflight CHECKPOINT=/aic-efs/aic-infer/models/vlm/Qwen4-35B-A3B \
  bash scripts/verl_e2e_qwen4/run_qwen4_e2e_ab.sh

# 2. Real 40-layer BF16 vLLM rollout probe (nvfp4 vs auto KV cache, no expert quant)
CUDA_VISIBLE_DEVICES=2,4 ROLLOUT_TP_SIZE=2 MAX_MODEL_LEN=2048 GPU_MEM_UTIL=0.55 \
  STAGE=rollout_probe CHECKPOINT=/aic-efs/aic-infer/models/vlm/Qwen4-35B-A3B \
  bash scripts/verl_e2e_qwen4/run_qwen4_e2e_ab.sh

# 3. Preview paired Path A vs Path B verl GRPO commands (requires verl + VeOmni installed)
DRY_RUN=1 STAGE=ab_10step ARM=both KV_FP4=on \
  bash scripts/verl_e2e_qwen4/run_qwen4_e2e_ab.sh
```

## Status

- **Validated on SM90 H20:** `QW4-01` checkpoint SHA-256 verification, 40-layer BF16 vLLM
  weight load & VRAM sizing on `TP=2` (`33.59 GiB/GPU` weights, `17.08–17.19 GiB/GPU` KV cache @
  `0.55` util, zero expert quantization), full 40-layer BF16 `nvfp4` vs `auto` teacher-forced
  vLLM probe on `aic-n02` (`73/73` mismatch, `max_abs_diff=2.7320`, `k3_kl=0.0553`, all finite),
  **paired full 40-layer BF16 Path A (`verl @ 73b8661 + VeOmni @ 3336c403 + vLLM ea639809b +
  QW4-07`, `R3`, `SwapAdamW`) 1-step GRPO on `aic-n06` 4 × H20** (`KV_FP4=on`: `EXIT_CODE=0`,
  `175.91 s`, `7289` mismatches, `rollout_corr/k3_kl=1.1175`; `KV_FP4=off`: `EXIT_CODE=0`,
  `302.86 s`, `7417` mismatches, `rollout_corr/k3_kl=1.2993`, `81.18 GiB` allocated on both — see
  `reports/experiments/qwen4-e2e-cuda-bf16-h20.md`), and A/B contract harness unit tests.
- **Merged upstream contracts wired into `harness.py` (rebased onto `7d2e38e7`):**
  - `#1246` (`QW4-07`): imports canonical `DEFAULT_KV_RECIPE_ID = "e4m3-per16/vllm-90d317c0"`
    (unbuilt-`_C` fallback bug fixed in `#1693`).
  - `#1136` (`QW4-53`): `evaluate_strict_gate_with_qw4_53()` delegates to
    `rl_engine.validation.models.qwen4_strict_logp_gate.evaluate_qwen4_strict_logp_gate`.
  - `#1120` (`QW4-65`): `compare_with_qw4_65()` delegates to `benchmarks.e2e.qwen4_perf.compare`.
  - `#1119` (`QW4-54`): merged on `test-qwen4-35b-a3b` (sync / R3 + QSA replay).
- **Pending / Notes:** vLLM `0.35.0rc1` intentionally disables `VLLM_BATCH_INVARIANT=1` for
  dilated `PLE_SHORT_CONV_ATTN`, which is separate from `#1121`'s
  `RL_KERNEL_QWEN4_ROLLOUT=strict` end-to-end parity setting. Reference 8-GPU 10/200-step Path A
  and Path B strict zero-mismatch A/B GRPO runs remain pending (`QW4-50`, `#1121`).
