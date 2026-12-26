# Strict Muse-Glimmer LoRA GRPO on Miles (track M: W6 + W8 + W9)

Pins: Miles 95d7d277, sglang-miles 0a126aaf, torchtitan 45e33cd4, torch 2.15.0+cu134 (`configs/hardware/muse_glimmer_miles_h100.json`).
Env: `tools/env/muse_miles_sglang_venv.sh` builds it; `source ~/rlk-muse/envs/miles-env/env.sh ~/rlk-muse/miles-env` uses it.

## One run

```
scripts/miles_e2e_lora/run.sh [--gpus 0,1] [--cap 900] -- \
  --config configs/integrations/orchestrators/miles/muse_glimmer_tp1_disagg.yaml \
  --model ~/rlk-muse/probes/phaseB/bcuts/m10-L16 --data ~/rlk-muse/data/m2-mix/selected-full/m10 \
  --reward-fn ~/rlk-muse/probes/m2/reward_fn.py:miles_reward --steps 10 --out <RUN> [--control nc-a|nc-b|nc-c]
```

What it does (`rl_engine/integrations/orchestrators/miles/muse_glimmer/launch.py run`):
1. stages the cut with its source checkpoint's tokenizer (`<RUN>/model`, symlinks);
2. exports the gated env on BOTH sides (`env.gated_env`): `RL_KERNEL_MUSE_STRICT=1`, `RL_KERNEL_MUSE_SGLANG_MODE=strict`,
   gen 2 `RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1 [+GEN2_OPS]`, `CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8`,
   `SGLANG_EXTERNAL_MODEL_PACKAGE`, gate/readback dirs, `PYTHONPATH=<bootstrap>:<repo>:<reward dir>`;
3. starts a private Ray head (own temp dir, stopped by match; the Miles legacy launcher's box-wide `pkill` is not used);
4. runs Miles' synchronous `train.py` with the recipe argv (`muse_glimmer/recipe.py`): TorchTitan `rlk_muse_glimmer`, TP1,
   one optimizer update per rollout step, `--get-mismatch-metrics --custom-tis-function-path ...miles.gate.exact_gate`,
   strict-v1 SGLang flags, disaggregated `--update-weight-transfer-mode broadcast` (or `--colocate --lora-base-cpu-backup`);
5. writes `<RUN>/verdict.json`, `bundle_gate.jsonl`, `bundle_gate.rc` (the `probes/m2/m2_controls.sh` contract).

The bootstrap (`bootstrap/sitecustomize.py`) applies hooks H1-H6 (`hooks.py`) in every process; each hook checks its Miles file's
sha256 (`pins.py`) first. A bootstrap error ends the interpreter (exit 78).

## Gate (every step)
- in-loop: int32-view mismatches == 0, nonfinite == 0, exact FP64 k3 == 0.0, compared tokens > 0 (`gate.py`, `gate/gate-rank<r>.jsonl`);
  `RL_KERNEL_MUSE_GATE_MODE=enforce` raises at the first failing microbatch (stops the job);
- Miles `train/train_rollout_logprob_abs_diff == 0.0`, `train/train_rollout_kl == 0.0` (`MILES_CI_GATE_RECORD_DIR=<RUN>/ci`);
- markers: one contract id on every rank of both sides, strict classes only, TP 1;
- adapter ack: SGLang slot sha256 == streamed sha256 == trainer BF16 export sha256 (H4), install by install;
- offline recount: `python -m rl_engine.validation.models.muse_glimmer.miles_run_report --run <RUN>` must AGREE.

Controls: `--control nc-a` (skip adapter sync), `nc-b` (passthrough rollout), `nc-c` (selftest k flips); each must read
`PASS-AS-CONTROL`; a control that passes reads `BROKEN-GATE`.

`--no-gen2` exists only for development on bundle0's L1 (no gen-2 switch); such a run records `gated_gen2: false` and is never a
gated run (plan item 28). `--passthrough` = strict trainer + native rollout (plumbing / NC-B without the control label).

## Tests
- CPU: `$PY -m pytest -q tests/integrations/orchestrators/miles/` (stubs; seconds).
- Real pinned Miles (miles-env): `$PY -m pytest -q tests/integrations/orchestrators/miles/contract_miles.py` (golden argv through the
  real parser, pins, hooks applied, refusals).
