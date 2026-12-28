# Muse-Glimmer zero-mismatch LoRA GRPO on Miles + strict SGLang (release v1)

This integration runs GRPO with LoRA on Muse-Glimmer-30B (1.0) and Muse-Glimmer-1.5-30B (1.5), text only. The
trainer is Miles with the TorchTitan backend, and rollout is SGLang. At every step, the FP32 logprob of every sampled
token must be bitwise equal between rollout and trainer. Scope of v1: Miles + SGLang at TP1. The verl / vLLM path is
not part of this release.

- Plan: `inbox/miles-spec/plan.md`. Section 0.1 items 1-28 are binding. Item 23 is the deployment, item 25 is
  graph-safe decode, item 27 is the gate matrix, and item 28 is gen 2.
- Cross-track contracts: `~/rlk-muse/miles/CONTRACTS.md`.
- Evidence index: [`docs/validation/muse-glimmer-miles-sglang.md`](../../../validation/muse-glimmer-miles-sglang.md).
- Release notes: [`docs/releases/muse-glimmer-miles-v1.md`](../../../releases/muse-glimmer-miles-v1.md).

## 1. Architecture

```
            Miles 95d7d277 train.py (synchronous GRPO, private Ray head per run)
            |                                                     |
 TorchTitan trainer (FSDP2, TP1)                       SGLang engines (TP1, one per GPU)
 model name rlk_muse_glimmer                           SGLANG_EXTERNAL_MODEL_PACKAGE =
 rl_engine/integrations/engines/train/                 rl_engine.integrations.engines.rollout.sglang.models
   torchtitan/models/muse_glimmer                      (strict subclass of MuseGlimmerFor{CausalLM,ConditionalGeneration})
            |  forward_train -> final hidden                      |  forward_paged over zero-copy views of SGLang's
            |  -> MuseHead.selected_logprob (FP32)                |  weights + KV pool -> MuseHead.selected_logprob (FP32)
            +------------------- L1 strict Muse model (rl_engine/models/muse_glimmer) -----------------+
                                 gen-2 kernels on both sides (RL_KERNEL_MUSE_GEN2=1)
 LoRA r32/a64: Miles/TorchTitan own the parameters, AdamW and the PEFT export; the BF16 adapter is broadcast
 (NCCL, trainer rank 0 -> every engine) and installed into L1 strict slots. The L1 strict LoRA op does the
 arithmetic on both sides.
 Gate (every microbatch, Miles custom TIS hook): int32 view of trainer vs rollout FP32 logprobs == 0 mismatches.
```

Pieces and owners (module paths in this tree):

| piece | path | what it does |
|---|---|---|
| L1 strict model | `rl_engine/models/muse_glimmer/` (`model.py`, `paged.py`, `head.py`, `lora.py`, `serving.py`, `gen2.py`, `gen2_lora.py`, `overlay.py`) | The one numeric implementation both sides call. `MuseHead.selected_logprob` produces every reported logprob. |
| SGLang strict package (track S) | `rl_engine/integrations/engines/rollout/sglang/` | Admission refusals, server-arg guards, a bitwise weight-view check against the checkpoint at load, the strict LoRA intercept (it installs the streamed bytes into L1 slots), per-forward readback and the strict marker. |
| TorchTitan package (track T) | `rl_engine/integrations/engines/train/torchtitan/models/muse_glimmer/` | Unfused q/k/v/o and gate/up/down, one LoRA A/B pair per HF projection, a BF16 frozen base, FP32 LoRA masters, readback, the marker and the item-27 weight checksum. |
| Miles bootstrap (track M) | `rl_engine/integrations/orchestrators/miles/bootstrap/sitecustomize.py`, `hooks.py`, `pins.py`, `env.py` | Hooks H1-H6. Each one checks the sha256 of its Miles target file first (`pins.FILES`). A bootstrap error ends the interpreter with exit 78. |
| Gate | `rl_engine/integrations/orchestrators/miles/gate.py` (`exact_gate`), `rl_engine/integrations/common/logprob_gate.py` | Counts int32-view mismatches with position 0 skipped, computes exact FP64 k3, and checks the in-loop adapter ack. |
| Launcher + verdict | `rl_engine/integrations/orchestrators/miles/muse_glimmer/{launch,recipe,m2_layout}.py` | Runs `plan`, `preflight`, `run` and `report`. The recipe has a closed key set. The verdict is `PASS` / `PASS-AS-CONTROL` / `FAIL` / `BROKEN-GATE` / `DEV-PASS`. |
| Runbooks | `scripts/miles_e2e_lora/{run.sh,run_8x.sh,preflight.sh,preflight.py}` | `run.sh` runs one gated run on the 2x box queue. `run_8x.sh` is the release 8x run. |
| Configs | `configs/integrations/orchestrators/miles/muse_glimmer_{tp1_disagg,tp1_colocate,8x_tp1x4_fsdp4}.yaml` | `tp1_disagg` is the M1/M2/M3-lite recipe. `8x_tp1x4_fsdp4` is the release run. `tp1_colocate` is refused by the launcher. |

Hooks (plan 6.4):
- **H1** puts the Muse TorchTitan package on Miles' `_MODEL_PACKAGE_ROOTS`.
- **H2** widens Miles' qwen3-only LoRA check for `rlk_muse_glimmer` only. **H2b** exposes `tie_word_embeddings=False` on
  the top-level config.
- **H3** forwards `RL_KERNEL_*`, `SGLANG_EXTERNAL_MODEL_PACKAGE` and `CUBLAS*` into the Ray runtime env.
- **H4** makes `hf_adapter_weights` yield BF16 and records the trainer adapter digest.
- **H5** re-points response-layout scoring to `model.lm_head(rows, targets)` = `MuseHead.selected_logprob`.
- **H6** publishes the rollout id to the gate and writes the backward-kernel record.

## 2. Pins and environment

- Miles `95d7d2776a342765ba2fa59a020f5cdb7417ad5b` (`~/rlk-muse/miles-v021`).
- sglang-miles `0a126aaf944d68baded99c1299d29327ca77eb9f` (`~/rlk-muse/miles-env/src/sglang-miles`).
- torchtitan `45e33cd413b64cb37a7840cfd3c9765d3c639ae1`.
- torch `2.15.0+cu134`, transformers 5.19.0, triton 3.9.0, ray 2.58.2.
- Sources: `rl_engine/integrations/orchestrators/miles/pins.py` and `configs/hardware/muse_glimmer_miles_{h100,b200}.json`.
  Never modify the pinned sources. The launcher refuses a Miles checkout with tracked modifications, and P07 refuses
  SGLang and TorchTitan checkouts with them.

Environment:
- `source ~/rlk-muse/envs/miles-env/env.sh ~/rlk-muse/miles-env`. This sets the CUDA 13.4 shim as `CUDA_HOME`, the venv
  `bin` first on `PATH`, `SGLANG_RUST_BUILD_MODE=never`, `PIP_CONSTRAINT`, HF offline and `PY`.
- Build `_C` in place, for sm_90a only (about 1 min):

```
cd <tree> && CXX=~/rlk-muse/envs/miles-env/cxx20-wrap/g++ TORCH_CUDA_ARCH_LIST=9.0 KERNEL_ALIGN_FORCE_SM90=1 \
  KERNEL_ALIGN_DET_GEMM_SM90=1 $PY setup.py build_ext --inplace
```

  On B200 the switches are `TORCH_CUDA_ARCH_LIST=10.0 KERNEL_ALIGN_SM100=1` instead (sm_100a only; the SM90 switches
  must be unset). The kernels then follow [`seg8_fp32_sm100.v1`](../../../contracts/seg8-fp32-sm100.md). On such a build
  the launcher adds `--sglang-disable-flashinfer-autotune` to the strict server, and the server refuses to start without
  it.

  On the 2x box this goes through `gpu_run.sh any1 1800`, since builds are exempt from the lock.
- Never use `python -I` together with `PYTHONPATH` (plan item 15). Use `-s`.

The launcher exports the gated environment on both sides (`env.gated_env`). The trainer actors get it through
`--train-env-vars`, and the engines through the private Ray head, which is started after the export:

| variable | value | meaning |
|---|---|---|
| `RL_KERNEL_MUSE_STRICT` | `1` | master switch (nothing is patched without it) |
| `RL_KERNEL_MUSE_SGLANG_MODE` | `strict` (`passthrough` = NC-B) | strict SGLang class |
| `RL_KERNEL_MUSE_OVERLAY`, `RL_KERNEL_MUSE_GEN2` | `1`, `1` | gen 2 on both sides (item 28); the `*_OPS` subsets are refused |
| `CUBLASLT_WORKSPACE_SIZE`, `CUBLAS_WORKSPACE_CONFIG` | `1`, `:16:8` | deterministic cuBLASLt no-split-K trainer dX (`rlkernel.det_gemm.cublaslt_nosplitk.v1`) |
| `RL_KERNEL_MUSE_GATE_MODE` | `enforce` (controls: `observe`) | raise at the first failing microbatch |
| `RL_KERNEL_MUSE_GATE_DIR`, `_READBACK_DIR`, `_M2_DIR` | `<run>/gate`, `<run>/readback`, `<run>` | evidence |
| `RL_KERNEL_MUSE_SGLANG_VERIFY_WEIGHTS`, `_SGLANG_CHECK_SLOTS` | `<model dir>`, `1` | bitwise views-vs-checkpoint check at load; KV slot checks |
| `TORCH_DIST_USE_NCCL2` | `0` | stock NCCL on the trainer too (torch 2.15's nccl2 breaks Miles' broadcast group) |
| `TRITON_DEFAULT_FP_FUSION` | `1` | pinned Triton FP fusion |
| `SGLANG_EXTERNAL_MODEL_PACKAGE` | `rl_engine.integrations.engines.rollout.sglang.models` | the strict package; the bootstrap raises if it is missing |

## 3. How to run

All commands run from the release tree with the miles-env sourced. On the 2x box every GPU job goes through
`~/rlk-muse/kernels/gpu_run.sh` (`run.sh` does that itself).

### M0 / M1: Miles 2-step GRPO on a 4-layer cut (TorchTitan on GPU0, one strict engine on GPU1)

```
scripts/miles_e2e_lora/run.sh --gpus 0,1 --cap 900 -- \
  --config configs/integrations/orchestrators/miles/muse_glimmer_tp1_disagg.yaml \
  --model ~/rlk-muse/probes/phaseB/bcuts/m10-L4 --data ~/rlk-muse/data/m2-mix/selected-full/m10 \
  --reward-fn ~/rlk-muse/probes/m2/reward_fn.py:miles_reward --steps 2 --out <RUN> [--control nc-a|nc-b|nc-c]
```

Use `m15-L4` with `selected-full/m15` for 1.5. The M1 probe rungs run without Miles:
- **M1a / M1b**, strict SGLang vs the L1 reference: `$PY tools/validation/models/museglimmer_sglang_strict_check.py job
  --cut <cut> --mode strict --out <dir> [--lora-session]`, inside one `gpu_run.sh --priority 0,1 900` job.
- **M1c**, TorchTitan standalone: `tools/validation/models/muse_glimmer_titan_check.py --rungs load,score,lora,backward,perf`.
- **Gate 7 pre-W10**: `probes/tpgate/gate7.sh --pre-w10` on a clean worktree.

### M2: 16-layer cuts, 10 judged steps + NC-A/B/C

```
scripts/miles_e2e_lora/run.sh -- --config configs/integrations/orchestrators/miles/muse_glimmer_tp1_disagg.yaml \
  --model ~/rlk-muse/probes/phaseB/bcuts/m10-L16 --data ~/rlk-muse/data/m2-mix/probe256-trainer \
  --reward-fn ~/rlk-muse/probes/m2/reward_fn.py:miles_reward --steps 11 --out <RUN> [--control nc-a|nc-b|nc-c]
```

Then run the referees: `~/rlk-muse/out-m2/m2_post.sh <tag>`. That is `m2_layout bridge`, `probes/m2/m2_step_report.py`,
`probes/m2/nc_gate.py gate|control` and `m2_layout offline-ncc`.

### M3(-lite): full 52 layers, TP1, 2 GPUs

Use the M2 recipe with these extra arguments:

```
--override '{"seq_length":16384,"sglang_context_length":16384,"sglang_mem_fraction_static":0.85,"titan_model_flavor":"full52"}' \
--model ~/models/Muse-Glimmer-30B --steps 6
```

Use `~/models/Muse-Glimmer-1.5-30B` for 1.5. The referee is `~/rlk-muse/out-m3lite/post.sh <tag>`. A 15-min job holds
about 6 steps (load ~200 s + ~97 s/step). M3.0, 20 steps in one run, needs a ~40-min cap (section 7).

### The 8x run (release v1; plan item 23)

The layout is 4 strict SGLang TP1 engines on GPUs 4-7 and a TorchTitan FSDP2 DP4 trainer on GPUs 0-3. One command
does everything:

```
scripts/miles_e2e_lora/run_8x.sh --variant 1.0            # 21 trained / 20 judged steps
scripts/miles_e2e_lora/run_8x.sh --variant 1.5            # 6 trained / 5 judged steps
scripts/miles_e2e_lora/run_8x.sh --variant 1.0 --dry-run  # preflight (hardware checks skipped) + the full Miles argv
```

It runs four stages, in order:
1. **Preflight** (`scripts/miles_e2e_lora/preflight.sh`, checks P01-P16 below). Any FAIL refuses the run with exit 2,
   and nothing is launched.
2. **Smoke.** The same 8x layout, gate and referees on the variant's 4-layer cut. It uses the M2 sizes: seq 2048,
   response 256, `probe256-trainer`, and the `m2_dense` reward, because a cut emits no correct answers. It runs 3 steps
   and must PASS before the main run starts. `--no-smoke` skips it and `--smoke-only` stops after it.
3. **Main run.**
   - Config: `configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml`.
   - Checkpoint: the full checkpoint of the variant.
   - Prompts: the selected set `data/m2-mix/selected-full/<m10|m15>` (0 < pass rate < 1 at n=8; plan item 19).
   - Reward: correctness, from `probes/m2/m2_rewards.py:miles_reward` with `M2_REWARD=correct`. These are verl's GSM8K
     strict `#### n` and MATH last-`\boxed{}` scorers, on the response re-decoded with `skip_special_tokens`.
   - Sizes: seq 16384, response 512 (the selection's setting), 8 prompts x n=8 = 64 = the global batch, so one optimizer
     update per rollout step. LoRA r32/a64 on the 7 fully qualified targets.
4. **Gate report and verdict.**
   - The launcher verdict, with `gated_gen2` read from the markers and the offline recount AGREE.
   - `m2_layout bridge`, then `m2_step_report` (`--world-size 4`), `nc_gate gate` (`--world-size 4`) and offline NC-C.
   - The result is `<out>/RELEASE_VERDICT.json` and `RELEASE RUN VERDICT: PASS|FAIL`. The exit code is 0 only on PASS.

Options:
- `--steps N`, `--model DIR`, `--data-set m10|m15|both`, `--out DIR` (default `~/rlk-muse/out-8x/<tag>-<UTC>`).
- `--control nc-a|nc-b|nc-c`: the expected verdict becomes PASS-AS-CONTROL.
- `--cap S`: default 900 + 180 x steps.
- `--queue auto|gpu_run|none`: `auto` uses `~/rlk-muse/kernels/gpu_run.sh` when present.
- `--no-hash-shards` and `--bitcheck always|sku`.
- `--rehearsal-2x`: exercises the runbook itself on the 2x box (preflight `--layout 2x`, trainer GPU0 + one strict
  engine GPU1, the smoke stage only, referees at world size 1). It is never the release run.

Outputs: `<out>/{preflight,smoke,main}/`. Each run dir holds `run.json`, `verdict.json`, `bundle_gate.jsonl`, `gate/`,
`readback/`, `weight_identity/`, `adapters/`, `dump/`, `m2/`, `step_report.*`, `gate.log`, `judge.json` and `train.log`.
The top level also holds `run_8x.log` and `RELEASE_VERDICT.json`.

#### Preflight checks (`preflight.sh --out DIR [--variant 1.0|1.5|both] [--dry-run]`)

| id | check | refuses when |
|---|---|---|
| P01 | GPUs (nvidia-smi) | not 8 GPUs, mixed SKUs, < 79 GiB, driver < 580, or not H100 (compute capability 9.0) or B200 (10.0). The capability selects the evidence box of P03, P07, P09 and P14 |
| P02 | GPUs idle | any compute process on any GPU |
| P03 | SKU vs the evidence box (H100 80GB HBM3, 132 SMs, cc 9.0; or B200, 148 SMs, cc 10.0) | never; a new SKU makes P14 mandatory |
| P04 | topology | never (records `nvidia-smi topo -m`) |
| P05 | host RAM | MemTotal < 256 GiB or MemAvailable < 200 GiB (WARN below 600 GiB) |
| P06 | disk | < 50 GB free under `--out` (WARN below 150 GB; a 21-step 52L run writes ~8 GB, mostly adapters) |
| P07 | env pins | torch / transformers / triton / ray versions differ from the hardware manifest; sglang, torchtitan or Miles are off their pin or have tracked modifications; CUDA_HOME is not the nvcc 13.4 shim; `SGLANG_RUST_BUILD_MODE != never`; HF not offline; `RAY_ADDRESS` set |
| P08 | release tree | tracked modifications (every marker would read `+dirty`) |
| P09 | `_C` of this tree | missing; does not import from this tree; `det_gemm_sm90_compiled()` false; an `*sm90*` entry point that the strict model or the CUDA backends call is missing. On B200: not a `KERNEL_ALIGN_SM100=1` build, or an `*sm100*` entry point is missing |
| P10 | checkpoints | missing; `verify_checkpoint` (pinned config/index, sizes, all shard sha256 unless `--no-hash-shards`) or the prompt identity fails; wrong variant |
| P11 | launcher plan + preflight of the 8x config | gen 2 not on both sides, an op subset set, CUBLAS env missing, not 4 x TP1 + DP4, seq != 16384, not one update per step, LoRA not r32/a64 on the 7 targets, gate hook missing, colocate; also any `launch preflight` refusal. The decode CUDA graph state (item 25) is recorded |
| P12 | layer cuts | the L4 cuts (smoke + bit check) missing or without tool provenance (L1/L16 recorded) |
| P13 | gate 7 | the pre-W10 result cannot be recorded at this tree (`gate7_status.py record-8x`); the state itself is record only |
| P14 | gen-2 bit check (`probes/gen2all/g2_gate.py` E,B,C on m10-L4 + m15-L4, one GPU, ~45 s) | self-consistency fails, or any digest differs from `docs/validation/muse-glimmer-miles-sglang/bitcheck-ref/` (H100) or `bitcheck-ref-b200/` (B200). `--bitcheck sku` runs it only on a new SKU; skipping it on a new SKU refuses |
| P15 | data + reward | the selected set's sha256 differs from the pin; the correctness reward does not score a right / wrong GSM8K and MATH answer 1 / 0 through the tokenizer path |
| P16 | tools | `probes/m2/{m2_step_report,nc_gate,m2_rewards,reward_fn}.py`, `probes/gen2all/g2_gate.py`, `probes/tpgate/gate7_status.py` or the verl scorer files are missing |

On a new box, copy these from the 2x box export before the first run: `envs/`, `miles-env` (restore with
`envs/miles-env/restore.sh`), `miles-v021`, the release tree, `models/`, `data/m2-mix/`, `probes/{m2,gen2all,tpgate,phaseB/bcuts}`,
`verl/verl/utils/reward_score/` and `out-gate7` or `out-release/gate7`.

## 4. Gates and negative controls

Every step of a gated run has to show all of the following. Missing evidence fails the run.

1. **Bits.** `trainer_fp32.view(int32) == rollout_fp32.view(int32)` on every loss-mask token. Prompt position 0 is
   skipped, and only that position (item 16). The summed mismatch count is 0, and the compared-token count equals the
   sum of response lengths and is > 0.
2. **Finite.** 0 non-finite values on either side.
3. **Exact KL.** FP64 k3 = mean(expm1(d) - d) == 0.0. k3 is evidence, not the criterion (item 22). Miles
   `train/train_rollout_logprob_abs_diff == 0`, `train/train_rollout_kl == 0` and `train/ppo_kl == 0` on each step.
4. **Readback.** Every SGLang strict forward and every trainer forward is `fallback_free` with the expected layer count,
   one kernel set and one base digest on both sides, and 0 fixed-leaf calls under gen 2.
5. **Adapter ack.** The SGLang slot sha256 == the streamed sha256 == the trainer's BF16 export sha256, install by
   install. The rollout's adapter for step k is the export after step k-1 (item 18).
6. **Markers.** One `RLK strict MuseGlimmer contract=... tree=... variant=... tp=r/w` per rank on both sides, with one
   contract id across the run that names every gen-2 and overlay op, one clean tree, the cut's variant and TP 1.
7. **Plan items 26-27.** One optimizer update per rollout step (`one_update`). Forward-to-backward weight identity
   (`fwd_bwd`, `weight_identity/rank<r>.jsonl`). Item-28 backward kernels, with no gen-1 fixed-leaf backward.
8. **SGLang load.** The bitwise views-vs-checkpoint report is clean: all tensors checked, none mismatched, padding rows
   zero.
9. **Offline recount** (`miles_run_report`) AGREEs with the in-loop records call by call.
10. **8x only (item 23).** Engine i == engine j on a shared probe batch, before step 1 and after every sync. **Not
    built in v1 and not judged.** The verdict checks only that the engines agree on structure (base weights, adapter,
    contract, layers). Each engine is compared bitwise with the trainer on its own samples, so equality between engines
    holds only indirectly. See CONTRACTS "Release 8x layout".

Verdict statuses (`launch report`):
- `PASS`: gated gen 2 taken from the markers, and every gate passed.
- `DEV-PASS`: the same without gen 2 (rc 1). This is never a release result.
- `FAIL`.
- `PASS-AS-CONTROL` / `DEV-PASS-AS-CONTROL`: the full control signature was seen.
- `BROKEN-GATE`: a control whose gate passed.

Negative controls (plan item 21). Each runs on its own, and each must read PASS-AS-CONTROL:

| control | switch | expected signature |
|---|---|---|
| NC-A | `--control nc-a` (`RL_KERNEL_MUSE_SKIP_ADAPTER_SYNC=1`) | step 0 matches; from the first step whose export changed, the sync check fails and mismatches > 0 (k* = 2 with `m2_dense`); grad_norm > 0 at step 0 |
| NC-B | `--control nc-b` (`RL_KERNEL_MUSE_SGLANG_MODE=passthrough`) | the rollout marker reads native and mismatches > 0 at step 1 under concurrency > 1 |
| NC-C | `--control nc-c` (`RL_KERNEL_MUSE_GATE_SELFTEST=k`, k = 8 per microbatch) | exactly the flipped positions mismatch, never position 0, and k3 > 0 |

## 5. Contract ids

| id | where |
|---|---|
| L1 gen-2 strict contract: `muse_glimmer.gen2.gateup[rlkernel.gemm.seg8_gateup_swiglu_sm90.v1@a82935e78]+muse_glimmer.gen2.lora[rlkernel.gemm.seg8_lora_fp32_sm90.v1@73bd38171]+muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm90.v1@b4f16ea2c]+muse_glimmer.gen2.resf1[rlkernel.muse.res_f1.f1_consumer.v1:rl_engine._C.seg8_res_f1_persist_sm90:seg8_res_f1_persist_kernel<P=0>@6e10bd8ef]+muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]+muse_glimmer.head.selected_logprob[cuda]+muse_glimmer.l1[cuda]+muse_glimmer.lora.muse-lora-v1+gen2.lora.seg8_lora_fp32_sm90.v1+muse_overlay.gated_attn@6ceb637ed{...}+muse_overlay.lmhead_logp@9f52c6809{...}+muse_overlay.res_f1@6e10bd8ef{no_grad}[...]` | Read from the L1 kernel_ids on every marker, never a literal. M1, M2 and M3-lite all show this same string; the full text is in each `verdict.json` under `markers.contract` |
| the same on a B200 build: `+gen2.sm100.<ops>`, kernel ids `rlkernel.gemm.seg8_*_sm100.v1` with the digest of the SM100 sources | [`seg8-fp32-sm100.md`](../../../contracts/seg8-fp32-sm100.md) |
| gen-2 dense arithmetic `seg8_fp32_sm90.v1` (8 K-segments, a wgmma FP32 chain per segment, a balanced FP32 tree) | plan item 28 |
| trainer dX `rlkernel.det_gemm.cublaslt_nosplitk.v1` + `rl_engine._C.fused_add_norm_backward` | the backward record `readback/trainer-bwd-rank<r>.jsonl` |
| marker schema `rlk.muse.strict_marker.v1`; evidence `rlk.muse.forward_evidence.v1`; gate record `rlk.muse.miles_gate.v1` | CONTRACTS Track M |
| base digest `base_sha256` (sha256 over `"{hf_name}:{tensor_digest:016x}\n"`, int16-view position-weighted sum) | CONTRACTS "Fix round" |
| release 8x layout (config keys, flags) | CONTRACTS "Release 8x layout" |

## 6. Fail-closed behaviour

Nothing falls back silently. Each of the following stops the run, or makes the verdict FAIL:
- **SGLang package.** A missing or broken strict package raises at bootstrap. SGLang itself would only log the error and
  load the native class.
- **Pinned files.** A hooked Miles file whose sha256 is not the pinned one, or an unpinned SGLang api surface, is
  refused.
- **Tensor parallelism.** TP>1 at any Miles L2 entry point raises `TP>1 not yet qualified (milestone TP-F)` before
  weights load.
- **Launcher refusals.** An unknown YAML key, an unknown flag, `topology: colocate`, `--save`, M2 arguments that differ
  from the recipe, an unknown or conflicting inherited `RL_KERNEL_MUSE_*`, `RAY_ADDRESS`, or a dirty Miles checkout.
- **LoRA targets.** A target that is not fully qualified, including a bare `gate_proj`, which would hit the attention
  output gate (item 4).
- **Gen 2.** `RL_KERNEL_MUSE_GEN2=1` without every gen-2 and overlay op in the contract. Op subsets are refused, and a
  gen-1 fixed-leaf call under gen 2 raises.
- **Admission.** Requests SGLang cannot serve strictly are refused: top-logprobs, token-id logprobs, sampling masks, a
  greedy request other than the health probe, a no-adapter request on a LoRA server, T != 1 or top-p/top-k, and
  context above 131072.
- **Trainer.** Entropy in a loss, or a non-BF16 base.
- **Gate.** In enforce mode the first failing microbatch raises. Missing gate records, markers, readback, adapter
  evidence, run.json `train_rc` or SGLang's views report make the verdict FAIL.
- **Runbook.** `run_8x.sh` refuses on any preflight FAIL and does not start the main run after a failed smoke.

## 7. Known limits (v1)

- **TP>1 (TP-F, W10) is not qualified.** Engines and trainer arithmetic are TP1. Gate 7 is recorded but does not block
  the TP1 run. Long context (M4, 128k) needs TP>1, because a TP1 engine holds about two 128k sequences.
- **verl / vLLM are not part of this release.**
- **Graph-safe strict decode (item 25)** is the default (P11 reads ON). Decode is 1.145x (batch 1) / 1.33x
  (concurrency 64) slower than native SGLang defaults: the 1.10x budget is missed (release notes).
- **M3.0 (20 steps in one 2x run, plus controls on it) was not done on 2x.** M3-lite instead ran 4 x 6 steps (1.0) and
  4 + 6 + 6 steps (1.5), with the controls in separate runs. The 8x 1.0 run (21 trained / 20 judged) covers the
  20-steps-in-one-run shape.
- **No LoRA checkpoint save or restore.** Miles 95d7d277 asserts on `--save` with LoRA, so the restore cases RS / RS-NC
  and resume cannot run at the pin. The radix-cache on/off case stays disabled until RL-kernel allows radix.
- **Colocated topology is refused** (no memory-saver safeguards). The 8x run is disaggregated.
- **Item 24 (sample from the reported projection) is deferred to L1.** The sampler logits come from a second projection
  of the same head. The mismatch gate cannot see that off-policy gap. SM100 builds have no such gap: they sample from
  the projection the reported logprob comes from ([contract](../../../contracts/seg8-fp32-sm100.md)).
- **Item-27 weight checksum (FIX_REVIEW M-2)** is fixed: a position-aware digest over base and LoRA, one Triton
  launch per layer. The engine i == engine j probe (item 23) is not built (release notes).
- **Trainer forward+backward** is 1.13-1.29x native at L16 (was 2.4x before the bwdperf work). The strict SGLang
  weight load is 25.9 s at L16 (native 3.5 s); at 52L it was 97 s before the views check moved to the GPU (~20 s
  projected, not measured). SGLang still copies q|k|v|gate (~5.6 GiB at 52L).
- **Trainer FP64 relative Frobenius 0.020 > the M1c tool's 1e-2** (non-bitwise heuristic). The grads are byte-identical
  run to run.
- **Bytes differ across environments.** venv-t37 and miles-env give different bytes for gen 1 and gen 2 alike, so
  trainer and rollout must use one build (miles-env).
