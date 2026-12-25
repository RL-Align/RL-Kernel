# Muse-Glimmer zero-mismatch LoRA RL on Miles + strict SGLang: release v1 (DRAFT)

Status: DRAFT. Written 2026-12-25 on the 2x H100 box. The release regression fills in the fields marked PENDING:
the tag, item 25 and the final regression. Tag: `release/muse-miles-v1` (PENDING: the commit and tree of the tag).

## What is in

- **Zero-mismatch LoRA GRPO** for Muse-Glimmer-30B (1.0) and Muse-Glimmer-1.5-30B, text only, on Miles 95d7d277:
  - TorchTitan trainer (`rlk_muse_glimmer`, FSDP2);
  - strict SGLang TP1 rollout engines (sglang-miles 0a126aaf);
  - LoRA r32/a64 on `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`, fully qualified, never the attention
    output gate;
  - LoRA-only NCCL broadcast sync;
  - one optimizer update per rollout step.
- **The same numbers on both sides.** At every step, every sampled token's FP32 logprob from the rollout (Miles
  `rollout_log_probs`) is bitwise equal to the trainer's (Miles `log_probs`). Both come from the same L1 function,
  `MuseHead.selected_logprob`, through the same gen-2 strict kernels.
- **Gen 2 on both sides** (plan item 28): `RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1`, all 5 gen-2 ops + 3 overlay
  ops, and a deterministic cuBLASLt no-split-K trainer dX. Gen 1 remains only as the answer key in byte-identity gates.
- **A gate on every step**:
  - int32-view mismatches == 0, with position 0 skipped and equal compared-token counts;
  - exact FP64 k3 == 0;
  - Miles abs_diff, kl and ppo_kl == 0;
  - adapter slot == streamed == export;
  - one gen-2 contract id on every marker, `fallback_free` readback, forward-to-backward weight identity and one
    update per step;
  - a clean SGLang views-vs-checkpoint report and the offline recount.

  Negative controls NC-A, NC-B and NC-C prove the gate flips.
- **The 8x final-run runbook** (plan item 23): `scripts/miles_e2e_lora/run_8x.sh` runs preflight (P01-P16, refuses on
  any failure), then a smoke on the L4 cut, the main run, the gate report and the verdict. The config is
  `configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml`: 4 strict SGLang TP1 engines on GPUs 4-7
  and a TorchTitan FSDP2 DP4 trainer on GPUs 0-3, seq 16384, the selected prompt sets at n=8, and the correctness
  reward.
- **Fail closed.** No silent native fallback. Unknown config keys, flags or env switches, TP>1, colocate, `--save`, a
  dirty or unpinned checkout, op subsets and missing evidence are all refused. See
  `docs/integrations/orchestrators/miles/muse-glimmer.md` section 6.

## Contract ids

- L1 gen-2 strict contract (C2), the same on every gated run since M1:
  `muse_glimmer.gen2.{gateup@a82935e78, lora@73bd38171, qkvg@b4f16ea2c, resf1@6e10bd8ef, seg8@430612656}`
  + `muse_glimmer.head.selected_logprob[cuda]` + `muse_glimmer.l1[cuda]` + `muse_glimmer.lora.muse-lora-v1`
  + `gen2.lora.seg8_lora_fp32_sm90.v1` + `muse_overlay.{gated_attn@6ceb637ed, lmhead_logp@9f52c6809, res_f1@6e10bd8ef}`.
  The full string is in `docs/validation/muse-glimmer-miles-sglang.md` and in every `verdict.json`.
- Dense arithmetic `seg8_fp32_sm90.v1`; trainer dX `rlkernel.det_gemm.cublaslt_nosplitk.v1`.
- Schemas: `rlk.muse.strict_marker.v1`, `rlk.muse.forward_evidence.v1`, `rlk.muse.miles_gate.v1`.
- The env names and the 8x layout keys are in `~/rlk-muse/miles/CONTRACTS.md`, sections Track M, "Fix round",
  "M2 evidence layout" and "Release 8x layout".

## Pins

| component | pin |
|---|---|
| Miles | `95d7d2776a342765ba2fa59a020f5cdb7417ad5b` (release/v0.2.1) |
| sglang-miles | `0a126aaf944d68baded99c1299d29327ca77eb9f` |
| torchtitan | `45e33cd413b64cb37a7840cfd3c9765d3c639ae1` |
| torch / CUDA | 2.15.0+cu134, nvcc 13.4 (CUDA_HOME shim), driver >= 580 |
| transformers / triton / ray | 5.19.0 / 3.9.0 / 2.58.2 |
| RL-Kernel `_C` | built in place, sm_90a only (`TORCH_CUDA_ARCH_LIST=9.0 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1`) |
| checkpoints | `~/models/Muse-Glimmer-30B` and `~/models/Muse-Glimmer-1.5-30B` (verify_checkpoint, 627 text tensors) |
| prompt sets | `data/m2-mix/selected-full/{m10,m15,both}` (train.parquet 110630c9 / d5b95fc9 / 1f50ef9a; train.jsonl sha256 pinned in `preflight.py`) |

## Evidence summary (2x H100; details and paths in `docs/validation/muse-glimmer-miles-sglang.md`)

| milestone | result |
|---|---|
| M0 (plumbing) | m10-L4 / m15-L4 PASS, 0 mismatches; NC-B PASS-AS-CONTROL |
| M1 (gen 2, L1/L4 cuts) | 1.0 green, 1.5 green. Miles 0/32768 and 0/32696; M1a 0/6805; M1b and M1c 0; NC-A/B/C PASS-AS-CONTROL; gate 7 pre-W10 green |
| M2 (L16, 10 judged steps per variant) | 1.0 and 1.5 pass: 0/179977 and 0/179532, nc_gate GATE PASS 10/10, NC-A/B/C PASS-AS-CONTROL |
| M3-lite (52 layers, seq 16384) | 1.0: 24 steps (4 runs, 20 judged), 0/387748. 1.5: 16 steps (13 judged), 0/262084. 52L controls PASS-AS-CONTROL |
| Rollout cost, strict vs native, same strict-v1 flags | L16 1.06-1.09x; 52L 0.94-1.01x per step (parity) |
| Trainer cost | forward 1.05x native, forward+backward 2.4x native (L16 standalone) |
| Item 25: graph-safe strict decode, vs native SGLang defaults (budget <= 1.10x end to end) | **PENDING**: graph == eager per bucket; measured ratio; gap if > 1.10x |
| Final regression at the tag | **PENDING** |
| 8x final run | not run here; the user runs `run_8x.sh` on 8x H100 |

## Known gaps

- **TP-F / TP>1 not qualified.** Every Miles L2 entry point raises `TP>1 not yet qualified (milestone TP-F)`. Gate 7
  is recorded, and its SGLang/L1 TP2 == TP1 part reads pending (W10 not landed). The 8x run is TP1 by design (item 23).
- **M4 long context is not in v1.** A TP1 engine holds about two 128k sequences, so M4 needs TP-F. v1 is certified at
  seq/context 16384 for training. The SGLang context cap is 131072.
- **verl / vLLM:** out of scope for this release.
- **Item 25: graph-safe strict decode.** PENDING, filled by the release regression:
  - graph == eager bitwise per decode bucket:
  - end-to-end ratio vs native SGLang defaults:
  - gap vs the 1.10x budget:
- **M3.0 (20 steps in one run, plus controls on it) was not done on 2x.** M3-lite ran 4 x 6 steps (1.0) and 4 + 6 + 6
  steps (1.5) as independent runs, because of the 15-min job cap and the lack of LoRA save at the pin. The 8x 1.0 run
  (21 trained / 20 judged steps) is the first 20-step single run.
- **Restore / radix cases.** RS / RS-NC (the first step after a restore) cannot run: Miles 95d7d277 asserts on `--save`
  with LoRA. Radix cache on/off stays disabled until RL-kernel allows radix (the strict flags disable it). "Base digests
  across memory-saver resumes" and "KV re-zero" are not exercised, because the colocated topology is refused.
- **Item 24 (sample from the reported projection) is deferred to L1.** The sampling-logits equality test passes, but
  the sampler uses a second projection.
- **FIX_REVIEW findings open:**
  - M-2: the item-27 checksum ignores position and does not cover LoRA. It matters for the DP4 trainer; see CONTRACTS
    "Release 8x layout" for the harden track's status.
  - m-1, m-2, m-4 and the nits.
- **The engine i == engine j probe (item 23, 8x only)** is owned by the harden track. See CONTRACTS "Release 8x layout"
  for its flag and status.
- **Untested at 8x.** The 4-engine broadcast group (world 5) and the DP4 trainer are covered by the multi-GPU track on
  2 GPUs only. On the 8x box, `run_8x.sh` runs the L4-cut smoke on the full 8x layout first.
- **Performance.**
  - The strict SGLang weight load takes ~97 s, against ~10 s native.
  - SGLang copies q|k|v|gate (~5.6 GiB at 52L).
  - The trainer forward+backward is 2.4x native (bwdperf track).
- **Bytes depend on the build environment.** One build (miles-env) must serve trainer and rollout. On a new box,
  preflight P14 compares the gen-2 digests with this box's before anything runs.
