# Muse-Glimmer zero-mismatch LoRA RL on Miles + strict SGLang: release v1

Status: RELEASE v1, 2026-12-25, 2x H100 box. Tag `release/muse-miles-v1` (local tag on this commit; `git show
release/muse-miles-v1` gives the commit, tree, contract ids and evidence paths). The final regression ran on
`12f668a1c` (Miles runs) and `22929ae54` (= 12f668a1c + the regenerated P14 reference: P14 bit check and the
`run_8x.sh --rehearsal-2x` runbook rehearsal); the tagged commit adds only this documentation on top of 22929ae54. Full report: `~/rlk-muse/out-release/REPORT.md`.

The 8x run (4 strict SGLang TP1 engines + TorchTitan FSDP2 DP4, plan item 23) has not run yet:
`scripts/miles_e2e_lora/run_8x.sh --variant 1.0`, then `--variant 1.5`, on the 8x box.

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
| Trainer cost (bwdperf track) | L16 standalone forward+backward 1.13x native at 383 tokens, 1.29x at 2.1k tokens (was 2.4x); forward at parity. 52L 383 tokens 769 -> 248 ms |
| Item 25: graph-safe strict decode (release default, `sglang_decode_graph_max_bs` 64) | graph == eager bitwise in all 17 probe groups (decode buckets b1..b64) on m10-L4 and m15-L4, at the graph track and again at the regression; adapter push under graphs 0/6805; stale-adapter NC caught (2042) |
| Item 25 speed vs native SGLang defaults (budget <= 1.10x) | **MISSED.** m10-L16, 1 H100: batch-1 decode 118.7 vs 135.9 tok/s (native 1.145x faster), concurrency-64 4907 vs 6513 tok/s (1.33x; 1.22x with chunked prefill 8192). Strict eager was 76.7 / 3492 |
| Miles step at L16, release head, 1 trainer GPU + 1 engine | m10 17.4-17.7 s, m15 17.7-18.2 s per steady step (M2: 32.2 / 33.2 s); rollout 3.6 s / 3.9-4.0 s; native rollout under the same strict flags (NC-B) 3.2 s, so strict rollout 1.12x, whole step at parity or better |
| Final regression (`12f668a1c`) | **PASS.** Miles 1+1, release default flags, gen 2 both sides: m10-L4 and m15-L4 2 steps 0 mismatches, k3 0, abs_diff/kl/ppo_kl 0, recount AGREE, every decode step a graph replay; NC-B PASS-AS-CONTROL; m10-L16 and m15-L16 3 steps 0 mismatches; P14 bit check PASS (121/121 digests equal on both cuts, reference regenerated at the release tree); runbook rehearsal (`run_8x.sh --rehearsal-2x`) PASS for 1.0 (preflight P01-P16 PASS, smoke 3 steps 0/49152, referees PASS) and PASS for 1.5 (preflight P01-P16 PASS, smoke 3 steps 0/49152, referees PASS); both on `22929ae54` |
| 8x final run | not run here; the user runs `run_8x.sh` on 8x H100 |

## Known gaps

- **TP-F / TP>1 not qualified.** Every Miles L2 entry point raises `TP>1 not yet qualified (milestone TP-F)`. Gate 7
  is recorded, and its SGLang/L1 TP2 == TP1 part reads pending (W10 not landed). The 8x run is TP1 by design (item 23).
- **M4 long context is not in v1.** A TP1 engine holds about two 128k sequences, so M4 needs TP-F. v1 is certified at
  seq/context 16384 for training. The SGLang context cap is 131072.
- **verl / vLLM:** out of scope for this release.
- **Item 25: graph-safe strict decode is in and is the default, but the 1.10x budget is missed.**
  - graph == eager bitwise per decode bucket: yes (b1..b64, both variants).
  - vs native SGLang defaults: 1.145x at batch 1, 1.33x at concurrency 64 (decode throughput, m10-L16, 1 H100).
  - The gap is GPU time: the deterministic gen-2 kernels and the second vocab-size LM-head pass
    (`MuseHead.selected_logprob` after sampling). The SGLang scheduler waits on the GPU 55% of its loop. Closing it
    needs kernel work.
  - Batches over 64 rows, prefill/mixed batches and the batch after an adapter layout change run eager (counted in the
    readback, bitwise equal). Eager decode: `--override '{"sglang_decode_graph_max_bs": 0}'`.
  - Full (non-LoRA) weight updates do not refresh the gen-2 packed weight copies (as before); the recipe is LoRA-only.
- **M3.0 (20 steps in one run, plus controls on it) was not done on 2x.** M3-lite ran 4 x 6 steps (1.0) and 4 + 6 + 6
  steps (1.5) as independent runs, because of the 15-min job cap and the lack of LoRA save at the pin. The 8x 1.0 run
  (21 trained / 20 judged steps) is the first 20-step single run.
- **Restore / radix cases.** RS / RS-NC (the first step after a restore) cannot run: Miles 95d7d277 asserts on `--save`
  with LoRA. Radix cache on/off stays disabled until RL-kernel allows radix (the strict flags disable it). "Base digests
  across memory-saver resumes" and "KV re-zero" are not exercised, because the colocated topology is refused.
- **Item 24 (sample from the reported projection) is deferred to L1.** The sampling-logits equality test passes, but
  the sampler uses a second projection.
- **FIX_REVIEW findings open:**
  - M-2 fixed: the item-27 guard is a position-aware digest over base and LoRA (`muse_strict.position_digest`), one
    Triton launch per layer (`position_digests`, bit-equal to the definition). m-1, m-2, n-1, n-2 fixed.
  - Open: m-4 (the trainer base digest is computed once, not per step), n-3, n-4.
- **The engine i == engine j probe (item 23, 8x only) is not built.** The verdict checks that the engines agree on
  structure (base weights, adapter, contract, layers), and each engine is compared bit for bit with the trainer on its
  own samples, so engine equality holds only indirectly.
- **Untested at 8x.** The 4-engine broadcast group (world 5) and the DP4 trainer are covered by the multi-GPU track on
  2 GPUs only. On the 8x box, `run_8x.sh` runs the L4-cut smoke on the full 8x layout first.
- **Performance.**
  - Decode is 1.145x / 1.33x slower than native SGLang defaults (item 25 above).
  - The strict SGLang weight load: L16 49.9 -> 25.9 s (native 3.5 s); 52L measured 97 s before the bwdperf fix
    (views check on the GPU now), ~20 s projected, not measured.
  - SGLang copies q|k|v|gate (~5.6 GiB at 52L).
  - Trainer forward+backward 1.13-1.29x native at L16 (a full weight transpose per LoRA backward remains). The 52L
    Miles step was not re-measured (M3-lite 93.5-102 s; projected ~55-60 s).
- **Bytes depend on the build environment.** One build (miles-env) must serve trainer and rollout. On a new box,
  preflight P14 compares the gen-2 digests with this box's before anything runs.
