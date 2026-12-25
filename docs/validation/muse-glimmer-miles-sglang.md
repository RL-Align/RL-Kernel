# Muse-Glimmer on Miles + strict SGLang: evidence index (release v1)

This file lists every milestone with its commit, contract id, numbers and the path of its evidence. The evidence paths
are on the 2x H100 box (`~/rlk-muse/...`, in the box export). Integration branch: `miles/muse` in `~/rlk-muse/miles/src`.
The runbook is [`docs/integrations/orchestrators/miles/muse-glimmer.md`](../integrations/orchestrators/miles/muse-glimmer.md).

## Common to every gated run

- **Pins.** Miles 95d7d277, sglang-miles 0a126aaf, torchtitan 45e33cd4, torch 2.15.0+cu134, transformers 5.19.0,
  triton 3.9.0, ray 2.58.2 (miles-env). The box is 2x NVIDIA H100 80GB HBM3 (132 SMs), driver 580.105.08.
- **Gate.** The int32 view of the FP32 selected-token logprobs. Prompt position 0 is skipped, compared-token counts
  must be equal, and k3 is computed exactly in FP64. A run passes only with 0 mismatches.
  - Every rollout logprob comes from `MuseHead.selected_logprob`.
  - Miles abs_diff, kl and ppo_kl must all be 0.
  - Also checked: adapter slot == streamed == export, one contract id on every marker, and the offline recount.
- **Gen 2 on both sides.** This holds for M1 and every later run (item 28): `RL_KERNEL_MUSE_OVERLAY=1
  RL_KERNEL_MUSE_GEN2=1`, all 5 gen-2 ops + 3 overlay ops, `CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8`.
- **Contract id (C2).** M1, M2, M3-lite and the release final regression all show the same one, read from the L1
  kernel_ids on the trainer and rollout markers. The string in `markers.contract` is byte-identical in all 8 M1, 9 M2,
  12 M3-lite and 16 release-final `verdict.json` files (sha256 `5dae282f4a44ca5f4aaf370a67731032615d64f3cbced0e3fff70d5b59a1a97a`,
  1239 bytes). Short form:

  `muse_glimmer.gen2.gateup[rlkernel.gemm.seg8_gateup_swiglu_sm90.v1@a82935e78]+muse_glimmer.gen2.lora[rlkernel.gemm.seg8_lora_fp32_sm90.v1@73bd38171]+muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm90.v1@b4f16ea2c]+muse_glimmer.gen2.resf1[rlkernel.muse.res_f1.f1_consumer.v1:rl_engine._C.seg8_res_f1_persist_sm90:seg8_res_f1_persist_kernel<P=0>@6e10bd8ef]+muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]+muse_glimmer.head.selected_logprob[cuda]+muse_glimmer.l1[cuda]+muse_glimmer.lora.muse-lora-v1+gen2.lora.seg8_lora_fp32_sm90.v1+muse_overlay.gated_attn@6ceb637ed{decode,prefill,train}[...]+muse_overlay.lmhead_logp@9f52c6809{backward,forward}[...]+muse_overlay.res_f1@6e10bd8ef{no_grad}[...]`

  The full string, exactly as the markers print it:

  ```
  muse_glimmer.gen2.gateup[rlkernel.gemm.seg8_gateup_swiglu_sm90.v1@a82935e78]+muse_glimmer.gen2.lora[rlkernel.gemm.seg8_lora_fp32_sm90.v1@73bd38171]+muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm90.v1@b4f16ea2c]+muse_glimmer.gen2.resf1[rlkernel.muse.res_f1.f1_consumer.v1:rl_engine._C.seg8_res_f1_persist_sm90:seg8_res_f1_persist_kernel<P=0>@6e10bd8ef]+muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]+muse_glimmer.head.selected_logprob[cuda]+muse_glimmer.l1[cuda]+muse_glimmer.lora.muse-lora-v1+gen2.lora.seg8_lora_fp32_sm90.v1+muse_overlay.gated_attn@6ceb637ed{decode,prefill,train}[rlk_gated_attention_ov_attn::bwd_combine_kernel+rlk_gated_attention_ov_attn::fwd_split_merge_kernel+rlk_gated_attention_ov_attn::fwd_split_partial_kernel+rlk_gated_attention_ov_attn::wg::bwd_delta_dq_kernel+rlk_gated_attention_ov_attn::wg::bwd_dkdv_wgmma_kernel+rlk_gated_attention_ov_attn::wg::fwd_wgmma_kernel]+muse_overlay.lmhead_logp@9f52c6809{backward,forward}[softcap_dh_wgmma_sm90_kernel+softcap_dw_wgmma_sm90_kernel+softcap_dz_vjp_bf16_kernel+softcap_linear_logp_wgmma_sm90_kernel+softcap_linear_logp_wgmma_sm90_kernel<kProjOnly>+softcap_z_bf16_kernel]+muse_overlay.res_f1@6e10bd8ef{no_grad}[seg8_res_f1_persist_kernel<P=0>]
  ```
- **Trainer backward.** `rlkernel.det_gemm.cublaslt_nosplitk.v1` dX + `rl_engine._C.fused_add_norm_backward`, and no
  gen-1 fixed-leaf call.
- **Build.** `_C` sha256 84d3ac73... is the miles-env build of gen2/all 20751cf1e, used by M1, M2 and M3-lite. The
  release build (in place at `ff596a5aa`..`12f668a1c`) is sha256 `4de8500ccf20d0367c492dc1a71dfdc8b2cac7007df8b10885967dc099d05fe9`
  (`~/rlk-muse/out-release/final/build.log`). Its gen-2 output bytes equal the 20751cf1e build: P14 matches all 61
  20751cf1e reference digests, and all 121 digests of the regenerated reference.
- **Commits.** Every commit is signed off by Ryan Huang (`git commit -s`), with no AI trailer. The history was rewritten
  to that identity on 2026-12-25 and the ids here refer to the rewritten commits. The `_C` sha256 values above were
  measured on the H100 box before the rewrite; a build of the rewritten tree differs only in embedded id strings (the
  SASS of every changed kernel is identical).

## Milestones

| milestone | code | contract | result | evidence |
|---|---|---|---|---|
| Gen-2 kernel gate | gen2/all `20751cf1e` (seg8 430612656, qkvg b4f16ea2c, gateup a82935e78, resf1 6e10bd8ef, lora 73bd38171, lmhead bwd 9f52c6809) | C2 | **PASS.** See "Gen-2 kernel gate" below | `~/rlk-muse/out-gen2/REPORT.md` (verifier addendum), `out-gen2/all/`, `out-gen2/verify/` |
| L1 backward memory | `fix/l1-bwd-mem` fad0ece78 + 03cb1166a | bits unchanged | **Fixed** (torch 2.7 only; see below). Not needed in miles-env | `~/rlk-muse/out-b0/BWD_MEMORY.md` |
| **M0**, env + plumbing (gen 1 + ov/all) | miles/muse `f1f6f0aee` | gen-1 / overlay contract (`gated_gen2: false`) | **PASS (plumbing, not gated).** See "M0" below | `~/rlk-muse/out-miles-m0/REPORT.md` |
| **M1**, full gate, gen 2 both sides (L1/L4 cuts) | `829649c65` (gen2/all merged as 3a995d8a7; tree `c3efb4b4acdb`) | C2 | **1.0 green, 1.5 green.** See "M1" below | `~/rlk-muse/out-miles-m1/REPORT.md`, `tables.md`, `g7/state` |
| FIX_REVIEW of f1f6f0aee..829649c65 | - | - | No BLOCKER; 3 major, 6 minor, 4 nit. M-1, M-3, m-3, m-5 and m-6 fixed later; M-2, m-1, m-2, n-1, n-2 fixed in the release (rel/harden, Triton digest 206eeab19); m-4, n-3, n-4 open | `~/rlk-muse/miles/FIX_REVIEW.md`, `REVIEW.md` |
| **M2** short, L16 cuts, 10 judged steps + NC-A/B/C | `3ec56469e` (frozen worktree m2run; 8386aa7c2 and 3f59f3442 change only the referee) | C2 | **1.0 pass, 1.5 pass.** See "M2" below | `~/rlk-muse/out-m2/REPORT.md`, `tables.md`, `results.tsv` |
| **M3-lite**, full 52 layers, TP1, seq 16384 | `a38d78a46` + `b2e805eb1` (frozen worktree m3run, tree `cd5b8f22cc51`) | C2 | **1.0 pass (24 steps), 1.5 pass (16 steps).** See "M3-lite" below | `~/rlk-muse/out-m3lite/REPORT.md`, `results.tsv`, `~/rlk-muse/out-m2/FINAL_EVIDENCE.md` |
| Verdict hardening after M3-lite | `009aeda62`, `5d00ac978`, `0ee2b0203`, `59df92bbb`, `cffb26cb2` | - | FIX_REVIEW M-1 (a strict verdict needs a clean SGLang views-vs-checkpoint report; applied afterwards to the M3-lite logs: 627/627 clean), M-3, m-3, m-5, m-6 | `git log 3f59f3442..cffb26cb2` on miles/muse |
| Gate 7 pre-W10 (TP2 == TP1 framework gate) | tree `c3efb4b4acdb` (M1) | - | (a), (b) and (c) green; see "Gate 7" below | `~/rlk-muse/out-miles-m1/g7/state/gate7_status.json`, `~/rlk-muse/out-gate7/` |
| Graph-safe strict decode (item 25) | `rel/graph` a5d1eb5a3, merged; release default | C2 (graph == eager per bucket) | **GREEN** (see "Item 25" below); 1.10x budget vs native defaults MISSED | `~/rlk-muse/out-release/graph/REPORT.md`, `graph/ge/`, `graph/m1a/`, `graph/nc/`, `graph/bench2/`, `graph/bench3/`, `graph/miles/m10-L4-2step/verdict.json` |
| Trainer / load performance (bwdperf) | `rel/bwdperf` 154963f2f, merged | bits unchanged (forward int32, LoRA grad bytes) | **green**: Miles L16 step 32.2 -> 20.0 s on the branch, PASS gated_gen2 0 mismatches | `~/rlk-muse/out-release/bwdperf/REPORT.md` |
| Hardening + 8x layout | `rel/harden` e9f6e7af1, merged | - | FIX_REVIEW M-1, M-2, m-1, m-2, n-1, n-2; per-engine / per-rank verdict; CPU 247 pass, gloo world 2/4 | `git log cffb26cb2..e9f6e7af1` |
| Multi-GPU, 2 GPUs (DP2, 2 engines) | `rel/mgpu` d300fc32f (fix 2f54e205e), merged | C2 | **PASS** (see "Multi-GPU" below) | `~/rlk-muse/out-release/mgpu/REPORT.md` |
| **Release final regression** | Miles runs on `12f668a1c`; P14 + rehearsal on `22929ae54`; tag `a47d9f6aa` | C2 | **PASS** (see "Final regression" below) | `~/rlk-muse/out-release/REPORT.md`, `~/rlk-muse/out-release/final/` |
| 8x final run (item 23) | release tag `release/muse-miles-v1` | C2 | **NOT RUN on this rental.** The user runs it with `scripts/miles_e2e_lora/run_8x.sh` | `<out>/RELEASE_VERDICT.json` on the 8x box |

### Gen-2 kernel gate

- **bundle0 real-cut tests.** L4 + L16, both variants, 6/6 each (miles-env L4 4/4). Also passed: cut round trip 2/2
  and the gen-2 GPU tests 5/5.
- **Determinism.** Same-process, recompute and 2-process digests match: 61/61 (L4) and 229/229 (L16).
- **Batch, chunk and path invariance, all bitwise.** B 1/8/64, chunk 512/1000, window 2047/2048/2049, decode, B=0 ==
  base, installed adapters == masters. These hold on L4, L16 and full 52L no-grad (30/30).
- **Kernel calls.** 0 fixed-leaf / `lora_delta` calls in a gen-2 train pass.
- **FP64 accuracy.** gen 2 <= gen 1 on 73/73 op pairs.
- **Switch OFF** == bundle0 `7a32e547d` bytes.

### L1 backward memory

- Cause: a torch 2.7 checkpoint early stop leaves each layer's recompute graph in a GC-only cycle.
- Peak over base at 52L: T=2048 3.39 GiB (was OOM); T=12288 20.31 GiB; T=16384 with offload 7.08 GiB.

### M0

- m10-L4 and m15-L4, 2 steps each: PASS, 0/32718 and 0/32685 mismatches, k3 0.
- m10-L4 with the ov/all overlay: PASS.
- NC-B on both cuts: PASS-AS-CONTROL (16334 and 16212 mismatches).

### M1

- **Miles GRPO, 2 steps.** m10-L4 0/32768 and m15-L4 0/32696 mismatches; k3 0; abs_diff, kl and ppo_kl 0; grad > 0.
- **Gate 4 forward evidence.** 256 trainer + 554/570 rollout forwards, one kernel set, one base digest, 0 fixed-leaf.
- **Adapter acks** 2/2, and the offline recount AGREEs.
- **M1a** (strict SGLang probes on L1 + L4: score, solo, 16-concurrent, 2600-token 512-chunked, decode 64-512): 0/6805
  on output and prefill-input logprobs.
- **Sampling-logits equality** 4/4. Views verified against the checkpoint: 15/15 (L1), 51/51 (L4).
- **M1b** adapter sessions v1 and v2: 0 mismatches, slot == streamed.
- **M1c** TorchTitan standalone: score, LoRA, after-step and FSDP2 all 0/11752.
- **Controls.**
  - NC-A: 16383-16384 mismatches per step after step 0; the probe's LSB flip gives 3863 / 3023.
  - NC-B: 16334 / 16271.
  - NC-C: 512 flips give 512 mismatches per step, k3 1.8e-10.

  All read PASS-AS-CONTROL.

### M2

- **Baselines.** m10-L16 and m15-L16, 11 trained / 10 judged steps each: 0/179977 and 0/179532 mismatches.
  - k3 0; abs_diff, kl and ppo_kl 0 on every step.
  - Weight identity held on 11/11 steps, with one optimizer step in each.
- **Referees.** m2_step_report PASS 10/10 non-zero grad. nc_gate GATE PASS 10/10 on sync, bitwise, marker, digest,
  one_update and fwd_bwd. Offline NC-C PASS.
- **NC-A.** k* = 2, 16383-16384 / 16384 mismatches from step 2.
- **NC-B.** Native marker, 16384 / 16384 at concurrency 64.
- **NC-C.** 512 (511) flips give the same number of mismatches.

All controls read PASS-AS-CONTROL on both the launcher and nc_gate.

### M3-lite

- **1.0.** 4 independent 6-step runs (seeds 1234, 2, 3, 4), 20 judged steps, 0/387748 mismatches.
- **1.5.** Runs of 4 + 6 + 6 steps, 13 judged, 0/262084 mismatches.
- **Every step.** k3 0; abs_diff, kl and ppo_kl 0; nc_gate GATE PASS on every check; offline NC-C PASS.
- **Controls live at 52L.** NC-A (1.0), NC-B (1.0 and 1.5) and NC-C (1.0): all PASS-AS-CONTROL.
- **Peak memory.** GPU0 78.5 GiB, GPU1 75.9 GiB.

### Item 25: graph-safe strict decode (rel/graph a5d1eb5a3; gen 2; m10-L4 and m15-L4)

- **graph == eager bitwise.** 17/17 probe groups per cut: score, solo, concurrent-16, chunked, decode-4, and b1 b2 b4
  b8 b12 b16 b24 b32 b40 b48 b56 b64. Sampled tokens and the output and input logprob hex were compared. The same
  17/17 held again at the regression on `ff596a5aa` (`out-release/final/{m10,m15}/ge/`).
- **M1a with graphs vs L1.** 0/30906 per cut, with 1024 graph replays over all 13 buckets and 0 eager decode.
- **Adapter push under graphs.**
  - v1 (recapture) and v2 (in place): 0/6805 each.
  - LSB flip detected: 3863 (m10) and 3023 (m15).
  - NC with a stale captured adapter: 2042/6805, so control PASS.
  - The first try of this gate found a real bug: stale and freed gen-2 LoRA derived operands. It is fixed in place.
- **Miles 1+1 m10-L4, 2 steps, graph defaults.** PASS 0/32768, with 510/510 decode steps graph replays. Step-1
  rollout was 1.77 s against 2.98 s eager.
- **Host syncs on a replayed step.** Two remain: a non-blocking metadata copy, and a 4-byte error flag read at SGLang's
  existing copy_done sync.

### Multi-GPU (rel/mgpu; 2 GPUs; gen 2; strict eager decode flags, before graphs landed)

- **TorchTitan FSDP2 DP2, m10-L4 and m15-L4.**
  - Score vs L1: 0/11752 per rank, on the shared batch and on each rank's own batch.
  - Two backwards are byte-identical, and the reduced grads are equal across ranks and launches.
  - After one AdamW step, export == digest, and the post-step forward == L1, 0/11752.
  - Peak 23.75 GiB allocated / 28.36 GiB reserved per rank.
  - The first try failed on the stale FSDP2 adapter digest; fixed by 2f54e205e.
- **DP2 == world 1.** Reduced grads, the exported adapter and scores are byte-identical (grads m10
  `8238e4539c4d7375`, m15 `bfc5e6f975d51b17`).
- **Two strict TP1 engines, same pushes.**
  - v1 and v2: 0/6805 on both engines; flip detected (3863 / 3023).
  - slot == streamed == pushed for all 3 installs.
  - Engine A and engine B tokens and logprobs are byte-identical in every phase.
  - Ready in 57-59 s; pushes take 0.54-0.64 s.
- **Miles 1+1 m10-L4, 2 steps, on rel/mgpu + rel/harden** (detached merge `72c92f534`). PASS gated_gen2 0/32768, one
  update per step, layout record correct. Steps took 16.7 / 10.2 s.

### Final regression (release default flags; trainer GPU0 + strict SGLang TP1 GPU1; gen 2 both sides)

| run | head | verdict | mismatches / compared | steady step / rollout |
|---|---|---|---|---|
| Miles m10-L4, 2 steps | 12f668a1c | PASS | 0/32588 | 6.57 s / 1.76 s |
| Miles m15-L4, 2 steps | 12f668a1c | PASS | 0/32685 | 6.74 s / 1.90 s |
| Miles m10-L16, 3 steps | 12f668a1c | PASS | 0/49152 | 17.43, 17.72 s / 3.63, 3.59 s |
| Miles m15-L16, 3 steps | 12f668a1c | PASS | 0/49152 | 17.69, 18.17 s / 3.92, 4.02 s |
| NC-B m10-L4, 2 steps | 12f668a1c | PASS-AS-CONTROL | 32766/32768 | 5.92 s / 1.30 s |
| NC-B m10-L16, 3 steps | ff596a5aa | PASS-AS-CONTROL | 49151/49152 | 24.88, 26.30 s / 3.22, 3.26 s |
| graph == eager, m10-L4 / m15-L4 | ff596a5aa | PASS | 17/17 groups each | - |
| P14 bit check (g2_gate E,B,C) | 12f668a1c / 22929ae54 | PASS | 121/121 digests, m10-L4 and m15-L4 | - |
| `run_8x.sh --variant 1.0 --rehearsal-2x` | 22929ae54 | PASS | smoke 3 steps 0/49152 | 6.60, 7.52 s / 1.80, 1.83 s |
| `run_8x.sh --variant 1.5 --rehearsal-2x` | 22929ae54 | PASS | smoke 3 steps 0/49152 | 6.90, 6.72 s / 1.97, 1.91 s |

- **Every PASS run** shows k3 0 and Miles abs_diff/kl/ppo_kl 0, recount AGREE, markers PASS with one contract (C2),
  adapters slot == streamed == export, one update per step, 0 fixed-leaf calls, verify-weights on, and every decode step
  a graph replay.
- **Rehearsal preflight.** P01-P16 PASS, with P05 WARN (host RAM below 600 GiB). Referees: step_report PASS, nc_gate
  PASS, offline NC-C PASS-AS-CONTROL.
- **Two failures, both on stale test files.** The first m10 run on ff596a5aa read FAIL only because the marker tree
  was dirty (test files were edited during the job); the rerun on the committed head passed. The early CPU run had 1
  failing serving test because the refusal message wording changed; it was fixed in ff596a5aa.
- **CPU tests at the release head.** 637 passed, 137 skipped, 0 failed (`final/cpu_tests_head.log`). The real pinned
  Miles parser gives 12 passed, 1 skipped (`final/contract_miles.log`).

### Gate 7

- (a) gloo TP2/4/8 == TP1: 31 tests + the CPU tree validator.
- (b) L2 world=2 refusal: 7 entry points, TP1 controls clean.
- (c) GPU validators.
- The GPU TP2 refusal fails as expected: `TP>1 not yet qualified (milestone TP-F)`.
- The SGLang/L1 TP2 == TP1 part stays pending until W10. Gate 7 never blocks the 8x TP1 run.

## Performance (strict vs native, same strict-v1 server flags unless stated)

| measure | value | source |
|---|---|---|
| M1 Miles rollout time, L4 step 0, strict gen 2 vs native (NC-B) | 1.20x (1.0), 1.13x (1.5); gen 1 was 2.0x / 3.3x | out-miles-m1/REPORT.md |
| M1 SGLang probes, strict/native tok/s (score, solo, 16-conc, chunked, decode), L4 | 0.90, 0.71, 0.79, 0.74, 0.69 (1.0) | out-miles-m1/REPORT.md |
| M1 TorchTitan standalone L4, forward | 1.17x faster than native (80.7k vs 69.3k tok/s) | out-miles-m1/REPORT.md |
| M1 TorchTitan standalone L4, forward + backward | 0.74x native throughput (23.3k vs 31.6k tok/s) | out-miles-m1/REPORT.md |
| M2 L16 steady rollout per step, strict vs native rollout | 6.20 vs 5.68 s (1.09x, 1.0), 6.60 vs 6.25 s (1.06x, 1.5) | out-m2/REPORT.md |
| M2 L16 steady step | 32.2 vs 31.6 s (1.0), 33.2 vs 33.0 s (1.5); gen-1 rehearsal 88-105 s | out-m2/REPORT.md |
| M2 L16 trainer standalone fwd / fwd+bwd vs native | 1.05x / 2.4x time (gen 1: 18.9x / 16.8x) | out-m2/REPORT.md, out-m2/titan-perf |
| M3-lite 52L steady rollout per step, strict vs native rollout | 14.6-15.7 vs 15.6 s (1.0; 0.94-1.01x), 15.8-17.6 vs 17.6 s (1.5) | out-m3lite/REPORT.md |
| M3-lite 52L steady step (2 GPUs; trainer ~77-82 s of it) | 93.5-96.4 s (1.0), 96.3-102.1 s (1.5) | out-m3lite/REPORT.md |
| M3-lite SGLang weight load, strict vs native | 97 s vs 9.9 s (views check over 627 tensors + q\|k\|v\|gate pack); 60.3 vs 52.1 GB | out-m3lite/REPORT.md |
| Native SGLang defaults (the item-25 budget denominator; decode graphs, radix, page 1) vs the strict-v1 flags | strict-v1 flags give 0.34-0.38x native output tok/s (TP2, plan 0.1) | plan.md 0.1 "Throughput facts" |
| Graph-safe strict decode vs native defaults (budget <= 1.10x), m10-L16, 1 H100, TP1, temperature 1, logprobs on | **MISSED**: b1 118.7 vs 135.9 tok/s (native 1.145x faster), conc-64 4907 vs 6513 (1.33x); chunked prefill 8192: 119.0 / 5341 (1.22x at conc-64); strict eager 76.7 / 3492 (1.77x / 1.87x) | `~/rlk-muse/out-release/graph/REPORT.md`, `graph/bench2/`, `graph/bench3/` (py-spy: scheduler 55% in copy_done waiting on the GPU) |
| Trainer standalone L16 fwd+bwd after bwdperf, strict vs native | 383 tokens 81.3 vs 71.7 ms (1.13x; was 241.0 ms); 2.1k tokens 233.5 vs 181.0 ms (1.29x; was 434.0 ms); 52L 383 tokens 769.0 -> 248.2 ms (no native arm) | `~/rlk-muse/out-release/bwdperf/REPORT.md` |
| Strict SGLang weight load after bwdperf | L16 49.9 -> 25.9 s (native 3.5 s); 52L views-vs-checkpoint check 34.3 -> 5.8 s; 52L load not re-measured (97 s at M3-lite, ~20 s projected) | `~/rlk-muse/out-release/bwdperf/REPORT.md` |
| Release head Miles steady step (1+1), strict vs M2 | m10-L16 17.43-17.72 s (rollout 3.59-3.63, actor_train 9.77-10.06), m15-L16 17.69-18.17 s (M2 32.2 / 33.2 s, about 1.8x) | `~/rlk-muse/out-release/final/head-m10-L16`, `head-m15-L16` |
| Release head rollout, strict vs native under the release flags (NC-B, decode graphs on) | m10-L16 3.6 vs 3.2 s (1.12x, ff596a5aa); m10-L4 1.76 vs 1.30 s (1.35x), whole L4 step 6.57 vs 5.92 s (1.11x) | `~/rlk-muse/out-release/final/` |
| 52L Miles step after the performance work | not measured (M3-lite 93.5-102.1 s; projected ~55-60 s) | - |

"Native" in the M2 and M3-lite rows is NC-B: the native SGLang Muse class under the same strict-v1 flags (no CUDA
graphs, no radix, page 16). It is not SGLang's defaults.

## Release 8x run evidence (filled on the 8x box)

The user runs `scripts/miles_e2e_lora/run_8x.sh --variant 1.0`, then `--variant 1.5`. Record here:
- the tag/commit and `RELEASE_VERDICT.json`;
- `preflight/preflight.json`, including P03 SKU, P13 gate 7 and P14 bit check;
- the smoke and main `judge.json` and `verdict.json`: steps, mismatches / compared tokens, `layout` (4 engines, DP4),
  `markers.contract` (must equal C2 above), wall per step;
- the engine i == j probe: **not built in v1** (no result to record; equality between engines is indirect).
