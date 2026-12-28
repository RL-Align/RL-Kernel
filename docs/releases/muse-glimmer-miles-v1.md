# Muse-Glimmer zero-mismatch LoRA RL on Miles + strict SGLang: release v1

Status: RELEASE v1, 2026-12-25, validated on a 2x H100 box. Scope: Miles + strict SGLang only (no verl / vLLM).

- **Tag** `release/muse-miles-v1` (local, not pushed) points at `a47d9f6aa` on `miles/muse` (tree `55ef6e1f`).
- **These final notes** are one docs-only commit on top of the tag (`git diff --stat release/muse-miles-v1 HEAD`
  touches `docs/` only). The tag was not moved. Code, configs, scripts and the P14 reference are the same at both
  commits, so either can be run.
- **Regression heads.** The final Miles runs ran on `12f668a1c` (marker tree `8b4f620d`). The P14 bit check and the
  runbook rehearsal ran on `22929ae54` (= 12f668a1c + the regenerated P14 reference; tree `1b553564`). `a47d9f6aa` adds
  only docs on top of 22929ae54.
- Full report: `~/rlk-muse/out-release/REPORT.md`. Evidence index: `docs/validation/muse-glimmer-miles-sglang.md`.

**The 8x run (plan item 23: 4 strict SGLang TP1 engines + TorchTitan FSDP2 DP4) has never run.** The user's test on 8x
H100 is its first run. See "How to run and judge the 8x release run" below.

## What is in

- **Zero-mismatch LoRA GRPO** for Muse-Glimmer-30B (1.0) and Muse-Glimmer-1.5-30B, text only, on Miles 95d7d277:
  - a TorchTitan trainer (`rlk_muse_glimmer`, FSDP2);
  - strict SGLang TP1 rollout engines (sglang-miles 0a126aaf), with **strict decode CUDA graphs on by default**
    (item 25, recipe key `sglang_decode_graph_max_bs` 64);
  - LoRA r32/a64 on `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`, fully qualified, never the attention
    output gate;
  - LoRA-only NCCL broadcast sync;
  - one optimizer update per rollout step.
- **The same numbers on both sides.** At every step, every sampled token's FP32 logprob from the rollout (Miles
  `rollout_log_probs`) is bitwise equal to the trainer's (Miles `log_probs`). Both come from the same L1 function,
  `MuseHead.selected_logprob`, through the same gen-2 strict kernels.
- **Gen 2 on both sides** (plan item 28): `RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1`, with
  `CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8`. That is all 5 gen-2 ops + 3 overlay ops, and a
  deterministic cuBLASLt no-split-K trainer dX. Gen 1 remains only as the answer key in byte-identity gates.
- **A gate on every step**:
  - int32-view mismatches == 0, with position 0 skipped and equal compared-token counts;
  - exact FP64 k3 == 0;
  - Miles abs_diff, kl and ppo_kl == 0;
  - adapter slot == streamed == export;
  - one gen-2 contract id on every marker;
  - `fallback_free` readback;
  - forward-to-backward weight identity (item 27: position-aware digest over base + LoRA);
  - one update per step;
  - a clean SGLang views-vs-checkpoint report (verify-weights on);
  - and the offline recount.

  Negative controls NC-A, NC-B and NC-C show that the gate flips.
- **The 8x runbook** (item 23): `scripts/miles_e2e_lora/run_8x.sh` runs preflight P01-P16 (any FAIL refuses), an
  L4-cut smoke on the full 8x layout, the main run, the referees and the verdict.
- **Fail closed.** There is no silent native fallback. All of these are refused:
  - unknown config keys, flags or env switches;
  - TP>1, colocate and `--save`;
  - a dirty or unpinned checkout;
  - op subsets and missing evidence.

  See `docs/integrations/orchestrators/miles/muse-glimmer.md` section 6.

## How to run and judge the 8x release run

On the 8x H100 box, after restoring the box export (`envs/`, `miles-env` via `envs/miles-env/restore.sh`, `miles-v021`,
this tree with `_C` built in place, `models/`, `data/m2-mix/`, `probes/{m2,gen2all,tpgate,phaseB/bcuts}`, the verl
scorer files, `out-gate7`; runbook section 3):

```
cd ~/rlk-muse/miles/src                               # miles/muse at release/muse-miles-v1 or this notes commit; clean tree
scripts/miles_e2e_lora/run_8x.sh --variant 1.0 --dry-run   # optional: preflight (hardware checks skipped) + full argv, ~16 s
scripts/miles_e2e_lora/run_8x.sh --variant 1.0             # 21 trained / 20 judged steps; cap 900 + 180 x 21 = 4680 s
scripts/miles_e2e_lora/run_8x.sh --variant 1.5             # 6 trained / 5 judged steps; cap 1980 s
# optional controls (each must end PASS-AS-CONTROL, exit 0):
scripts/miles_e2e_lora/run_8x.sh --variant 1.0 --control nc-b --steps 2
```

`run_8x.sh` sources `~/rlk-muse/envs/miles-env/env.sh` itself and sets `CUDA_VISIBLE_DEVICES=0,...,7`. It places the
trainer on GPUs 0-3 (DP4) and the 4 engines on GPUs 4-7. The config is
`configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml`: seq 16384, response 512, 8 prompts x n=8 =
64 = the global batch, the selected prompt set of the variant, and the correctness reward. Without `gpu_run.sh` on the
box, `--queue auto` runs directly. Outputs go to `~/rlk-muse/out-8x/<m10|m15>-<baseline|nc-x>-<UTC>/` (`--out DIR` to
change).

What to look at, in order:
1. **Exit code and the last line.** Exit 0 and `RELEASE RUN VERDICT: PASS` (1 = FAIL, 2 = refused).
   `<out>/RELEASE_VERDICT.json` must show `verdict: PASS`, `preflight: PASS`, and `smoke` and `main` both `PASS` with
   `gated_gen2: true`, `mismatches: 0`, and referees `step_report PASS`, `nc_gate PASS`, `offline_ncc PASS-AS-CONTROL`.
2. **`<out>/preflight/preflight.json`.** P01-P16 PASS. P05 (host RAM) may WARN and P13 (gate 7) is record-only. P14
   must read `121/121 digests equal` for m10 and m15; a mismatch means the build bytes differ from this box.
3. **`<out>/main/verdict.json`.**
   - `status: PASS` and `recount.status: AGREE`.
   - Every step has `mismatches 0` and `k3_sum 0.0`. Miles `train_rollout_logprob_abs_diff`, `train_rollout_kl` and
     `ppo_kl` are all 0.
   - `layout`: `engines 4, engine_tp 1, trainer_dp 4, global_batch 64, optimizer_updates_per_rollout_step 1`.
   - `one_update`: one `opt` per step on each of the 4 ranks, with the `fwd` counts summing to 64.
   - `adapters`: installs on all 4 engines.
   - `readback.fixed_leaf_calls 0`.
   - `markers.contract` equal to the C2 string below; its sha256 is `5dae282f...a1a97a`, the same in every gated
     verdict since M1.
4. **Speed** (`<out>/main/train.log`, `perf/step_time`, `perf/rollout_time`). At 52L on 2 GPUs (M3-lite, before the
   performance work) a step took 93.5-102.1 s, of which rollout was 14.6-17.6 s. There is no 8x baseline. The SGLang
   log's `bind phases` line gives the strict weight load (52L: 97 s before the views-check fix, about 20 s projected).
5. **Engine i == engine j is NOT checked by a live probe** (not built; see gaps). Each engine is compared bitwise with
   the trainer on its own samples.

## Contract ids (read from the strict markers in the run logs)

- **The L1 gen-2 strict contract (C2)** is one string. It is byte-identical in all 8 M1, 9 M2, 12 M3-lite and 16
  release-final `verdict.json` files (`markers.contract`; sha256
  `5dae282f4a44ca5f4aaf370a67731032615d64f3cbced0e3fff70d5b59a1a97a`, 1239 bytes):
  `muse_glimmer.gen2.{gateup@a82935e78, lora@73bd38171, qkvg@b4f16ea2c, resf1@6e10bd8ef, seg8@430612656}`
  + `muse_glimmer.head.selected_logprob[cuda]` + `muse_glimmer.l1[cuda]` + `muse_glimmer.lora.muse-lora-v1`
  + `gen2.lora.seg8_lora_fp32_sm90.v1` + `muse_overlay.{gated_attn@6ceb637ed, lmhead_logp@9f52c6809, res_f1@6e10bd8ef}`.
  The full string, with kernel lists, is in `docs/validation/muse-glimmer-miles-sglang.md`.
- **Marker line**: `RLK strict MuseGlimmer contract=<C2> tree=<git tree> variant=<1.0|1.5> tp=0/1`, one per rank on
  each side.
- **Dense arithmetic** `rlkernel.gemm.seg8_fp32_sm90.v1`. **Trainer backward**: `rlkernel.det_gemm.cublaslt_nosplitk.v1`
  dX + `rl_engine._C.fused_add_norm_backward+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32`, with no gen-1
  fixed-leaf call.
- **Schemas**: `rlk.muse.strict_marker.v1`, `rlk.muse.forward_evidence.v1`, `rlk.muse.miles_gate.v1`.
- **Env names and 8x layout keys**: `~/rlk-muse/miles/CONTRACTS.md`, sections Track M, "Fix round", "M2 evidence layout"
  and "Release 8x layout".

## Pins and commits

| component | pin |
|---|---|
| Miles | `95d7d2776a342765ba2fa59a020f5cdb7417ad5b` (release/v0.2.1), unmodified |
| sglang-miles | `0a126aaf944d68baded99c1299d29327ca77eb9f`, unmodified |
| torchtitan | `45e33cd413b64cb37a7840cfd3c9765d3c639ae1`, unmodified |
| torch / CUDA | 2.15.0+cu134, nvcc 13.4 (CUDA_HOME shim `miles-env/cuda-home-cu134`), driver 580.105.08 on the evidence box (>= 580 required) |
| transformers / triton / ray | 5.19.0 / 3.9.0 / 2.58.2 |
| RL-Kernel `_C` | built in place in miles-env, sm_90a only; release build sha256 `4de8500c...` (M1-M3-lite used the gen2/all build `84d3ac73...`; P14 shows the gen-2 output bytes equal: the 61 20751cf1e digests all match) |
| checkpoints | `~/models/Muse-Glimmer-30B`, `~/models/Muse-Glimmer-1.5-30B` (verify_checkpoint; SGLang views check 627/627 tensors) |
| prompt sets | `data/m2-mix/selected-full/{m10,m15,both}` (train.parquet sha256 `110630c9` / `d5b95fc9` / `1f50ef9a`; train.jsonl pinned in `preflight.py`) |

Integration on `miles/muse`, base `cffb26cb2`:

| commit | what |
|---|---|
| `176ab2e9c` | merge rel/harden `e9f6e7af1` (FIX_REVIEW M-1/M-2/m-1/m-2/n-1/n-2, 8x layout + per-engine / per-rank verdict) |
| `646dabaa9` | merge rel/mgpu `d300fc32f` (2f54e205e: FSDP2 adapter-digest cache key; DP and two-engine check tools) |
| `071b43a47` | merge rel/bwdperf `154963f2f` (trainer backward and load speedups, bits unchanged) |
| `2def89d09` | merge rel/graph `a5d1eb5a3` (graph-safe strict decode, release default) |
| `60cd43cc7` | merge rel/docs `c0c085b74` (runbook, `run_8x.sh`, preflight P01-P16, 8x config) |
| `ff596a5aa` | golden 8x argv with the graph flags; serving refusal test wording |
| `ea3d00868` | merge rel/final-perf `206eeab19` (Triton `position_digests` for the item-27 guard, bit-equal) |
| `12f668a1c` | merge rel/final-docs (`4c44f8943`: preflight P14 gpu_run path fix). **Regression head** |
| `22929ae54` | P14 bit-check reference regenerated at the release tree (121 digests) |
| `a47d9f6aa` | release docs. **Tag `release/muse-miles-v1`** |
| (this commit) | final release notes and evidence index, docs only |

Every commit is signed off by Ryan Huang (`git commit -s`) and carries no AI trailer. The H100 history was rewritten to
that identity on 2026-12-25; every commit id and the contract digest in these notes refer to the rewritten commits.

## Evidence summary (2x H100; paths in `docs/validation/muse-glimmer-miles-sglang.md`)

| milestone | result |
|---|---|
| M0 (plumbing, gen 1 + ov/all) | m10-L4 0/32718, m15-L4 0/32685, ov/all 0/32718; NC-B PASS-AS-CONTROL (16334 / 16212) |
| M1 (gen 2, L1/L4 cuts) | 1.0 green, 1.5 green. Miles 0/32768 and 0/32696; M1a 0/6805 each cut; M1b v1/v2 0/6805; M1c 0/11752; NC-A/B/C PASS-AS-CONTROL; gate 7 pre-W10 green |
| M2 (L16, 11 trained / 10 judged steps per variant) | 1.0 0/179977, 1.5 0/179532; nc_gate GATE PASS 10/10; NC-A/B/C PASS-AS-CONTROL |
| M3-lite (52 layers, TP1, seq 16384) | 1.0: 4 runs x 6 steps = 24 steps (20 judged), 0/387748. 1.5: 4 + 6 + 6 = 16 steps (13 judged), 0/262084. 52L NC-A/B/C PASS-AS-CONTROL |
| Item 25 graph gate (rel/graph `a5d1eb5a3`, m10-L4 + m15-L4) | graph == eager bitwise in 17/17 probe groups (decode buckets b1..b64) on each cut; M1a with graphs 0/30906 per cut (1024 graph replays, 13 buckets, 0 eager decode); adapter push under graphs v1 (recapture) and v2 (in place) 0/6805; LSB flip detected (3863 / 3023); stale-adapter NC 2042/6805; Miles 1+1 0/32768, 510/510 decode steps graph replays |
| Multi-GPU (rel/mgpu, 2 GPUs) | TorchTitan FSDP2 DP2: 0/11752 per rank vs L1, grads byte-identical run to run, DP2 == world 1 bytes; two strict TP1 engines: 0/6805 per engine for v1 and v2, engine A == engine B bytes, flip detected; Miles 1+1 on rel/mgpu + rel/harden 0/32768 |
| **Final regression** (`12f668a1c`, release default flags, trainer GPU0 + strict engine GPU1) | **PASS.** Miles m10-L4 2 steps 0/32588; m15-L4 0/32685; m10-L16 3 steps 0/49152; m15-L16 0/49152. Every run: k3 0, abs_diff/kl/ppo_kl 0, recount AGREE, one contract, every decode step a graph replay. NC-B m10-L4 32766/32768 PASS-AS-CONTROL. On `ff596a5aa` (same rollout code): graph == eager 17/17 on both cuts, NC-B m10-L16 49151/49152 |
| P14 + runbook rehearsal (`22929ae54`) | P14 121/121 digests equal on m10-L4 and m15-L4. `run_8x.sh --rehearsal-2x` PASS for 1.0 and 1.5: preflight P01-P16 PASS (P05 WARN, host RAM), smoke 3 steps 0/49152 each, step_report PASS, nc_gate PASS, offline NC-C PASS-AS-CONTROL |
| CPU tests at the release head | 637 passed, 137 skipped, 0 failed; real pinned Miles parser 12 passed, 1 skipped (includes the 8x golden argv) |
| 8x final run | **not run**; the user runs `run_8x.sh` on 8x H100 |

## Performance

Miles steady step at the release head, 1 trainer GPU + 1 engine GPU, release defaults:

| | before | release head |
|---|---|---|
| m10-L16 step / rollout / actor_train | 32.2 s / 6.20 s / 21.6 s (M2) | **17.43-17.72 s / 3.59-3.63 s / 9.77-10.06 s** |
| m15-L16 step / rollout | 33.2 s / 6.60 s (M2) | **17.69-18.17 s / 3.92-4.02 s** |
| m10-L4 step / rollout | 10.0 s / 3.1 s (M1, eager) | **6.57 s / 1.76 s** |
| m15-L4 step / rollout | 10.0 s / 3.2 s (M1, eager) | **6.74 s / 1.90 s** |

- **L16 step about 1.8x faster than M2** (m10 32.2 -> 17.6 s, m15 33.2 -> 17.9 s). Three changes did it: decode
  graphs, the bwdperf trainer work, and the Triton item-27 digest.
- **Against native SGLang under the release server flags (NC-B, decode graphs on).**
  - m10-L16 rollout: 3.6 vs 3.2 s, strict 1.12x (both on ff596a5aa).
  - m10-L4: rollout 1.76 vs 1.30 s (1.35x); whole step 6.57 vs 5.92 s (1.11x).
- **Item 25 budget, <= 1.10x against native SGLang defaults: MISSED.** Measured on m10-L16, one H100, TP1, gen 2,
  temperature 1, logprobs on:

  | arm | batch-1 decode tok/s | concurrency-64 output tok/s |
  |---|---|---|
  | native SGLang defaults | 135.9 | 6513 |
  | strict, decode graphs (release default) | 118.7 | 4907 |
  | strict, decode graphs, chunked prefill 8192 (diagnostic) | 119.0 | 5341 |
  | strict eager (pre-release) | 76.7 | 3492 |

  - Native is 1.145x faster at batch 1 and 1.33x at concurrency 64 (1.22x with chunked prefill 8192).
  - Graphs vs eager: 1.55x faster at batch 1, 1.41x at concurrency 64.
  - The gap is GPU time: the SGLang scheduler waits on the GPU for 55% of its loop. The causes are the deterministic
    gen-2 kernels and the second vocab-size LM-head pass, because every rollout logprob is recomputed by
    `MuseHead.selected_logprob`. Closing it needs kernel work.
- **Trainer** (standalone L16, fwd+bwd). 383 tokens: 241.0 -> 81.3 ms (native 71.7 ms, 1.13x). 2.1k tokens: 434.0 ->
  233.5 ms (native 181.0 ms, 1.29x; was 2.43x). The forward is at parity. 52L at 383 tokens: 769.0 -> 248.2 ms.
- **Strict SGLang weight load.** L16: 49.9 -> 25.9 s (native 3.5 s; 18 s of it is a cut-only per-tensor sha256
  re-hash). 52L: 97 s at M3-lite (native 9.9 s; about 85 s of it was the strict bind). The bind was reworked (the
  views-vs-checkpoint check alone went from 34.3 to 5.8 s at 52L), so about 20 s is projected but not measured.
- **Not measured after the performance work:** the 52L Miles step (M3-lite 93.5-102.1 s; about 55-60 s projected) and
  anything at 8x.

## Known gaps (honest list)

- **The 8x run has never run.** That covers DP4, 4 engines, the world-5 LoRA broadcast and the 52L trainer memory at
  DP4 (estimated about 44.4 GiB per GPU, 46.9 worst case; not measured). DP-N is covered at DP2 on 2 GPUs and by gloo
  world 2/4 on CPU, and multiple engines by 2 engines on 2 GPUs. `run_8x.sh` runs the L4 smoke on the full 8x layout
  before the main run.
- **TP>1 is not in v1 (RED against the user's later requirement).** At 03:11Z and 03:21Z the user required TP1, TP2
  and TP4. v1 is TP1 only: every L2 entry point raises `TP>1 not yet qualified (milestone TP-F)`. Gate 7 records the
  pre-W10 framework part green and the SGLang/L1 TP2 == TP1 part pending. The TP-F work (tpf/l1, tpf/sglang,
  tpf/titan, tpf/lc) is on separate branches, not in this tag, and not gated end to end.
- **M4 long context is not in v1 (RED against the same 03:11Z requirement).** v1 is certified at seq / context 16384 for training, and the SGLang context cap is
  131072. A TP1 engine holds about two 128k sequences, so M4 needs TP-F. A trainer microbatch fits one sample of up to
  about 3.9K tokens at DP4 (estimate).
- **Item 25: decode graphs are in, but the 1.10x budget is missed** (1.145x at batch 1, 1.33x at concurrency 64).
  - These run eager, counted in the readback and bitwise equal: batches over 64 rows, prefill and mixed batches, and
    the batch after an adapter layout change.
  - To go back to eager decode: `--override '{"sglang_decode_graph_max_bs": 0}'`.
  - Full (non-LoRA) weight updates do not refresh the gen-2 packed weight copies. The recipe is LoRA-only.
- **M3.0 (20 steps in one run, plus controls on it) was not done.** M3-lite ran independent 6-step runs because of
  the 15-min job cap and because Miles 95d7d277 cannot save a LoRA checkpoint. The 8x 1.0 run (21 trained / 20
  judged) is the first 20-step single run.
- **Restore and radix cases were not run.**
  - RS / RS-NC (the first step after a restore) cannot run: Miles 95d7d277 asserts on `--save` with LoRA. The
    `probes/m2/m2_engine_cases.sh` restore cases are ready but have not run.
  - Radix cache on / off was not run: the strict flags disable radix.
  - "Base digests across memory-saver resumes" and "KV re-zero" were not exercised, because colocate is refused.
- **The engine i == engine j live probe (item 23) is not built.** The verdict checks that the engines agree on
  structure: base weights, adapter, contract and layers. Each engine is compared bit for bit with the trainer on its
  own samples, so equality between engines holds only indirectly. The rel/mgpu two-engine check showed A == B bytes
  on 2 GPUs.
- **Item 24 (sample from the reported projection) is deferred to L1.** The sampling-logits equality test passes (4/4),
  but the sampler uses a second projection. This second projection is also part of the item-25 gap. SM100 builds do
  sample from the reported projection ([contract](../contracts/seg8-fp32-sm100.md)).
- **FIX_REVIEW findings still open: m-4, n-3, n-4.**
  - m-4: the trainer's base-weight digest is computed once per run, not every step.
  - n-3: the overlay-ops setting is stricter than needed (it still fails closed).
  - n-4: one extra activation copy per layer.

  M-1, M-2, M-3, m-1, m-2, m-3, m-5, m-6, n-1 and n-2 are fixed.
- **The M1c FP64 backward heuristic reads `FAIL`.** It gives 0.0204 / 0.0208 relative Frobenius against the tool's own
  1e-2 threshold. It is not a gate: grads are byte-identical, gen 1 gave 0.030 and BF16 eager gives 0.70.
- **verl / vLLM** are out of scope.
- **Bytes depend on the build environment.** One build (miles-env) must serve trainer and rollout. On a new box,
  preflight P14 compares the gen-2 digests with this box's before anything runs.
