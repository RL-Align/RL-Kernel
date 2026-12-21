# Vidu S3 framework support gate (RFC #1015 row 02)

Which RL frameworks can train a causal few-step audio-video DiT such as Vidu S3, and which
native baseline do the later rows (40, 41, 44, 55) compare against? Surveyed on 2026-12-14
from public repositories at the commits listed under [Sources](#sources), plus the RL-Kernel
docs in this tree. A cell says **yes** or **no** only with a cited source. Anything else is
**not verified**.

## What Vidu S3 needs from a framework

From RFC #1015 sections 1, 2 and 4:

1. **Chunked block-causal rollout** with a KV cache (sink + sliding window, history re-roped each chunk).
2. **A deterministic few-step flow generator.** The released sampler is an ODE update with seeded re-noise, so
   there is no transition log-probability (RFC row 42).
3. **LoRA** on the backbone, with the adapter synced into the rollout engine.
4. **Multi-stream inputs and outputs** (video, audio and caption streams).

## Survey

| Candidate | 1. Chunked block-causal rollout + KV cache | 2. Deterministic few-step flow generator | 3. LoRA + adapter sync | 4. Audio + video streams |
| --- | --- | --- | --- | --- |
| verl (core) | Not found [V1] | Not found; diffusion lives in verl-omni, core keeps one image Flow-GRPO example [V1] | Not verified for diffusion | Not found [V1] |
| **verl-omni** | **Not found**: no KV-cache, block-causal or self-forcing code in pipelines, trainer, workers or docs. The causal hits are LLM adapters [V2] | Partial. Flow-GRPO runs an SDE sampler with an explicit noise level (H3 adapter default 0.8). DiffusionNFT is "solver-agnostic during rollout" and needs only clean final latents and rewards [V2] | **Yes**: `workers/lora_sync.py` chooses merged weights or adapter-only sync; H3 LoRA recipes [V2] | **Yes**: MiniMax-H3 any-to-video+audio (Flow-GRPO, DiffusionNFT); LTX-2.3 text-to-video+audio (Flow-GRPO, OmniNFT) [V2] |
| vime | No: LLM trainer on slime, vLLM and Megatron; no mention of diffusion, flow matching or text-to-video in any `.py` / `.md` file [V3] | No [V3] | Not verified | No [V3] |
| Miles | Not found | Not found; the README sends diffusion to miles_diffusion and the repo has no diffusion Python files (docs only) [V4] | Not verified for diffusion | Not found for diffusion [V4] |
| **miles_diffusion** | **Not found**: its causal hits are an LLM encoder kernel and LTX position offsets, not an attention cache [V5] | Partial. Flow-GRPO (SDE), DiffusionNFT, SFT and a **DMD2 4-step H3 distillation** recipe. Rollout strategies can run pure ODE (`sde=None`) [V5] | **Yes**: `--use-lora --lora-ipc-weight-sync` ships only `lora_A` / `lora_B` to colocated rollout engines (NCCL when not colocated) [V5] | **Yes**: MiniMax-H3 T2VA / Ref2VA and LTX-2.3 `--audio`, with per-stream flow shifts and per-stream trained / ODE-rolled roles [V5] |
| AReaL | No: LLM / VLM; diffusion RL is "planned but not in progress" [V6] | No [V6] | "Comprehensive LoRA support" is also planned [V6] | No [V6] |
| Flow-GRPO (`flow_grpo`) | No: diffusers-based, SD3.5 / FLUX / Qwen-Image / Bagel / Wan2.1 scripts [V7] | No: SDE sampler with log-probs; the README advises fp16 to shrink log-prob error [V7] | LoRA config documented; sync into an engine not applicable (diffusers sampler) [V7] | Not found [V7] |
| DanceGRPO | No: HunyuanVideo, SkyReels-I2V and Wan-2.1 on FastVideo [V8] | Not verified | LoRA variant documented [V8] | Video only; no audio found [V8] |

Reading the table: no surveyed framework satisfies column 1. verl-omni and miles_diffusion are the only
ones that cover columns 3 and 4 for an audio-video DiT, and both do it for **non-causal** generators
(H3, LTX-2.3). Their model-adapter layout shows the cost of a Vidu adapter: verl-omni pairs a
`vllm_omni_rollout_adapter.py` with a `diffusers_training_adapter.py` and a `weight_sync.py` per model;
miles_diffusion takes a `TrainPipelineConfig`. Whether vLLM-Omni or SGLang-diffusion can host a chunked
KV-cache rollout of Vidu S3 is **not verified**.

The released Vidu S3 engine is inference-only [V9]: its modules run under `inference_mode` / `no_grad` /
`requires_grad_(False)`, and the repo has no optimizer, backward, LoRA or training entry point. The offline CLI
launches exactly four ranks. The backbone and refiner accept `gemm_backend` `bf16`
(Pro: `w4a8` or `bf16`; Mini and refiner: `int8` or `bf16`), defaulting to the quantized
backends, and attention imports SageAttention and FlashAttention [V9].

### What RL-Kernel already documents

| Source in this tree | What it establishes |
| --- | --- |
| `docs/integrations/orchestrators/verl/dsv4-zero-mismatch.md` | A verl LLM run with RL-Kernel as the actor engine and a vLLM plugin; LoRA adapters live in RL-Kernel and are synced to the rollout. LLM only. |
| `docs/integrations/orchestrators/vime/dense/README.md` | vime GRPO consistency experiment on Qwen3-8B (LLM only). |
| `README.md`, `docs/contributing/contributor-guide.md`, `rl_engine/integrations/orchestrators/{miles,areal}/` | Orchestration is vime and verl; Miles and AReaL are reserved packages with no implementation. |
| `docs/blog/2026-11-02-rl-kernel-practical-guide.md` | verl-omni and miles are listed as planned integrations, not completed ones. |

So RL-Kernel has no verl-omni or miles_diffusion integration document yet. This report does not claim one.

## Recommendation: a framework-free native baseline

Pick the baseline RFC row 02 names: **released engine rollout + reference PyTorch replay**, with no RL framework in the
loop.

| Part | Component | Status |
| --- | --- | --- |
| Rollout | The released offline CLI, unchanged, on four ranks, wrapped by the row 40 recorder (`benchmarks/vidu_s3/native_baseline.py`, pending: lands with #1180). It records per-chunk backbone latents, refiner and decode windows, the conditioning tensors (source latent, audio, captions) as sha256 ledgers, and per-chunk latency | Row 40 |
| Replay | `rl_engine.models.vidu_s3.streaming.replay` (row 14): windowed, grad-enabled, detached prefix, same seed and noise draws, prefix KV recomputed from committed latents | #1050 (pending, not merged) |
| Parity | `streaming.parity_report` and the ledger comparison (`vidu_s3_trajectory`), first-drift locator | #1043 / #1050 (pending, not merged) |
| Trainer | A minimal PyTorch LoRA loop around the replay (rows 29, 41, 44); no orchestrator | Later rows |

Why not a framework as the baseline: none runs the causal rollout (column 1), and the released sampler has no
log-probability, so a Flow-GRPO-style trainer would need a new SDE noise law and would no longer train the released
generator (RFC items 26, 42). The framework-free baseline keeps rollout = released engine, which is what rows 40
and 55 compare against.

**Relation to row 40.** The recorder is the rollout half. Its ledger keys (chunk, step, layer, stream, name) and the
recorded conditioning tensors are exactly what the replay is fed and compared against, so a replay run can prove it
started from the same inputs. Row 02 adds no new recorder; it fixes which pair (recorder + replay) is *the*
baseline and which frameworks are comparators.

**Caveat on the first comparison.** The released CLI defaults to W4A8 / INT8 GEMM and SageAttention, while the
reference replay is strict BF16 (RFC section 4, item 2). The first recorder-versus-replay cell is therefore a
*measured* mismatch (RFC items 47-48), not a pass. Two arms follow:

- **A. Released default profile** (what row 40 records).
- **B. `gemm_backend=bf16` arm**, if attention can also run in BF16. The offline CLI has no flag for it; the module it
  launches (`engine/apps/validate_transformers.py`) takes `--backbone-gemm-backend bf16` and
  `--refiner-gemm-backend bf16` [V9]. Whether a fully BF16 run works is **not verified**.

**Framework comparators (not baselines).** Once rows 41 and 44 exist, verl-omni (DiffusionNFT, `lora_sync.py`) and
miles_diffusion (DiffusionNFT, `--lora-ipc-weight-sync`) are the nearest places to compare LoRA sync and a
likelihood-free objective. DiffusionNFT is the only surveyed objective that does not need a transition
log-probability [V2, V5]. That it fits the few-step, block-causal generator is a design inference for row 42,
not something any source here verifies.

## Not verified

- Whether vLLM-Omni or SGLang-diffusion can serve a chunked block-causal KV-cache rollout (neither source was read at that depth).
- Whether verl core, vime, Miles and AReaL could host such a rollout; only their public text was grepped.
- Whether the released engine runs with BF16 GEMMs and BF16 attention end to end: the flags exist (see arm B), no run was made.
- Vidu S3's own post-training recipe (Hybrid Forcing, Self-Replay Forcing with DMD) is described in the RFC; the
  technical report was not read for this survey, and no training code is released [V9].
- Any performance, convergence or bitwise claim for the candidate frameworks on this model: none was run.
- Public-repo status is a snapshot at one commit; docs sites (readthedocs, `miles.radixark.com`) were not fetched.

## Sources

Public repositories, read at the shallow-clone commit shown (2026-12-14; V9 re-read on 2026-12-21 at the commit row 01 pins):

| Tag | Repository | Commit | Files read |
| --- | --- | --- | --- |
| V1 | `verl-project/verl` | `6e278ed7f19cb8098dec27729f75d6ba22aab7f7` | `README.md`, `examples/README.md`, `verl/workers/rollout/llm_server.py` |
| V2 | `verl-project/verl-omni` | `0bd36b3411dd592f039847a5fc7f98f59f2236dc` | `README.md`, `docs/algo/diffusionnft.md`, `docs/algo/diffusion_opd.md`, `examples/flowgrpo_trainer/minimax_h3/README.md`, `examples/omninft_trainer/README.md`, `verl_omni/workers/lora_sync.py`, `verl_omni/pipelines/minimax_h3_flow_grpo/*`, keyword search of `verl_omni/` and `docs/` |
| V3 | `vllm-project/vime` | `6a5aa38867d18d5f968415c31597d2bf04f0a02d` | `README.md`, keyword search of all `.py` / `.md` files |
| V4 | `radixark/miles` | `4998bbe87cfd6486f2567a9422c4b27b1f3e4708` | `README.md`, file listing |
| V5 | `radixark/miles_diffusion` | `0c21958a822c20d0a7d787dd69156330d2f1cf8c` | `README.md`, `docs/advanced/{lora,sde-backend}.md`, `docs/models/h3/h3.md`, `miles/rollout/step_strategy_hub.py`, `miles/backends/fsdp_utils/loss_hub/dmd2.py`, `tests/fast/utils/test_multi_stream_recipes_parse.py`, keyword search |
| V6 | `areal-project/AReaL` | `c799c740c3f03a3be537f034a8acca1d716bed62` | `README.md`, `ROADMAP.md` |
| V7 | `yifan123/flow_grpo` | `879042cf5707f8b90daa98d147d7deac2317c5da` | `README.md`, `scripts/` listing |
| V8 | `XueZeyue/DanceGRPO` | `15cc71d53cc2e6e18a68ee607d5fb6ba9a99e344` | `README.md` |
| V9 | `shengshu-ai/Vidu-S3` | `8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85` (the code revision row 01 pins) | `README.md`, `engine/apps/{offline_inference,validate_transformers}.py`, `engine/transformer/models/{dense,moe}_backbone.py`, `dense_refiner.py`, `engine/transformer/modules/attention.py`, keyword search for training code |

Other: RL-Align/RL-Kernel RFC #1015 (sections 1, 2, 4, 5), the in-tree files named in the table above, and
`rl_engine/models/vidu_s3/streaming.py` (row 14 rollout / replay, PR #1050, pending).
