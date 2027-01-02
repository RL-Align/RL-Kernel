<p align="center">
  <img src="docs/assets/logo.png" width="220" alt="RL-Kernel logo">
</p>

<h1 align="center">RL-Kernel</h1>

<p align="center">
  <strong>Building cross-hardware and multi-model RL post-training infrastructure for kernel-level train–inference consistency.</strong>
</p>

<p align="center">
  <a href="https://rl-align.github.io/RL-Kernel/"><img src="https://img.shields.io/badge/Documentation-Docs-2ea44f" alt="Documentation"></a>
  <a href="https://rlalign.ai"><img src="https://img.shields.io/badge/Website-rlalign.ai-FF844B?logo=googlechrome&logoColor=white" alt="RL-Align website"></a>
  <a href="https://rl-align.slack.com/join/shared_invite/zt-46bxj7uyt-gEK3xzwSJr_lppJsZolR~g#/shared-invite/email"><img src="https://img.shields.io/badge/Slack-Join%20Us-4A154B" alt="Slack"></a>
  <a href="https://www.linkedin.com/company/rl-align"><img src="https://img.shields.io/badge/LinkedIn-Follow-0A66C2?logo=linkedin&logoColor=white" alt="Follow RL-Align on LinkedIn"></a>
  <a href="https://x.com/RLKernel"><img src="https://img.shields.io/badge/X-Follow-000000?logo=x&logoColor=white" alt="Follow RL-Kernel on X"></a>
  <a href="docs/community/wechat.md"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat"></a>
  <a href="docs/assets/whatsapp-group.png"><img src="https://img.shields.io/badge/WhatsApp-Join%20Group-25D366?logo=whatsapp&logoColor=white" alt="WhatsApp"></a>
  <a href="https://deepwiki.com/RL-Align/RL-Kernel"><img src="https://img.shields.io/badge/Ask-DeepWiki-7B3FE4" alt="Ask DeepWiki"></a>
  <a href="#hardware-support"><img src="https://img.shields.io/badge/Supported-CUDA%20%7C%20ROCm-2ea44f" alt="CUDA and ROCm supported"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#current-scope-and-roadmap">Current scope</a> ·
  <a href="#benchmark-highlights">Results</a> ·
  <a href="#hardware-support">Hardware support</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://rl-align.github.io/RL-Kernel/">Documentation</a>
</p>

**RL-Kernel** is high-performance infrastructure for RL post-training. It provides
deterministic operators for consistent numerical computation across rollout and training
engines, together with hardware-specific kernels for faster execution and lower memory
use in GRPO, PPO, and related workloads.

We validated Qwen3-8B with vime, vLLM, and Megatron-LM. For DeepSeek-V4-Flash
and DeepSeek-V4.1-Flash, we ran LoRA GRPO with verl and vLLM.

## Why RL-Kernel?

Rollout and training engines can produce different log probabilities for the same tokens
and model weights because their kernels, batching, and reduction orders differ. Those
differences enter the policy ratios and KL terms used by RL algorithms.

- **Exact train–inference consistency:** deterministic operators keep rollout and training
  computations aligned. The published runs recorded zero mismatched tokens at every
  step for Qwen3-8B (200 steps) and both DeepSeek models (100 steps each).
- **RL operators:** deterministic attention, dense FFN, LogP, GRPO and PPO objectives,
  and collectives cover the numerical boundaries in RL post-training.
- **Performance:** fused computation and hardware-specific kernels reduce rollout time,
  memory use, and synchronization costs.
- **vime integration:** vime orchestrates vLLM rollout and Megatron-LM training, with
  RL-Kernel supplying the operators used by both engines.
- **Hardware:** NVIDIA SM90 and AMD gfx942 are supported. Ascend dav_c220 has partial
  operator coverage. Support for other hardware is in progress.

## Repository layout

The [directory and ownership guide](docs/architecture/repository-layout.md) describes
models, contracts, shared operators, hardware backends, rollout/train engines, tests,
CI and benchmark locations. See the [Dense refactor acceptance checklist](docs/validation/refactor-acceptance.md)
for CUDA/ROCm validation. Legacy import and launcher paths remain supported.

## Architecture

RL-Kernel sits between execution engines and accelerator backends. Its runtime adapters
select the operator implementation for each backend while keeping the same numerical
contract across rollout and training.

The architecture below shows how orchestration frameworks, execution engines, RL-Kernel
operators, and hardware backends fit together.

<p align="center">
  <img src="docs/assets/RL-Kernel underlying operator library technical architecture.png" alt="RL-Kernel global architecture" width="800">
</p>

## Current Scope and Roadmap

The end-to-end paths run Qwen3-8B Dense with vime, DeepSeek-V4-Flash and
DeepSeek-V4.1-Flash MoE with verl, and the MiniMax-H3 video and audio model with
verl-omni (see [Quick Start](#quick-start)).

| Area | Current | Next |
| :--- | :--- | :--- |
| **Model** | Qwen3-8B Dense; DeepSeek-V4-Flash and DeepSeek-V4.1-Flash MoE (LoRA); MiniMax-H3 diffusion transformer (LoRA) | More MoE models |
| **Orchestration** | vime, verl, verl-omni | Miles and AReaL |
| **Engines** | vLLM rollout, vLLM-Omni rollout (MiniMax-H3); Megatron-LM training (Qwen3-8B), RL-Kernel's own engine (DeepSeek-V4 / V4.1, MiniMax-H3) | More rollout and training engines |
| **Hardware** | Qwen3-8B: H100 and MI300X; DeepSeek-V4: H200 and MI308X (two nodes); DeepSeek-V4.1: H200; MiniMax-H3: H100 and B200 | DeepSeek-V4.1 on ROCm |

## Benchmark Highlights

The [Qwen3-8B benchmarks](docs/blog/2026-09-18-rl-kernel-amd-vime-qwen3-8b-train-rollout-bitwise-consistency.md)
below cover 200 steps. Both G10 and G11 reused rollout logprobs for the loss.
The consistency check compared them with logprobs recomputed by the trainer.

| Hardware | KL loss coefficient | Response limit |
| :--- | ---: | ---: |
| H100 | 0.001 | 7,168 tokens |
| MI300X | 0.01 | 6,912 tokens |

### CUDA H100

<img src="docs/assets/blog/rl-kernel-v0.1.0/cuda-training-consistency.png" alt="Qwen3-8B H100 train/rollout mismatch count and maximum absolute LogP difference over 200 steps">

<img src="docs/assets/blog/rl-kernel-v0.1.0/cuda-mean-logprob-difference.png" alt="Qwen3-8B H100 mean absolute train/rollout LogP difference over 200 steps">

<img src="docs/assets/blog/rl-kernel-v0.1.0/cuda-performance.png" alt="Qwen3-8B H100 200-step performance matrix">

### ROCm MI300X

<img src="docs/assets/blog/rl-kernel-v0.1.0/rocm-training-consistency.png" alt="Qwen3-8B ROCm train/rollout mismatch count and maximum absolute LogP difference over 200 steps">

<img src="docs/assets/blog/rl-kernel-v0.1.0/rocm-mean-logprob-difference.png" alt="Qwen3-8B ROCm mean absolute train/rollout LogP difference over 200 steps">

<img src="docs/assets/blog/rl-kernel-v0.1.0/rocm-performance.png" alt="Qwen3-8B ROCm MI300X 200-step performance matrix">

## Hardware Support

RL-Kernel currently supports the following hardware targets.

| Hardware | Architecture | Software | Status |
| :--- | :--- | :--- | :--- |
| NVIDIA H100, H200, GH200 | SM90 | CUDA | **Supported** |
| AMD Instinct MI300A, MI300X, MI308X, MI325X | gfx942 | ROCm | **Supported** |
| AMD Instinct MI355X | gfx950 | ROCm | **Partial** |
| Huawei Ascend dav_c220 | dav-2201 | CANN 9.1.0 and Ascend C | **Partial** |
| Moore Threads | In development | MUSA | **In progress** |

Each published run used one eight-GPU node, except DeepSeek-V4-Flash on ROCm,
which used two, and MiniMax-H3, which used two nodes of four GPUs. We tested
Qwen3-8B on H100 and MI300X, both DeepSeek models on H200, DeepSeek-V4-Flash on
2 x 8 MI308X GPUs, and MiniMax-H3 on H100 and B200.

## Quick Start

Pick a model; each link goes to its commands.

| Model | Framework | Hardware | Result | Guide |
| :--- | :--- | :--- | :--- | :--- |
| [Qwen3-8B](#qwen3-8b-with-vime) | vime: Megatron-LM training, vLLM rollout | 8 x H100 (CUDA), 8 x MI300X (ROCm) | 0 mismatched tokens over 200 steps | [Blog](docs/blog/2026-09-18-rl-kernel-amd-vime-qwen3-8b-train-rollout-bitwise-consistency.md) |
| [DeepSeek-V4-Flash](#deepseek-v4-flash-with-verl) | verl: RL-Kernel engine, vLLM rollout, LoRA | 8 x H200 (CUDA) | 0 mismatched tokens over 100 steps, 43 layers | [Blog](docs/blog/2026-12-02-rl-kernel-verl-dsv4-zero-mismatch.md) |
| [DeepSeek-V4-Flash (ROCm)](#deepseek-v4-flash-on-rocm-with-verl) | verl: RL-Kernel Megatron engine plugin, vLLM rollout | 2 x 8 MI308X, 8 x MI355X (ROCm) | 0 mismatched tokens in 3 layouts (MI355X: 2), 43 layers | [Blog](docs/blog/2026-12-18-rl-kernel-verl-amd-dsv4-zero-mismatch.md) (MI308X), [MI355X](docs/integrations/orchestrators/verl/dsv4-rocm-plugin.md#one-node-with-eight-mi355x-gpus) |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-with-verl) | verl: RL-Kernel engine, vLLM rollout, LoRA | 8 x H200 (CUDA) | 0 mismatched tokens over 100 steps, 40 layers | [Blog](docs/blog/2026-12-02-rl-kernel-verl-dsv41-zero-mismatch.md) |
| [MiniMax-H3](#minimax-h3-with-verl-omni) | verl-omni: RL-Kernel engine, vLLM-Omni rollout, LoRA | 2 x 4 H100, 2 x 4 B200 (CUDA) | 0 mismatched velocities and transition means over 100 steps | [Blog](docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md) |

### Qwen3-8B with vime

Use a compatible vime environment on an eight-GPU H100 or MI300X node.
Clone the project and follow the [installation guide](docs/getting_started/installation.md)
for your CUDA or ROCm build:

git clone https://github.com/RL-Align/RL-Kernel.git<br>
cd RL-Kernel

Complete the one-time [CUDA setup](docs/usage/qwen3-vime-consistency.md#cuda-quick-path)
or [ROCm setup](docs/usage/qwen3-vime-consistency.md#rocm-mi300x-and-gfx942).
Save the backend, Python, framework, model and data paths in .rlk-profile.json
or select a profile with RLK_REPRO_PROFILE. No launcher edits are needed.
The command below uses the same settings on both backends and disables
rollout logprob reuse by default. The [published benchmarks](#benchmark-highlights)
enabled reuse and used a different KL coefficient and response limit on H100.

```bash
./rlk run --tp 4 --rollout-tp 4 --temperature 0.7 --top-p 0.95 \
  --lr 5e-7 --kl-coef 0.01 --max-response-len 6912 --max-tokens-per-gpu 4096 --steps 200
```

Training TP and rollout TP are independent: choose 1, 2, 4 or 8. Training CP
defaults to 8 / TP; set --cp explicitly if needed. `run` defaults to consistency
mode and validates train/rollout logprobs.
Add --mode native for a native comparison, or replace run with plan to
inspect the command without launching a job.

On ROCm, this command selects Triton chunked Attention and sparse top-p
logprob/monitoring-entropy scoring. Training logprobs are independently
recomputed and validation requires bitwise agreement with rollout. Apply the
updated ROCm companion patches and rebuild the extension when updating.
With the supplied ROCm profile, a three-step check measured 58.29 s/step
versus native's 57.40 s (+1.55%), with zero raw-bit logprob mismatches.
Use `--steps 3` for that short check; timing depends on generated lengths and
the environment, and the native execution-record limitation is documented below.
See [ROCm performance reproduction](docs/usage/rocm-sparse-performance.md)
for the full comparison command, measurements and validation limits.

On CUDA, rollout CP and top-k are configurable too; this short check performs
two real updates and validates their artifacts:

```bash
./rlk verify --tp 1 --rollout-tp 1 --rollout-cp 8 --temperature 0.7 --top-p 0.95 --top-k -1
```

Rollout TP × CP must divide eight. CUDA accepts top-k -1 (disabled) or a
positive integer, and temperature 0 for greedy sampling. ROCm currently
requires top-k -1 and positive temperature. ROCm rollout CP > 1 remains
unvalidated, and verify is CUDA-only. See the
[CUDA/ROCm support table](docs/usage/cuda-rocm-consistency-audit.md#common-command)
and [measured H100 results](docs/usage/h100-matrix-validation.md) for exact coverage.

### DeepSeek-V4-Flash with verl

Hopper GPUs (H100 or H200); the full model needs 8 x H200. Setup builds vLLM from source and
downloads a checkpoint of about 160 GB, so allow 3 to 4 hours the first time.

```bash
git clone https://github.com/RL-Align/RL-Kernel && cd RL-Kernel
cd scripts/verl_e2e_lora

bash setup.sh rlkernel               # environment: RL-Kernel, vLLM, verl, DeepGEMM, FlashMLA
bash setup.sh data                   # checkpoint and DAPO-Math-17k

bash run.sh gate                     # 2 GPUs: byte-for-byte check of rollout, actor and training forward
bash run.sh rlkernel                 # 8 GPUs: 20 GRPO steps on the full 43 layers
```

The [published comparison](docs/blog/2026-12-02-rl-kernel-verl-dsv4-zero-mismatch.md#setup)
ran both stacks for 100 steps. RL-Kernel used DP8/EP8 for rollout and the verl
baseline used TP8/EP8. See the [run guide](scripts/verl_e2e_lora/README.md)
for experiment settings and the [verl guide](docs/integrations/orchestrators/verl/dsv4-zero-mismatch.md)
for command overrides.

### DeepSeek-V4-Flash on ROCm with verl

Two nodes with eight AMD Instinct MI308X (gfx942) GPUs each, official verl at `cc35929b` and RL-Kernel at
`15b25b94` on the [`dsv4-rocm`](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm) branch.
RL-Kernel registers its Megatron-based engine through `model.external_lib` and supplies the
vLLM worker; verl and vLLM are unmodified. The
[Plugin Recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/PLUGIN.md)
has the pinned dependencies, the launch command for the M2F-1, M2F-2 and M2F-3 layouts and the
acceptance checks; the [blog](docs/blog/2026-12-18-rl-kernel-verl-amd-dsv4-zero-mismatch.md#setup)
has the configuration and results.

One node with eight MI355X (gfx950) GPUs runs from `main`: see the
[image and commands](docs/integrations/orchestrators/verl/dsv4-rocm-plugin.md#one-node-with-eight-mi355x-gpus).

### DeepSeek-V4.1-Flash with verl

The DeepSeek-V4 requirements, plus about 196 GB of host memory per node for the Engram
tables. `MODEL_FAMILY=dsv41` selects a separate environment (torch 2.14, vLLM main) and the
V4.1 release.

```bash
git clone https://github.com/RL-Align/RL-Kernel && cd RL-Kernel
cd scripts/verl_e2e_lora

MODEL_FAMILY=dsv41 bash setup.sh rlkernel   # environment for DeepSeek-V4.1 (vLLM main)
MODEL_FAMILY=dsv41 bash setup.sh data       # checkpoint and DAPO-Math-17k

bash experiments.sh D41G                    # 8 GPUs: the 100-step run
```

RL-Kernel's extension is built inside the checkout for one torch version: to run both
DeepSeek-V4 and V4.1, use one checkout for each.

### MiniMax-H3 with verl-omni

FlowGRPO on text-to-video-and-audio generation, on two nodes with four H100 or B200 GPUs each. The code is
on the [`test-h3`](https://github.com/RL-Align/RL-Kernel/tree/test-h3) branch. Setup downloads about
210 GB of model and reward weights.

```bash
git clone -b test-h3 https://github.com/RL-Align/RL-Kernel && cd RL-Kernel

bash scripts/h3_verl_omni/setup.sh all     # locked environment, MiniMax-H3 and reward weights, prompts
bash scripts/h3_verl_omni/run.sh gate      # 2 steps: bitwise check of rollout and trainer
bash scripts/h3_verl_omni/run.sh rr        # 8 steps with RL-Kernel
bash scripts/h3_verl_omni/run.sh stock     # 8 steps of the stock verl-omni recipe
```

The [recipe guide](https://github.com/RL-Align/RL-Kernel/blob/test-h3/scripts/h3_verl_omni/README.md)
has the container image and the other GPU layouts; the
[blog](docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md#results)
has the 100-step results and a narrated video.

## Community and Contributions

Join us on [Slack](https://rl-align.slack.com/join/shared_invite/zt-46bxj7uyt-gEK3xzwSJr_lppJsZolR~g#/shared-invite/email)
or [WeChat](docs/community/wechat.md), and
[open an issue](https://github.com/RL-Align/RL-Kernel/issues) for bugs and feature requests.
We hold a weekly developer meeting on Google Meet, Saturdays 21:00–22:00 Beijing time
(UTC+8) — see the [community page](docs/community/README.md#developer-meeting).
Contributions to kernels, framework integrations, hardware adaptation, and benchmarks
are welcome. See the [contributing guide](docs/contributing/README.md).

## Acknowledgments

RL-Kernel builds on the work of the open-source AI infrastructure community, including
[vime](https://github.com/vllm-project/vime), [vLLM](https://github.com/vllm-project/vllm),
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM), and
[FlashInfer](https://github.com/flashinfer-ai/flashinfer).
We thank their contributors and everyone helping bring RL-Kernel to new accelerators.

Licensed under the [Apache License 2.0](LICENSE).
