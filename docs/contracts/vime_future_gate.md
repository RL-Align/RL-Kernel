# Kimi-K3.1 Vime Future Gate (RFC #924 Item 45)

This item is a documentation and gate task. It adds no CUDA kernel, no ROCm kernel and no change to
any existing operator. It records what Vime lacks for Kimi-K3.1, ties each gap to the PR that would
close it, defines the evidence a future Vime bring-up must supply, and measures the RL-Kernel
kernels that Vime's existing providers already bind at K3.1 shapes.

Under the RFC's G5 rule, Vime bring-up needs its own evidence and must not block text CUDA closeout.
It is optional and sits behind item 02 (see [framework_support_gate.md](framework_support_gate.md)).

- Gate module: `rl_engine/validation/k31_vime_future_gate.py`
- Tests: `tests/validation/test_k31_vime_future_gate.py` (CPU), `tests/integrations/orchestrators/vime/test_vime_provider_k31_shapes_cuda.py` (H20)
- Benchmark and charts: `benchmarks/benchmark_kimi_k31_vime_future_gate.py`, `docs/assets/validation/kimi-k31-vime-future-gate/`

## Gate rule

1. `evaluate_vime_gate(smoke_artifact=None)` returns `BLOCKED` and lists every unmet requirement
   (V01..V13) until it is given a smoke artifact that passes `validate_smoke_artifact` and the item-02
   framework gate is consistent.
2. `assert_vime_baseline_claim_allowed()` raises unless the gate is not blocked. No document, table or
   comparison may call anything a "Vime baseline" while it raises.
3. Consistency with item 02 is a hard check. `check_framework_gate_consistency` fails if
   `k31_framework_support_gate` records Vime as anything other than `unsupported` on any of the six
   capability axes without a valid smoke artifact, if the Vime record is missing, is not
   `RL-Align/vime` / `future_gate`, or is marked merged to `main`. This item does not change any item-02
   verdict.
4. If a valid smoke artifact does arrive, the gate reports `SMOKE_VALIDATED` and
   `framework_gate_update_required`: the item-02 record must then be updated by a separate change.
5. Every check fails closed. The validator rejects unknown fields, missing fields, wrong types
   (`bool` is not an `int`), placeholder strings, all-zero or single-character hashes, and any raised
   exception.

## Audited revisions (2026-12-07)

| Repo | SHA | What it is |
| --- | --- | --- |
| `RL-Align/vime` | `b9ecdf5d6b359e9421aabc9a90ffb6bb666f6716` | `main` HEAD (merge of PR #44, 2026-08-28); tree `2479a14af4db3717e47a88638f397cbe4ba0217e` |
| `RL-Align/vime` | `c80200e7aef08edc918e50a3998ea981bd689934` | companion-patch base pinned by `examples/vime_qwen3_8b_tp4_cp2_200/companion_patches/sources.json`; its tree is identical to the `main` HEAD tree, so every `main` finding holds for it |
| `RL-Align/vime` | `4a25438f5172aa75a076a51574a0564937757aa1` | companion "tested commit"; GitHub answers `not our ref`, so it cannot be fetched. Only the patch that recreates it is available, and that patch touches no model, converter, registry or rollout-engine file (Qwen3 launch scripts, `linear_logp_provider.py`, `loss.py`, `model.py`, vLLM arguments/engine/rollout, tests) |
| `vllm-project/vllm` | `752a3a504485790a2e8491cacbb35c137339ad34` | tag `v0.25.1`, Vime's CUDA base image |
| `vllm-project/vllm` | `43914dd743ab0500abcd69fe072e02465c944dcf` | `VLLM_TAG` of Vime's ROCm Dockerfile |
| `vllm-project/vllm` | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | tag `v0.34.0`, newest audited tag; registers K3.1 |
| `NVIDIA/Megatron-LM` | `1dcf0dafa884ad52ffb243625717a3471643e087` | Vime's pinned Megatron |
| `ISEEKYAN/mbridge` | `89eb10887887bc74853f89a4de258c0702932a1c` | Vime's pinned mbridge |
| `radixark/Megatron-Bridge` | `07d61e1547a8356cc34928f7eb20226d2f9db3fa` | Vime's pinned Megatron-Bridge |
| `RL-Align/RL-Kernel` | `8990c226ddc7a0d906a0defd41d5bd9566f8fd05` | `test-kimi-k31` base used for the provider findings |

## Gap table with evidence

Every entry is machine-checked: `benchmarks/benchmark_kimi_k31_vime_future_gate.py --verify-evidence`
re-reads read-only snapshots of the repositories at the SHAs above, confirms each `path:line` still holds the
quoted text, and re-runs each absence search. All 43 evidence entries verified (no Vime code was run or
imported). Absence evidence reads "searched patterns P in scope S of tree SHA T".

| ID | Gap | Status | Key evidence |
| --- | --- | --- | --- |
| V01 | No Kimi-K3.1 / `kimi_k3` / `kimi_linear` model registry or Megatron provider | missing | absent: `kimi[_-]?k3`, `kimik3`, `kimi_linear`, `KimiLinear`, `k3\.1`, `\bk31\b` in the whole `main` tree. The only Kimi recipes are K2 (`scripts/models/kimi-k2-thinking.sh:30` MLA, `:45` 384 experts). `vime_plugins/mbridge/__init__.py:12` exports ten bridges, none Kimi |
| V02 | No HF to Megatron converter or bridge | missing | `vime/backends/megatron_utils/megatron_to_hf/__init__.py:34` dispatch by model name, `:62` raises `Unsupported model`. Pinned mbridge tree has no `kimi`/`kda`/`moonshot` path. Pinned Megatron-Bridge only has `KimiK2ForCausalLM` (`kimi_bridge.py:36`) |
| V03 | No KDA linear attention with conv state | missing | absent: `\bkda\b`, `kimidelta`, `kimi_delta`, `KimiDeltaAttention`, `kda_`. Nearest is Qwen GDN (`vime_plugins/models/qwen3_next.py:25`, `qwen_gdn_backend.py:28`), a different recurrence. Pinned Megatron-LM has `megatron/core/ssm/gated_delta_net.py` but no KDA path |
| V04 | No Gated DSA / 32x128 indexer / top-2048 contract | partial | DSA analogue exists: `vime_plugins/mbridge/deepseek_v32.py:8`, `vime_plugins/models/glm5/glm5.py:29,75` (GLM-5 tilelang indexer). absent: `gated_dsa`, `dsa_gate`, `gated[_-]sparse` |
| V05 | No AttnRes | missing | absent: `attn_?res`, `attention_?residual`, `AttnRes` in the whole tree |
| V06 | No SiTU-GLU | missing | absent: `situ[_-]?glu`, `situglu`; recipes only expose `--swiglu` (`kimi-k2-thinking.sh:26`) |
| V07 | No latent MoE (896 experts, top-16); router-bias export only for other models | partial | absent: `latent_moe`, `moe_latent`, `latent_expert`, ...; no recipe with 890+ experts. `e_score_correction_bias` is mapped for other models (`megatron_to_hf/deepseekv3.py:131`) |
| V08 | No MXFP4 compressed-tensors expert format | missing | `megatron_to_hf/processors/__init__.py:14` "only int4 at the moment", `:17` unknown quant methods such as mxfp4 are passed through as BF16. This is the silent BF16 substitution that item 10 forbids. MXFP4 appears only in an offline GPT-OSS tool (`tools/preprocess_gpt_oss.py:26`) |
| V09 | No routed-expert LoRA, no adapter-only weight sync | missing | absent: `lora_rank/alpha/adapter`, `enable_lora`, `--lora`, `peft`, `LoraConfig`, `LoRARequest`, `adapter-only` in `vime`, `vime_plugins`, `scripts`, `train*.py` (only MLA `q_lora_rank` flags exist). Weight update streams full tensors (`update_weight_from_tensor.py:106`) |
| V10 | Rollout engine does not know K3.1 | missing | Vime's only backend is vLLM (`vime/backends/vllm_utils/vllm_engine.py:124`; SGLang appears only in comments). CUDA base `vllm/vllm-openai:v0.25.1` (`docker/Dockerfile:1`) and ROCm `VLLM_TAG="43914dd74"` (`docker/Dockerfile.rocm:157`) have no `KimiK3*` in `registry.py` (only `KimiLinear`, `KimiVL`, `KimiK25`). vLLM v0.34.0 registers `KimiK31ForConditionalGeneration` (`registry.py:493`); earlier tags were not bisected |
| V11 | No MoonViT-V2 path (Phase B) | missing | absent: `moonvit`, `moon_vit`, `moon-vit`. Vime VLM support is Qwen3-VL and GLM-4V-MoE only (`vime_plugins/megatron_bridge/glm4v_moe.py:173`) |
| V12 | RL-Kernel's Vime providers cover only selected logprob and a ROCm-only attention core | partial | `providers/logp.py:190`; `providers/attention.py:40` imports the ROCm backend only. No `kda`/`attnres`/`situ_glu`/`moonvit`/`mxfp4`/`latent` anywhere in `rl_engine/integrations/orchestrators/vime` |
| V13 | No K3.1 recipe and no independent full train+rollout smoke | missing | RL-Kernel's only Vime evidence is the Qwen3-8B TP4/CP2 companion patch (`sources.json:4-5`). absent: the K3.1 name patterns in `scripts` and `examples` |

For planning a port: the item-02 gate records Miles PRs #4666 (`miles_plugins/mbridge/kimi_k31.py`,
DSA indexer) and #4667 (W4A16 MXFP4 experts, routed-expert LoRA, adapter-only weight sync) as the
reproducible K3.1 reference. They are the natural source for the Vime-side PRs above; this item does
not audit them further.

## Required PRs

Vime-side PRs do not exist yet (every "none open" below). RL-Kernel-side entries use the issue #924
table as of 2026-12-07; the gate module asserts that its snapshot of those PR numbers matches.

| Gap | Vime-side PR needed | RL-Kernel items (PR) |
| --- | --- | --- |
| V01 model provider | K3.1 Megatron provider + recipe | 01 (open), 05 (open), 07 (#970) |
| V02 converter | K3.1 mbridge bridge + `megatron_to_hf` converter + dispatch | 05 (open), 41 (#979) |
| V03 KDA | KDA layer spec (conv + recurrent state); needs a Megatron newer than the pin or a patch | 11, 12, 13 (#930), 19 (#967) |
| V04 Gated DSA | Gated-DSA spec reusing the GLM-5 indexer scaffolding | 14 (open), 15 (open), 16 (#932), 17 (open), 18 (#971) |
| V05 AttnRes | AttnRes decoder-block spec | 24 (#935) |
| V06 SiTU-GLU | SiTU-GLU activation hook | 23 (#931) |
| V07 latent MoE | latent-MoE spec + router/expert export | 20 (#958), 21 (open) |
| V08 MXFP4 | MXFP4 quantizer/loader; fail closed on unknown quant methods | 10 (open), 22 (open) |
| V09 LoRA | LoRA training, adapter-only sync, vLLM LoRA loading | 25 (#968), 41 (#979), 50 (#972) |
| V10 rollout engine | bump the CUDA and ROCm vLLM pins to a K3.1-capable release; rebase `docker/patch/*/vllm.patch` | 44 (open); vLLM itself needs no change from v0.34.0 |
| V11 MoonViT | K3.1 VLM bridge | 58 (#973), 59 (#969), 60 (in progress) |
| V12 providers | none (RL-Kernel side) | 26 (open), 42 (#980), 06 (#966), plus a new RL-Kernel PR for KDA/DSA/AttnRes/SiTU-GLU/MoE/MXFP4 provider entry points |
| V13 recipe and smoke | K3.1 recipe + CI smoke that emits the artifact below | 03 (#986), 42 (#980) |

## Smoke artifact schema

The future independent full train+rollout smoke must produce one JSON object with exactly these
fields (schema `rlkernel.k31.vime_smoke.v1`). Any missing, extra, mistyped or inconsistent field makes
the gate stay `BLOCKED`.

| Field | Rule |
| --- | --- |
| `schema_version` | `rlkernel.k31.vime_smoke.v1` |
| `platform` | `cuda` or `rocm` |
| `vime.repo`, `vime.commit` | `RL-Align/vime`; 40-char lowercase hex SHA |
| `rl_kernel.commit` | 40-char lowercase hex SHA |
| `checkpoint.repo_id`, `checkpoint.revision` | `moonshotai/Kimi-K3.1-Pro`; 40-char SHA |
| `rollout_engine.name`, `.version`, `.supports_k31_architecture` | `vllm` or `sglang`; non-placeholder version string; literally `true` |
| `optimizer_update.policy_version_before`, `.policy_version_after`, `.optimizer_steps` | ints; after greater than before; steps at least 1 (a real optimizer update) |
| `optimizer_update.weights_sha256_before`, `.weights_sha256_after`, `.rollout_refreshed_policy_version` | 64-char SHA-256, must differ; refreshed version equals `policy_version_after` |
| `logprobs.trainer_source`, `.copied_from_rollout` | `independent_recompute`; literally `false` (RFC rule 1) |
| `logprobs.tokens_compared`, `.mismatched_tokens` | ints; tokens above 0; mismatches in range (reported, not required to be 0 for a bring-up smoke) |
| `logprobs.trainer_policy_version`, `.rollout_policy_version` | both equal `policy_version_before` (same-version comparison) |
| `logprobs.trainer_forward_calls` | int at least 1: a real trainer forward ran |
| `logprobs.trainer_logprobs_sha256`, `.rollout_logprobs_sha256`, `.recompute_trace_sha256` | SHA-256; the trace must be a distinct artifact |
| `artifacts` | SHA-256 for `vime_train_log`, `rollout_log`, `optimizer_update_log`, `trainer_logprobs`, `rollout_logprobs`, `recompute_trace`; the last three must equal the matching `logprobs` hashes |
| `covered_requirement_ids` | must contain every requirement id V01..V13 and nothing unknown |

Copied rollout logprobs are rejected by `copied_from_rollout`, `trainer_source`,
`trainer_forward_calls`, the distinct recompute trace, and the same-version policy check. Equal
trainer and rollout logprob hashes are allowed only with zero mismatches and a real recompute trace,
because a bit-exact strict run legitimately hashes equal; hash equality alone is never accepted as proof.

## CUDA evidence: Vime-bound kernels at K3.1 shapes

Hidden 7168, vocabulary 163840, one NVIDIA H20 (sm_90, 96 GB, 4.0 TB/s HBM, measured copy roof in the
results), torch 2.8.0+cu128. Three RL-Kernel paths sit behind Vime's existing providers:

| Path | Vime entry | Kernel |
| --- | --- | --- |
| `logp_provider` | `providers/logp.py:provider` | WS2 vocab-parallel tile reference (torch ops running on the GPU; the CUDA build has no native kernel here) |
| `local_logits_sm90` | `providers/linear_logp_provider.py`, reused local logits | `sm90_deterministic_logp_from_local_logits_tp` (CUDA), TP=1 via a world-size-1 NCCL group |
| `fused_linear_logp_sm90` | `providers/linear_logp_provider.py`, strict hidden route | `sm90_deterministic_linear_logp` (CUDA fused LM head + logp) |

The Vime attention provider is ROCm-only: on this CUDA device the call fails with the registry's
"No attention backend supports the requested WS2 contract on cuda" error. It is recorded as having no
CUDA path rather than being forced to run.

Measured with `benchmarks/benchmark_kimi_k31_vime_future_gate.py` (median latency, `triton.testing.do_bench`).
"row alone" computes rows 0, T/2 and T-1 on their own and compares bits with the same rows inside the
batch; "reversed batch" feeds the batch in reverse order and compares bits after un-reversing.

| Path | T | ms provider | ms torch | speedup | run-to-run bitwise | row alone bitwise | reversed batch bitwise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `logp_provider` | 1 | 5.21 | 0.045 | 0.01x | yes | yes | yes |
| `logp_provider` | 64 | 5.76 | 0.126 | 0.02x | yes | yes | yes |
| `logp_provider` | 1024 | 6.38 | 1.576 | 0.25x | yes | **no** (1.9e-6) | yes |
| `logp_provider` | 4096 | 15.87 | 6.19 | 0.39x | yes | yes | yes |
| `local_logits_sm90` | 1 | 0.390 | 0.045 | 0.12x | yes | yes | yes |
| `local_logits_sm90` | 64 | 0.403 | 0.128 | 0.32x | yes | yes | yes |
| `local_logits_sm90` | 1024 | 1.053 | 1.577 | 1.50x | yes | yes | yes |
| `local_logits_sm90` | 4096 | 3.608 | 6.19 | 1.72x | yes | yes | yes |
| `fused_linear_logp_sm90` | 1 | 13.85 | 0.68 | 0.05x | yes | yes | yes |
| `fused_linear_logp_sm90` | 64 | 13.90 | 1.19 | 0.09x | yes | yes | yes |
| `fused_linear_logp_sm90` | 1024 | 33.35 | 18.57 | 0.56x | yes | yes | yes |
| `fused_linear_logp_sm90` | 4096 | 116.89 | 73.64 | 0.63x | yes | yes | yes |

The torch reference is fp32 `log_softmax` over the full row then gather (for the fused path it is
preceded by a bf16 cuBLAS GEMM, so the logits are rounded to bf16 first). Maximum absolute difference
to torch: 1.9e-6 for the two logits paths, up to 7.8e-3 for the fused path (different rounding point
and reduction tree; not a bitwise comparison).

Findings, stated as measured:

- All three paths run at hidden 7168 / vocab 163840 and are run-to-run bitwise at every token count.
- The two CUDA kernels are batch invariant (row alone and reversed batch bitwise) at every count
  tested.
- The Vime `logp` provider path (torch ops, 64 vocab tiles) is **not** fully batch invariant: at
  T=1024 a sampled row alone differs from the same row inside the batch by 1.9e-6 (one fp32 step of
  the logp), while T=1, 64 and 4096 match. The reduction shape follows the batch size. The WS2 tile
  reference is designed for cross-TP bitwise identity, not batch invariance, and this provider has no
  native CUDA kernel. The GPU test therefore characterizes it (difference below 1e-4) instead of
  asserting bitwise row independence. It is also slower than torch at every count (0.01x to 0.39x),
  dominated by the per-tile Python loop and validation syncs.
- The strict local-logits kernel beats torch from T=1024 (1.50x, 1.72x at T=4096) and is slower below.
- The strict fused linear_logp is slower than the cuBLAS-plus-torch reference at every count (0.05x to
  0.63x). Its latency is nearly flat for T up to 64 (about 13.9 ms), i.e. it is bound by streaming
  the 2.35 GB LM-head weight with the fixed vocab-split schedule of the strict contract, which uses
  about 170 GB/s of the 4 TB/s HBM at small T. That is the price of the frozen reduction contract.

### H20 roofline

Roofs from `benchmarks/common/roofline.py` (H20: 4.0 TB/s HBM; FP32 44 TFLOP/s; BF16 tensor 148
TFLOP/s). Useful work: logits paths 4 FLOP per logit and one bf16 read of the logits; fused path
2*T*D*V FLOP plus one read of the weight. Point T=1 is omitted from the plot.

| Kernel | FLOP/byte | bound | % of roof |
| --- | --- | --- | --- |
| `logp_provider` T=4096 | 2 | memory | 2.1% |
| `local_logits_sm90` T=1024 | 2 | memory | 8.0% |
| `local_logits_sm90` T=4096 | 2 | memory | 9.3% |
| `fused_linear_logp_sm90` T=64 | 64 | compute (BF16) | 7.3% |
| `fused_linear_logp_sm90` T=1024 | 1020 | compute (BF16) | 48.7% |
| `fused_linear_logp_sm90` T=4096 | 4000 | compute (BF16) | 55.6% |

The logits paths are memory-bound and far from the HBM roof (the strict reduction contract, not a
bandwidth limit, sets their speed); the fused path reaches about half of the BF16 tensor roof at
large T. Full tables are in `docs/assets/validation/kimi-k31-vime-future-gate/summary.md` and
`results.json`.

### Coverage matrix (K3.1 op to Vime provider)

| K3.1 op | RFC items (PR) | Vime provider | CUDA run |
| --- | --- | --- | --- |
| selected logprob, vocab 163840 | 26 (open) | present | above |
| dense attention core | 14 (open) | present, ROCm only | not runnable on CUDA |
| KDA scan / decode / backward | 11-13 (#930), 19 (#967) | MISSING | - |
| Gated DSA indexer, top-2048, sparse attention | 15 (open), 16 (#932), 17 (open), 18 (#971) | MISSING | - |
| AttnRes | 24 (#935) | MISSING | - |
| SiTU-GLU | 23 (#931) | MISSING | - |
| latent MoE router / expert mapping | 20 (#958), 21 (open) | MISSING | - |
| MXFP4 dequant / grouped expert GEMM | 10 (open), 22 (open) | MISSING | - |
| expert / all-linear LoRA epilogues | 25 (#968) | MISSING | - |
| MoonViT-V2 encoder and merge | 58 (#973), 59 (#969) | MISSING | - |

Charts: `vime-gate-matrix.png` (requirements by status plus provider coverage), `vime-gate-perf.png`,
`vime-gate-roofline.png`.

## Scope

- Evidence is as of 2026-12-07 and covers the exact SHAs above; Vime `main` and the pins can move.
- The tested companion commit `4a25438f` could not be fetched; findings rest on its base `c80200e7`
  (same tree as `main` HEAD) plus the patch contents.
- vLLM was checked at the three SHAs above only; the first release that registers K3.1 between
  v0.25.1 and v0.34.0 was not bisected.
- No Vime code was run, imported or built. The GPU measurements run RL-Kernel kernels only, on one
  H20 with TP=1/CP=1: real multi-GPU NCCL, TP/EP/CP topologies and the 93-layer model are not covered.
- ROCm was not run here. Only the static facts about the ROCm provider and Vime's ROCm vLLM pin are
  recorded.
- The ops with no Vime provider (KDA, Gated DSA, AttnRes, SiTU-GLU, latent MoE, MXFP4, LoRA, MoonViT)
  are marked MISSING; this item writes no kernels for them.
- Nothing here is a Vime baseline. The gate stays `BLOCKED`.
