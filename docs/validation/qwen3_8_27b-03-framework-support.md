# Qwen3.8-27B framework support gate (RFC #954 row 03)

What the native VIME stack (Megatron training, vLLM rollout) can do with Qwen3.8-27B, where
each capability comes from, and the revisions it was read and checked at. Checked 2026-12-17,
CUDA, stage S1. It covers the native stack only; RL-Kernel strict bindings are rows 38 and 39.

## Pinned container

| Item | Value |
| --- | --- |
| Image | `vllm/vime@sha256:764243f1d3be79359906fbfb0609906d3e644fabba0871afd2fbe35193c72f0f` (multi-arch index) |
| Platform manifest used here | linux/amd64 `sha256:a28bef767e066aae285f9f09d9e7fa49d6d8566de906aea2208a35a75d67e373` |
| Tag at check time (informational) | `vllm/vime:slime-8ec3d9edd9d1-vime-a29de73749b3` |

The published image is layered on earlier VIME releases. It is not a clean build of VIME's
`docker/Dockerfile`, so the revisions below were read from the image's file system, not from
the Dockerfile. Pin the digest; `latest` moves.

`enroot import` (tried on one cluster) fails on this image while converting whiteouts
(`failed to create ovlfs whiteout ... /root/vime: File exists`).
`tools/validation/qwen3_8_framework_gate/unpack_image.py` applies the layers with the OCI
semantics and checks every blob against its digest.

## Revisions in the image

| Component | Revision | Upstream location | Image-only changes |
| --- | --- | --- | --- |
| VIME | `a29de73749b3f3a9da521b4db0789c7b73c5b735` (`vime 0.4.0`, clean tree) | `vllm-project/vime` `main` | none |
| Megatron-LM | `ae76c60e6c35d913867d6dd7bad0f30b128b54e7` (`megatron-core 0.20.0`) | `NVIDIA/Megatron-LM` **`dev`**, not `main` | VIME `megatron.patch`, 10 files |
| vLLM | `83c078d955cd6e0c63d3b12abe669c8de936a370` (`0.32.1rc1.dev361`) | `vllm-project/vllm` `main` (ancestor) | 12 VIME patches |
| transformers | `5.20.2` | release | not checked |
| FLA (training) | `flash-linear-attention 0.5.2` | release | not checked |
| FLA (rollout) | copy vendored in vLLM at the commit above | vLLM `main` | none |
| CUDA | toolkit `13.0.2` (nvcc `13.0.88`), `torch 2.14.0+cu130` | vLLM base image | |
| Other | `flashinfer 0.7.2`, `flash-attn 2.8.3`, `flash-attn-3 3.0.0`, `tilelang 0.1.12`, `triton 3.8.0`, `transformer_engine 2.18.0+27486e03`, `nccl 2.30.7`, `ray 2.59.0`, Python 3.12.3 | | |

`flash_qla` is not installed, so `--qwen-gdn-backend flashqla` is unavailable in this image.

Source check: every `.py` file that the image's vLLM shares with `83c078d` plus the 12 patches
(applied in VIME's Dockerfile order) is byte-identical (2,940 files); the image adds only
generated and vendored third-party files. Megatron's 786 `megatron/**/*.py` files are
byte-identical to `ae76c60e` plus `megatron.patch`.

## Capabilities

"main" means the upstream project's `main` branch at the revision above. "image" means the
behavior exists only through VIME's patches inside the image. No capability on the CUDA path
needs an open PR.

| Capability | Path | Where it lives | Checked by | Result |
| --- | --- | --- | --- | --- |
| Load, rollout | vLLM `Qwen3_5ForConditionalGeneration` | vLLM main | ran: 4-layer random-weight model | pass |
| Load, training | HF → Megatron `qwen3_5` converter, native GDN weight mapping | VIME main | ran: VIME converter tests (synthetic tensors) | 60 passed |
| Load, released checkpoint | both sides | | not run (rows 62, 64) | unverified |
| Train provider | `vime_plugins.models.qwen3_5` with `--qwen-gdn-implementation megatron` | VIME main | ran: import only | pass |
| GDN forward / backward | Megatron `GatedDeltaNet`, FLA chunk kernel | GDN module on Megatron `main` and `dev`; pinned commit is `dev` | ran: Megatron unit tests, 1 GPU | 27 passed, 1 skipped; decode 4 passed |
| Attention output gate | Megatron `attention_output_gate` option, which VIME sets | option in `attention.py` and `transformer_config.py` on Megatron `main` (since `65dccab`) and `dev`; the `attention_output_gate.py` helper and `test_attention_output_gate.py` are on the pinned `dev` commit only | ran on the pinned commit: Megatron unit tests; not run on `main` | 50 passed |
| Full 64-layer training step | VIME actor + Megatron | | not run (row 05) | unverified |
| TP / CP / SP for GDN | Megatron native GDN | Megatron `dev` | not run: a 4-rank run of these tests did not finish | unverified |
| Rollout, GDN prefill | FlashInfer kernel (`requested=auto`); the CuTe-DSL Blackwell kernel on SM100, a JIT-compiled FlashInfer kernel on SM90 | vLLM main | ran (SM90, SM100) | pass |
| Rollout, attention | vLLM auto selection: `FLASH_ATTN` on SM90, `FLASHINFER` on SM100 | vLLM main | ran (SM90, SM100) | pass |
| Rollout, GDN decode | vendored FLA: packed Triton recurrence for decode-only batches (`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE`, default on), `fused_sigmoid_gating_delta_rule_update` for mixed batches | vLLM main | read from source; the smoke test generates tokens but the kernel id is not logged | dispatch unverified |
| Logprob return | `logprobs_mode=processed_logprobs` | vLLM main | ran | finite, aligned with tokens |
| Logprobs of the top-p support | `return_sampling_mask_logprobs`, required by the recipe (top-p 0.95 with score centering) | **image** (`vllm-score-centering.patch`) | ran | aligned with the sampling mask |
| Weight sync, NCCL (recipe default) | VIME `update_weight` → vLLM weight transfer engine | VIME main, vLLM main | import and source only | unverified |
| Weight sync, disk, full | `reload_weights` RPC | VIME main, vLLM main | ran: swap to other weights and back | logprobs change, then restore bit for bit |
| Weight sync, disk, delta | `pull_weights` RPC | **image** (`vllm-pull_weights.patch`) | not run | unverified |
| Native GDN → HF names on publish | fused `in_proj` split into `qkv` / `z` / `b` / `a` | VIME main | ran: VIME converter tests | pass |
| Multi-node | Ray actor groups; recipe uses 3 training and 3 inference nodes | VIME main | read from source only | unverified |
| RL-Kernel strict GDN, attention, logprob bindings | rows 38, 39 | not on `main` or `test-qwen38-27b` | | missing |

Runtime checks ran on one NVIDIA H100 (driver 580.178.04), the hardware row 03 names, and on one
NVIDIA B200 (driver 580.126.20). Both runs gave the same test counts.
The gate's failure conditions were added after these two runs; with them it passed again on the
B200 with the same counts, and has not been rerun on the H100.

## What rows 38, 39 and 62 should know

1. **Megatron `deterministic_mode` is not a strict path for this recipe.** For GDN it requires
   `gdn_kernel_backend="torch"` (covered by the unit tests above), and the module rejects packed
   sequences in deterministic mode (read in `gdn.py`). VIME passes packed sequences.
2. **Training and rollout run different GDN code.** Training uses pip FLA 0.5.2; rollout uses
   FlashInfer for prefill and vLLM's vendored FLA for decode.
3. **The Megatron pin is a `dev` commit.** `main` has the `attention_output_gate` option but not the helper
   module or its unit tests, so the 50 passed above do not carry over to `main`; a move needs that checked again.
4. **One logprob field.** VIME starts vLLM with `processed_logprobs`; the raw model logp that
   RFC §4 item 14 asks for is not part of the native path (row 25).

## Open upstream work seen, not required for CUDA

VIME #512 and #548 (Ascend GDN head TP) and #635 (NPU Qwen3.8-Flash-Next). The search covered
open PR titles for Qwen3.5 / Qwen3.8 / gated delta, so it is not exhaustive.

## Reproduce

```bash
python tools/validation/qwen3_8_framework_gate/unpack_image.py \
  sha256:a28bef767e066aae285f9f09d9e7fa49d6d8566de906aea2208a35a75d67e373 "$WORK/img"
mksquashfs "$WORK/img/rootfs" "$WORK/vime.sqsh" -all-root -comp zstd
# inside that image, one GPU
bash tools/validation/qwen3_8_framework_gate/run_gate.sh "$META" "$OUT"
```

`run_gate.sh` exits non-zero when a step fails, an import or vLLM architecture is missing, or the
rollout check fails: every logprob finite and <= 0, sampling mask aligned with the tokens, and a disk
weight reload that changes the output and then restores it bit for bit.

`$META` holds the non-`.safetensors` files of `Qwen/Qwen3.8-27B` at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0` (the revision row 01 pins). No weights are needed:
the rollout check builds a 4-layer (3 GDN + 1 attention) random-weight model. It is a smoke
test, not the row 07 fixture and not full-model evidence.
