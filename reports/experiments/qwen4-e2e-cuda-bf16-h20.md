# Qwen4-35B-A3B CUDA BF16 E2E Preflight Report (`QW4-61`, SM90 H20)

Date: 2026-12-24  
Work item: RFC #923 `QW4-61` (`qwen4_e2e_cuda_bf16`, CUDA)  
Branch: `feat/qw4-61-e2e-cuda-bf16` (base `upstream/test-qwen4-35b-a3b` @ `ae642c06`)

> **Status summary:** Checkpoint verification, 40-layer BF16 weight loading/memory sizing on
> 2 × NVIDIA H20 (96 GB), and paired A/B harness unit tests are **validated**. Full 40-layer
> vLLM teacher-forced rollout parity and paired 1/10/200-step `verl` GRPO runs remain **pending**
> due to two concrete upstream vLLM `0.35.0rc1` blockers documented below and in-flight PR
> dependencies (`#1246`, `QW4-50`, `#1121`, `#1119`, `#1136`, `#1120`).

---

## 1. Pinned Hardware & Software Provenance

Captured directly via `scripts/verl_e2e_qwen4/harness.py --mode preflight`:

| Field | Value |
| --- | --- |
| Model ID | `Qwen/Qwen4-35B-A3B` |
| Pinned HF / ModelScope revision | `849378c8db0d4537b7c6731738147378729d8920` / `04cbdb17f3178938b2528c7056c7115056fa285c` |
| `config.json` SHA-256 | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` (matches `QW4-01`) |
| `tokenizer_config.json` SHA-256 | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` (matches `QW4-01`) |
| `validate_architecture(..., trust_remote_code=True)` | **PASS** |
| GPU (bring-up host `n01`) | 2 × `NVIDIA H20` (96 GB HBM3, `sm_90`) — RFC #923 reference sizing is 1 × 8 H200 / B200 |
| NVIDIA Driver / CUDA | `580.178.04` / `13.0` |
| Python | `3.13.18` |
| PyTorch / Triton | `2.14.0+cu130` / `3.8.0` |
| vLLM / Transformers | `0.35.0rc1.dev1014+gea639809b` / `5.25.1` |
| Safetensors / FlashInfer | `0.8.0` / `0.7.6.post1` |
| `verl` / `veomni` / `fla` | not installed in this rollout probe environment (`null`) |

---

## 2. Validated: Real 40-Layer BF16 Load & Memory Sizing (`TP=2`, H20)

Command (`CUDA_VISIBLE_DEVICES=2,4`, `dtype=bfloat16`, `quantization=None`,
`kv_cache_dtype=nvfp4`, `max_model_len=2048`, `gpu_memory_utilization=0.55`,
`enforce_eager=True`, `enable_prefix_caching=False`, `VLLM_BATCH_INVARIANT=1`):

```text
Resolved architecture: Qwen4MoeForConditionalGeneration
Filesystem type for checkpoints: AUTOFS. Checkpoint size: 105.84 GiB. Available RAM: 1252.38 GiB.
Resolved Engram configuration: EngramConfig(cpu_offload=True, disk_offload=False, ...)
Loading weights took 174.00 seconds
Model loading took 33.59 GiB memory and 178.207024 seconds   (Worker_TP1)
Model loading took 33.59 GiB memory and 178.231489 seconds   (Worker_TP0)
Encoder cache can hold 16384 tokens of image embeddings across requests (0.06 GiB, taken from the KV cache).
Available KV cache memory: 17.08 GiB
```

**Takeaway:** All 40 BF16 layers with zero expert quantization (`quantization=None`, no
MXFP4/MXFP8) load cleanly across **2 × H20 (96 GB)** at **`33.59 GiB/GPU`** weights (with frozen
PLE tables automatically CPU-offloaded) and leave **`17.08 GiB/GPU`** for KV cache at
`gpu_memory_utilization=0.55`.

---

## 3. Blockers Discovered in vLLM `0.35.0rc1.dev1014+gea639809b` on SM90 H20

Two distinct blockers prevented completion of the 40-layer teacher-forced `nvfp4` vs `auto`
generation step in this environment:

1. **`VLLM_BATCH_INVARIANT=0` (default mode) — missing `cutlass` dependency**
   - `vllm/models/qwen4_exp/nvidia/hyperconnection.py:182` unconditionally imports
     `from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m` on SM80/90/100/120
     when `VLLM_BATCH_INVARIANT=0`, raising `ModuleNotFoundError: No module named 'cutlass'`.
   - Additionally, FlashInfer kernels were disabled in this runtime because `flashinfer-cubin`
     and `nvcc`/`ninja` are absent.
2. **`VLLM_BATCH_INVARIANT=1` (strict rollout mode) — `PLE_SHORT_CONV_ATTN` unsupported**
   - After loading all 40 BF16 layers cleanly (Section 2), KV cache initialization failed with:
     ```text
     RuntimeError: VLLM batch_invariant mode is not supported for PLE_SHORT_CONV_ATTN.
     ```
   - Source: `vllm/v1/attention/backends/short_conv_attn.py:147` (`return "PLE_SHORT_CONV_ATTN"`).
   - **Actionable coordination note for `QW4-48` (`#1121`) and `QW4-61` Path B:** vLLM's native
     `VLLM_BATCH_INVARIANT=1` mode must either gain a deterministic `PLE_SHORT_CONV_ATTN` backend
     or be overridden by the RL-Kernel vLLM model plugin for layer `1` (`ple_layer_ids: [2]`).

---

## 4. Validated vs Pending Checklist

| Item | Status | Evidence |
| --- | --- | --- |
| `QW4-01` checkpoint SHA-256 & `validate_architecture` | ✅ Validated | `config_matches_qw4_01=true`, `tokenizer_matches_qw4_01=true` |
| 40-layer BF16 weight load & VRAM sizing on 2 × H20 (`TP=2`) | ✅ Validated | `33.59 GiB/GPU` weights, `17.08 GiB/GPU` KV budget @ `0.55` util |
| Paired A/B contract harness & launcher (`DRY_RUN=1`) | ✅ Validated | `tests/validation/e2e/test_qwen4_e2e_cuda_bf16.py` (6/6 passed) |
| 40-layer `nvfp4` vs `auto` teacher-forced logprob diff | ⏳ Blocked/Pending | Needs `cutlass` + `flashinfer-cubin` (non-BI) or `PLE_SHORT_CONV_ATTN` BI support |
| Path A (`verl + VeOmni`) 1/10/200-step GRPO baseline | ⏳ Pending | Needs `verl` + `VeOmni` + `#1246` (`QW4-07`) + `QW4-03`/`QW4-49`/`QW4-55` |
| Path B (`verl + RL-Kernel`) strict 0-mismatch A/B | ⏳ Pending | Needs `QW4-50`, `#1121` (`QW4-48`), `#1119` (`QW4-54`), `#1136` (`QW4-53`), `#1120` (`QW4-65`) |
