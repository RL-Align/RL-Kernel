# Qwen4-35B-A3B CUDA BF16 E2E Report (`QW4-61`, SM90 H20)

Date: 2026-12-24  
Work item: RFC #923 `QW4-61` (`qwen4_e2e_cuda_bf16`, CUDA)  
Branch: `feat/qw4-61-e2e-cuda-bf16` (base `upstream/test-qwen4-35b-a3b` @ `7d2e38e7`)

> **Status summary:** Checkpoint verification, 40-layer BF16 weight loading/memory sizing on
> 2 × NVIDIA H20 (96 GB), **full 40-layer BF16 `nvfp4` vs `auto` teacher-forced vLLM rollout
> logprob comparison** (on `aic-n02`, zero expert quantization), **paired full 40-layer BF16 Path A
> (`verl @ 73b8661 + VeOmni @ 3336c403 + vLLM ea639809b + QW4-07`, `R3`, `SwapAdamW`) 1-step GRPO
> runs for `BF16_KV_FP4` (`KV_FP4=on`) vs `BF16_KV_FP4_OFF` (`KV_FP4=off`)** (on `aic-n06`
> 4 × H20), launcher alignment with `verl @ 73b8661` (shared with `#1120`), integration of merged
> upstream contracts (`#1246`, `#1136`, `#1120`), and paired A/B harness unit tests are
> **validated**. Reference 8-GPU 10/200-step Path A and Path B strict 0-mismatch A/B GRPO runs
> remain **pending** (Path B needs `QW4-50` and `#1121`).

---

## 1. Pinned Hardware & Software Provenance

Captured directly via `scripts/verl_e2e_qwen4/harness.py`:

| Field | `n01` (load & BI probe) | `aic-n02` (40-layer `nvfp4` vs `auto` probe) |
| --- | --- | --- |
| Model ID | `Qwen/Qwen4-35B-A3B` | `Qwen/Qwen4-35B-A3B` |
| Pinned HF / ModelScope / `verl` rev | `849378c8db0d4537b7c6731738147378729d8920` / `04cbdb17f3178938b2528c7056c7115056fa285c` / `73b8661` (`#1120`) | same |
| `config.json` SHA-256 | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` (`QW4-01` match) | same |
| `tokenizer_config.json` SHA-256 | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` (`QW4-01` match) | same |
| GPU / SM | 2 × `NVIDIA H20` (96 GB, `sm_90`) | 2 × `NVIDIA H20` (96 GB, `sm_90`, GPUs 5 & 7) |
| Driver / CUDA | `580.178.04` / `13.0` | `535.161.08` + `cuda-compat-13-0` (`580.196.11`) / `13.0` |
| Python / PyTorch / Triton | `3.13.18` / `2.14.0+cu130` / `3.8.0` | `3.13.18` / `2.14.0+cu130` / `3.8.0` |
| vLLM / Transformers | `0.35.0rc1.dev1014+gea639809b` / `5.25.1` | `0.35.0rc1.dev1014+gea639809b` / `5.25.1` |
| FlashInfer / CuTe-DSL | `0.7.6.post1` / not installed | `0.7.6.post1` / `cutlass 4.8.0` (bundled `nvidia/cu13/bin/nvcc`) |
| `verl` / `veomni` / `fla` | not installed (`null`) | not installed (`null`) |

*(Reference sizing note: RFC #923 also lists `1 × 8 H200 / B200` as the reference platform; these
bring-up measurements are on `2 × H20 96 GB` `sm_90`.)*

---

## 2. Validated: 40-Layer BF16 Load & Memory Sizing (`TP=2`, Zero Expert Quant)

- **Checkpoint size:** `105.84 GiB` (Engram/PLE auto CPU-offloaded; host RAM available `1252.38 GiB` on `n01`).
- **Model load (`dtype=bfloat16`, `quantization=None`, `gpu_memory_utilization=0.55`, `max_model_len=2048`):**
  - `33.59 GiB/GPU` weights on both TP0 and TP1 (`174.00 s` safetensors read / `178.21 s` load on `n01` `VLLM_BATCH_INVARIANT=1`; `131.06 s` cached load on `aic-n02` `auto`).
  - Available KV cache memory: `17.08 GiB/GPU` (`n01` BI mode) / `17.19 GiB/GPU` (`aic-n02` `auto` mode), encoder cache `0.06 GiB` (16,384 tokens).

---

## 3. Validated: 40-Layer BF16 `nvfp4` vs `auto` Teacher-Forced Rollout Probe (`aic-n02`)

Run on `aic-n02` GPUs 5 & 7 with `CUDA_HOME=.../nvidia/cu13`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`,
`cuda-compat-13-0`, `cutlass 4.8.0`, `TP=2`, `dtype=bfloat16`, `quantization=None`,
`max_model_len=2048`, `gpu_memory_utilization=0.55`, `enforce_eager=True`,
`enable_prefix_caching=False`, `prompt_set_sha256=6bfd4e4a2dda9ee349d8527c1ce5057787f067c03d263dea3393d9012d4f4956`
(4 prompts, 77 prompt tokens, 73 scored logprob tokens, `temperature=0.0`, `max_tokens=1`):

| Metric | `nvfp4` (`kv_cache_dtype=nvfp4`) | `auto` (`kv_cache_dtype=auto`) |
| --- | --- | --- |
| Load time (s) | `543.801` *(first-run JIT + autotune)* | `131.064` *(cached)* |
| Prompt eval time (s) | `0.699` | `2.052` |
| Prompt throughput (tok/s) | `110.18` | `37.52` |
| Scored tokens / finite | `73` / `true` | `73` / `true` |
| `nvidia-smi` GPU 5 / GPU 7 used (MiB) | `68295` / `78017` | `68285` / `78007` |

**Raw `nvfp4` vs `auto` teacher-forced parity (`rollout_correction_applied=false`):**

| Metric | Value |
| --- | --- |
| `total_tokens` | `73` |
| `bit_mismatch_count` | **`73` / `73` (`100.0%`)** |
| `all_finite` | `true` |
| `max_abs_diff` | **`2.7320`** |
| `mean_abs_diff` | **`0.1822`** |
| `k3_kl` | **`0.0553`** |
| `strict_pass` | `false` |

*(Why this matters: `k3_kl = 0.0553` and `max_abs_diff = 2.7320` on identical BF16 weights confirm
why RFC #923 requires matched NVFP4 K/V round-trip arithmetic on both trainer and rollout sides —
mixing `auto` and `nvfp4` creates large drift well above acceptable RL precision.)*

*(Environment note: non-BI mode on `aic-n02` required `VLLM_ALLREDUCE_USE_FLASHINFER=0` because
`flashinfer/comm/trtllm_mnnvl_ar.py` failed to locate `/usr/local/cuda`, and `CUDA_HOME` pointed at
the venv-bundled `nvidia/cu13` toolkit so `qsa_nvfp4_paged_attention` could JIT-compile.)*

---

## 4. Validated: Paired 40-Layer BF16 Path A 1-Step GRPO (`KV_FP4=on` vs `KV_FP4=off`) on 4 × H20 (`aic-n06`)

Both arms ran on `aic-n06` (4 × `NVIDIA H20` 96 GB, `sm_90`, driver `535.161.08` +
`cuda-compat-13-0`, zero expert quantization) with `verl @ 73b8661a`, `VeOmni @ 3336c403`,
`vLLM 0.35.0rc1.dev1014+gea639809b`, `QW4-07` (`#1246` + `#1693` unbuilt-`_C` fallback),
`EP=4, SP=1, PLE=4, rollout TP=2`, `router_replay.mode=R3`, `freeze_ple_embeddings=true`,
`mixed_precision=true`, `quack` fused MoE, `train_batch_size=8`, `ppo_mini_batch_size=8`,
`rollout.n=4`, `max_prompt_length=256`, `max_response_length=256`, `seed=42`,
`enforce_eager=true`, and VeOmni's `SwapAdamW` (`state_offload=cpu`,
`state_offload_device_memory_fraction=0.4`, `state_offload_pin_memory=true`,
`param_offload=true`, `optimizer_offload=false`). The only config changes between arms are
`KV_FP4={on,off}` and `vllm.kv_cache_dtype={nvfp4,auto}` (plus output/log paths):

- **`BF16_KV_FP4` (`KV_FP4=on`, `kv_cache_dtype=nvfp4`):** GPUs `0,2,3,5` (`run6c`).
- **`BF16_KV_FP4_OFF` (`KV_FP4=off`, `kv_cache_dtype=auto`, diagnostic bypass):** GPUs `4,5,6,7`
  (`path_a_4gpu_1step_kv_off.log`, run while GPUs `0–3` carried competing host traffic).

| Metric | `BF16_KV_FP4` (`KV_FP4=on`) | `BF16_KV_FP4_OFF` (`KV_FP4=off`) |
| --- | --- | --- |
| Status / training progress | **`EXIT_CODE=0`**, `1/1` (`100%`) | **`EXIT_CODE=0`**, `1/1` (`100%`) |
| `timing_s/gen` | `41.15 s` | `43.70 s` |
| `timing_s/old_log_prob` / `update_actor` / `update_weights` | `44.08 s` / `47.53 s` / `43.10 s` | `87.74 s` / `90.26 s` / `81.11 s`\* |
| `timing_s/adv` / `timing_s/step` | `0.026 s` / `175.91 s` | `0.029 s` / `302.86 s`\* |
| `perf/total_num_tokens` / `perf/throughput` | `9299` / `13.22 tok/s/GPU` | `9465` / `7.81 tok/s/GPU`\* |
| `response_length/mean` / `clip_ratio` | `228.09` / `0.6563` | `232.66` / `0.7188` |
| `critic/rewards/mean` (`min` / `max`) | `0.4375` (`0.0` / `1.0`) | `0.2500` (`0.0` / `1.0`) |
| `actor/pg_loss` / `actor/grad_norm` / `actor/entropy` | `0.09269` / `4.4002` / `1.2391` | `0.08157` / `3.4573` / `1.4741` |
| `actor/old_logprobs_mismatch_count` | **`0`** | **`0`** |
| `training/rollout_logprobs_mismatch_count` | **`7289`** | **`7417`** |
| `training/rollout_logprobs_diff_max` / `mean` | `19.9656` / `1.3552` | `19.8235` / `1.4841` |
| `training/rollout_probs_diff_max` / `mean` / Pearson corr | `0.9999` / `0.1923` / `0.6845` | `1.0000` / `0.1947` / `0.6985` |
| `rollout_corr/kl` / `rollout_corr/k3_kl` | **`1.2472`** / **`1.1175`** | **`1.3732`** / **`1.2993`** |
| `rollout_corr/training_ppl` vs `rollout_ppl` (`ppl_ratio`) | `21.84` vs `1.74` (`8.35×`) | `37.65` vs `2.02` (`10.28×`) |
| `rollout_corr/chi2_token` | `6.0509` | `32.2364` |
| `actor/perf/max_memory_allocated_gb` / `reserved_gb` | **`81.18 GiB`** / **`89.63 GiB`** | **`81.18 GiB`** / **`89.63 GiB`** |
| `actor/perf/cpu_memory_used_gb` | `486.92 GiB` | `483.92 GiB` |

*\*Timing note: `timing_s/gen` was nearly identical (`41.15 s` vs `43.70 s`), whereas all three
host-memory/PCIe-heavy phases (`old_log_prob`, `update_actor`, `update_weights`) scaled almost
uniformly by `1.88×–1.99×` on `BF16_KV_FP4_OFF` even though it bypasses KV fake-quant and shows
identical GPU VRAM (`81.18 GiB` allocated / `89.63 GiB` reserved). Because GPUs `0–3` on
`aic-n06` carried 4 active jobs (`~25 GiB`, `31–81%` util) during the `KV_FP4=off` run (and
GPUs `4–7` sit on a different topology slice), those slower host/PCIe phases reflect host
contention/topology rather than `KV_FP4=off` compute overhead.*

**Key takeaway:** Disabling NVFP4 KV cache on both sides (`BF16_KV_FP4_OFF`, `auto` + bypass)
does **not** eliminate Path A's rollout-trainer discrepancy (`7417` raw mismatches, `max_diff =
19.8235`, `k3_kl = 1.2993`, `ppl_ratio = 10.28×` vs `7289`, `19.9656`, `1.1175`, `8.35×` with
`KV_FP4=on`). Paired with the isolated teacher-forced vLLM probe in §3 (where `nvfp4` vs `auto`
contributed `k3_kl = 0.0553`), this confirms that the dominant `k3_kl ≈ 1.1–1.3` divergence on
Path A originates in the non-strict trainer-vs-rollout stack rather than NVFP4 KV quantization.
(Note: these are paired GRPO runs, not teacher-forced identical tokens, so rollout lengths and
rewards differ modestly across arms; `actor/old_logprobs_mismatch_count = 0` on both confirms
actor self-consistency.)

**Memory & sizing notes on 4 × H20 (96 GB):**
- With standard on-GPU `AdamW` (`mixed_precision=true`, `param_offload=true`,
  `optimizer_offload=true`), full 40-layer forward + backward passed and `Adam.step()` OOM'd by
  only `160 MiB` (`exp_avg_sq` needed `512 MiB` with `351.88 MiB` free; `89.68 GiB` allocated +
  `2.25 GiB` sleeping vLLM).
- Switching to VeOmni's `SwapAdamW` (`state_offload=cpu`, `optimizer_offload=false`,
  `state_offload_device_memory_fraction=0.4`) kept `mixed_precision=true` + `quack` fused MoE
  intact and completed step 1 cleanly at `81.18 GiB` allocated / `89.63 GiB` reserved on both
  arms (4 `expandable_segments` allocation warnings logged per run without crashing).
- Running `mixed_precision=false` with default `quack` MoE fails in `quack/gemm_sm90.py:639`
  (`TypeError: Type width mismatch: 32 != 16`).

**Real bring-up findings surfaced during these runs:**
1. **`QW4-07` (`#1246`) unbuilt-`_C` fallback bug — fixed in `#1693`:** `_resolve_qw4_21_ops()` in
   `rl_engine/integrations/qwen4/verl_veomni/kv_fp4.py` did not probe `cuda_mod._extension()`, so
   with `require_cuda_backend=False` and no compiled `rl_engine._C`, layer-3 QSA crashed with
   `RuntimeError: Build the CUDA extension first.` instead of falling back to bit-exact
   `qw4_21_pytorch`.
2. **`verl @ 73b8661` `StreamingDataloader`:** with `trust_remote_code=True`, Ray workers require
   `$HF_HOME/modules` on `PYTHONPATH` (else `ModuleNotFoundError: No module named 'transformers_modules'`).
3. **Python 3.13 / newer dep compat:** `VeOmni @ 3336c403`'s `model_outputs.py` imports removed
   `Qwen2_5OmniThinkerCausalLMOutputWithPast` under `transformers 5.25.1`; `flash-linear-attention 0.6.2`
   moved `fla.modules.convolution` → `fla.modules.causal_conv1d` and `fla.modules.fused_norm_gate` →
   `fla.modules.norm.fused_norm_gate`.
4. **`SwapAdamW` via Hydra:** `override_optimizer_config.optimizer_config` requires
   `_target_=types.SimpleNamespace` (otherwise Ray passes a plain `dict` lacking `.state_offload`)
   and `actor_rollout_ref.actor.veomni.optimizer_offload=false` (otherwise `verl` attempts to
   `cudaMemcpyDtoH` already-CPU states).
5. **`SP=2` + `sdpa` limitation (8-GPU probe):** even for text-only GRPO, `Qwen4Exp` executes
   `self.visual.dummy_forward()`, so `ulysses_parallel_size=2` with `attn_implementation=sdpa`
   fails with `NotImplementedError: Qwen4-Exp vision sequence parallelism requires FlashAttention`.
   Keep `SP=1` when `flash_attn` is unavailable (or install `flash_attn` for `SP=2`).

---

## 5. `VLLM_BATCH_INVARIANT=1` vs `RL_KERNEL_QWEN4_ROLLOUT=strict` & `verl @ 73b8661` Alignment

On `n01` (`VLLM_BATCH_INVARIANT=1`), after loading all 40 BF16 layers cleanly, KV cache
initialization failed with:

```text
RuntimeError: VLLM batch_invariant mode is not supported for PLE_SHORT_CONV_ATTN.
```

Source: `vllm/v1/attention/backends/short_conv_attn.py:144-156` and worker check
`vllm/v1/worker/gpu/attn_utils.py:270-278`. vLLM intentionally keeps batch invariance disabled
for dilated PLE. Per `#1419` coordination with `@WEIXILIN0307`, **`VLLM_BATCH_INVARIANT=1` and
`#1121`'s `RL_KERNEL_QWEN4_ROLLOUT=strict` are separate settings**: the `PLE_SHORT_CONV_ATTN`
check should remain in place in vLLM and is **not** a blocker for `#1121` strict mode, which
still requires end-to-end parity verification. Also, without `nvidia-cutlass-dsl`,
`VLLM_BATCH_INVARIANT=0` fails at `vllm/models/qwen4_exp/nvidia/hyperconnection.py:182`
(`ModuleNotFoundError: No module named 'cutlass'`).

**Pinned `verl` revision (`73b8661`, shared with `#1120`):** Hydra overrides in
`scripts/verl_e2e_qwen4/run_qwen4_e2e_ab.sh` are updated to match `VeOmniEngineConfig`
composition tested against `verl @ 73b8661`:
- Engine-scoped overrides under `actor_rollout_ref.actor.{veomni,rlkernel}.*`: `seed`,
  `param_offload`, `optimizer_offload`, `ulysses_parallel_size`, `expert_parallel_size`,
  `ple_parallel_size`, `freeze_ple_embeddings=true`, and `router_replay.mode=R3` (dropped
  `trainer.seed`, which Hydra rejects).
- `+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype={nvfp4,auto}` and
  `actor_rollout_ref.rollout.disable_log_stats=false` (required for `#1120` rollout timings).
- Explicit GRPO batch/group defaults on both arms (matching `verl @ 73b8661`'s Qwen3.8 example and
  avoiding singleton `rollout.n=1` handling): `data.train_batch_size=64`,
  `actor_rollout_ref.actor.ppo_mini_batch_size=64`, and `actor_rollout_ref.rollout.n=8`
  (overridable via `TRAIN_BATCH_SIZE`, `PPO_MINI_BATCH_SIZE`, `ROLLOUT_N`).

---

## 6. Validated vs Pending Checklist

| Item | Status | Evidence |
| --- | --- | --- |
| `QW4-01` checkpoint SHA-256 & `validate_architecture` | ✅ Validated | `config_matches_qw4_01=true`, `tokenizer_matches_qw4_01=true` |
| 40-layer BF16 weight load & VRAM sizing on 2 × H20 (`TP=2`) | ✅ Validated | `33.59 GiB/GPU` weights, `17.08–17.19 GiB/GPU` KV @ `0.55` util |
| 40-layer BF16 `nvfp4` vs `auto` teacher-forced vLLM probe | ✅ Validated | `73/73` mismatch, `max_abs_diff=2.7320`, `k3_kl=0.0553`, all finite |
| Path A (`verl @ 73b8661 + VeOmni`) 4 × H20 1-step GRPO | ✅ Validated (`on` & `off`) | `KV_FP4=on`: `EXIT_CODE=0`, `175.91 s`, `k3_kl=1.1175`; `KV_FP4=off`: `EXIT_CODE=0`, `302.86 s`, `k3_kl=1.2993` (`81.18 GiB` alloc, `SwapAdamW`) |
| `QW4-07` `kv_fp4.py` unbuilt-`_C` fallback bug | ✅ Fixed PR | `#1693` (`52 passed` + live 4 × H20 verified) |
| Paired A/B contract harness & launcher (`DRY_RUN=1`) | ✅ Validated | `tests/validation/e2e/test_qwen4_e2e_cuda_bf16.py` (7/7 passed) |
| Upstream `QW4-07`/`QW4-53`/`QW4-65`/`QW4-54` contracts | ✅ Merged & wired | `DEFAULT_KV_RECIPE_ID="e4m3-per16/vllm-90d317c0"`, `evaluate_strict_gate_with_qw4_53`, `compare_with_qw4_65` (rebased onto `7d2e38e7`) |
| `VLLM_BATCH_INVARIANT=1` on dilated PLE | ℹ️ Upstream guard | Disabled by design in vLLM (`short_conv_attn.py:144-156`); separate from `RL_KERNEL_QWEN4_ROLLOUT=strict` (`#1121`) |
| `verl @ 73b8661` Hydra overrides (`#1120` alignment) | ✅ Updated | `actor_rollout_ref.actor.{veomni,rlkernel}.*`, `+...engine_kwargs.vllm.kv_cache_dtype`, `disable_log_stats=false` |
| Path A 8-GPU 10/200-step GRPO reference run | ⏳ Pending | Needs 8 idle GPUs (`EP=8, SP=2, PLE=8`) |
| Path B (`verl @ 73b8661 + RL-Kernel`) strict 0-mismatch A/B | ⏳ Pending | Needs `QW4-50` & `#1121` (`QW4-48`); `#1119`, `#1136`, `#1120` merged |
