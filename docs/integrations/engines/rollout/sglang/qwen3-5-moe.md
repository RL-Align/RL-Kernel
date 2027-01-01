# SGLang rollout adapter for Qwen3.6-35B-A3B (RFC #642 Task 46)

This adapter runs RL-Kernel operators inside SGLang's own Qwen3.5-MoE model during rollout, and
records which implementation ran at every numerical site. It also captures the target logprob of
every sampled token independently of SGLang's sampler. It is the framework that the operator
tasks bind into. In this first round:

- RoPE and the target-logprob capture are bound.
- The GDN conv, gating, recurrence and state handoff are bound wherever the Task 21–23 operators
  (`rl_engine.ops.linear_attn`) are importable.
- Every other family is reported unbound, with the task that owns it.
- `strict` mode refuses to start until those tasks land.

| Item | Location |
| --- | --- |
| Adapter | `rl_engine/integrations/engines/rollout/sglang/qwen3_5_moe.py` |
| Capture | `rl_engine/integrations/engines/rollout/sglang/logprob_capture.py` |
| SGLang plugin | `rl_engine/integrations/engines/rollout/sglang/srt_plugin.py`, entry point `sglang.srt.plugins: rl_kernel_qwen3_5_moe` |
| Evidence tool | `tools/validation/models/qwen3_5_moe_sglang_rollout.py` (`slice`, `run`, `check-sglang`) |
| SGLang pin | `configs/integrations/engines/rollout/sglang-qwen3_6.json` (commit, seam-file digest, image and how to overlay it) |
| Fixture | `tools/validation/models/qwen3_5_moe_fixture.py` (`build`, `load`; the one place Task 8's fixture plugs in) |
| Tests | `tests/integrations/engines/rollout/sglang/test_qwen3_5_moe_sglang_adapter.py`, `tests/validation/models/test_qwen3_5_moe_fixture.py`, `tests/integrations/engines/rollout/sglang/test_sglang_pin.py` |

## Target

The target is `Qwen/Qwen3.6-35B-A3B` at revision `345d467b`, the manifest of #697. It loads as
`Qwen3_5MoeForConditionalGeneration` and runs text only, in BF16, with ordinary decode (no
MTP/EAGLE).

The SGLang is the one in the miles Qwen3.6 recipe (radixark/miles `65feb4a6`). Its Dockerfile
starts from `lmsysorg/sglang:v0.5.22` and then checks out the `sglang-miles` branch head *at build
time*. The recipe therefore does not pin an SGLang commit. The adapter is written against
`sglang-miles` `297e54fd`, the last `sglang-miles` commit before the miles pin.

The adapter's gate fingerprints SGLang's source, not its version string. The miles images install
SGLang editable, so the version string they report (e.g. `0.5.24.dev105+g6840aa6`) is not the
commit that runs.

## SGLang's execution path (sglang-miles `297e54fd`)

`model_runner.model` is a `Qwen3_5MoeForConditionalGeneration`, a subclass of
`Qwen3VLForConditionalGeneration`. Its parts are:

- `.model`: the backbone `Qwen3_5MoeForCausalLM` (in `models/qwen3_5.py`, not in
  `qwen3_5_text.py`). It contains:
  - `.embed_tokens`;
  - `.layers[i]`;
  - `.norm` (`GemmaRMSNorm`).
- `.lm_head`: a `ParallelLMHead`. It is untied, and its weight is used in
  `LogitsProcessor._compute_lm_head`.
- `.logits_processor`.

The layer type comes from `config.layers_block_type`. A layer is full attention when
`(i + 1) % 4 == 0`, so layers 3, 7, …, 39 are full attention and the rest are linear attention.

| Layer | Site (module or method) | What SGLang runs on CUDA |
| --- | --- | --- |
| both | `input_layernorm`, `post_attention_layernorm` | `GemmaRMSNorm` (1+w), `sgl_kernel.gemma_[fused_add_]rmsnorm` |
| GDN (`Qwen3_5LinearDecoderLayer`) | `linear_attn.in_proj_qkvz` / `in_proj_ba` / `out_proj` | `MergedColumnParallelLinear` / `RowParallelLinear`, `UnquantizedLinearMethod.apply` |
| GDN | `linear_attn.attn` (`RadixLinearAttention`) | Runs through the hybrid backend's `GDNAttnBackend`:<br>- **decode:** `fused_qkvzba_causal_conv1d_update_contiguous`, then `fused_recurrent_gated_delta_rule_packed_decode` (gating and recurrence in one Triton kernel);<br>- **prefill:** `causal_conv1d_fn`, `fused_gdn_gating`, then `chunk_gated_delta_rule`.<br>State lives in `MambaPool` (conv BF16, temporal FP32). |
| GDN | `linear_attn.norm` | fla `RMSNormGated`: `rmsnorm(x)·w·silu(z)` (plain weight) |
| attention (`Qwen3_5AttentionDecoderLayer`) | `qkv_proj`, `o_proj` | `QKVParallelLinear` (per head `[q|gate]`), `RowParallelLinear` |
| attention | `forward_prepare_cuda_fused` | `fused_qk_gemma_rmsnorm_rope_gate`: Gemma QK-norm, NeoX RoPE on 64 of 256 channels and the gate split in one kernel. `q_norm`, `k_norm` and `rotary_emb` are **not called**; only their weights and tables are read. |
| attention | `attn` (`RadixAttention`) | The full-attention backend of the hybrid backend:<br>- SM90: `fa3`;<br>- SM100: `triton` or `trtllm_mha`. |
| attention | `self_attention` | `fused_sigmoid_mul`: `attn *= sigmoid(gate)` |
| MoE (`Qwen2MoeSparseMoeBlock`) | `mlp.gate`, `mlp.topk` | Router GEMM (`ReplicatedLinear`), then `TopK`:<br>- SM90: softmax top-8;<br>- SM100 default: bypassed into the FlashInfer TRT-LLM kernel. |
| MoE | `mlp.experts` (`FusedMoE`) | Runner: Triton on SM90, `flashinfer_trtllm` on SM100 |
| MoE | `mlp.shared_expert.{gate_up_proj, act_fn, down_proj}` | `Qwen2MoeMLP`, `SiluAndMul` |
| MoE | `mlp` (block forward) | Routed sum, then `fused_gate_sigmoid_mul_add`, which applies the shared-expert gate. `shared_expert_gate` is not called as a module. |
| model | `logits_processor` | BF16 lm_head matmul, cast to FP32. **Runs inside the decode CUDA graph.** |
| model | `ModelRunner.sample` | `Sampler`: temperature, softmax or log-softmax, and the sampled-token logprob |

Points that shape the design:

- **Decode CUDA graphs are on by default and include the logits processor.** A replay re-runs the
  recorded kernels, not the Python forwards. Bound and counted forwards therefore need eager
  decode, so the adapter refuses graphs. Graphs belong to Task 55.
- **TP partial sums are reduced at the layer boundaries.** Under TP on SM90/SM100, the FlashInfer
  all-reduce fusion calls `norm.forward_with_allreduce_fusion` and bypasses `norm.forward`; the
  adapter refuses it.
- **Several modules exist but are not called**: `q_norm`, `k_norm`, `rotary_emb`,
  `shared_expert_gate`, `conv1d`. Their arithmetic sits inside fused kernels. The adapter counts
  them at the method or module that does call the fused kernel.
- **Norm instances are held by reference in SGLang's stage plans.** The adapter therefore
  replaces `instance.forward` (and instance methods) and never reassigns modules.
- **The plugin hook point is `TpModelWorker.init_attention_backends`.** SGLang loads
  `sglang.srt.plugins` entry points in every scheduler/TP process. After that method runs, the
  weights are loaded and the backends exist, and graph capture has not happened yet.

## Families and status

Every site belongs to a family. A family is bound when RL-Kernel has a qualified operator for it.

| Family | Owner task(s) | Status in this round |
| --- | --- | --- |
| `embedding` | 9 | unbound |
| `residual_norm`, `qk_norm` | 10 | unbound |
| `gdn_output_norm` | 10, 22 | unbound |
| `projection` | 12 | unbound |
| `gdn_conv` | 21 | **bound where `rl_engine.ops.linear_attn` is importable** (Tasks 21–23, not yet on this branch) |
| `gdn_gating` | 22 | same |
| `gdn_recurrence` | 23, 24 | same (canonical recurrence for decode **and** extend) |
| `gdn_state` | 26 | same: copy-only gather/scatter of SGLang's slots; prefix reuse refused |
| `rope` | 11 | **bound**: `TritonQwen3_6PartialRoPEOp` (#713) |
| `full_attention` | 15, 16 | unbound |
| `attention_gate` | 14 | unbound |
| `router` | 12, 29 | unbound |
| `experts` | 14, 30–32 | unbound |
| `shared_expert` | 14, 31, 33 | unbound |
| `moe_combine` | 33, 34 | unbound |
| `tp_reduction` (TP > 1) | 38 | unbound |
| `lm_head` | 17 | unbound |
| `target_logprob` | 18 | **bound**: independent capture with `triton_deterministic_linear_logp` |

**RoPE binding.** Binding RoPE means SGLang's fused kernel no longer runs. The bound
`forward_prepare_cuda_fused` instead calls, in turn:

1. SGLang's `qkv_proj`;
2. a copy-only `[q|gate]` split;
3. SGLang's own `q_norm` and `k_norm` (`GemmaRMSNorm`), reported as native fallbacks of
   `qk_norm`;
4. the #713 RoPE with the adapter's FP32 tables (`qwen3_6-text-rope-table-v1`).

The tables use `angle[p, j] = p · θ^(−2j/64)` with θ = 10⁷. The angles are computed in FP64 on the
CPU and rounded once to FP32. The training side must build its table the same way; this is to be
agreed with Tasks 11 and 45.

Positions must be text positions: all three M-RoPE rows must be equal.

`shadow` runs SGLang's fused kernel on the same `qkv_proj` output and compares q, k and gate bit
for bit. It does not change what is served.

**GDN binding.** The GDN binding replaces `linear_attn.attn.forward` (SGLang's
`RadixLinearAttention`) in every GDN layer. The replacement runs `causal_conv1d_sequence` and then
`gated_delta_rule_recurrent` from `rl_engine.ops.linear_attn`, under the Task 20
`vllm_decode_v1` profile (FP32 beta). It does this for decode *and* extend; SGLang's chunked
extend kernel is neither chunk- nor phase-invariant.

The state stays in SGLang's `MambaPool`, handled in three copy-only steps:

1. The request slots (`forward_metadata.mamba_cache_indices`) are gathered into a compact bank
   indexed `0..B-1`.
2. Requests with no prefix start from zero state, as SGLang's `has_initial_state` does.
3. The new conv and recurrent states are copied back into the same slots.

The binding has two side effects:

- SGLang's fused projection+conv decode path is switched off
  (`qwen3_5._gdn_decode_fused_proj_conv`, restored by `remove()`), so decode hands the bound
  forward the split projection.
- The radix cache is refused while GDN is bound: it snapshots and restores GDN state outside
  this path, which is Task 26.

The operators come from the Task 21–23 branch, which is not yet on `test-qwen36-miles`. Until it
lands, the families stay unbound, and the binding is detected and activated automatically once
the operators are importable.

**Target-logprob capture.** The capture records three things for every row SGLang samples:

1. the backbone's final-normed hidden state;
2. the sampled token, request id and position;
3. the raw `log_softmax(h·W_lmᵀ)[token]` in FP32, with no temperature, top-k or top-p, from the
   frozen-contract Triton fused linear-logprob. At TP > 1 this is the TP variant over the
   lm_head shards.

SGLang's own sampler logprob is recorded next to it for comparison only. The capture never
changes what SGLang samples or returns: the engine's caller still receives SGLang's logprob. The
report therefore lists `target_logprob` as `bound` but `"served": false`.

The rows go to the readback directory only, so without one the capture is off (`strict` refuses
to start). If the capture fails in an `observe` run at TP 1, it stops, the report's
`capture_error` says why, and SGLang keeps serving; the evidence tool does not pass such a run. In
the other modes, and at TP > 1 where the capture merges over the TP group, the error stops the
worker.

## Modes

| Mode | Numerics | Unbound families | Readback |
| --- | --- | --- | --- |
| `observe` | SGLang's own (P/P) | counted, reported | reported after every forward |
| `partial` | bound families use RL-Kernel ops | SGLang's own, counted, listed as native fallbacks | asserted after every forward |
| `strict` | every family must be bound | **refused before any change**, one error naming each family, its owner task and what SGLang would run | asserted after every forward |

`strict` is never weaker than `partial`, and a `partial` run is never reported as strict.

## Refusals

The adapter refuses all of the following before any forward changes. In the plugin, a refusal
stops the TP worker and writes the reason to its report.

- **Settings that cannot be read:** a misspelled mode, module or flag in the `RL_KERNEL_SGLANG_*`
  variables. SGLang only logs a plugin entry point that raises and then serves its own numerics,
  so the plugin keeps the error and raises it in the worker. The report lists the values under
  `settings`.
- **SGLang source digest not in `TESTED_SGLANG_SOURCES`.** This applies in every mode. In
  `observe`/`partial`, `allow_untested` overrides it and the override is recorded; `strict` never
  accepts the override. The miles recipe pins no SGLang commit (its image takes the
  `sglang-miles` head at build time), so the adapter's pin is
  `configs/integrations/engines/rollout/sglang-qwen3_6.json`: `sglang-miles` `297e54fd`, digest
  `8a300d05…`. `check-sglang --root <checkout>/python/sglang` compares a tree with it before any
  engine starts.
- **Server settings that bypass a forward or change the model:**
  - CUDA graphs;
  - `torch.compile`;
  - speculative decoding;
  - quantization;
  - LoRA;
  - PP > 1;
  - DP attention;
  - an MoE all-to-all backend;
  - mixed chunks;
  - FlashInfer all-reduce fusion at TP > 1.
- **A model that is not this one:**
  - a different architecture or backbone class;
  - an unexpected layer or MoE class;
  - a missing attention output gate;
  - a rotary dimension other than 64 of 256;
  - quantized, LoRA or non-BF16 projections;
  - a TP-size mismatch.

## Readback

The handle counts the calls at every site and counts the model forwards.

- `handle.readback()` lists every site that did not run exactly once per forward. That happens
  when SGLang took another path or a fused kernel bypassed the site.
- `handle.implementations` names what ran at each site: an RL-Kernel operator, or `native: …`.

Each rank writes `<readback dir>/sglang/rank<r>.json` with the following fields:

- `families`, `sites`, `readback`;
- `engine_config`: the attention, GDN and MoE backend classes SGLang selected;
- `sglang`: version, source root, per-file SHA-256 and digest;
- `target_logprob`, and `capture_error` when an observed run's capture stopped.

The captured rows go to `rank<r>-target-logprobs.jsonl`.

A missing `rank<r>.json` means that the adapter is not installed on that rank. This happens when
SGLang cannot find or import the entry point, or cannot find the method it hooks: SGLang logs the
error and serves its own numerics, and no code of the adapter runs to stop it. Whoever sets
`RL_KERNEL_SGLANG_ROLLOUT` and a readback directory must therefore check for one report per rank,
as the evidence tool does.

## Interface with Task 44 (miles orchestrator)

Task 44 (#698 and #715, merged) installs the plan through miles' `custom_megatron_init_path` for
Megatron. It does not reach SGLang engine processes and leaves that to Task 46. The SGLang side
is therefore defined here:

- **Configuration.** `SGLangRolloutConfig(mode, readback_dir, capture_logprobs, shadow,
  allow_untested, modules)` is passed as environment variables (`to_environment()` /
  `from_environment()`; `modules` is `RL_KERNEL_SGLANG_MODULES`, a comma list, empty for every
  module). The orchestrator sets them in the SGLang engine actor's environment, and SGLang's
  scheduler and TP children inherit them. An unset or `off` mode installs nothing and writes
  nothing, which is Task 44's "disabled does nothing" rule.
- **Installation.** No miles import is needed. The SGLang entry point does the install in every TP
  worker, including remote engines, as long as RL-Kernel is importable there.
- **Plan mapping.** `SGLangRolloutConfig.from_miles_config(MilesConfig)` reads the rollout side of
  each module's case in the merged `IntegrationPlan`:

  | Rollout side of the plan | Mode | Bound |
  | --- | --- | --- |
  | integration disabled | none (`None`) | nothing; no hook, no files |
  | every module production (`P/P`, `R/P`) | `observe` | the target-logprob capture only |
  | some modules RL-Kernel (`P/R`, `R/R`) | `partial` | those modules' families that have an operator |
  | every module RL-Kernel | `partial`, or `strict` with `strict=True` | the same, for every module |
  | an RL-Kernel module without any operator | **refused** | – |

  The last row keeps a run from being labelled `P/R` while SGLang's numerics serve it, as the
  Megatron side refuses a selection it has no class for. Today only `attention` can be selected
  (RoPE, and GDN where its operators are importable). `ffn` waits on its operator tasks and `logp`
  on Task 17: the target-logprob capture alone does not count, because it is not what the engine
  returns. `from_miles_config` raises before any engine starts, and each engine checks its own
  bindings again at install.

  The modules' families (`MODULE_FAMILIES`) are `attention` → RoPE, QK norm, full attention,
  attention gate and the GDN families; `ffn` → router, experts, shared expert and MoE combine;
  `logp` → lm_head and the target logprob. Families of an unselected module stay SGLang's and are
  reported `native by plan`. Embedding, residual norm, projection and the TP reduction belong to
  no module and are bound only when every module is. `strict` with any module left production is
  refused. The readback directory follows the miles config, including an explicit disable. The
  shared `FrameworkName` still has no `"sglang"`, and nothing in miles sets these variables on the
  engine actors yet.
- **Readback location.** Readbacks go to the `sglang/` subdirectory so they do not collide with
  Task 44's `<framework>-<target>-<pid>.json` audit records.

## Results (B200 and H100, 4-layer slice)

**Setup.**

| Item | Value |
| --- | --- |
| Hardware | 2 × B200 (one node); the same 19 runs on 2 × H100 (one node), see "H100" below |
| Container | miles image: torch 2.14.1+cu130, sglang-kernel 0.4.11 |
| SGLang source | `sglang-miles` `297e54fd`, overlaid on the image's SGLang (source digest `8a300d05…`) |
| Checkpoint | 4-layer slice of the pinned checkpoint: the first three GDN layers and one full-attention layer, plus the embedding, final norm, lm_head and the vision tower (SGLang builds it for this architecture; text requests never run it). All tensors are copied unchanged and verified against the manifest. `fixture.json` records the source shards, the config changes and the weights' sha256; `run` checks the checkpoint against it before the engine starts and copies it into `run.json`. |
| Engine flags | `--disable-cuda-graph`; at TP2, all-reduce fusion off |
| Workload | Four token-id prompts (lengths 11, 9, 15 and 2), 16 greedy tokens each. Run as a batch, then prompt 0 alone, then the batch again: 48 sampled forwards. On B200 the run counts 49 model forwards: SGLang's default MoE runner there is FlashInfer TRT-LLM, whose autotune runs one extra forward at startup. On H100 the default is Triton fused MoE, with no autotune, so the count is 48. |
| GDN operators | The `partial+GDN` and `strict+GDN` runs overlay the Task 21–23 branch's `rl_engine.ops.linear_attn`. |
| `_C` build | TP2 needs `rl_engine._C` for the TP capture. torch 2.14's headers need C++20 for host C++; `build_tools/extensions.py` now picks `-std=c++20` for torch 2.14 and later and keeps `-std=c++17` for older torch. The B200 runs and the first two H100 rounds were built from a copy with the flag patched by hand; the last H100 round built `_C` unpatched with this change. |

This 4-layer slice is a development fixture until Task 8's fixture lands, never full-model
acceptance. When Task 8 lands, `qwen3_5_moe_fixture.build` delegates to it and sets its own
`source`; `load`, `run` and the evidence scripts stay as they are.

**Per-run results, B200.**

| Run | Readback (sites, all once per forward) | RoPE shadow vs SGLang fused (q / k / gate bitwise calls) | Capture = SGLang sampler (bitwise rows) | Capture, TP ranks identical | Request 0 alone = in batch (rows) | Batch rerun bitwise |
| --- | --- | --- | --- | --- | --- | --- |
| observe TP1 | clean (59) | – | 0/144 (max \|Δ\| 0.030) | – | 16/16 | 64/64 |
| partial TP1 (RoPE) | clean (61) | 42/49, 47/49, 49/49 (max 1 BF16 ulp) | 0/144 | – | 16/16 | 64/64 |
| partial+GDN TP1 | clean (61) | 39/49, 46/49, 49/49 | 0/144 | – | **4/16** | 64/64 |
| observe TP2 | clean (59) | – | 0/144 (max 0.030) | yes | **0/16** | 64/64 |
| partial+GDN TP2 | clean (61) | 45/49, 49/49, 49/49 | 0/144 | yes | 0/16 | 64/64 |
| strict, strict+GDN (TP1, TP2) | refused before serving; every rank names each unbound family and its owner task | | | | | |
| observe on the image's own SGLang (`0.5.24.dev105+g6840aa6`) | refused: source digest `17e5b35b…` is not a validated revision | | | | | |

Diagnostic variants (`--disable-overlap-schedule`, `--disable-radix-cache`, and SGLang's split
decode projection path) give the same batch-invariance results as the runs above.

**Findings.**

- **Readback.** Every site ran exactly once per model forward, and every implementation was the
  expected one, at TP1 and TP2.
- **Bound RoPE vs SGLang's fused kernel.** SGLang's fused QK-norm/RoPE kernel differs from SGLang's
  own `GemmaRMSNorm` followed by #713 RoPE in a few calls, by at most 1 BF16 ulp. The fused
  kernel's arithmetic is therefore not the separable composition. The training side must use the
  bound composition, not SGLang's fused kernel.
- **Captured logprob vs SGLang's sampler logprob.** The two never match bitwise (max \|Δ\| 0.03),
  because they use different arithmetic. SGLang uses a BF16 lm_head matmul, an FP32 cast and a
  log-softmax; the capture uses the FP32-accumulated fused linear-logprob. This is why the capture
  is independent and has a declared contract.
- **Native SGLang is not batch-invariant.** On B200, request 0's logprobs differ alone vs in a
  batch of four at TP2; at TP1 the native path happened to be invariant for this workload. On H100
  it is the other way round (see below).
- **On B200, with GDN bound at TP1, request 0 diverges from decode step 4.**
  - A per-request GDN trace (instrumented copy, not committed) localizes it. At layer 0, step 4,
    the `b` input differs between the two runs, while `mixed_qkv` and `a` are equal. The backend
    object and slot indices were verified correct.
  - `b` comes from SGLang's native `in_proj_ba` BF16 GEMM, which is not bitwise batch-invariant
    (M = 1 vs M = 4).
  - SGLang's native GDN decode rounds `beta = sigmoid(b)` to BF16 and hides the 1-ulp change. The
    `vllm_decode_v1` profile keeps beta in FP32 and exposes it.
  - In isolation (GPU test, Qwen3.6 geometry), the bound GDN is bitwise batch-invariant for
    request 0.
  - The fix is the `projection` family (Task 12), which `strict` already refuses as unbound.
- **Determinism.** Every run is bitwise identical run to run.

**H100.** The same 19 runs on 2 × H100 in the same miles image, with one difference in the
engine arguments: `attention_backend="triton"`. On SM90 SGLang defaults to FlashAttention-3,
which the image's `sglang-kernel` 0.4.11 does not ship, so the engine does not start without it.
Every run passes; the checks that do not depend on the board give the B200 results:

- readback clean on every rank, the same sites and the same implementation counts as B200, the
  full-attention backend `TritonAttnBackend` on every rank;
- 48 model forwards per rank (49 on B200, see the workload row above);
- strict and strict+GDN refused at TP1 and TP2 naming the same families; the image's own SGLang
  refused by its source digest;
- capture vs SGLang sampler 0/144 bitwise rows (max \|Δ\| 0.029–0.030); TP2 capture identical
  across ranks; batch rerun 64/64; RoPE shadow vs SGLang's fused kernel equal in most calls,
  max \|Δ\| 0.016.

Batch invariance (request 0 alone vs in the batch of four, bitwise rows of 16) depends on the
board:

| Run | B200 | H100 |
| --- | --- | --- |
| observe TP1 | 16/16 | **0/16** |
| partial TP1 (RoPE) | 16/16 | **0/16** |
| partial+GDN TP1 | **4/16** | 16/16 |
| observe TP2 | **0/16** | 16/16 |
| partial+GDN TP2 | **0/16** | 16/16 |

- On H100, SGLang runs its GDN extend path through `FlashInferGDNKernel` (`TritonGDNKernel` on
  B200; SGLang's own choice per board). With the GDN families bound to RL-Kernel, TP1 becomes
  invariant, so the native TP1 variance on H100 lies in the GDN families.
- The `in_proj_ba` variance found on B200 does not show on H100 for this workload. The
  `projection` family stays unbound on both boards and `strict` refuses it.
- None of these rows is a proof of invariance for other batch shapes; only bound families carry
  that contract.

A later H100 round on the final adapter code (fixture entry point, C++20 build change, SGLang pin
and `check-sglang`) built `_C` unpatched (host `-std=c++20`), ran the
CPU and build tests (72 passed, 4 skipped), the SGLang pin check (the `297e54fd` overlay accepted,
the image's SGLang refused) and the partial TP1 and TP2 runs again: every summary value equals the
earlier H100 round.
