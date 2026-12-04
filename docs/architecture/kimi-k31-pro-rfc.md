Status: **Proposed**  
Date: 2026-12-04  
Related: #415 (Gemma-4 RFC template), #642 (Miles integration), #230 (ablation), #872 (operator groups), #915 (umbrella roadmap).

## 1. Motivation and scope

Bring **[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** into RL-Kernel. Following #415, the deliverable is an auditable **operator-level train/rollout consistency contract**, WS1/WS2 coverage, ablations, and an end-to-end **native framework vs native framework + RL-Kernel** comparison. RL-Kernel does **not** replace RL orchestration, dataset flow, rewards, optimizer, or weight synchronization.

**Phase A:** text-decoder LoRA RL using released MXFP4 frozen-base checkpoint; CUDA-first on Miles/Megatron/SGLang. Reproduce actual weight updates, then qualify strict selected-token logprob parity, parallel layouts and performance. **Phase A-ROCm:** verl/Megatron mLite/vLLM as a separate, explicitly supported comparison. **Phase B:** MoonViT-V2 multimodal path, gated independently.

**Prior art matters.** [Inferact/zero-mismatch-rl](https://github.com/Inferact/zero-mismatch-rl) and the [vLLM November 6 report](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) already report a **100-step K3.1 CUDA zero-mismatch LoRA run** and an AMD MI355X zero-mismatch path. The project must *not* claim first-ever K3.1 bitwise consistency. The goal is independent RL-Kernel operator coverage, reusable contracts, heterogeneous platform support, verified flexible parallelism and competitive *same-hardware* performance.

Out of initial scope: full-parameter BF16 fine-tuning of the 2.8T model, cross-vendor byte identity, one-million-token **training** certification, default P/D or speculative decoding, and multimodal RL before Phase A is closed.

## 2. Model/checkpoint fingerprint (freeze exact commit before implementation)

| Item | Published architecture / constraint |
| --- | --- |
| Official checkpoint | `moonshotai/Kimi-K3.1-Pro`; `KimiK31ForConditionalGeneration`, nested `kimi_linear` text config |
| Parameters | 2.8T total, ~104B active |
| Decoder | 93 layers: 69 KDA, 24 gated MLA + DSA; first dense layer, remaining MoE |
| Hidden / vocabulary / context | 7168 / 163840 / 1048576 advertised tokens (not a validated training context) |
| Sparse attention | DSA on 24 MLA layers, 32 index heads × 128, top-2048 causal keys; gated MLA and NoPE specifics must come from pinned config |
| Mixture of experts | 896 routed experts, top-16 per token, 2 shared; sigmoid routing + normalization; latent MoE and SiTU-GLU |
| Residual/state | AttnRes block boundary; KDA recurrent state, DSA index/latent KV cache, prefill and decode |
| Precision | Released MXFP4-compressed weights, model/activation quantization and BF16 LoRA epilogues must be pinned per runtime; no assumed full-BF16 equivalence |
| Vision (Phase B) | MoonViT-V2 ~401M; image+text model, not automatically validated by text RL |

Sources: [official model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json), [vLLM K3.1 serving](https://vllm.ai/blog/2026-11-04-kimi-k31-pro).

**Checkpoint-ID gate:** Miles' merged documentation still refers to `moonshotai/Kimi-K3.1`, while the official released public model is `moonshotai/Kimi-K3.1-Pro`. Check the actual loader/model alias and hash/processor compatibility rather than assuming these names resolve to identical weights. A recipe that cannot load the *exact target checkpoint* is not an accepted baseline.

### 2.1 Internal architecture and RL-Kernel boundaries

<img width="1500" alt="Kimi K3.1 Pro 93-layer KDA DSA MoE decoder architecture and RL-Kernel consistency map" src="../assets/rfc/kimi-k31-pro/kimi-k31-pro-architecture.svg">

**Figure 1 — Model architecture and WS1/WS2 boundaries.** The text decoder is Phase A; MoonViT-V2 and vision token injection are separate Phase B gates. The 69 KDA and 24 Gated DSA layers are interleaved according to the **pinned checkpoint configuration**, not two executable towers. The diagram is schematic, not a claim of verified implementation.

<img width="1500" alt="Kimi K3.1 Pro decoder block KDA gated DSA indexer top2048 MoE and AttnRes numerical contracts" src="../assets/rfc/kimi-k31-pro/kimi-k31-pro-layer.svg">

**Figure 2 — One decoder-layer consistency boundary.** KDA and Gated DSA are alternative per-layer attention paths. Both feed the model-specific Dense/MoE and AttnRes structures. An operator reused from DeepSeek requires a new K3.1 precision, shape, reduction-order and runtime-provenance qualification before strict mode may select it.

SVG sources on the [`test-kimi-k31` remote branch](https://github.com/RL-Align/RL-Kernel/tree/test-kimi-k31/docs/assets/rfc/kimi-k31-pro) are editable, following the two-figure layout of [Gemma #415](https://github.com/RL-Align/RL-Kernel/issues/415).

## 3. Main-branch operator audit — reuse before new kernels

**Source reviewed:** `RL-Align/RL-Kernel@main`, including **merged [#635](https://github.com/RL-Align/RL-Kernel/pull/635) DeepSeek-V4 CUDA** and **merged [#867](https://github.com/RL-Align/RL-Kernel/pull/867) DeepSeek-V4.1 CUDA**. The existing model implementations are under `rl_engine/models/deepseek_v4/` and `rl_engine/models/deepseek_v41/`. General operator/implementation/contract responsibilities follow the post-[#497](https://github.com/RL-Align/RL-Kernel/pull/497) layout. A source match is a **reuse candidate**, not proof that it already gives identical results for Kimi.

### 3.1 Concrete reuse inventory

| Capability / actual existing code | Decision | Kimi-K3.1-Pro gap / acceptance |
| --- | --- | --- |
| Runtime registration, strict fail-closed, provenance: `rl_engine/runtime/` | **Reuse** | New K3.1 model profile, kernel IDs, fallback and actual-path readback |
| Deterministic BF16/FP8 GEMM and projection primitives: `rl_engine/kernels/ops/cuda/matmul/`, `rl_engine/backends/cuda/gemm/` | **Reuse + qualify** | Hidden 7168, projection shapes, accumulation, selected GEMM plan, backward / LoRA |
| MXFP4/MXFP8 format codecs: `rl_engine/moe/mx_format.py`; quant kernels: `rl_engine/kernels/ops/cuda/quant/` | **Reuse + extend** | K3.1 released compressed-tensors layout, scales, MXFP4 weights / MXFP8 activation and W4A16 baseline epilogues must match by byte |
| Fused SM90 routed-expert implementation: `rl_engine/moe/backends/sm90_fused_mlp.py`, `csrc/cuda/moe/` | **Extend, not drop-in** | 896 routed experts, top-16, latent expert shape, SiTU-GLU rather than DSv4 clamp-SwiGLU; verify per-expert LoRA backward |
| Routing and fixed-order EP planning/combine: `rl_engine/models/deepseek_v4/{router,moe}.py`, `rl_engine/kernels/ops/cuda/moe/` | **Reuse algorithm, extend mapping** | DSv4 router is top-6/hash and uses a different gate; K3.1 sigmoid top-16, 2 shared experts and rank-specific ownership require new semantics |
| Stable Top-K: `rl_engine/kernels/ops/{pytorch,cuda}/topk/stable_topk.py`, `csrc/cuda/topk/stable_topk.cu` | **Reuse candidate** | **Existing max top-k is 2048**, but the DSv4 selector resolves ties with larger local index first: **verify K3.1 indexer ranking/ties before reusing it** |
| Indexer scoring and selection: `rl_engine/kernels/ops/cuda/indexer/{select,indexer_q}.py` | **Extend** | Existing DSv4 RoPE/FP8 indexer is not the K3.1 DSA indexer; validate 32×128 scores, key norm, no-RoPE path, sparse global offsets |
| Sparse attention + backward: `rl_engine/models/deepseek_v4/attention.py`, `rl_engine/kernels/ops/cuda/attention/{dsv4_attention,dsa_backward}.py` | **Extend** | K3.1 Gated DSA top-2048 mask, KV selection, attention gate, prefill/decode and gradient; FlashMLA ABI/geometry cannot be assumed equal |
| Unmerged LoRA arithmetic: `rl_engine/models/deepseek_v4/lora.py` | **Reuse + extend** | Adapter target names, per-expert factors, rank-sliced export/import and post-update sync belong to the Miles adapter |
| LM head / selected-token logprob: `rl_engine/kernels/ops/cuda/logprob_dsv4/dsv4_logprob.py`, `rl_engine/backends/cuda/logprob/` | **Reuse + qualify** | K3.1 vocab, dtype and TP reduction with independently recomputed logprobs rather than copied rollout logprobs |
| Existing norm, embedding, activation, packing, TP/EP/CP interfaces: `rl_engine/ops/`, `rl_engine/distributed/` | **Reuse scaffolding** | Do not assume SiTU-GLU or KDA recurrence is implemented just because an activation/attention namespace exists |
| Existing V4.1 Engram, mHC and compressed KV paths: `rl_engine/models/deepseek_v41/`, `rl_engine/kernels/ops/cuda/mhc/` | **Do not directly reuse model semantics** | K3.1 **AttnRes ≠ DeepSeek mHC**; no evidence K3.1 uses Engram or V4.1's cross-layer KV scheme |

**Important distinction:** A generic top-k=2048 kernel, grouped MoE GEMM or sparse attention kernel already present in `main` is not sufficient to claim that the corresponding K3.1 contract is done. First inspect the pinned K3.1 scorer/tie-breaking, expert layout, masks, cache representation, training backward, quantization mode and actual rollout kernels; reuse the implementation only where all relevant arithmetic semantics match.

### 3.2 Genuine Kimi-family/K3.1-specific delta for RL-Kernel

| Boundary | Status relative to RL-Kernel `main` | What to implement or qualify |
| --- | --- | --- |
| **KDA** (69 attention layers) | **New** | Chunked prefill vs autoregressive decode state arithmetic, state reset/serialization, deterministic scan and LoRA backward. No KDA implementation was identified in the current RL-Kernel `main` model code. |
| **Gated DSA** (24 attention layers) | **New model path; extend shared Top-K/indexer/attention** | Frozen indexer, exact 32-head scoring, top-2048 selection, sparse MLA gather, gating, KV layout and backward. |
| **Hybrid 93-layer schedule** | **New model assembly** | One dense layer, KDA/DSA order, all 93 layer weights and checkpoint mapping. |
| **K3 latent MoE** | **Extend existing MoE core** | 896 experts/top-16, 2 shared, sigmoid gate, latent sizes, per-rank mapping and fixed combine. |
| **SiTU-GLU** | **New numerical activation contract** | Exact forward/backward, casts and activation quantization; DSv4 clamp-SwiGLU is not equivalent. |
| **AttnRes** | **New model-specific residual/state contract** | K3 grouped attention-residual semantics; DSv4/V4.1 mHC cannot be substituted. |
| **MoonViT-V2 multimodal** | **New (Phase B)** | Image encoder, processor/token insertion/masks, multimodal training/rollout parity. |
| **Miles + SGLang orchestration adapter** | **New adapter built on existing engine hooks** | `rl_engine/integrations/orchestrators/miles/__init__.py` currently only reserves an extension point. Miles continues owning sampling/reward/RL scheduling/weight sync; RL-Kernel binds numerics and independently measures parity. |

**Novelty wording:** KDA, SiTU-GLU, AttnRes and the latent MoE are inherited Kimi-family architecture features, not necessarily *new inventions in K3.1*. Relative to **Kimi K3**, the key K3.1 attention change is the **DSA lightning indexer on its 24 MLA layers**. In this RFC, **New** always means *new implementation/contract work for RL-Kernel*, not newly invented by Moonshot.

### 3.3 Canonical code placement and acceptance

- New model fingerprints and assembly: `rl_engine/models/kimi_k31/`; validate against pinned `moonshotai/Kimi-K3.1-Pro` checkpoint.
- Generic arithmetic semantics and reference: `rl_engine/ops/`, `rl_engine/reference/`, `rl_engine/contracts/`; model-specific kernels only when generic reuse is impossible.
- CUDA implementations: `rl_engine/backends/cuda/`, with `csrc/cuda/` for native code. Register new backends/IDs rather than modifying a passing V4/V4.1 profile in place.
- Miles adapters: `rl_engine/integrations/orchestrators/miles/`, training through Megatron and rollout through SGLang; orchestration stays upstream in Miles.
- Validation: `tests/models/kimi_k31/`, `tests/ops/`, `tests/distributed/`, `tests/validation/` and `reports/`.
- Run existing V4 and V4.1 CUDA regression suites after every shared-kernel change. No shared change may alter their published bitwise signatures.
- Every reused kernel requires **K3.1-Pro-specific forward, backward (where relevant), batch/chunk invariance, precision, topology and runtime dispatch** evidence.

## 4. Native framework investigation and selection

| Framework | Training / rollout / weight sync | Verified source state as of 2026-12-04 | Role |
| --- | --- | --- | --- |
| **Miles** | Megatron + **SGLang**; native W4A16 LoRA RL with model-indexer integration, streamed expert LoRA sync | [#4666](https://github.com/radixark/miles/pull/4666) and [#4667](https://github.com/radixark/miles/pull/4667) are **open drafts**; [merged recipe documentation](https://github.com/radixark/miles/blob/main/docs/models/kimi/kimi-k31.md) references `radixark/miles:kimi-k31` image and reports 44 H200 steps, logprob abs diff ~0.014–0.018. Latest draft head needs fresh validation. | **Primary CUDA baseline and upstream orchestration**, conditional on task 01/03 |
| **verl** | Megatron **mLite** + **vLLM**; full-model LoRA GRPO, sliced expert sync and explicit native-fast vs batch-invariant arms | [#8574](https://github.com/verl-project/verl/pull/8574) is an **open draft**, reporting 3 steps on 2×8 MI355X with zero selected-logprob difference in BI mode, and nonzero difference in fast mode. Requires patched sources/plugins/image; not merged upstream. | **Secondary ROCm baseline and integration** |
| **vime** | Megatron + **vLLM** | Main has Kimi-K2 scripts and reusable KDA/MoE components but no identified native K3.1 provider, checkpoint conversion or complete train+rollout recipe. | **Follow-up only**; do not label native K3.1 supported |

**Decision gate:** Use Miles for the first reproducible CUDA end-to-end comparison; choose a *pinned* native image/PR head, not arbitrary `main`. If task 01 or 03 fails, stop the K3.1-Pro baseline claim and reassess the framework with documented evidence. Keep verl's already-aligned BI path as a *stronger* reference when doing ROCm comparisons.

**Fair controls:** Reproduce Miles' *published native* configuration first, including its attention-DP/SGLang options and `--use-rollout-logprobs` if enabled. Preserve the algorithm, seeds, policy versions and hardware when comparing arms; run no-DP or alternative topologies as **separate** RL-Kernel strict validation cells, not as if they were identical to the published native baseline. Rollout logprob reuse is not evidence of independently recomputed train/rollout equality.

## 5. Strict numerical and evidence contract

1. Compare **the same logical token IDs, same actual model/adapter weights, same policy version, positions, masks, image inputs (Phase B), routing decisions and sampling context**. Training independently recomputes selected-token logprobs; do not report copied rollout logprobs as a consistency test.
2. For every strict operator, pin accumulator dtype, reduction tree/merge order, cast points, MXFP4 dequantization, FP32/BF16/FP8 epilogues and launch/split policy. Unsupported strict shapes or hardware **fail closed**; no silent native fallback.
3. KDA recurrent scan and cached decode must preserve identical arithmetic. DSA index-score and **top-2048** selection must agree, including ties and padding; real sparse-selection tests require **more than 2048 valid history tokens in a single sequence**. MoE routing must record exact selected expert IDs and combination order.
4. Run both fixed-layer fixtures and the **full 93-layer released text checkpoint**. Validate forward, backward/recompute, at least 3 nonzero *effective* optimizer updates, adapter sync, then longer 10/100-step runs when hardware capacity is confirmed. A reduced-layer success is not a full-model claim.
5. Strict acceptance within a declared identical-platform configuration: **mismatched selected-token logprobs = 0, mean/max absolute diff = 0**, with token counts, checkpoints, separate recompute provenance and actual kernels recorded. If strict equality is not possible for a cell, report the failure; do not silently relax tolerance.
6. WS2: validate actual TP/PP/EP/CP/SP layouts on single-node and ≥2 homogeneous nodes, and matching logical inputs across supported layouts. Cross-CUDA/ROCm bit equality is an **independent optional claim**; hardware-specific strict results must be separate.
7. Keep the [#230](https://github.com/RL-Align/RL-Kernel/issues/230) ablation taxonomy and [#872](https://github.com/RL-Align/RL-Kernel/issues/872) operator groups; log requested vs actual implementation and fallback state. No new subsystem should bypass the canonical [#497](https://github.com/RL-Align/RL-Kernel/pull/497) repo layout.

## 6. Work-item table

Status: 🙋 unclaimed → ⏳ in progress → 👀 review → ✅ merged. All **61 tasks** remain open for community claims. The **Owner** cell is intentionally empty until someone claims it; no placeholder dashes. **Reuse / qualify** means an implementation exists on main but K3.1-specific exactness remains unverified; **Extend** means change or specialize existing code; **New** requires a missing model-specific contract or adapter. All three require focused tests, runtime provenance and an explicit PR.

| # | Work item | Acceptance / implementation | Track | Platform | Reuse class | Dependency | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | `checkpoint_identity` | Pin `moonshotai/Kimi-K3.1-Pro` commit, tokenizer/processor, config, license, safetensors shard hashes; resolve Miles docs' `moonshotai/Kimi-K3.1` naming discrepancy before running | foundation P0 | CUDA + ROCm | New | Official HF checkpoint |  | 🙋 |
| 02 | `framework_support_gate` | Record exact Miles/verl/vime model, training, rollout, weight sync, multi-node and LoRA support by main vs draft PR vs custom image; select a reproducible primary revision | foundation P0 | CUDA + ROCm | New | Miles #4666/#4667; verl #8574 |  | 🙋 |
| 03 | `native_miles_baseline` | Reproduce Miles W4A16 text-only LoRA RL, SGLang rollout, one *real* optimizer update and post-update adapter sync; retain native knobs and versioned logs | foundation P0 | CUDA | New | Miles #4666/#4667; image |  | 🙋 |
| 04 | `native_verl_rocm_reference` | Reproduce distinct default/BI paths in verl K3.1 MI355X recipe, including post-update expert LoRA slice sync; label as secondary comparator, not assumed merged | foundation P1 | ROCm | New | verl #8574 |  | 🙋 |
| 05 | `k31_arch_fingerprint` | Machine-check 93-layer schedule (69 KDA/24 DSA), dense/MoE identity, AttnRes, projections, top-k and quantized parameter keys; reject stale K3 layouts | foundation P0 | CUDA + ROCm | New | 01 |  | 🙋 |
| 06 | `k31_operator_trace` | Per-layer/per-token runtime trace: training vs rollout implementation IDs, dtype, quant/dequant, split/order, selected experts/DSA keys, cache and fallback provenance | foundation P0 | CUDA + ROCm | Reuse / qualify | 05; existing trace infra |  | 🙋 |
| 07 | `capacity_and_fixture` | Capacity plan for published ~1.56 TB checkpoint, LoRA/optimizer/CPU offload and sync; 4-layer KDA+DSA fixture plus >=13-layer AttnRes-boundary fixture | foundation P0 | CUDA + ROCm | Extend | 01-05; original tensor shapes |  | 🙋 |
| 08 | `embedding_norm_contract` | Embedding, scale/norm and BF16/FP32 cast order; forward/backward, packing/batch invariance | WS1 P1 | CUDA first; ROCm next | Reuse / qualify | Reuse existing embedding/norm |  | 🙋 |
| 09 | `deterministic_dense_projections` | Qualify Q/K/V, gate, output, LM and latent projections; deterministic GEMM shape families and gradients | WS1 P1 | CUDA first; ROCm next | Reuse / qualify | Reuse det-GEMM |  | 🙋 |
| 10 | `mxfp4_weight_dequant` | MXFP4 packed weights/scales, grouping, BF16 dequant and reproducible epilogues; never silently substitute full BF16 weights | WS1 P1 | CUDA first; ROCm next | Extend | 07; published checkpoint |  | 🙋 |
| 11 | `kda_prefill_state` | KDA chunk scan, causal/packed segment boundaries, recurrent state update order and intermediate state precision | WS1 P1 | CUDA first; ROCm next | New | 05; reuse linear-attention infra |  | 🙋 |
| 12 | `kda_prefill_decode_parity` | Align KDA chunked prefill, token-by-token decode and cached-state continuation on identical tokens; vary chunk/batch placement | WS1 P1 | CUDA first; ROCm next | New | 11 |  | 🙋 |
| 13 | `kda_backward` | Deterministic KDA backward/recompute for LoRA trainer; gradients and state reset on packed sequences | WS1 P1 | CUDA first; ROCm next | New | 11-12 |  | 🙋 |
| 14 | `gated_mla_projection_rope` | Gated MLA q/kv low-rank projections, NoPE/RoPE dimensions, output gate and cast order | WS1 P1 | CUDA first; ROCm next | Extend | 05; existing MLA |  | 🙋 |
| 15 | `dsa_indexer_scores` | 32-head DSA indexer, key normalization/precision, causal/padding mask, FP8 index cache and deterministic scoring | WS1 P1 | CUDA first; ROCm next | Extend | 05; reuse DSA if qualified |  | 🙋 |
| 16 | `dsa_topk_exact` | Deterministic top-2048 index selection incl ties, masking, index ordering, TP/CP ownership; test single sequences >2048 valid keys | WS1 P1 | CUDA first; ROCm next | Extend | 15 |  | 🙋 |
| 17 | `dsa_sparse_attention_fwd` | Gather exactly selected latent KV and fixed-order sparse MLA forward; compare explicit masked reference on reduced fixtures | WS1 P1 | CUDA first; ROCm next | Extend | 14-16 |  | 🙋 |
| 18 | `dsa_sparse_attention_bwd` | Backward/recompute matching selected keys, ordering and numeric/cast contract; frozen indexer policy explicit | WS1 P1 | CUDA first; ROCm next | New | 17 |  | 🙋 |
| 19 | `hybrid_state_cache` | KDA recurrent state + DSA index/latent KV layout, prefill/decode handoff, chunked prefill and cache-hit/miss invariance | WS1 P1 | CUDA first; ROCm next | New | 11-18 |  | 🙋 |
| 20 | `moe_router_top16` | 896-expert sigmoid router, stable top-16 ordering, renormalization and expert-index provenance; tie/near-tie cases | WS1 P1 | CUDA first; ROCm next | Extend | 05; existing MoE/R3 |  | 🙋 |
| 21 | `latent_expert_mapping` | Latent MoE dimensions, expert index/weight map, 2 shared experts and dense-first-layer semantics | WS1 P1 | CUDA first; ROCm next | New | 20; model fingerprint |  | 🙋 |
| 22 | `mxfp4_grouped_expert_gemm` | MXFP4 grouped expert GEMM forward, BF16 LoRA/expert backward, fixed scatter/accumulate order and deterministic EP combine | WS1 P1 | CUDA first; ROCm next | Extend | 10;20-21 |  | 🙋 |
| 23 | `situ_glu_activation` | SiTU-GLU beta/linear-beta, forward and backward, reduction/cast semantics | WS1 P1 | CUDA first; ROCm next | New | 05; model config |  | 🙋 |
| 24 | `attnres_residual` | Attention-residual (AttnRes) block-of-12 contract, norm/add order and boundary fixture incl backward | WS1 P1 | CUDA first; ROCm next | New | 07;05 |  | 🙋 |
| 25 | `all_linear_expert_lora` | Rank/alpha adapter matmul epilogues incl attention, dense/shared MLP and routed experts; no base-weight merge; train+rollout agreement | WS1 P1 | CUDA first; ROCm next | Extend | 09;22 |  | 🙋 |
| 26 | `lm_head_selected_logp` | Vocabulary-parallel fused selected-token logp and deterministic FP32 reduction, full forward/backward; distinguish independent recompute from reused rollout logp | WS1 P1 | CUDA first; ROCm next | Reuse / qualify | 09; strict logp infra |  | 🙋 |
| 27 | `ws1_four_layer_chain` | Reduced 4-layer KDA+DSA+MoE chain with real checkpoint-derived tensors and first-drift localization; compare train/decode | WS1 closeout P1 | CUDA first; ROCm next | New | 08-26 |  | 🙋 |
| 28 | `ws1_13layer_boundary` | Validate at least one 12-layer AttnRes boundary, packed attention and sparse top-k with >2048 valid history | WS1 closeout P1 | CUDA first; ROCm next | New | 27 |  | 🙋 |
| 29 | `ws1_full93_text_chain` | Full 93-layer text decoder with released checkpoint, no fake expert dimensions; independent selected-logprob same-version bit equality | WS1 closeout P1 | CUDA first; ROCm next | New | 27-28; capacity |  | 🙋 |
| 30 | `batch_chunk_graph_regression` | Batch-row insert/reorder, prefill/decode, chunk size, packing/unpacking, CUDA graph variants, padding and cache mutation matrix | WS1 closeout P1 | CUDA first; ROCm next | Reuse / qualify | 29 |  | 🙋 |
| 31 | `tp2_tp4_tp8` | Tensor parallel GEMM/attention/vocab reduction placement invariance; qualify each actual topology, not infer from one TP value | WS2 P1 | CUDA + ROCm separately | Reuse / qualify | 29; existing WS2 |  | 🙋 |
| 32 | `ep4_ep8_ep16_ep32` | MoE expert ownership, dispatch, fixed combine order and router replay across EP; reject unsupported maps | WS2 P1 | CUDA + ROCm separately | Extend | 20-22 |  | 🙋 |
| 33 | `pp2_pp4_pipeline` | Pipeline stage boundaries, AttnRes state, per-stage LoRA ownership and sync consistency, including full-model mapping | WS2 P1 | CUDA + ROCm separately | Reuse / qualify | 24-29 |  | 🙋 |
| 34 | `cp2_cp4_dsa_global_indices` | CP zigzag/global-packed DSA index mapping and exact top-k merge, plus KDA state partition/handoff | WS2 P1 | CUDA + ROCm separately | Extend | 11;15-18 |  | 🙋 |
| 35 | `sequence_parallel` | SP layout and reduction ordering on qualified TP/PP/EP/CP configs | WS2 P2 | CUDA + ROCm separately | Reuse / qualify | 31-34 |  | 🙋 |
| 36 | `distributed_ownership_trace` | Actual TP/PP/EP/CP/SP ranks and comm order, kernel ID and fallback per rank; fail closed for strict unsupported routes | WS2 P1 | CUDA + ROCm separately | Reuse / qualify | 06;31-35 |  | 🙋 |
| 37 | `single_to_multinode_matrix` | Start single-node fixture, then required homogeneous >=2 nodes; compare matching logical tokens across supported layouts and rank placement | WS2 P1 | CUDA first; ROCm next | Extend | 31-36; capacity |  | 🙋 |
| 38 | `ws2_full_model_closeout` | Full-checkpoint strict logprob, post-update adapter sync, no silent DP/TP/EP changes; publish exact checked topology cells | WS2 closeout P1 | CUDA first; ROCm next | Extend | 29;37 |  | 🙋 |
| 39 | `miles_megatron_adapter` | Bind RL-Kernel training-side kernels/selected-logp into Miles Megatron without replacing optimizer, dataflow or reward | integration P0 | CUDA | New | 02-03; existing RLK adapter |  | 🙋 |
| 40 | `sglang_rollout_adapter` | Bind strict kernels into Miles SGLang engine; ensure actual dispatch path and plugin versions, not monkeypatched no-op | integration P0 | CUDA | New | 39; Miles #4666/#4667 |  | 🙋 |
| 41 | `miles_weight_sync_audit` | Keep Miles owner of scheduling/weight sync. Validate adapter-only streaming, expert shard/rank checksum, policy version and post-update rollout refresh | integration P0 | CUDA | New | 03;39-40 |  | 🙋 |
| 42 | `miles_mode_switch` | Off/native, Audit and Strict opt-in with provenance, no regression for existing model paths; compare independently recomputed logprobs | integration P0 | CUDA | New | 39-41; runtime policy |  | 🙋 |
| 43 | `verl_mlite_rocm_adapter` | Reuse verl #8574's Megatron mLite K3.1 training and 2x8 MI355X orchestration; RL-Kernel changes only numerical hot paths | integration P2 | ROCm | New | 04; #8574 |  | 🙋 |
| 44 | `vllm_rocm_rollout_adapter` | Strict vLLM ROCm DSA/KDA/MXFP4/LoRA path with real vLLM plugin and per-rank expert slice provenance | integration P2 | ROCm | New | 43; #8574 |  | 🙋 |
| 45 | `vime_future_gate` | Document Vime's missing K3.1 provider/converter and required PRs; no Vime baseline claim until independent full train+rollout smoke | integration P2 | CUDA + ROCm | New | 02; optional |  | 🙋 |
| 46 | `ablation_kda_scan` | Native vs strict KDA chunk/scan/decode state and shape/schedule changes; mismatch signatures and perf | ablation P1 | CUDA first; ROCm next | Reuse / qualify | 11-13; #230 |  | 🙋 |
| 47 | `ablation_dsa_topk` | Indexer precision, top-2048 tie order, sparse KV gather and cache hit/miss, report first divergent key/token | ablation P1 | CUDA first; ROCm next | Reuse / qualify | 15-19; #230 |  | 🙋 |
| 48 | `ablation_moe_r3` | Router and R3 replay on/off, EP order, MoE quant and expert top-16; report routing divergence separately from logp drift | ablation P1 | CUDA first; ROCm next | Reuse / qualify | 20-22; Miles R3 |  | 🙋 |
| 49 | `ablation_mxfp4_mxfp8` | Quant/dequant and activation precision choices, FP32 epilogue vs native; no zero-mismatch claim across different contracts | ablation P1 | CUDA + ROCm separately | Reuse / qualify | 10;25 |  | 🙋 |
| 50 | `ablation_lora_sync` | Same-version vs stale adapter, streamed expert slices, error before/after weight update; separate lag from kernel mismatch | ablation P1 | CUDA + ROCm separately | Reuse / qualify | 25;41 |  | 🙋 |
| 51 | `ablation_attnres_logp` | AttnRes/norm and vocab selected-logprob group switches incl fused vs unfused paths | ablation P1 | CUDA + ROCm separately | Reuse / qualify | 24;26 |  | 🙋 |
| 52 | `ablation_parallel_batch` | Reordering, packing, TP/EP/CP/PP reduction and communication schedules; extend existing A0-A7/C0-C2 controls | ablation P1 | CUDA + ROCm separately | Reuse / qualify | 30-38; #230 |  | 🙋 |
| 53 | `controlled_cuda_comparison` | Same 32xH200 hardware/checkpoint/topology/dataset/seeds and unchanged Miles algorithm: native Miles vs Miles+RL-Kernel Strict; optional Relaxed arm separately labelled | final P1 | CUDA | New | 03;29;38;42 |  | 🙋 |
| 54 | `cuda_multiupdate_strict` | 3 valid optimizer updates then longer 10/100-step plan; at each step compare independently recomputed same-version selected logp and refreshed rollout weights | final P1 | CUDA | New | 53; published capacity |  | 🙋 |
| 55 | `perf_memory_report` | GPU-hour, tokens/s, E2E step, rollout/train/sync phase time, kernel latency, peak HBM/host and delta vs native & already-aligned implementations | perf P1 | CUDA first; ROCm next | Reuse / qualify | 53-54 |  | 🙋 |
| 56 | `rocm_controlled_comparison` | Compare on the *same* MI355X topology: verl default fast, verl BI already aligned, and verl+RL-Kernel strict; no novelty claim for existing zero mismatch | final P2 | ROCm | New | 04;43-44 |  | 🙋 |
| 57 | `reproducibility_upstream` | Publish complete revisions, environment/container hashes, full command, sampled-token mismatch counts, speed/quality tables and upstream-ready adapter PRs | final P1 | CUDA + ROCm | Reuse / qualify | 53-56 |  | 🙋 |
| 58 | `moonvit_vision_trace` | Phase B: MoonViT-V2 image encoder, patch/merge and image-token construction; exact processor/checkpoint inputs | multimodal P2 | CUDA first | New | 29; separate phase |  | 🙋 |
| 59 | `vision_merge_mask` | Phase B: deterministic soft-token injection, interleaving, position/mask and train/rollout vision alignment | multimodal P2 | CUDA first | New | 58 |  | 🙋 |
| 60 | `multimodal_rl_full_chain` | Phase B: fixed image+text rollout, independent trainer recompute, and real RL update; strict WS1/WS2 gates separate from text-only | multimodal P2 | CUDA first | New | 58-59 |  | 🙋 |
| 61 | `long_context_agentic_extensions` | Optional: >2K sparse-key, 16K/128K/1M-scale feasibility, multi-turn tool trajectories, P/D and speculative decode each separate gate | extension P2 | CUDA + ROCm | New | 30; full text baseline |  | 🙋 |

## 7. Ablation and controlled baseline matrix

Run **matched-hardware** comparisons, not results stitched across different accelerators or datasets.

| Arm | Framework / engine | Numerics | Required evidence |
| --- | --- | --- | --- |
| C0 | Stock Miles + Megatron + SGLang | Native published W4A16 LoRA configuration | Nonzero/zero *measured*, real updates, selected logprob recompute instrumented separately, throughput/memory |
| C1 | Same Miles revision + RL-Kernel | **Strict**, same checkpoint/topology/algorithm | Token-level zero-mismatch proof and kernel readback; post-sync policy version; full step cost |
| C2 (optional) | Same Miles + RL-Kernel | Qualified selective/relaxed groups | Explicitly report nonzero mismatches; never advertise as strict |
| R0 | verl #8574 `VLLM_BATCH_INVARIANT=0` | Native fast | Same MI355X cluster and dataset; reported prior nonzero mismatch |
| R1 | verl #8574 `VLLM_BATCH_INVARIANT=1` | Existing aligned baseline | Already reported zero mismatch; compare against it on identical hardware |
| R2 | Same verl + RL-Kernel | Strict, only after adapter qualification | Zero-mismatch evidence **and** performance deltas against R0/R1 |

For each: pins for HF/engine/Megatron/SGLang-vLLM/RLK; GPU SKU/node count, TP/PP/EP/CP/SP/DP actual values, sequence lengths, quantization, tokens checked, mean/max abs diff, mismatch count, reward/quality, GPU-hours and full E2E step breakdown. Separate **kernel mismatch** at identical policy version from **stale-policy weight lag**. R3 router replay and DSA indexer replay are distinct switches and must be reported as such.

## 8. Delivery gates / recommended claim order

- **G0 (P0):** tasks 01–07, 39–42. Prove the *exact Pro checkpoint* works on the chosen native Miles route; freeze the environment and a reduced structural fixture. Do not start 2.8T duplicate implementation from scratch.
- **G1 (WS1):** 08–30. Close dense/KDA/DSA/router/MXFP4/AttnRes/LoRA/selected-logp strict contracts, then pass the 4-layer, 13+-layer and full-model text chain.
- **G2 (WS2):** 31–38. Start with feasible TP/EP/PP/CP/SP matrices; require real ≥2-node validation for distributed completion. Unsupported geometries are clearly marked rather than inferred.
- **G3 (evidence):** 46–55, 57. Run ablations, C0/C1 (optional C2), 3 nontrivial updates first, then longer 10/100 steps and reproducible perf/quality tables.
- **G4 (ROCm):** 04, 43–44, 56. Use R0/R1/R2 on MI355X; compare against the **already zero-mismatch** upstream aligned mode.
- **G5 (optional independent phases):** 45, 58–61. Vime bring-up, multimodal path, agentic long context, P/D and speculative decoding must have their own evidence and must not block text CUDA closeout.

A row is **not done** on CPU tests only, copied rollout logprobs, a single lucky batch, mismatched model IDs or an unverified image. Model-wide completion requires actual full-checkpoint results and the gate-specific runtime traces.

## 9. References

- RFC template: #415; RL-Kernel/Miles integration roadmap: #642; umbrella: #915.
- Official checkpoint: https://huggingface.co/moonshotai/Kimi-K3.1-Pro
- Official config: https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json
- Miles implementation: https://github.com/radixark/miles/pull/4666 and https://github.com/radixark/miles/pull/4667
- Miles merged model page: https://github.com/radixark/miles/blob/main/docs/models/kimi/kimi-k31.md
- verl ROCm: https://github.com/verl-project/verl/pull/8574
- Native K3.1 zero-mismatch report: https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl
- vLLM day-0 runtime: https://vllm.ai/blog/2026-11-04-kimi-k31-pro
- Vime: https://github.com/vllm-project/vime

If interested, comment below with the **exact work-item ID**, target hardware and proposed PR scope.