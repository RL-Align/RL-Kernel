Status: Proposed  
Date: 2026-12-04  
Related: #415 (Gemma-4 RFC template), #642 (Miles integration), #230 (ablation), #872 (operator groups), #915 (umbrella roadmap).

## 1. Motivation and scope

Bring **[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** into RL-Kernel. Following #415, the deliverable is an auditable **operator-level train/rollout consistency contract**, WS1/WS2 coverage, ablations, and an end-to-end **native framework vs native framework + RL-Kernel** comparison. RL-Kernel does **not** replace RL orchestration, dataset flow, rewards, optimizer, or weight synchronization.

**Phase A:** text-decoder LoRA RL using released MXFP4 frozen-base checkpoint; CUDA-first on Miles/Megatron/SGLang. Reproduce actual weight updates, then qualify strict selected-token logprob parity, parallel layouts and performance. **Phase A-ROCm:** verl/Megatron mLite/vLLM as a separate, explicitly supported comparison. **Phase B:** MoonViT-V2 multimodal path, gated independently.

**Prior art matters.** [Inferact/zero-mismatch-rl](https://github.com/Inferact/zero-mismatch-rl) and the [vLLM November 6 report](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) already report a **100-step K3.1 CUDA zero-mismatch LoRA run** and an AMD MI355X zero-mismatch path. The project must *not* claim first-ever K3.1 bitwise consistency. The goal is independent RL-Kernel operator coverage, reusable contracts, heterogeneous platform support, verified flexible parallelism and competitive *same-hardware* performance.

Out of initial scope: full-parameter BF16 fine-tuning of the 2.8T model, cross-vendor byte identity, one-million-token **training** certification, default P/D or speculative decoding, and multimodal RL before Phase A is closed.

## 2. Model identity and architecture

Pin the exact moonshotai/Kimi-K3.1-Pro checkpoint, tokenizer, processor, config and weight-shard revisions before implementing any kernel. This is a **2.8T-parameter MoE (~104B active)** with **93 decoder layers: 69 KDA and 24 Gated DSA**, one dense layer, then MoE layers. The hidden dimension is **7168**, vocabulary **160K**, and advertised maximum context **1,048,576 tokens** (not yet a validated RL-training context).

The **Gated DSA** indexer uses **32 × 128-dimensional heads** and selects **2048 keys**. The latent MoE has **896 routed experts, top-16 selection and two shared experts**, with SiTU-GLU. Quantization is **MXFP4 weights / MXFP8 activations**, and the multimodal model includes **MoonViT-V2 (401M parameters)**. KDA recurrent state, DSA index/KV caches, AttnRes residual-state ordering and checkpoint-specific cast/scale rules need separate numerical contracts.

**Phase A** covers text-only LoRA RL and independent logprob recomputation. **Phase B** covers the image encoder, visual-token construction and multimodal attention; image support must not be inferred from text-only results. The two diagrams below follow the visual structure of #415. KDA and DSA are **interleaved alternative per-layer paths**, not parallel towers; their exact order comes from the pinned config.



### 2.1 Internal architecture and RL-Kernel boundaries

<img width="1500" alt="Kimi K3.1 Pro 93-layer KDA DSA MoE decoder architecture and RL-Kernel consistency map" src="../assets/rfc/kimi-k31-pro/kimi-k31-pro-architecture.svg">

**Figure 1 — Model architecture and WS1/WS2 boundaries.** The text decoder is Phase A; MoonViT-V2 and vision token injection are separate Phase B gates. The 69 KDA and 24 Gated DSA layers are interleaved according to the **pinned checkpoint configuration**, not two executable towers. The diagram is schematic, not a claim of verified implementation.

<img width="1500" alt="Kimi K3.1 Pro decoder block KDA gated DSA indexer top2048 MoE and AttnRes numerical contracts" src="../assets/rfc/kimi-k31-pro/kimi-k31-pro-layer.svg">

**Figure 2 — One decoder-layer consistency boundary.** KDA and Gated DSA are alternative per-layer attention paths. Both feed the model-specific Dense/MoE and AttnRes structures. An operator reused from DeepSeek requires a new K3.1 precision, shape, reduction-order and runtime-provenance qualification before strict mode may select it.

SVG sources on the [test-kimi-k31 remote branch](https://github.com/RL-Align/RL-Kernel/tree/test-kimi-k31/docs/assets/rfc/kimi-k31-pro) are editable, following the two-figure layout of [Gemma #415](https://github.com/RL-Align/RL-Kernel/issues/415).

## 3. Reuse audit against the merged V4 / V4.1 CUDA work

Compared with current main, **[#635](https://github.com/RL-Align/RL-Kernel/pull/635)** and **[#867](https://github.com/RL-Align/RL-Kernel/pull/867)** already provide reusable, tested infrastructure under rl_engine/models/deepseek_v4/, deepseek_v41/, rl_engine/kernels/ops/cuda/, rl_engine/moe/, rl_engine/runtime/ and rl_engine/distributed/. These are **reuse candidates**, not proof of Kimi K3.1 parity.

**Reuse after K3.1 qualification:** deterministic BF16/FP8 GEMM, embedding/norm/packing, MXFP4/MXFP8 reference formats and quantization helpers, unmerged LoRA arithmetic, vocab-parallel selected-token logprob, runtime provenance, and the TP/EP ordering harness. The existing [CUDA stable Top-K](https://github.com/RL-Align/RL-Kernel/blob/main/rl_engine/kernels/ops/cuda/topk/stable_topk.py) supports **K = 2048**, but Kimi's indexer score and tie-breaking semantics must be checked before binding it.

**Extend rather than copy:** the existing sparse-attention/indexer pieces, fixed-order MoE dispatch/combine and SM90 fused MXFP4 expert GEMM. DeepSeek's scorer, attention cache, router and expert layouts differ from K3.1's **896-expert / top-16 latent MoE**. Validate Kimi's DSA indexer, mask, sparse gather, sigmoid routing, shared experts, MXFP4 scaling and per-expert LoRA before reusing their implementations. No kernel is considered complete until the Kimi-specific forward, backward (where required), batch/chunk and topology gates pass.

**New in RL-Kernel for this model:** KDA recurrent prefill/decode scan and backward, Gated DSA arithmetic and cache contract, the 69+24 hybrid layer assembly, **SiTU-GLU**, **AttnRes**, MoonViT-V2 (Phase B) and the **Miles + SGLang adapter**. The existing rl_engine/integrations/orchestrators/miles/__init__.py is only an extension point. **AttnRes is not DeepSeek mHC; SiTU-GLU is not DeepSeek clamp-SwiGLU; Engram is not a K3.1 feature.** Here, *New* means new work for RL-Kernel, not necessarily an architectural invention over Kimi K3; DSA on K3's MLA layers is the key K3.1 attention change.

Keep shared operators under rl_engine/ops/ / contracts/, model assembly under rl_engine/models/kimi_k31/, CUDA implementations under backends/cuda/ or csrc/cuda/, and Miles integration under integrations/orchestrators/miles/, following #497. Changes to common kernels must preserve the merged V4/V4.1 regression signatures.



## 4. Framework selection and native baselines

**CUDA first — Miles + Megatron + SGLang.** Miles [#4666](https://github.com/radixark/miles/pull/4666) and [#4667](https://github.com/radixark/miles/pull/4667) provide K3.1 training/LoRA recipes, but both were open drafts at the time of audit. The [Miles model page](https://github.com/radixark/miles/blob/main/docs/models/kimi/kimi-k31.md) describes a W4A16 LoRA run on 32 H200s with **44 recorded steps** and nonzero train/rollout logprob absolute difference (**~0.014–0.018**). Pin the source/image, reproduce an effective update and post-update weight refresh, and verify the documentation's moonshotai/Kimi-K3.1 reference resolves to the exact requested **moonshotai/Kimi-K3.1-Pro checkpoint**.

**ROCm secondary — verl + Megatron mLite + vLLM.** [verl #8574](https://github.com/verl-project/verl/pull/8574) is a draft reporting three MI355X GRPO steps with a **zero-difference batch-invariant arm** and a **nonzero native-fast arm**, based on patched engines/plugins. Benchmark RL-Kernel against **both** on the same ROCm configuration, not only against native fast.

**vime:** reusable Megatron/vLLM infrastructure exists, but no verified complete native K3.1-Pro training, rollout and sync recipe was identified; it is not the first baseline.

**Scope boundary:** Miles/verl own sampling, data flow, optimizer, scheduling and weight synchronization; RL-Kernel owns operator numerics, integration bindings and verification. [Inferact/zero-mismatch-rl](https://github.com/Inferact/zero-mismatch-rl) and [vLLM's November report](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) already document K3.1 zero-mismatch experiments. This RFC is about independent RL-Kernel reuse, coverage, parallelism and efficiency, **not a first-ever K3.1 zero-mismatch claim**.



## 5. Strict numerical and evidence contract

1. Compare **the same logical token IDs, same actual model/adapter weights, same policy version, positions, masks, image inputs (Phase B), routing decisions and sampling context**. Training independently recomputes selected-token logprobs; do not report copied rollout logprobs as a consistency test.
2. For every strict operator, pin accumulator dtype, reduction tree/merge order, cast points, MXFP4 dequantization, FP32/BF16/FP8 epilogues and launch/split policy. Unsupported strict shapes or hardware **fail closed**; no silent native fallback.
3. KDA recurrent scan and cached decode must preserve identical arithmetic. DSA index-score and **top-2048** selection must agree, including ties and padding; real sparse-selection tests require **more than 2048 valid history tokens in a single sequence**. MoE routing must record exact selected expert IDs and combination order.
4. Run both fixed-layer fixtures and the **full 93-layer released text checkpoint**. Validate forward, backward/recompute, at least 3 nonzero *effective* optimizer updates, adapter sync, then longer 10/100-step runs when hardware capacity is confirmed. A reduced-layer success is not a full-model claim.
5. Strict acceptance within a declared identical-platform configuration: **mismatched selected-token logprobs = 0, mean/max absolute diff = 0**, with token counts, checkpoints, separate recompute provenance and actual kernels recorded. If strict equality is not possible for a cell, report the failure; do not silently relax tolerance.
6. WS2: validate actual TP/PP/EP/CP/SP layouts on single-node and ≥2 homogeneous nodes, and matching logical inputs across supported layouts. Cross-CUDA/ROCm bit equality is an **independent optional claim**; hardware-specific strict results must be separate.
7. Keep the [#230](https://github.com/RL-Align/RL-Kernel/issues/230) ablation taxonomy and [#872](https://github.com/RL-Align/RL-Kernel/issues/872) operator groups; log requested vs actual implementation and fallback state. No new subsystem should bypass the canonical [#497](https://github.com/RL-Align/RL-Kernel/pull/497) repo layout.

## 6. Work-item table

Status: Open · In progress · In review · Merged. One unified task table covers all **61 work packages**. **Reuse / qualify** requires Kimi-specific gates; **Extend** specializes existing code; **New** adds a missing model or integration path. Leave Owner blank until claimed.

| # | Work item | Scope / acceptance and dependencies | Track / platform | Reuse | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | checkpoint_identity | Pin moonshotai/Kimi-K3.1-Pro commit, tokenizer/processor, config, license, safetensors shard hashes; resolve Miles docs' moonshotai/Kimi-K3.1 naming discrepancy before running<br><sub>Depends on: Official HF checkpoint</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 02 | framework_support_gate | Record exact Miles/verl/vime model, training, rollout, weight sync, multi-node and LoRA support by main vs draft PR vs custom image; select a reproducible primary revision<br><sub>Depends on: Miles #4666/#4667; verl #8574</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 03 | native_miles_baseline | Reproduce Miles W4A16 text-only LoRA RL, SGLang rollout, one *real* optimizer update and post-update adapter sync; retain native knobs and versioned logs<br><sub>Depends on: Miles #4666/#4667; image</sub> | foundation P0<br><sub>CUDA</sub> | New |  | Open |
| 04 | native_verl_rocm_reference | Reproduce distinct default/BI paths in verl K3.1 MI355X recipe, including post-update expert LoRA slice sync; label as secondary comparator, not assumed merged<br><sub>Depends on: verl #8574</sub> | foundation P1<br><sub>ROCm</sub> | New |  | Open |
| 05 | k31_arch_fingerprint | Machine-check 93-layer schedule (69 KDA/24 DSA), dense/MoE identity, AttnRes, projections, top-k and quantized parameter keys; reject stale K3 layouts<br><sub>Depends on: 01</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 06 | k31_operator_trace | Per-layer/per-token runtime trace: training vs rollout implementation IDs, dtype, quant/dequant, split/order, selected experts/DSA keys, cache and fallback provenance<br><sub>Depends on: 05; existing trace infra</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | Reuse / qualify |  | Open |
| 07 | capacity_and_fixture | Capacity plan for published ~1.56 TB checkpoint, LoRA/optimizer/CPU offload and sync; 4-layer KDA+DSA fixture plus >=13-layer AttnRes-boundary fixture<br><sub>Depends on: 01-05; original tensor shapes</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | Extend |  | Open |
| 08 | embedding_norm_contract | Embedding, scale/norm and BF16/FP32 cast order; forward/backward, packing/batch invariance<br><sub>Depends on: Reuse existing embedding/norm</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 09 | deterministic_dense_projections | Qualify Q/K/V, gate, output, LM and latent projections; deterministic GEMM shape families and gradients<br><sub>Depends on: Reuse det-GEMM</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 10 | mxfp4_weight_dequant | MXFP4 packed weights/scales, grouping, BF16 dequant and reproducible epilogues; never silently substitute full BF16 weights<br><sub>Depends on: 07; published checkpoint</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 11 | kda_prefill_state | KDA chunk scan, causal/packed segment boundaries, recurrent state update order and intermediate state precision<br><sub>Depends on: 05; reuse linear-attention infra</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 12 | kda_prefill_decode_parity | Align KDA chunked prefill, token-by-token decode and cached-state continuation on identical tokens; vary chunk/batch placement<br><sub>Depends on: 11</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 13 | kda_backward | Deterministic KDA backward/recompute for LoRA trainer; gradients and state reset on packed sequences<br><sub>Depends on: 11-12</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 14 | gated_mla_projection_rope | Gated MLA q/kv low-rank projections, NoPE/RoPE dimensions, output gate and cast order<br><sub>Depends on: 05; existing MLA</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 15 | dsa_indexer_scores | 32-head DSA indexer, key normalization/precision, causal/padding mask, FP8 index cache and deterministic scoring<br><sub>Depends on: 05; reuse DSA if qualified</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 16 | dsa_topk_exact | Deterministic top-2048 index selection incl ties, masking, index ordering, TP/CP ownership; test single sequences >2048 valid keys<br><sub>Depends on: 15</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 17 | dsa_sparse_attention_fwd | Gather exactly selected latent KV and fixed-order sparse MLA forward; compare explicit masked reference on reduced fixtures<br><sub>Depends on: 14-16</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 18 | dsa_sparse_attention_bwd | Backward/recompute matching selected keys, ordering and numeric/cast contract; frozen indexer policy explicit<br><sub>Depends on: 17</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 19 | hybrid_state_cache | KDA recurrent state + DSA index/latent KV layout, prefill/decode handoff, chunked prefill and cache-hit/miss invariance<br><sub>Depends on: 11-18</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 20 | moe_router_top16 | 896-expert sigmoid router, stable top-16 ordering, renormalization and expert-index provenance; tie/near-tie cases<br><sub>Depends on: 05; existing MoE/R3</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 21 | latent_expert_mapping | Latent MoE dimensions, expert index/weight map, 2 shared experts and dense-first-layer semantics<br><sub>Depends on: 20; model fingerprint</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 22 | mxfp4_grouped_expert_gemm | MXFP4 grouped expert GEMM forward, BF16 LoRA/expert backward, fixed scatter/accumulate order and deterministic EP combine<br><sub>Depends on: 10;20-21</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 23 | situ_glu_activation | SiTU-GLU beta/linear-beta, forward and backward, reduction/cast semantics<br><sub>Depends on: 05; model config</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 24 | attnres_residual | Attention-residual (AttnRes) block-of-12 contract, norm/add order and boundary fixture incl backward<br><sub>Depends on: 07;05</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 25 | all_linear_expert_lora | Rank/alpha adapter matmul epilogues incl attention, dense/shared MLP and routed experts; no base-weight merge; train+rollout agreement<br><sub>Depends on: 09;22</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 26 | lm_head_selected_logp | Vocabulary-parallel fused selected-token logp and deterministic FP32 reduction, full forward/backward; distinguish independent recompute from reused rollout logp<br><sub>Depends on: 09; strict logp infra</sub> | WS1 P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 27 | ws1_four_layer_chain | Reduced 4-layer KDA+DSA+MoE chain with real checkpoint-derived tensors and first-drift localization; compare train/decode<br><sub>Depends on: 08-26</sub> | WS1 closeout P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 28 | ws1_13layer_boundary | Validate at least one 12-layer AttnRes boundary, packed attention and sparse top-k with >2048 valid history<br><sub>Depends on: 27</sub> | WS1 closeout P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 29 | ws1_full93_text_chain | Full 93-layer text decoder with released checkpoint, no fake expert dimensions; independent selected-logprob same-version bit equality<br><sub>Depends on: 27-28; capacity</sub> | WS1 closeout P1<br><sub>CUDA first; ROCm next</sub> | New |  | Open |
| 30 | batch_chunk_graph_regression | Batch-row insert/reorder, prefill/decode, chunk size, packing/unpacking, CUDA graph variants, padding and cache mutation matrix<br><sub>Depends on: 29</sub> | WS1 closeout P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 31 | tp2_tp4_tp8 | Tensor parallel GEMM/attention/vocab reduction placement invariance; qualify each actual topology, not infer from one TP value<br><sub>Depends on: 29; existing WS2</sub> | WS2 P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 32 | ep4_ep8_ep16_ep32 | MoE expert ownership, dispatch, fixed combine order and router replay across EP; reject unsupported maps<br><sub>Depends on: 20-22</sub> | WS2 P1<br><sub>CUDA + ROCm separately</sub> | Extend |  | Open |
| 33 | pp2_pp4_pipeline | Pipeline stage boundaries, AttnRes state, per-stage LoRA ownership and sync consistency, including full-model mapping<br><sub>Depends on: 24-29</sub> | WS2 P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 34 | cp2_cp4_dsa_global_indices | CP zigzag/global-packed DSA index mapping and exact top-k merge, plus KDA state partition/handoff<br><sub>Depends on: 11;15-18</sub> | WS2 P1<br><sub>CUDA + ROCm separately</sub> | Extend |  | Open |
| 35 | sequence_parallel | SP layout and reduction ordering on qualified TP/PP/EP/CP configs<br><sub>Depends on: 31-34</sub> | WS2 P2<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 36 | distributed_ownership_trace | Actual TP/PP/EP/CP/SP ranks and comm order, kernel ID and fallback per rank; fail closed for strict unsupported routes<br><sub>Depends on: 06;31-35</sub> | WS2 P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 37 | single_to_multinode_matrix | Start single-node fixture, then required homogeneous >=2 nodes; compare matching logical tokens across supported layouts and rank placement<br><sub>Depends on: 31-36; capacity</sub> | WS2 P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 38 | ws2_full_model_closeout | Full-checkpoint strict logprob, post-update adapter sync, no silent DP/TP/EP changes; publish exact checked topology cells<br><sub>Depends on: 29;37</sub> | WS2 closeout P1<br><sub>CUDA first; ROCm next</sub> | Extend |  | Open |
| 39 | miles_megatron_adapter | Bind RL-Kernel training-side kernels/selected-logp into Miles Megatron without replacing optimizer, dataflow or reward<br><sub>Depends on: 02-03; existing RLK adapter</sub> | integration P0<br><sub>CUDA</sub> | New |  | Open |
| 40 | sglang_rollout_adapter | Bind strict kernels into Miles SGLang engine; ensure actual dispatch path and plugin versions, not monkeypatched no-op<br><sub>Depends on: 39; Miles #4666/#4667</sub> | integration P0<br><sub>CUDA</sub> | New |  | Open |
| 41 | miles_weight_sync_audit | Keep Miles owner of scheduling/weight sync. Validate adapter-only streaming, expert shard/rank checksum, policy version and post-update rollout refresh<br><sub>Depends on: 03;39-40</sub> | integration P0<br><sub>CUDA</sub> | New |  | Open |
| 42 | miles_mode_switch | Off/native, Audit and Strict opt-in with provenance, no regression for existing model paths; compare independently recomputed logprobs<br><sub>Depends on: 39-41; runtime policy</sub> | integration P0<br><sub>CUDA</sub> | New |  | Open |
| 43 | verl_mlite_rocm_adapter | Reuse verl #8574's Megatron mLite K3.1 training and 2x8 MI355X orchestration; RL-Kernel changes only numerical hot paths<br><sub>Depends on: 04; #8574</sub> | integration P2<br><sub>ROCm</sub> | New |  | Open |
| 44 | vllm_rocm_rollout_adapter | Strict vLLM ROCm DSA/KDA/MXFP4/LoRA path with real vLLM plugin and per-rank expert slice provenance<br><sub>Depends on: 43; #8574</sub> | integration P2<br><sub>ROCm</sub> | New |  | Open |
| 45 | vime_future_gate | Document Vime's missing K3.1 provider/converter and required PRs; no Vime baseline claim until independent full train+rollout smoke<br><sub>Depends on: 02; optional</sub> | integration P2<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 46 | ablation_kda_scan | Native vs strict KDA chunk/scan/decode state and shape/schedule changes; mismatch signatures and perf<br><sub>Depends on: 11-13; #230</sub> | ablation P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 47 | ablation_dsa_topk | Indexer precision, top-2048 tie order, sparse KV gather and cache hit/miss, report first divergent key/token<br><sub>Depends on: 15-19; #230</sub> | ablation P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 48 | ablation_moe_r3 | Router and R3 replay on/off, EP order, MoE quant and expert top-16; report routing divergence separately from logp drift<br><sub>Depends on: 20-22; Miles R3</sub> | ablation P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 49 | ablation_mxfp4_mxfp8 | Quant/dequant and activation precision choices, FP32 epilogue vs native; no zero-mismatch claim across different contracts<br><sub>Depends on: 10;25</sub> | ablation P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 50 | ablation_lora_sync | Same-version vs stale adapter, streamed expert slices, error before/after weight update; separate lag from kernel mismatch<br><sub>Depends on: 25;41</sub> | ablation P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 51 | ablation_attnres_logp | AttnRes/norm and vocab selected-logprob group switches incl fused vs unfused paths<br><sub>Depends on: 24;26</sub> | ablation P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 52 | ablation_parallel_batch | Reordering, packing, TP/EP/CP/PP reduction and communication schedules; extend existing A0-A7/C0-C2 controls<br><sub>Depends on: 30-38; #230</sub> | ablation P1<br><sub>CUDA + ROCm separately</sub> | Reuse / qualify |  | Open |
| 53 | controlled_cuda_comparison | Same 32xH200 hardware/checkpoint/topology/dataset/seeds and unchanged Miles algorithm: native Miles vs Miles+RL-Kernel Strict; optional Relaxed arm separately labelled<br><sub>Depends on: 03;29;38;42</sub> | final P1<br><sub>CUDA</sub> | New |  | Open |
| 54 | cuda_multiupdate_strict | 3 valid optimizer updates then longer 10/100-step plan; at each step compare independently recomputed same-version selected logp and refreshed rollout weights<br><sub>Depends on: 53; published capacity</sub> | final P1<br><sub>CUDA</sub> | New |  | Open |
| 55 | perf_memory_report | GPU-hour, tokens/s, E2E step, rollout/train/sync phase time, kernel latency, peak HBM/host and delta vs native & already-aligned implementations<br><sub>Depends on: 53-54</sub> | perf P1<br><sub>CUDA first; ROCm next</sub> | Reuse / qualify |  | Open |
| 56 | rocm_controlled_comparison | Compare on the *same* MI355X topology: verl default fast, verl BI already aligned, and verl+RL-Kernel strict; no novelty claim for existing zero mismatch<br><sub>Depends on: 04;43-44</sub> | final P2<br><sub>ROCm</sub> | New |  | Open |
| 57 | reproducibility_upstream | Publish complete revisions, environment/container hashes, full command, sampled-token mismatch counts, speed/quality tables and upstream-ready adapter PRs<br><sub>Depends on: 53-56</sub> | final P1<br><sub>CUDA + ROCm</sub> | Reuse / qualify |  | Open |
| 58 | moonvit_vision_trace | Phase B: MoonViT-V2 image encoder, patch/merge and image-token construction; exact processor/checkpoint inputs<br><sub>Depends on: 29; separate phase</sub> | multimodal P2<br><sub>CUDA first</sub> | New |  | Open |
| 59 | vision_merge_mask | Phase B: deterministic soft-token injection, interleaving, position/mask and train/rollout vision alignment<br><sub>Depends on: 58</sub> | multimodal P2<br><sub>CUDA first</sub> | New |  | Open |
| 60 | multimodal_rl_full_chain | Phase B: fixed image+text rollout, independent trainer recompute, and real RL update; strict WS1/WS2 gates separate from text-only<br><sub>Depends on: 58-59</sub> | multimodal P2<br><sub>CUDA first</sub> | New |  | Open |
| 61 | long_context_agentic_extensions | Optional: >2K sparse-key, 16K/128K/1M-scale feasibility, multi-turn tool trajectories, P/D and speculative decode each separate gate<br><sub>Depends on: 30; full text baseline</sub> | extension P2<br><sub>CUDA + ROCm</sub> | New |  | Open |

## 7. Controlled experiments and rollout baselines

**CUDA:** **C0** is the unmodified Miles W4A16 LoRA path; **C1** uses the same Miles revision, model, dataset, hardware, topology and RL algorithm with RL-Kernel **Strict**; **C2** optionally uses an explicitly named selective/relaxed preset and must *not* be described as bitwise-consistent. Keep Miles' native attention-DP, R3 and --use-rollout-logprobs settings visible. A copied rollout logprob is not an independent train/rollout comparison.

**ROCm:** **R0** is verl #8574 native fast, **R1** its already-aligned batch-invariant arm, and **R2** the same stack with RL-Kernel Strict after qualifying the actual adapter. R2 must be compared on the *same* MI355X hardware against **both** R0 and R1. Separate kernel mismatch at the same policy version from stale-policy weight lag.

**Record for each run:** pinned checkpoint/engine/source and container hashes, GPU/node count, actual TP/PP/EP/CP/SP/DP layout, precision, tokens checked, mismatches, mean/max logprob difference, per-stage latency, tokens/s, peak HBM/host memory, GPU-hours, reward and quality. No claims based on different hardware, different datasets or unreproduced draft-PR results.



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