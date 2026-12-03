# DSv4.1 ROCm: the M0 contract

Roadmap module M0, item 0: what every other module of the ROCm port of
DeepSeek-V4.1-Flash-1017 agrees on. Follows the CUDA release on `main`
(`docs/architecture/dsv41-design.md`, `rl_engine/models/deepseek_v41/config.py`), with the
roadmap's layer-reduction rules. Decided 2026-12-03: where the roadmap and the CUDA release
differ, the CUDA release wins (frozen weights + LoRA, no DSpark, no Megatron). One exception,
also decided 2026-12-03: vision (M5) is implemented as the roadmap describes, off by default
(`docs/operators/dsv41-vision-rocm.md`); the CUDA release is text only (D10).

Code: `rl_engine/models/deepseek_v41/contract_rocm.py`. Generated files:
`examples/operators/dsv41_rocm_contract/` (four reduced-layer specs, `layer-roles.md`).
Tools: `scripts/make_dsv41_reduced_configs_rocm.py` (regenerates them),
`scripts/check_dsv41_contract_rocm.py` (preflight; fails closed).

## 1. Pins

| What | Value | Source |
| :--- | :--- | :--- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | roadmap |
| Revision | `08c8657f02291e11b6f6b63e0e16014f8e748518` | `config.py` `OFFICIAL_REVISION` |
| `config.json` sha256 | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` | fetched at the revision; byte-identical to `tests/models/deepseek_v41/fixtures/config.json` as committed (a Windows checkout adds CR) |
| PyTorch | `2.13.0+rocm10.0.0` (exact) | MI300X run of 2026-11-20 (`examples/operators/dsv41_4l/results/mi300x_model_20261120/runtime.json`) |
| HIP | `7.15.26333` (exact) | same |
| Triton | `3.8.0` (exact) | same |
| aiter | `0.1.29` (exact) | same |
| RCCL | `2.30.4` (exact) | same |
| GPU arch | `gfx942` | same |
| vLLM ROCm | `>= 0.31` | roadmap; exact version at the first rollout run |
| CK | unpinned | record at the first MI300X run |
| verl | unpinned | RL-Align/verl fork commit, record at the first run |
| Megatron | not used | the CUDA design trains through the RL-Kernel engine |

The preflight fails on any mismatch of an exact or minimum pin, on a missing pinned package,
on a `config.json` whose sha256 differs, and on a reduced-layer spec that does not
re-derive. Unpinned entries warn; `--require-all-pins` makes them fail too.

## 2. Layer roles

Derived from the config, with the CUDA release's semantics (`Dsv41Config.layer_role` on
`main`): a compressed layer reads the nearest KV source and index source at or below it.
Full table: `examples/operators/dsv41_rocm_contract/layer-roles.md`.

| Layers | Part | Ratio | Mode |
| :--- | :--- | :--- | :--- |
| 0, 1 | encoder | 0 | window only (Engram at 1) |
| 2, 8, 14 | encoder | 2 | full: KV and index source (Engram at 14) |
| 3–7, 9–13, 15–19 | encoder | 2 | reuse |
| 20 | decoder | 1 | full, and the candidate source (publishes candidate blocks, does not use them) |
| 21–23, 25–27, 29–31, 33–35, 37–39 | decoder | 1 | reuse |
| 24, 28, 32, 36 | decoder | 1 | reindex: index source that selects inside layer 20's candidates |

- Decoder = layers at or above the KV source of the last layer (20); encoder = below it.
- Routing: every layer scored (`noaux_tc`, sqrt-softplus top-6 of 384); the config has no
  hash layers.
- DSpark taps 37–39 and the 3 next-n layers are listed but unsupported (CUDA D9).
- Image tokens (`image_token_id` 129264): multimodal is opt-in (`DeepSeekV41TextModel(vision=True)`
  plus the vision tower). Image-span tokens route with `gate.bias_vl` and get no Engram
  contribution. Without it, the model is text only and those ids are plain text.

## 3. Reduced-layer specs

Original layer numbers are kept; training and inference load the same spec. Each spec
carries the model, revision and config sha256 and a fingerprint, and the loader re-derives
it from the config, so a stale or edited spec fails closed.

| Tier | Layers | Note |
| :--- | :--- | :--- |
| 4+4 | 0–3, 20, 21, 22, **24** | rule 2 replaces 23 by 24: 21–23 are all reuse layers, so none selects inside the candidates |
| 10+10 | 0–9, 20–29 | adds the second encoder KV source (8) |
| 15+15 | 0–14, 20–34 | adds the second Engram layer (14, also a KV source) |
| 20+20 | 0–39 | the whole backbone |

- Rule 1: every kept layer's KV source, index source and (for candidate users) candidate
  source are kept.
- Rule 2: the kept decoder layers include an index source that selects inside the
  candidates and a reuse layer; otherwise the last decoder layer is replaced by the first
  such index source.
- Rule 3: PP2 cuts between encoder and decoder; no layer reads a source in the other stage.
- Rule 4: DSpark only on 20+20; DSpark itself is unsupported (CUDA D9).

## 4. Boundaries

The points at which rollout, actor log-prob and training are compared byte for byte, and
where the first-difference diagnosis looks. They are the trace points of the ROCm model
(`collect_trace=True`):

| Scope | Trace points |
| :--- | :--- |
| Model | `embedding`, `hidden`, `logits` (FP32), `raw_token_logprobs` (FP32) |
| Attention, per layer | `attention.input`, `attention.q`, `attention.raw_kv`, `attention.compressor_latent` (KV sources), `attention.index_scores`, `attention.indices` (index sources), `attention.sparse`, `attention.residual` |
| Residual stream | `layers.N.next_pre` (mHC pre carried to the next sublayer), `layers.N.hidden` |
| Engram | `layers.N.engram` (layers 1, 14) |
| MoE | `moe.expert_ids`, `moe.routing_weights` (M3 block internals in `docs/operators/dsv41-moe-rocm.md`) |
| State | `state.layers.N.window`, `partial_kv`, `partial_score` (open ratio-2 group), shared KV / index owners |

The comparison is on raw FP32 log-probs before any sampling transform. KL = 0 is not a pass.

## 5. Arithmetic

Every kernel is batch-invariant: fixed tiles, no split-K, no value atomics, a fixed K-loop
order, `enable_fp_fusion=False`, correctly rounded division and square root. Numeric
profiles in use:

| Module | Profile |
| :--- | :--- |
| Dense MXFP8 linear (checkpoint projections stored as MXFP8: attention `wq_a`, `wq_b`, `wkv`, `wo_b`, indexer `wq_b`) | `dsv41-ocp-fp8-block32-fixed-k-bf16-output-input-ste-v1` |
| Projections stored in BF16 (compressor `wkv` / `wgate`, indexer `wk`, `weights_proj`) and `wo_a` (dequantized to BF16 at load) | PyTorch library GEMM: no profile, not batch-invariant (see below) |
| Shared expert, D12 BF16 GEMM | `dsv41-triton-bf16-gemm-v1` |
| Routed experts forward / backward | `dsv41-triton-routed-mlp-v1`, `dsv41-triton-routed-bwd-bf16-v1` |
| MoE block (router, plan, slot-order combine) | `dsv41-rocm-moe-v1` |
| LoRA | `dsv41-triton-lora-v1` |
| Vision tower (ViT, aligner) | `dsv41-triton-vision-v1` |
| Sparse attention backward (aiter, CSR) | `aiter.326c.h16.k32.csr64.sink32.canonical_queries.v1` |
| Whole model today | `dsv41-text-frozen-quant-embedding-head-input-ste-shared-kernels-v1` (model operator line) |

Constants: RMSNorm eps `1e-20`; mHC eps `1e-6`, 20 Sinkhorn iterations, pre delayed to the
next sublayer, post multiplier 2; SwiGLU clamp 10; routed scaling 1.5.

Open (model operator line): six library-GEMM call sites are not batch-invariant
(`docs/operators/dsv41-rocm-batch-invariance.md`).

## 6. Trainable parameters

As the CUDA release (`dsv41-design.md` section 8): every checkpoint weight is frozen, and
the trainable parameters are LoRA adapters.

| LoRA target | ROCm status |
| :--- | :--- |
| Routed experts fc1 / fc2 (one adapter shared by all experts) | done (M3, `lora_rocm.py`) |
| Shared expert fc1 / fc2 | done (M3) |
| Attention `wq_a`, `wkv`, `wq_b`, `wo_b` | **not implemented** |

Frozen: vision tower (ViT, aligner, image delimiter embeddings), routed experts (MXFP4),
shared expert, router gate, `bias` and `bias_vl`, attention and
compressor weights, indexer, mHC, norms, sink, Engram tables and projections, embedding,
head. Frozen parts pass dX only.

Gaps to close (model operator line): the ROCm model registers the attention, compressor,
Engram, mHC and norm weights as trainable `nn.Parameter`s (its profile above trains them).
They must be frozen, and the attention LoRA added. The roadmap's full-parameter plan
(item 16, re-quantization after updates) does not apply under this decision.

## 7. Quantization points

| Point | Format |
| :--- | :--- |
| Dense weights stored as MXFP8 (attention `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`; indexer `wq_b`; shared expert) | E4M3 codes, 32x32 blocks, UE8M0 scales; `wo_a` and the shared expert are dequantized exactly to BF16 at load |
| Weights stored in BF16 (compressor `wkv` / `wgate`, indexer `wk`, `weights_proj`) | BF16, no scales (as the CUDA release, design 4.1) |
| Dense linear inputs | MXFP8 fake quant per 32 values, scale `2^ceil(log2(max(amax, 1e-4) / 448))`, STE backward |
| Shared expert (D12) | weights dequantized exactly to BF16; inputs rounded to MXFP8 |
| Routed expert inputs | MXFP8 per 32 values, OCP floor rule, E8M0 scales |
| Routed expert weights | MXFP4 E2M1, low nibble first, 32-value groups, E8M0 scales |
| Window KV (`raw_kv`) and the attention output before `wo_a` | FP8 round trip |
| Indexer Q and K | FP4, group 32, E8M0 scales |
| Compressed KV | FP4, group 16, E4M3 scales |
| Engram tables | FP8 codes and scales, never upcast in storage |
| Embedding, head | BF16; the head is promoted exactly to FP32 and logits stay FP32 |
| Vision tower weights, image delimiter embeddings | BF16, no scales; the tower's RMSNorm weights upcast exactly to FP32 |

Unlike the CUDA release on SM90 (D11, D15: FP8 KV and FP8 indexer K), the ROCm model uses
the release's FP4 formats for the compressed KV and the indexer.

## 8. Not done yet (needs MI300X)

- Item 0.5: recorded samples from the Baseline (RL-Kernel OFF: RL-Align/verl fork with
  vLLM ROCm) on a reduced model. Needs the vLLM ROCm rollout (M4) and MI300X.
- Item 0.6: memory and host-memory measurements per tier, written back to the roadmap's
  parallel-configuration table.
- First MI300X run: pin CK, vLLM and verl, and run `scripts/check_dsv41_contract_rocm.py
  --checkpoint <dir> --reduced examples/operators/dsv41_rocm_contract/reduced-4+4.json`.
