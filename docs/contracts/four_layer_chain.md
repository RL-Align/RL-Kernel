# Kimi-K3.1 reduced four-layer chain (RFC #924 item 27, `ws1_four_layer_chain`)

A reduced 4-layer K3.1 text chain (KDA + dense MLP, KDA + MoE, KDA + MoE, DSA + MoE) built from
**real tensors of `moonshotai/Kimi-K3.1-Pro`**, with a train mode (packed varlen prefill and a
selected-token-logp backward) and a rollout mode (per-request chunked prefill, then token-by-token
decode with the #967 hybrid cache). Every operator boundary of every layer is fingerprinted with the
#966 row-fingerprint kernel, so any train/rollout/ablation difference is localised to the first
divergent (layer, op, token, element).

Code: `rl_engine/validation/k31_chain/` (`chain`, `weights`, `ops`, `boundaries`, `matrix`,
`calibrate`, `fetch_tensors`, `config`), axes in `rl_engine/contracts/diagnostics/k31_chain.py`,
tests `tests/validation/test_k31_four_layer_chain.py` and `tests/contracts/test_k31_chain_axes.py`,
benchmark `benchmarks/benchmark_kimi_k31_four_layer_chain.py`, results
`docs/assets/validation/kimi-k31-four-layer-chain/`. The chain builder is generic in the layer count
(item 28, the 13-layer AttnRes boundary, reuses it; it is **not** done here).

New CUDA kernel of this PR: the q/k/v causal short convolution + SiLU of the KDA layers,
`k31_kda_short_conv` (contract: [`kda_short_conv.md`](kda_short_conv.md)). The strict chain calls it
in train prefill, chunked rollout prefill and decode; the call fails closed (`RuntimeError`, no
silent fallback) if the extension symbol is missing.

## 1. Real-tensor provenance

The released checkpoint is 96 shards of about 16 GB; the full shards do not fit on the disk. Only the
needed tensors were fetched with HTTP `Range` requests from `https://hf-mirror.com/<repo>/resolve/main/<shard>`
(8-byte header length, JSON header, then the tensor byte ranges) and written to a small local
safetensors cache (`/root/autodl-tmp/work/k31_text4l`, read-only afterwards). `manifest.json` records,
for each of the 687 tensors: source shard, absolute byte offsets inside the shard, dtype, shape,
byte length and sha256. `verify_manifest()` checks file/header/offset consistency;
`verify_manifest(deep=True)` recomputes every sha256 (run once: 687 tensors, 9,828,025,344 bytes,
9 files, all consistent). A missing or inconsistent cache fails closed (`CacheMissingError`, tests
skip with the reason on machines without the cache).

| cache file | source shard | bytes | time | rate |
|---|---|---|---|---|
| layer0 (attn, dense MLP, norms, AttnRes) | model-00001 | 2,341,213,184 | 337.5 s | 6.94 MB/s |
| layer1 (non-routed tensors) | model-00002 | 1,267,744,256 | 220.5 s | 5.75 MB/s |
| layer2 (non-routed tensors) | model-00003 | 1,267,744,256 | 236.8 s | 5.35 MB/s |
| layer3 (non-routed tensors, DSA indexer) | model-00004 | 859,212,800 | 167.2 s | 5.14 MB/s |
| layer1_experts (32 experts, MXFP4) | model-00002 | 561,512,448 | 94.4 s | 5.95 MB/s |
| layer2_experts | model-00003 | 561,512,448 | 98.3 s | 5.71 MB/s |
| layer3_experts | model-00004 | 561,512,448 | 121.5 s | 4.62 MB/s |
| common (`lm_head`, final norm, output AttnRes) | model-00094 | 2,348,853,248 | 276.6 s | 8.49 MB/s |
| embed_rows (only the fixture token rows) | model-00001 | 58,720,256 | 9.6 s | 6.14 MB/s |
| **total** | 5 shards | **9.83 GB** | **1562 s (26 min)** | 4.6 - 8.5 MB/s |

Per-tensor shard names, offsets and sha256 are in `manifest.json` of the cache (for example
`language_model.lm_head.weight`: shard 94, bytes [584, 2,348,810,824), sha256 `75688d92...c37c6e`).

Contents for layers 0..3: all non-routed-expert tensors (KDA/MLA projections, q/k/v short-conv
weights, DSA indexer, norms, AttnRes `res_norm`/`res_proj`, router gate and
`e_score_correction_bias`, shared experts, latent `routed_expert_up/down_proj`,
`routed_expert_norm`, layer-0 dense MLP), `lm_head`, the final norm, and 32 MXFP4 routed experts
(`weight_packed` + `weight_scale`, w1/w2/w3) per MoE layer.

## 2. Restricted-expert deviation (documented)

The checkpoint has 896 routed experts per MoE layer; only 32 per layer are fetched. Routing is
restricted to that subset: **after the real gate GEMM** (fp32, all 896 logits) the logits **and the
choice bias** of the 864 excluded experts are masked to `-inf`, identically on the train and the
decode side, then the real top-16 / sigmoid / renormalise rule runs over the 32 survivors. This is a
reduced chain, not the production router; it is not the item-29 "no fake expert dimensions" case.
The subset was chosen layer by layer with the **real router** on the fixture tokens (2848 router
tokens): layer L was calibrated with the chain restricted to the already-chosen subsets of earlier
layers, the 32 most-hit experts were kept (`calibrate.py`, hit counts in `expert_calibration`).

| MoE layer | experts (0-based ids) | min hits | share of top-16 slots covered |
|---|---|---|---|
| 1 | 30 49 58 87 200 229 241 287 321 338 345 360 362 369 382 452 514 523 529 539 586 587 593 642 643 652 661 668 719 745 774 825 | 134 | 18.5% |
| 2 | 66 155 176 188 261 262 292 371 382 386 393 441 464 496 506 509 520 521 559 601 652 653 667 693 735 763 776 795 819 825 829 846 | 154 | 29.9% |
| 3 | 82 86 122 133 144 196 215 235 277 285 326 337 354 368 467 477 500 581 592 613 626 643 644 657 766 782 785 791 804 816 837 871 | 322 | 64.3% |

(distinct experts hit by the real router: 885 / 863 / 712). The restriction concentrates tokens on
32 experts, which makes the expert GEMMs larger than in production (about 1424 tokens per expert).

## 3. Stand-ins (no production kernels written for them)

| item | owner | stand-in used here |
|---|---|---|
| 08 embedding / norm | other | torch embedding on the fetched rows + repo row-wise `rmsnorm_forward` |
| 09 dense projections | other | `det_gemm_linear` (cuBLASLt no-split-K, M-invariant; K % 8 == 0) |
| 10 MXFP4 dequant | other | `rl_engine.moe.mx_format.mx_dequantize` |
| 14 gated MLA projection / RoPE | other | transcribed from the public K3 code (NoPE: no rotation, output gate) |
| 15 indexer scores | other | DeepGEMM FP8 indexer logits + stable top-k (#932), FP8 quantisation as in #961 |
| 17 / 18 sparse attention fwd / bwd | other | fixed-order FP32 reference (`ops.sparse_attention_ref`, tree sums, recompute backward) |
| 21 latent expert mapping | other | transcribed from the K3 code (down proj -> experts -> combine -> norm -> up proj) |
| 22 grouped expert GEMM | other | per-expert strict GEMMs on dequantized weights, ascending expert id |
| 26 LM-head selected logp | other | `sm90_deterministic_linear_logp` (fwd), det-GEMM `dX` backward |
| KDA gated norm / indexer `k_norm` | this PR | fixed-tree FP32 torch (`gated_rmsnorm_tree`, `layernorm_tree`) |
| KDA short conv | this PR | **the new CUDA kernel** (the earlier torch stand-in is kept for the HF reference path) |

Reused strict ops of finished items: KDA (#930), SiTU-GLU (#931), DSA top-2048 (#932), AttnRes
(#935), router top-16/896 (#958), operator trace + fingerprints (#966), hybrid cache (#967),
fixture layer types (#970).

## 4. Indexer and NoPE-MLA assumptions

The K3.1 DSA indexer is not public (the K3 code has no DSA). ASSUMED (labelled `ASSUMPTION` in
`chain.py`): a V3.2-style indexer on the normalised q latent and the layer input; `weights_proj`
scaled by `n_heads^-0.5 * head_dim^-0.5` (1/64); `k_norm` is a LayerNorm (eps 1e-6, with bias); no
RoPE on the indexer (`index_rope_dim=0`); FP8 quantisation as in the repo DeepGEMM path; top-2048
selection over the causal window with the stable tie rule. MLA is NoPE as in the K3 code
(`mla_use_nope=true`): `q_rot`/`k_rot` are concatenated without rotation, the attention output is
gated by `sigmoid(g_proj(x))`. The HF-reference DSA is dense eager attention masked to the selected
keys. These are layout/semantics assumptions about a non-public design, so the logp values are
not claimed to equal the released model's.

## 5. Fixture and schedule

Three requests of 2304, 416 and 128 tokens (2848 tokens, seed 20261207) of real token ids (rows
fetched from the real embedding); the 2304-token request has more than 2048 visible keys, so the DSA
layer really selects. Layer schedule (0-based): `kda+dense`, `kda+moe`, `kda+moe`, `dsa+moe`; then
output AttnRes, final norm and the selected-token logp (layer `-1` = global boundaries). Train: one
packed varlen prefill. Rollout: per-request chunked prefill (chunks of 512; the last 16 tokens of
each request are decoded one token per step, batched over the three requests with teacher forcing).
Random slots/pages are used for the cache allocations. Settings:
`CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`.

## 6. Matrix results (H20, after the kernel swap)

| row | result |
|---|---|
| A0 strict train vs rollout | bitwise 0 on 114 boundaries, the selected logp, and 111 #966 trace events |
| C0 batch composition / chunk schedule (6 cases) | bitwise 0 |
| C1 request reorder (pack order, slots, pages) | bitwise 0 |
| C2 run-to-run | bitwise 0 |
| B0-B2 backward (6 gradient boundaries) | bitwise 0 |

| ablation | detected | first drift (0-based layer, op, token) | logp rows differing | max abs logp diff |
|---|---|---|---|---|
| A1 `torch.topk` tie rule in DSA | yes | L3 `dsa_topk` (tok 170) | 76 / 2848 | 0.0119 |
| A2 FP16 KDA state round trip | yes | L0 `kda_core` (tok 512) | 1824 / 2848 | 0.403 |
| A3 default cuBLAS GEMM (train and rollout) | yes | L0 `f_a_proj` (tok 2288) | 161 / 2848 | 0.28 |
| A4 arrival-order MoE combine | yes | L1 `moe_combine` (tok 12) | 2842 / 2848 | 0.409 |
| A5 BF16 AttnRes | yes | L0 `mlp_mix` (tok 0) | 2848 / 2848 | 0.545 |

Every ablation is first seen at its expected (layer, op); the heatmaps
(`four-layer-chain-consistency.png`, layer x op, colour = max |a-b| / boundary amax) show the drift
growth down the chain. **HF reference**: strict train vs the HF transcription reference (different
contracts: default cuBLAS, torch FP32 norms/softmax, token-serial FP32 KDA, dense masked DSA): first
drift at L0 `input_norm`, selected-logp max |diff| 14.84, mean 0.524, 0 / 2848 rows bitwise equal.
That drift is reported, zero is not claimed.

![consistency](../assets/validation/kimi-k31-four-layer-chain/four-layer-chain-consistency.png)

### Short-conv kernel vs the chain's previous torch stand-in

On the real layer-0..2 conv weights and the real chain activations (72 conv calls, 624.6 M output
elements, train and rollout) the kernel is **not byte-equal** to the old stand-in: 568 elements
differ (9e-7), by at most 1 bf16 ulp (max |diff| 0.0039), and the final conv state is exactly equal.
Cause: the kernel's golden (`rl_engine/reference/linear_attn/k31_short_conv.py`) computes SiLU as
`acc / (1 + exp2(acc * -log2e))` with separately rounded FP32 steps, the stand-in used `F.silu`. The
kernel is byte-equal to its own golden (76 tests in `tests/ops/linear_attn`). The chain contract is
unaffected: the kernel is deterministic and chunk/batch invariant, so A0, C0-C2, B0-B2 stay bitwise
with it. The stand-in is still used by the HF reference path.

## 7. Performance, roofline, bottlenecks (1 x H20, strict chain)

| mode | tokens/s | notes |
|---|---|---|
| train prefill (packed, 2848 tok) | 1035 | 2.75 s |
| rollout chunked prefill (512) | 968 | |
| rollout decode (batch 3) | 53.3 | 56.3 ms / step |
| train fwd + bwd (with boundary capture) | 221 | 12.9 s |
| HF reference train prefill | 2931 | strict takes 2.83x the HF time |

The strict chain is slower than the HF reference (default cuBLAS + dense eager attention) by
construction: the sparse-attention stand-in is a fixed-order FP32 reference, not a kernel.

Short conv inside the chain (q/k/v of the 3 KDA layers, stream ms per call): train prefill
1.89 vs 12.96 ms (6.8x), rollout prefill chunk 1.48 vs 2.67 (1.8x), decode step 0.34 vs 1.69 (5.0x).
End-to-end throughput changes little (train 1035 vs 1053 tok/s with the stand-in; decode 53.3 vs
50.6 tok/s) because the conv is a minor part of the stream time. Isolated (T=2848, C=12288): 0.173 ms
vs 1.46 ms (8.5x); three separate launches 0.466 ms, fused q|k|v launch 0.414 ms, but 0.552 ms
including the `cat` it needs, so the chain keeps the three launches.

Roofline (H20 peaks from `benchmarks/common/roofline.py`; compulsory-traffic bytes; measured copy
roof equals the datasheet roof within rounding):

| operator | % of roof | bound |
|---|---|---|
| det-GEMM `q_proj` 2848x7168x12288 | 91.1% (134.9 TFLOP/s) | compute (BF16) |
| MoE expert MLP (w1,w3,w2; M=1424) | 76.0% | compute (BF16) |
| LM-head logp (2848x7168x163840) | 54.1% | compute (BF16) |
| KDA core (H=96, K=V=128) | 11.6% | FP32 CUDA-core roof (cost model 8 FLOP / state element / token) |
| DSA sparse attention reference (T=2304, top-2048) | 0.2% | stand-in (item 17) |
| `k31_kda_short_conv` (T=2848, C=12288) | 20.2% of the FP32 roof, 24.1% of the measured copy roof (806 GB/s) | memory |

Bottlenecks (CUDA-stream time per call, per-op event profile; each interval includes the glue since
the previous op boundary):

* **train prefill (2.71 s)**: 87% is the DSA sparse attention reference of layer 3 (2.37 s). It
  materialises FP32 K/V gathers and tree-sum intermediates for 2 query rows at a time (0.2 GB/s of
  useful traffic, 0.2% of roof) and has one host sync per chunk (width of the valid prefix). Next:
  LM head 3%, MoE expert loops 1% per layer. That stand-in belongs to items 17/18; a fused sparse
  attention kernel is the single change that would move the train and prefill numbers.
* **rollout prefill chunk (419 ms)**: the same op, 80%.
* **rollout decode step (59 ms, 53 tok/s)**: not attention. LM head 13.9 ms (23%; the M=3 fused
  det-GEMM logp streams a 2.3 GB weight, ideal about 0.6 ms: poor occupancy at tiny M, item 26),
  MoE expert loop 9-10 ms per layer (16% each; 32 experts x 3 no-split-K det-GEMMs at M of 1 to 3, about
  likely few CTAs per GEMM (an inference, not profiled per kernel), plus about 900 kernel launches and 43 host syncs per step; torch-profiler
  kernel time is about half the step, the other half is host launch latency).

Cheap changes made in chain code of this PR (bitwise rows re-verified): MoE dispatch builds the
(token, slot) plan on the host from a single `ids.cpu()` instead of one `nonzero()` sync per expert,
and the expert outputs are scattered with in-place `index_put_` instead of a full `[T, 16, C]` copy
per expert. Decode went from 46.7 to about 50.4 tok/s in the first re-measure (53.3 in the final
run); train prefill is unchanged because it is dominated by the sparse-attention stand-in. Removing
the per-chunk host sync of the sparse-attention stand-in was rejected: the per-chunk valid width is
what keeps early query rows cheap, a global width would make them compute 2048 keys each.

![perf](../assets/validation/kimi-k31-four-layer-chain/four-layer-chain-perf.png)
![roofline](../assets/validation/kimi-k31-four-layer-chain/four-layer-chain-roofline.png)

## 8. Scope and limits

* 4 layers only; the 13-layer AttnRes boundary is item 28 (the builder is layer-count generic).
* One H20, one process; no multi-GPU and no NCCL path is covered.
* Restricted experts (32 of 896 per MoE layer) and the assumed DSA indexer (section 4).
* Strict-vs-HF drift is a report, not a claim of equality; the logp is of the real weights on a
  reduced chain, not of the full model.
* The sparse attention, grouped expert GEMM, indexer and embedding/norm paths are other owners'
  stand-ins; their timings are not kernel performance claims.
* Tests need the tensor cache and an SM90 device with the strict cuBLAS environment, else they skip
  with a reason.

Commands (H20): `PYTHONPATH=. python -m pytest tests/validation/test_k31_four_layer_chain.py
tests/ops/linear_attn/test_k31_kda_short_conv.py tests/contracts -q` (332 passed) and
`PYTHONPATH=. python benchmarks/benchmark_kimi_k31_four_layer_chain.py`.
