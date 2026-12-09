# Kimi-K3.1 full 93-layer text chain on the released checkpoint (RFC #924 item 29)

The item 27/28 `K31Chain` ([`four_layer_chain.md`](four_layer_chain.md),
[`13layer_boundary.md`](13layer_boundary.md)) run over the whole text decoder of
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`: 93 layers (69 KDA, 24 Gated
DSA at 0-based 3, 7, ..., 91 and 92; layer 0 dense, layers 1-92 latent MoE with **all 896 routed experts**,
top-16, 2 shared experts), the full 163840-row embedding, the output AttnRes, the final norm and the
LM head. Nothing is reduced: no expert subset or mask, no embedding window, no synthetic tensors.

Code: `rl_engine/validation/k31_full93/` (`checkpoint`, `weights`, `ops`, `pipeline`, `cells`),
runner `benchmarks/kimi_k31_full93_chain.py`, charts `benchmarks/plot_kimi_k31_full93_chain.py`,
token fixture `tools/validation/kimi_k31_text_fixture.py`, tests
`tests/validation/test_k31_full93_chain.py`, results `docs/assets/validation/kimi-k31-full93-chain/`.

## 1. Checkpoint identity

Owned by items 01/05 (`rl_engine/models/kimi_k31/checkpoint_identity.py`, #953): the packaged
manifest pins the size, tensor count and SHA-256 of all 96 shards. A run starts only with that
verifier's `--mode full` JSON report of the same directory (`checkpoint.require_verified`: same
manifest digest, 96/96 shards SHA-256 verified, sizes unchanged on disk); the run summary records the
manifest digest. Weights are read straight from the shards with `safetensors` (header map built from
the shard headers; no converted copy, no BF16 dequantised copy on disk).

## 2. Capacity and placement

Text weights are 1560.3 GB (routed experts stay MXFP4-packed: 16.99 GB per MoE layer, 2.34 GB for
the dense layer 0, 2.35 GB embedding, 2.35 GB LM head). One 8 x B200 node would need 202.7 GB per
GPU, so the smallest layout is two nodes. `checkpoint.plan_stages` places contiguous layer ranges on
16 ranks minimising the largest stage (exact: binary search on the capacity with a greedy check):
15 ranks x 6 layers and the last rank 3 layers + head, at most 101.5 GB per GPU.

A layer always runs whole on one GPU (`pipeline.StageChain`): rank 0 embeds, each rank runs its
layers with the unchanged item 27/28 `run_layer`, the AttnRes `prefix [T, 7168]` and the committed
block history `[T, k, 7168]` (BF16) cross a stage boundary by NCCL point-to-point (a byte copy), and
the last rank broadcasts the FP32 selected-token logp. The placement therefore never enters the
arithmetic. Routed experts are dequantised to BF16 when the dispatch reaches them
(`weights.dequant_mxfp4`, bit-identical to `mx_dequantize`; E8M0 NaN codes are rejected once per
layer at load). Every rank keeps its own host-offloaded `BoundaryStore`; `pipeline.gather_drift`
merges the per-rank first-drift reports in layer order.

## 3. Operator contract on Blackwell

Items 27/28 bind three SM90-only operators. `ops.PortableStrictOps` replaces exactly those three;
every other operator is the item 27/28 one.

| operator | items 27/28 (SM90) | item 29 (B200) |
|---|---|---|
| dense / expert GEMM | cuBLASLt no-split-K | `det_gemm_fwd_rhs_transposed` midpoint K-tree (item 31), canonical K chunks for K > 32768 (dense `down_proj`, 2 chunks + fixed tree) |
| DSA indexer logits | DeepGEMM `fp8_mqa_logits` | same formula on the same FP8 payload, `sum_h w_h relu((q8_h . k8) k_scale)`, FP32 with fixed trees over 128 dims and 32 heads |
| LM head + selected logp | `fused_linear_logp_sm90` | det-GEMM BF16 logits + WS2 `CudaVocabParallelLogprobOp` at TP1 (64 global vocab tiles), row chunks of 1024 |
| KDA short conv / recurrence, AttnRes mix + history, SiTU-GLU, router, top-2048, hybrid cache, sparse attention, RMSNorm | unchanged | unchanged |

These are a Blackwell qualification of their own: B200 bits are never compared with the SM90
contract. The DSA indexer structure (weights_proj scale, LayerNorm `k_norm`, no RoPE) keeps the item
27 `ASSUMPTION` labels (the K3.1 indexer code is not public).

## 4. Cells

Strict (bitwise over every recorded boundary and the FP32 logp):

* **S1** trainer recompute (packed varlen prefill of all requests) vs rollout (per-request chunked
  prefill of 512 through the hybrid cache, then 16 batched token-by-token decode steps);
* **S2** trainer recompute with the requests packed in reverse order;
* **S3** request 1 alone and requests 0 + 2 together;
* **S4** rollout with chunk 300 and 21 decode steps.

Negative controls (must be detected and localized):

* **C1** rollout dense projections through default cuBLAS -> layer 0 `q_proj`;
* **C2** rollout MoE combine in expert-id order -> layer 1 `moe_combine`;
* **C3** one routed expert of layer 46 (the most-routed one in the baseline) at another weight
  version (one E8M0 scale byte of `w2` + 1) -> layer 46 `expert_out`.

## 5. Results (2 x 8 B200)

Natural-text fixture of 3 requests (2304/416/128 tokens, 2848 scored targets), checkpoint verified
96/96. Train NLL 0.4500, logp SHA-256 `bd4e99c7c166fda9...`. Full tables:
[`summary.md`](../assets/validation/kimi-k31-full93-chain/summary.md).

| cell | boundaries identical | logp rows differing | result |
|---|---|---|---|
| S1 train vs rollout | 2820 / 2820 | 0 / 2848 | bitwise |
| S2 reversed packing | 2820 / 2820 | 0 / 2848 | bitwise |
| S3 request 1 alone; requests 0 + 2 | 2820 / 2820 each | 0 | bitwise |
| S4 chunk 300, 21 decode steps | 2820 / 2820 | 0 / 2848 | bitwise |
| C1 cuBLAS projections | 15 / 2820 | 2657 / 2848 | first drift L0 `q_proj` (expected) |
| C2 MoE combine in expert-id order | 60 / 2820 | 2618 / 2848 | first drift L1 `moe_combine` (expected) |
| C3 expert 203 of L46 at another version | 1414 / 2820 | 2139 / 2848 | first drift L46 `expert_out` (expected) |

Weights load in 45-82 s per rank (in parallel, straight from the shards); peak allocation 99.9 GiB
per GPU. A packed train pass of the 2848 tokens takes 336 s through the 16-stage pipeline (eager
reference operators, not a performance path).

![drift growth](../assets/validation/kimi-k31-full93-chain/full93-drift-growth.png)
![capacity](../assets/validation/kimi-k31-full93-chain/full93-capacity.png)

## 6. Running

```bash
python -m rl_engine.models.kimi_k31.checkpoint_identity --checkpoint-dir CKPT --mode full --out REPORT.json
python tools/validation/kimi_k31_text_fixture.py --ckpt CKPT --out tokens.json
torchrun --nnodes 2 --nproc-per-node 8 ... benchmarks/kimi_k31_full93_chain.py \
    --ckpt CKPT --verify-report REPORT.json --tokens tokens.json --out OUT
python benchmarks/plot_kimi_k31_full93_chain.py --summary OUT/summary.json \
    --out docs/assets/validation/kimi-k31-full93-chain
```

`--save-logp` also writes the S0 FP32 selected-token logp to `OUT/s0_train_logp.pt` (rank 0), for
anchoring other layouts of the same model to this run.

Build `rl_engine._C` on the B200 node with `KERNEL_ALIGN_DET_GEMM_SM90=1` (det_gemm TMA tree,
sm_100a). `--end N --smoke-unverified` runs a truncated debug chain (never item-29 evidence).

## 7. Scope

Forward only (selected-token logp); the backward of the full chain, LoRA, TP/EP/CP of the full model
(item 38), the SGLang/Miles engines (items 39/40) and the SM90 contract on the full model (needs at
least 20 x 80 GB) are out of scope.
