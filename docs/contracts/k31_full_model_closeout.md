# Kimi-K3.1-Pro full-checkpoint WS2 closeout (RFC #924 item 38)

Contract id: `k31-full-model-closeout-v1` (schema `rlkernel.k31.full_model_cells.v1`).
Code: `rl_engine/validation/distributed/k31_full_model_cells.py` (cell plan, ledger gates),
`k31_checkpoint_bank.py` (checkpoint slices, MXFP4 experts), `k31_full_model.py` (per-rank state, tokens).
Runner: `benchmarks/kimi_k31_full_model_closeout.py`. Plan: `docs/assets/validation/kimi-k31-full-model/plan-table.md`.

## Question

Do the layouts that items 31/32/33/35/37 qualified on reduced fixtures still give the
same bits when the released checkpoint (`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`,
93 layers, 896 MXFP4 experts) is loaded, without any silent change of DP/TP/EP, and
which topology cells were actually checked?

## What runs

* **Chain.** Item 37's layout chain on the `k31_full93_ckpt` fixture: same layouts,
  placements, fixed-tree TP reduce, CP relay, slot-order EP combine, PP hand-off and
  first-drift localization. Checkpoint mode changes only where the synthetic fixture
  differs from the release: full-rank KDA output gate `g_proj`, `routed_expert_norm`
  on the combined latent (`latent_moe_use_norm`), per-layer real experts,
  `embed_tokens` of real token ids, AttnRes weights mapped to
  `self_attention_res_*` / `mlp_res_*`. It also follows item 27's transcription of
  `modeling_kimi_linear.py` where item 37's synthetic DSA layer differs: MLA is NoPE
  (`mla_use_nope`, the 64 extra Q/K channels are not rotated), the `q_a`/`kv_a` norms
  use the `KimiRMSNorm` default eps 1e-6, the indexer (item 27 `ASSUMPTION`, the K3.1
  indexer code is not public) uses LayerNorm(eps 1e-6) keys and the FP8 payload with
  power-of-two scales, `sum_h w_h relu((q8_h . k8) k_scale)`, and the sparse
  attention output is rounded to BF16 before the `g_proj` gate.
* **Weights.** Each rank reads only its slice from the safetensors shards
  (column-parallel rows, row-parallel columns, replicated tensors whole). No BF16
  copy is written to disk. Routed experts stay MXFP4 on the device and are
  dequantized exactly (E2M1 x 2^k is exact in BF16) 64 experts at a time, then run by
  #968's batch-invariant grouped row GEMM. A row depends only on its own expert, so
  chunking changes no bit (unit test vs `K31ReferenceExperts`).
* **Inventory.** The per-tensor inventory derived from the pinned config is checked
  against the shard headers tensor by tensor (name, dtype, shape). Text decoder:
  1,560,322,659,328 bytes, of which routed experts 1,446,456,066,048.
* **Tokens.** Item 29's text fixture (`tokens-text-2304-416-128.json`): three requests of
  BOS + 2304/416/128 tokens from the checkpoint's own tokenizer, 2848 scored targets.
  The 2304-token request exceeds the 2048 DSA top-k, so the sparse selection is exercised.
* **Reference.** TP1/PP1/CP1/EP1 on one B200, streaming each layer from the node page
  cache (1.47 TB per forward does not fit in 178.4 GiB), two repeats. Multi-node cells
  compare against its file.

## Gates per cell

| gate | meaning |
| --- | --- |
| `bitwise_equal_all` | every DP replica and repeat equals the reference: selected logp, LSE, every op-boundary row fingerprint |
| `no_silent_layout_change` | observed TP/CP/PP/DP/EP sizes and rank count (from each rank's mesh coordinates) equal the requested layout |
| `complete` | every rank reported every repeat; each stage traced exactly its layers; layers 0-92 covered |
| `fallback_free` | no #977 trace event used a fallback kernel (strict tracer fails closed) |
| `checkpoint_revision_ok`, `token_digest_agree` | pinned revision on every rank; one token digest |

A negative control (one bit of one rank's `o_proj` shard in the last stage) must be
caught by the first-drift localization.

## Cell plan (B200, 8 x 178.4 GiB per node)

Per-rank GiB = resident weights + dequant scratch + activation estimate + 6 GiB reserve.
Routed experts shard only over EP, so EP1 layouts cannot hold the 1.45 TB expert bank
(`exceeds_hbm`). Item 37's SP cells run item 35's chain without the routed-expert term,
so they are not full-model cells (`sp_with_routed_experts_not_composed`).

| nodes | layout | placement | DP | stages | per-rank GiB (by stage) | mode | code |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | `tp1_pp1_cp1_ep1` | contiguous | 1 | 1 | 1470.6 | streamed_reference |  |
| 2 | `tp8_pp2_cp1_ep1_sp8` | contiguous | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp1_cp1_ep1_sp8` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp4_pp2_cp1_ep1_sp4` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp2_cp1_ep1_sp8` | node_reversed | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp1_cp1_ep1` | contiguous | 2 | 1 | 1385.6 | rejected | exceeds_hbm |
| 2 | `tp8_pp1_cp1_ep1` | round_robin_nodes | 2 | 1 | 1385.6 | rejected | exceeds_hbm |
| 2 | `tp4_pp1_cp1_ep1` | round_robin_nodes | 4 | 1 | 1397.7 | rejected | exceeds_hbm |
| 2 | `tp8_pp2_cp1_ep8` | contiguous | 1 | 2 | 112.9, 107.1 | resident |  |
| 2 | `tp1_pp2_cp1_ep8` | contiguous | 8 | 2 | 154.4, 150.6 | resident |  |
| 2 | `tp1_pp1_cp2_ep16` | contiguous | 8 | 1 | 203.5 | rejected | exceeds_hbm |
| 2 | `tp2_pp1_cp8_ep1` | contiguous | 1 | 1 | 1417.5 | rejected | exceeds_hbm |
| 2 | `tp1_pp1_cp8_ep1` | round_robin_nodes | 2 | 1 | 1464.1 | rejected | exceeds_hbm |
| 2 | `tp1_pp1_cp1_ep16` | contiguous | 16 | 1 | 207.2 | rejected | exceeds_hbm |
| 2 | `tp2_pp1_cp1_ep16` | contiguous | 8 | 1 | 158.6 | resident |  |
| 2 | `tp4_pp1_cp2_ep16` | contiguous | 2 | 1 | 132.3 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | contiguous | 2 | 2 | 129.2, 123.1 | resident |  |
| 2 | `tp8_pp2_cp1_ep8` | node_reversed | 1 | 2 | 112.9, 107.1 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | shuffled | 2 | 2 | 129.2, 123.1 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | round_robin_nodes | 2 | 2 | 129.2, 123.1 | resident |  |
| 4 | `tp1_pp1_cp1_ep1` | contiguous | 1 | 1 | 1470.6 | streamed_reference |  |
| 4 | `tp8_pp4_cp1_ep1_sp8` | contiguous | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp8_pp2_cp1_ep1_sp8` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp4_pp4_cp1_ep1_sp4` | shuffled | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp1_pp1_cp1_ep32` | contiguous | 32 | 1 | 163.4 | resident |  |
| 4 | `tp2_pp1_cp4_ep32` | contiguous | 4 | 1 | 110.9 | resident |  |
| 4 | `tp8_pp4_cp1_ep8` | contiguous | 1 | 4 | 63.2, 62.8, 62.8, 57.4 | resident |  |
| 4 | `tp4_pp2_cp2_ep16` | contiguous | 2 | 2 | 73.8, 69.6 | resident |  |
| 4 | `tp8_pp2_cp2_ep16` | contiguous | 1 | 2 | 67.9, 63.6 | resident |  |
| 4 | `tp8_pp1_cp1_ep1` | round_robin_nodes | 4 | 1 | 1385.6 | rejected | exceeds_hbm |
| 4 | `tp1_pp1_cp8_ep1` | round_robin_nodes | 4 | 1 | 1464.1 | rejected | exceeds_hbm |
| 4 | `tp8_pp4_cp1_ep8` | node_reversed | 1 | 4 | 63.2, 62.8, 62.8, 57.4 | resident |  |
| 4 | `tp4_pp2_cp2_ep16` | shuffled | 2 | 2 | 73.8, 69.6 | resident |  |

## Per-layer cells (H100: a node that cannot hold the checkpoint)

An H100 node has 4 x 93.1 GiB and 730 GiB of host memory, so no H100 layout holds the
1.56 TB checkpoint, even streamed from host memory. Instead the B200 reference
writes the input and output state of seven layers (`--dump-dir`, default `OUT/dumps`):

| layer | kind | why |
| --- | --- | --- |
| 0 | KDA, dense MLP | first layer, AttnRes commit of the embedding |
| 1 | KDA, MoE | first MoE layer (control layer) |
| 3 | DSA, MoE | first DSA layer |
| 11 | KDA, MoE | last layer of AttnRes block 0 |
| 12 | KDA, MoE | first layer of block 1 (commit) |
| 91 | DSA, MoE | second to last |
| 92 | DSA, MoE + head | last layer, output AttnRes, final norm, LM head logp |

A dump holds `(h, blocks)` before and after the layer, `cu_seqlens`, the targets, the
checkpoint revision and SHA-256 digests (re-checked on load). `--layer-cells DUMPS` on
one 4-GPU node replays each layer under TP1 (twice), TP2, TP4, CP2, CP4, EP2, EP4,
TP2xEP4, TP4xEP4, TP2xCP2xEP4 (contiguous and reverse_local), plus a one-bit
`o_proj` control on layer 1. Each cell holds the layer's full 896-expert MoE,
sharded over EP only. Gates: bits of the output, the AttnRes history, every op
boundary (and the logp on layer 92) vs the same node's TP1 cell; requested ==
observed layout; one dump digest on every rank. The distance to the B200 dump is
reported, not gated (another architecture). Coverage composes layer by layer: each
cell starts from the B200 reference state, so layout invariance of each layer kind
on SM90 is checked without holding the model.

`--dsa-impl sm90` (default on SM90: both) runs the DSA layers through the strict
SM90 operators instead of item 37's portable layer: #956 gated MLA projections (the
TP rank's head count, eps 1e-6), #957 indexer projections and Profile B FP8 scoring,
absorbed sparse attention in FP32 per head, #956 value projection and output gate,
item 37's canonical row-parallel `o_proj`.

Routed experts use the exact-dequant BF16 grouped GEMM on both architectures. P5's
SM90 MXFP4 expert kernel (`K31Sm90MxExperts`) computes DSv4 clamp-SwiGLU, not K3.1
SiTU-GLU, so it is not a K3.1 expert kernel.

## Open items

* Semantics anchor: the TP1 reference is compared with item 29's full93 train logp on the
  same tokens (S0_train, 2848 rows, sha256 `bd4e99c7...`). Item 29 runs its own op stack
  (det-GEMM midpoint K-tree, fixed-tree indexer, `k31_chain.run_layer`), so this is a
  distance, not bits; the bitwise claims of item 38 are layout invariance of one chain.
  B200 result: mean |dlogp| 0.0153, p99 0.283, max 0.996 (236/2848 rows equal);
  nll_mean 0.4521 vs 0.4500. The gap sits where the indexer selects: request 0 (2304
  tokens) is 8.6e-5 over its first 2048 rows and 5.3e-3 after (top-2048 active); the
  short requests (416, 128) are 0.078 and 0.075.
* #956's contract defaults `q_a`/`kv_a` eps to the config `rms_norm_eps` (1e-5); item
  27 uses the `KimiRMSNorm` default 1e-6. The SM90 path passes 1e-6 explicitly.
* Post-update adapter sync uses #991's native Miles launcher unchanged, on 4 B200
  nodes. #991 targets H200; the ledger records the real SKU.
