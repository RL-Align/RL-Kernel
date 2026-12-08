# Kimi-K3.1-Pro full-checkpoint WS2 closeout (RFC #924 item 38)

Contract id: `k31-full-model-closeout-v1` (schema `rlkernel.k31.full_model_cells.v1`).
Code: `rl_engine/validation/distributed/k31_full_model_cells.py` (cell plan, ledger gates),
`k31_checkpoint_bank.py` (checkpoint slices, MXFP4 experts), `k31_full_model.py` (per-rank state, tokens).
Runner: `benchmarks/kimi_k31_full_model_closeout.py`. Plan: `docs/assets/validation/kimi-k31-full-model/plan.json`.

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
  `self_attention_res_*` / `mlp_res_*`.
* **Weights.** Each rank reads only its slice from the safetensors shards
  (column-parallel rows, row-parallel columns, replicated tensors whole). No BF16
  copy is written to disk. Routed experts stay MXFP4 on the device and are
  dequantized exactly (E2M1 x 2^k is exact in BF16) 64 experts at a time, then run by
  #968's batch-invariant grouped row GEMM. A row depends only on its own expert, so
  chunking changes no bit (unit test vs `K31ReferenceExperts`).
* **Inventory.** The per-tensor inventory derived from the pinned config is checked
  against the shard headers tensor by tensor (name, dtype, shape). Text decoder:
  1,560,322,630,656 bytes, of which routed experts 1,446,456,066,048.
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
| 2 | `tp1_pp1_cp1_ep1` | contiguous | 1 | 1 | 1471.2 | streamed_reference |  |
| 2 | `tp8_pp2_cp1_ep1_sp8` | contiguous | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp1_cp1_ep1_sp8` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp4_pp2_cp1_ep1_sp4` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp2_cp1_ep1_sp8` | node_reversed | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 2 | `tp8_pp1_cp1_ep1` | contiguous | 2 | 1 | 1385.9 | rejected | exceeds_hbm |
| 2 | `tp8_pp1_cp1_ep1` | round_robin_nodes | 2 | 1 | 1385.9 | rejected | exceeds_hbm |
| 2 | `tp4_pp1_cp1_ep1` | round_robin_nodes | 4 | 1 | 1398.1 | rejected | exceeds_hbm |
| 2 | `tp8_pp2_cp1_ep8` | contiguous | 1 | 2 | 113.1, 107.4 | resident |  |
| 2 | `tp1_pp2_cp1_ep8` | contiguous | 8 | 2 | 154.7, 151.2 | resident |  |
| 2 | `tp1_pp1_cp2_ep16` | contiguous | 8 | 1 | 203.8 | rejected | exceeds_hbm |
| 2 | `tp2_pp1_cp8_ep1` | contiguous | 1 | 1 | 1417.5 | rejected | exceeds_hbm |
| 2 | `tp1_pp1_cp8_ep1` | round_robin_nodes | 2 | 1 | 1464.2 | rejected | exceeds_hbm |
| 2 | `tp1_pp1_cp1_ep16` | contiguous | 16 | 1 | 207.8 | rejected | exceeds_hbm |
| 2 | `tp2_pp1_cp1_ep16` | contiguous | 8 | 1 | 159.0 | resident |  |
| 2 | `tp4_pp1_cp2_ep16` | contiguous | 2 | 1 | 132.4 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | contiguous | 2 | 2 | 129.3, 123.3 | resident |  |
| 2 | `tp8_pp2_cp1_ep8` | node_reversed | 1 | 2 | 113.1, 107.4 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | shuffled | 2 | 2 | 129.3, 123.3 | resident |  |
| 2 | `tp2_pp2_cp2_ep8` | round_robin_nodes | 2 | 2 | 129.3, 123.3 | resident |  |
| 4 | `tp1_pp1_cp1_ep1` | contiguous | 1 | 1 | 1471.2 | streamed_reference |  |
| 4 | `tp8_pp4_cp1_ep1_sp8` | contiguous | 1 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp8_pp2_cp1_ep1_sp8` | round_robin_nodes | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp4_pp4_cp1_ep1_sp4` | shuffled | 2 | - | - | rejected | sp_with_routed_experts_not_composed |
| 4 | `tp1_pp1_cp1_ep32` | contiguous | 32 | 1 | 164.0 | resident |  |
| 4 | `tp2_pp1_cp4_ep32` | contiguous | 4 | 1 | 111.0 | resident |  |
| 4 | `tp8_pp4_cp1_ep8` | contiguous | 1 | 4 | 63.4, 63.1, 63.1, 57.7 | resident |  |
| 4 | `tp4_pp2_cp2_ep16` | contiguous | 2 | 2 | 73.9, 69.7 | resident |  |
| 4 | `tp8_pp2_cp2_ep16` | contiguous | 1 | 2 | 68.0, 63.8 | resident |  |
| 4 | `tp8_pp1_cp1_ep1` | round_robin_nodes | 4 | 1 | 1385.9 | rejected | exceeds_hbm |
| 4 | `tp1_pp1_cp8_ep1` | round_robin_nodes | 4 | 1 | 1464.2 | rejected | exceeds_hbm |
| 4 | `tp8_pp4_cp1_ep8` | node_reversed | 1 | 4 | 63.4, 63.1, 63.1, 57.7 | resident |  |
| 4 | `tp4_pp2_cp2_ep16` | shuffled | 2 | 2 | 73.9, 69.7 | resident |  |

## SM90-only kernels

Strict DSA (#956/#957), the P5 MXFP4 expert GEMM and the sm_90a det_gemm are SM90-only.
The B200 cells use item 37's portable DSA layer and the BF16 grouped GEMM on exactly
dequantized MXFP4 weights. The available H100 allocation (2 x 4 x 93.1 GiB = 745 GiB)
cannot hold the 1.56 TB checkpoint, so these kernels are not run at full model; rows
31/32 cover them on reduced fixtures.

## Open items

* Real-model semantics shared with item 29 (MLA RoPE with `mla_use_nope`, indexer
  precision, q_a/kv_a norm eps, the final AttnRes mix tensor names): the TP1
  reference is anchored to item 29's full93 logp on the same tokens.
* Post-update adapter sync uses #991's native Miles launcher unchanged.
