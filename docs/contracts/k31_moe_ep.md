# Kimi-K3.1 latent-MoE expert parallelism (RFC #924 item 32 `ep4_ep8_ep16_ep32`)

Profile `k31-ep-nccl-a2a-v1`. Code: `rl_engine/models/kimi_k31/moe_ep.py`. Multi-rank check:
`scripts/check_k31_moe_ep.py`. Tests: `tests/models/kimi_k31/test_moe_ep_contract.py` (CPU),
`tests/distributed/ep/test_k31_moe_ep.py` (1 and 2-4 GPUs). Results:
`docs/assets/validation/kimi-k31-moe-ep/` (`k31-ep-summary-table.md`, 3 charts).

## Layout

One latent-MoE layer: 896 routed experts, top-16 sigmoid router (#958), 2 shared experts,
routed experts on the 3584-wide latent (`routed_expert_hidden_size`), FFN 3072
(`moe_intermediate_size`). The EP group is `R` ranks; each rank holds its own tokens (global
token id rank-major, as with attention data parallelism) and its own experts.

```
x [T, 7168] --router--> ids, w [T, 16]               gate replicated on every rank
            --latent down--> x_lat [T, 3584]
            --dispatch (NCCL all_to_all_single)--> owner rank
            --routed experts on the owner--> y rows
            --return (reverse all_to_all)--> home rank, sender's plan order
            + shared experts (local)        slots 16, 17
            --combine: FP32, ascending slot, one BF16 cast (#960 k31_moe_combine)
            --latent up--> out [T, 7168] --head--> selected logp
```

## Ownership (fail closed)

* Expert `e` lives on rank `e // (896 / R)`, `R` in `{1, 2, 4, 8, 16, 32}`.
* Shared experts are replicated (never in the map); the dense first layer
  (`first_k_dense_replace = 1`) is replicated and never expert parallel.
* Rejected before any data moves, each with an error code: other EP sizes
  (`unsupported_ep_size`: 3, 6, 7, 12, 24, 64, ...), interleaved or rotated maps
  (`non_canonical_map`), unbalanced maps, duplicate owners, unowned experts, shared experts in
  the map, out-of-range ranks or ids, a dense layer (`dense_layer_not_expert_parallel`).
* `check_group_ownership`: every rank all-gathers `(EP size, map digest)` and then judges, so
  a rank that declares another EP size (`ep_world_mismatch`) or holds another map
  (`ownership_digest_mismatch`) makes *every* rank raise; none enters the dispatch.

## Dispatch and return

* A rank sorts its routed pairs `(token, slot)` stably by expert: `(expert, token, slot)`.
* Per-expert counts go through one `all_to_all_single`; the host reads the splits (one sync).
* Rows (BF16 latent), `p_s` (FP32) and the key `global_token * 16 + slot` (int64) travel by
  `all_to_all_single` (byte movement only).
* The owner stable-sorts the arrivals (source-rank major) by local expert, which gives
  `(expert, global token, slot)`, the EP = 1 order. The owner checks this order on the keys
  it received and raises `dispatch_order_violation` otherwise.
* Results return along the reverse splits and land in the sender's plan order; the sender
  scatters them back to `(token, slot)`.
* #977 `ep_token_ownership_map` recomputes the per-owner counts on the GPU; a mismatch with
  the send splits raises `ownership_count_mismatch`.

## Combine

`out[t] = BF16(((y[t,0] + y[t,1]) + ...) + y[t,17])` in FP32 on the token's home rank: the 16
routed rows in router slot order, then the 2 shared rows. Nothing depends on `R`, on which
rank computed a row, or on the token split. The non-strict orders exist only as negative
controls: `expert_id_asc_fp32` (same FP32 chain, expert-id order) and `ep_rank_partials_fp32`
(per-rank partial sums, then ranks ascending; the arithmetic of a reduce over EP ranks).

## Router replay (R3)

`replay_ids` `[T, 16]` replace the top-16 selection; the weights are recomputed from this
run's FP32 logits (#960 `strict_weights_for_ids`). Ids outside `[0, 896)` or a token that
replays one expert twice are rejected. Ids recorded at one EP size replay at another.

## Backward

An upstream gradient `dout` `[T, 7168]` goes through the latent up-projection, then along the
dispatch splits to the owners, through the expert backward (`dx` rows, `dp_s`), back along
the return splits, through the slot-order fan-in (FP32) and the latent down-projection, plus
the router `dx` from `dp_s` (#958 `k31_router_backward_dx`).

## Per-rank trace (`K31EPRankTrace`)

Selected ids `[T, 16]`, owner of each combine slot `[T, 18]` (`-1` = replicated shared expert),
combine order tag and expert sequence `[T, 18]`, the `(expert, key)` rows the rank computed in
order, send/receive splits, #977 per-owner routing digests, stage timings. The validator
`validate_ep_traces` compares the concatenated traces with the EP = 1 routing of the same
global tokens and reports the first mismatch of each kind.

## Reference paths (items 21 and 22 are claimed elsewhere)

* Routed and shared experts: `K31ReferenceExperts` (`rlk_k31_ref_grouped_bf16_situ_v1`).
  MXFP4 weights from the #970 shard-invariant synthesizer, dequantized exactly to BF16,
  multiplied by #968 `k31_grouped_expert_lora_down` (one fixed-order FP32 dot product per
  output element, row-local), SiTU-GLU (#931, `beta = 4`, `linear_beta = 25`) with `p_s` as its
  per-row weight. Not the item-22 MXFP4 grouped GEMM; an item-22 kernel plugs in through
  `K31ExpertCompute` (`forward(x_rows, local_ids, p_s)`, `backward(ctx, dy_rows)`), and the EP
  contract only needs it to be row-local. Rows arrive grouped by local expert in ascending
  order, routed and shared alike (shared rows are expert-major: every token for shared
  expert 0, then 1); `require_grouped_rows` raises `ungrouped_expert_rows` otherwise.
* `K31Sm90MxExperts`: the repo's SM90 MXFP8 x MXFP4 WGMMA expert kernel (`Sm90FusedMoeMlp`,
  P5 profile, DSv4 clamp-SwiGLU) on the same synthesized MXFP4 weights. SM90 only; it is the
  H100 handoff row, not a K3.1 activation.
* Latent projections: one-expert calls of the same row-local GEMM, no norm
  (`rlk_k31_ref_latent_bf16_v1`); item 21 owns the real mapping.
* LM head: `triton_deterministic_linear_logp` (frozen contract, batch invariant).
