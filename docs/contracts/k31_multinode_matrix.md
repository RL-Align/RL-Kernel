# Kimi-K3.1 single-node to multi-node layout matrix (RFC #924 item 37)

Contract id: `k31-multinode-matrix-v1`.
Code: `rl_engine/validation/distributed/k31_multinode_matrix.py`.
Runner: `benchmarks/kimi_k31_multinode_matrix.py`.

## Question

Does one logical batch give the same bits on every supported parallel layout and
rank placement, from one node to several homogeneous nodes? The reference is the
single-node TP1/PP1/CP1/EP1 run on physical rank 0. Every other cell must equal it
bit for bit. No layout is inferred from another.

## Logical batch

The item 31 fixtures, with the same seeds, packed sequences (2560 + 512 tokens) and
full K3.1 widths. Their MoE layers also run the routed experts:

| Fixture | Layers | Content |
|---|---|---|
| `k31_4layer_kda_dsa_moe` | 4 | KDA x3, DSA (layer 4), dense layer 0, MoE layers 1-3 |
| `k31_13layer_attnres_boundary_moe` | 13 | adds the AttnRes block boundary at layer 12 and DSA at 8, 12 |

The MoE MLP is `BF16(shared + routed)`:

* `shared` is the item 31 TP-sharded shared-expert MLP.
* `routed` is the item 32 latent path: router (#958, the same weights as item 31),
  latent down, dispatch, reference experts, return, FP32 slot-order combine, latent up.

The routed experts and latent projections are item 32's labelled reference stand-ins
for items 21/22, at the real widths (latent 3584, `moe_intermediate_size` 3072). One
expert bank serves every MoE layer; each layer routes with its own router.

## Layout

`K31Layout(tp, pp, cp, ep, sp)`. DP replicas fill the world, and every replica runs
the same logical batch. Logical ranks follow #977's decomposition: tp fastest, then
cp, dp, pp. EP groups are contiguous blocks of one pipeline stage.

| Axis | Supported | Mechanism |
|---|---|---|
| TP | 1, 2, 4, 8 | item 31: canonical K-tree GEMM, fixed-tree all-reduce, global-tile logp |
| PP | 1, 2, 4, 8 | item 33 stage map (NeMo block-aligned if it exists, else even layers); `(hidden, block_residual)` handed over by NCCL P2P |
| CP | 1, 2, 4, 8 | #976 zigzag map; KDA state relay; short conv and DSA on the CP-gathered sequence; #976 per-shard top-2048 candidates + exact merge |
| EP | 1, 2, 4, 8, 16, 32 | item 32 dispatch / combine; ownership by group rank |
| SP | 1 | SP > 1 is pending item 35 and rejected (`sp_pending_item35`) |

### CP details

* Row-local ops run on the CP rank's zigzag rows: projections, norms, AttnRes, MLP,
  router, experts and logp.
* KDA relay: zigzag chunk `c` of every sequence starts from the FP32 final state of
  chunk `c - 1`, received by P2P from that chunk's owner. The relay order is
  `0, 1, ..., cp-1, cp-1, ..., 0`, with `2*cp - 2` hand-offs. Every token sees the
  CP1 state sequence (single-GPU test: relay == one pass, bitwise).
* The short causal convolution reads three earlier tokens. It runs on the
  CP-gathered sequence and keeps the local rows (elementwise FP32, per-row identical).
* DSA: the indexer scores and the sparse attention run on the CP-gathered sequence.
  The top-2048 of each local query comes from #976 on real ranks:
  1. every CP rank takes the exact top-k of its own key shard;
  2. the candidates are all-gathered;
  3. `k31_cp_exact_topk_merge` merges them for the local queries;
  4. the merged ids are all-gathered.

  The selected set must equal the single-node `dsa_topk_prefill` set; it is recorded
  sorted. Query-sharded DSA attention needs an M-invariant attention kernel. The strict
  #956/#957 kernels are SM90-only, so that cell is pending (H100 runbook).

## Placement

A placement maps logical ranks to physical ranks:

* `contiguous`;
* `reverse_local`: GPU order reversed inside each node;
* `node_reversed`: node order reversed;
* `round_robin_nodes`: consecutive logical ranks on different nodes, so every
  group spans nodes;
* `shuffled`: seeded permutation.

`torch.distributed.new_group` sorts ranks, so inside a TP group the coordinate
follows the physical rank (as in every framework). The EP coordinate is the group
rank. CP order is explicit: gathers reorder by CP coordinate, and relay P2P names
physical ranks.

A TP group that spans nodes cannot use the CUDA-IPC fixed tree. It evaluates the
same tree on NCCL-gathered partials (`nccl_gather`). Item 31 checks the two bit for
bit, and `tp_transport="ipc"` across nodes is rejected.

## Comparison and localization

Per cell, per DP replica and repeat:

* selected logp and LSE (FP32 bits);
* every op-boundary row fingerprint, in execution order across stages. TP-sharded
  tensors are taken at the canonical TP8 chunk grid; CP rows are put in global token
  order.

The first drifting boundary is localized to:

* layer, op, token row and canonical chunk;
* the owner: pp stage of the layer, CP rank owning the token (zigzag), TP rank
  owning the chunk, DP replica;
* the owner's logical rank, physical rank and node.

Per-rank provenance:

* #977 trace events per layer, keyed by the logical rank. For each non-contiguous
  placement, every logical rank's trace is compared with the contiguous placement
  (`compare_distributed_traces`).
* PP hand-off row digests at both ends.
* EP row conservation per layer, and #977 `ep_token_ownership_map` counts equal to
  the dispatch splits.
* CP relay P2P log.

Before any data moves, every rank all-gathers a digest of (layout, placement,
fixture). If the ranks disagree, the cell is rejected.

## Negative controls

| Control | Expected |
|---|---|
| 1-bit flip in one rank's `o_proj` shard (stage 1, last TP rank; node 1 on 2 nodes, node 3 on 4) | drift at that weight boundary, localized to the faulty rank and node |
| NCCL all-reduce instead of the fixed tree (TP8; across nodes on 2 nodes) | drift at the first row-parallel reduction |
| top exponent bit of one element of the hidden received by stage 1 | drift at stage 1's first boundary; PP hand-off digests differ |
| KDA relay dropped (`zero_init`: every chunk starts from zero) | drift at the first KDA recurrence |
| one rank announces a different layout | rejected before any data moves |

A flip of the lowest mantissa bit of one received element was not detected in the
reduced smoke run: the stage-1 AttnRes mix rounded it away. The control therefore flips
the top exponent bit, and the receiver digests the hidden after the flip.

## Rejected (fail closed)

The runner lists them in `summary.json` (`rejected_layouts`):

* TP 3/16; EP 3/64; CP 3/16;
* PP 8 on 4 layers; PP 2 with `block_aligned` on 4 layers (one AttnRes block);
* EP that spans pipeline stages;
* SP > 1 (pending item 35);
* EP on a fixture without routed experts;
* `tp*pp*cp` that does not divide the world;
* IPC fixed tree across nodes;
* zigzag padding (a sequence that is not `2*cp` whole chunks);
* inhomogeneous nodes (all ranks all-gather GPU name, capability and local world).

## Findings

* #977 `K31ParallelTopology.pp_layer_range` hard-codes the even split of 93 layers:
  (0, 47) and (47, 93) at PP2. Item 33's NeMo block-aligned map is (0, 48) and
  (48, 93), and the two differ at PP 2, 4 and 8. A strict #977 tracer would reject
  a rank running the item 33 stage map. Item 37 sets the tracer's stage range
  explicitly.
* #977's strict comm-order set names `ep_fixed_expert_id_combine`. Item 32's
  qualified combine is slot order on the home rank, and item 32 lists expert-id
  order as a non-strict control. #977's set also has no entry for the CP KDA state
  relay. Item 37 records both orders (`ep_slot_asc_fp32_home_rank`,
  `cp_kda_state_relay_p2p`) and runs the #977 tracer in audit mode.
* #976's KDA hand-off composes `S' = diag(decay) S + B`. KDA's delta rule
  `S_t = (I - b k k^T) diag(a_t) S_{t-1} + b k v^T` has a dense chunk transition, so
  a diagonal decay cannot reproduce it. Item 37 relays the exact FP32 state instead.

## Not covered

* 93-layer real-checkpoint cells (item 29, unclaimed).
* SP (item 35).
* Backward and optimizer steps (items 31/32/33 cover them per axis).
* Query-sharded CP DSA.
* SM90 strict kernels (H100 runbook).
