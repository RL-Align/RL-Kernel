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
| `k31_4layer_kda_dsa`, `k31_13layer_attnres_boundary` | 4, 13 | the item 31 fixtures without routed experts: the SP set |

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
| SP | 1, 2, 4, 8 (`sp = tp`) | item 35: SP on the TP group; its chain runs on this matrix's meshes |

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
  #956/#957 kernels are SM90-only, so that cell is not in this matrix.

### SP details

`sp = tp` cells run item 35's `run_sp_chain` unchanged:

* the residual stream (hidden, prefix, AttnRes blocks) is token-sharded between TP
  regions;
* region entry is a rank-ordered all-gather; region exit is a reduce-scatter built
  from an NCCL all-to-all plus item 31's rank-ascending fixed tree;
* PP stages hand over the SP shard between equal SP ranks.

None of this uses CUDA IPC, so an SP group may span nodes (item 35 itself keeps the
group inside one node). The SP group is the mesh's TP group in canonical order, and
the stage hand-off peers come from the placement.

Item 35's chain has no routed-expert term. SP cells therefore use the SP fixture set.
Two references, both from the single-node run:

* selected logp and LSE: this matrix's TP1 reference of the same fixture;
* boundaries: item 35's TP1 chain on physical rank 0 (`item35_tp1_reference`). Its
  boundary set adds two norm boundaries, so it is not compared with this chain's
  boundaries. Its logp and LSE must equal this matrix's TP1 reference.

The first drift is localized to the SP rank owning the row, then to its logical rank,
physical rank and node.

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
| item 35's one-bit fault in one reduce-scatter row (last SP rank; SP group across nodes on 2 nodes) | drift at that layer's KDA `o_proj`, localized to the SP rank and node |

A flip of the lowest mantissa bit of one received element was not detected in the
reduced smoke run: the stage-1 AttnRes mix rounded it away. The control therefore flips
the top exponent bit, and the receiver digests the hidden after the flip.

## Rejected (fail closed)

The runner lists them in `summary.json` (`rejected_layouts`):

* TP 3/16; EP 3/64; CP 3/16;
* PP 8 on 4 layers; PP 2 with `block_aligned` on 4 layers (one AttnRes block);
* EP that spans pipeline stages;
* `sp != tp`, SP x CP (item 35 fails it closed), SP with routed experts or EP > 1
  (item 35's EP family is a different MoE layer; see Not covered);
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

## B200 results

Measured at `265891fea` on homogeneous 8x B200 nodes (sm_100a det_gemm TMA, torch
2.13.0+cu130, NCCL 2.29.7). One runner invocation per node count; the 2- and 4-node
runs load the 1-node reference files. Results: `docs/assets/validation/kimi-k31-multinode/`.

| Nodes | Strict cells | Replica runs | of which SP cells / runs | Cells with a group across nodes (TP / CP / EP / PP) | All bitwise |
|---|---:|---:|---:|---|---|
| 1 | 69 | 229 | 20 / 42 | - | yes |
| 2 | 44 | 294 | 10 / 44 | 12 / 6 / 12 / 14 | yes |
| 4 | 30 | 432 | 8 / 74 | 8 / 6 / 10 / 14 | yes |

Every strict cell also passed its provenance checks:

* PP hand-off digests are equal at both ends;
* EP rows are conserved per layer;
* for every non-contiguous placement, the #977 trace of every logical rank aligns with
  the contiguous placement (30 cells).

The item 35 TP1 chain (the SP boundary reference) equals this chain's TP1 reference in
logp and LSE.

Negative controls (all detected or rejected):

| Nodes | Control | Logp tokens | First drift | Owner |
|---|---|---:|---|---|
| 1 | weight bit flip, TP4 x PP2 | 1265 | layer 2 `o_proj.weight_t` | node 0, logical 7 (pp1 tp3) |
| 1 | NCCL all-reduce, TP8 | 2929 | layer 0 `kda.o_proj_reduced` | node 0 |
| 1 | PP wire corruption, PP2 | 2381 | layer 2 `attn_res.attn_mix` (hand-off digests differ) | node 0, logical 4 (pp1) |
| 1 | KDA relay dropped, CP2 | 2147 | layer 0 `kda.recurrence` | node 0, logical 1 (cp1) |
| 1 | SP reduce-scatter row fault, SP8 | 0 | layer 1 `kda.o_proj_reduced` | node 0, SP rank 7 |
| 1 | layout disagreement | - | rejected before any data moved | - |
| 2 | weight bit flip, TP8 x PP2 | 1939 | layer 2 `o_proj.weight_t` | node 1, logical 15 (pp1 tp7) |
| 2 | NCCL all-reduce, TP8 across nodes | 2931 | layer 0 `kda.o_proj_reduced` | node 0 |
| 2 | PP wire corruption, TP8 x PP2 (stage boundary = node boundary) | 2381 | layer 2 `attn_res.attn_mix` | node 1, logical 8 (pp1) |
| 2 | KDA relay dropped, CP8 across nodes | 2692 | layer 0 `kda.recurrence` | node 1, logical 1 (cp1) |
| 2 | SP reduce-scatter row fault, SP8 across nodes | 0 | layer 1 `kda.o_proj_reduced` | node 1, SP rank 7 (physical 11) |
| 4 | weight bit flip, TP8 x PP4 | 3 | layer 3 `o_proj.weight_t` | node 3, logical 29 (pp3 tp5) |

The SP row fault flips the lowest bit of one element. The output rounds it away (0
logp tokens), and only the boundary fingerprints catch it. That is why every cell
compares boundaries, not only logp.

## H100 results

Measured on two H100 nodes with 4 GPUs each (93.1 GiB per card, sm_90a det_gemm TMA,
torch 2.13.0+cu130, Triton 3.7.1, NCCL 2.29.7). Nodes with 4 GPUs get their own plan
(`default_cells(world, 4)`): 48 strict cells on 1 node and 40 on 2 nodes. Cells wider
than 4 ranks span both nodes. The 2-node run loads the 1-node reference files. H100
bits are their own qualification and are not compared with B200.

There are two rounds. The main one, at `fc8baed2d`, uses the default routed FFN 3072
(no `--routed-ffn`), so the full 896-expert BF16 bank is loaded on every rank. An
earlier round at `dcf4b6634` used `--routed-ffn 1024`. Both are bitwise on every
strict cell. Results: `results-h100-ffn3072-{1,2}node.json` (FFN 3072) and
`results-h100-{1,2}node.json` (FFN 1024) in the same folder.

| FFN | Nodes | Strict cells | Replica runs | Cells with a group across nodes (TP / CP / EP / PP) | Peak per rank | Matrix time | All bitwise |
|---:|---|---:|---:|---|---:|---:|---|
| 3072 | 1 | 48 | 104 | - | 60.15 GiB | 129.5 s | yes |
| 3072 | 2 | 40 | 146 | 10 / 6 / 6 / 14 | 60.15 GiB | 93.6 s | yes |
| 1024 | 1 | 48 | 104 | - | 23.4 GiB | 73.9 s | yes |
| 1024 | 2 | 40 | 146 | 10 / 6 / 6 / 14 | 23.4 GiB | 58.4 s | yes |

In both rounds every strict cell passed its provenance checks, and all 15 rejected
layouts were rejected on every run. The test file passes on one H100 (61 tests, none
skipped).

Negative controls at FFN 3072 (all detected or rejected; the FFN 1024 round detects
the same controls at the same layer, tensor and owner):

| Nodes | Control | Logp tokens | First drift | Owner |
|---|---|---:|---|---|
| 1 | weight bit flip, TP2 x PP2 | 2340 | layer 2 `o_proj.weight_t` | node 0, logical 3 (pp1 tp1) |
| 1 | NCCL all-reduce, TP4 | 2927 | layer 0 `kda.o_proj_reduced` | node 0 |
| 1 | PP wire corruption, PP2 | 2385 | layer 2 `attn_res.attn_mix` (hand-off digests differ) | node 0, logical 2 (pp1) |
| 1 | KDA relay dropped, CP2 | 2146 | layer 0 `kda.recurrence` | node 0, logical 1 (cp1) |
| 1 | SP reduce-scatter row fault, SP4 | 0 | layer 1 `kda.o_proj_reduced` | node 0, SP rank 3 |
| 1 | layout disagreement | - | rejected before any data moved | - |
| 2 | weight bit flip, TP4 x PP2 | 2039 | layer 2 `o_proj.weight_t` | node 1, logical 7 (pp1 tp3) |
| 2 | NCCL all-reduce, TP8 across nodes | 2922 | layer 0 `kda.o_proj_reduced` | node 0 |
| 2 | PP wire corruption, TP4 x PP2 (stage boundary = node boundary) | 2385 | layer 2 `attn_res.attn_mix` | node 1, logical 4 (pp1) |
| 2 | KDA relay dropped, CP4 round-robin over nodes | 2504 | layer 0 `kda.recurrence` | node 1, logical 1 (cp1) |
| 2 | SP reduce-scatter row fault, SP4 round-robin over nodes | 0 | layer 1 `kda.o_proj_reduced` | node 1, SP rank 3 (physical 5) |

### SM90 strict kernels (H100)

`--dsa sm90_strict --experts sm90mx` replaces the portable DSA and the BF16 reference
experts with the SM90-only kernels (they refuse every other device before any cell
runs):

* DSA: Q / KV from #956 `gated_mla_qkv_proj` with a heads-local contract (NoPE, as the
  strict contract requires); indexer from #957, replicated; top-2048 and the #976 CP
  merge as on the portable path; per-head FP32 masked softmax in the absorbed latent
  space. #956's fused `o_proj` is not split consistent over TP (item 31 probe P2), so
  the latent output is gathered over TP and every rank runs the fused op on all heads:
  the DSA layer has no TP reduction.
* Routed experts: item 32's MXFP8 x MXFP4 WGMMA kernel (DSv4 clamp-SwiGLU stand-in, not
  the item 22 SiTU-GLU kernel). Each EP slice owns its backend (`preexpand=False`).

The plan of this round keeps the cells of this module's chain and drops the SP cells,
the item 35 cross-check and the SP control (item 35's chain has only the portable DSA).
It adds `nc_dsa_oproj_bitflip`: one exponent bit of one rank's copy of the replicated
DSA `o_proj` (layer 3). Measured at `2511ac3ea` on the same two H100 nodes, default
routed FFN 3072. Results: `results-h100-sm90-{1,2}node.json`.

| Nodes | Strict cells | Replica runs | Cells with a group across nodes (TP / CP / EP / PP) | Peak per rank | Matrix time | All bitwise |
|---|---:|---:|---|---:|---:|---|
| 1 | 34 | 68 | - | 22.57 GiB | 48.2 s | yes |
| 2 | 28 | 88 | 6 / 6 / 6 / 10 | 22.57 GiB | 42.4 s | yes |

Every strict cell passed its provenance checks, all 15 rejected layouts were rejected,
and the test file passes on one H100 (69 tests, none skipped). Controls (all detected or
rejected):

| Nodes | Control | Logp tokens | First drift | Owner |
|---|---|---:|---|---|
| 1 | weight bit flip, TP2 x PP2 | 2018 | layer 2 `o_proj.weight_t` | node 0, logical 3 |
| 1 | NCCL all-reduce, TP4 | 2917 | layer 0 `kda.o_proj_reduced` | node 0 |
| 1 | PP wire corruption, PP2 | 2383 | layer 2 `attn_res.attn_mix` | node 0, logical 2 |
| 1 | KDA relay dropped, CP2 | 2130 | layer 0 `kda.recurrence` | node 0, logical 1 |
| 1 | layout disagreement | - | rejected before any data moved | - |
| 1 | DSA `o_proj` exponent flip, TP2 | 37 | layer 3 `moe.routed_latent_combine` | node 0 |
| 2 | weight bit flip, TP4 x PP2 | 1358 | layer 2 `o_proj.weight_t` | node 1, logical 7 |
| 2 | NCCL all-reduce, TP8 across nodes | 2924 | layer 0 `kda.o_proj_reduced` | node 0 |
| 2 | PP wire corruption, TP4 x PP2 | 2383 | layer 2 `attn_res.attn_mix` | node 1, logical 4 |
| 2 | KDA relay dropped, CP4 round-robin over nodes | 2509 | layer 0 `kda.recurrence` | node 1, logical 1 |
| 2 | DSA `o_proj` exponent flip, TP8 across nodes | 32 | layer 3 `moe.routed_latent_combine` | node 0 |

The DSA output is replicated and recorded from TP rank 0, so the flipped rank's drift
first shows at the next boundary that mixes ranks (the routed-expert combine of layer 3).

## Not covered

* 93-layer real-checkpoint cells (item 29, unclaimed).
* SP x routed EP: item 35's EP family (#984's latent MoE layer on the SP group) is
  qualified by item 35 on 1-2 nodes, not composed with this chain's shared + routed
  MLP.
* Backward and optimizer steps (items 31/32/33 cover them per axis).
* Query-sharded CP DSA.
* The 4-node matrix on H100 (not run: no 4-node H100 allocation). B200 covers 1, 2 and
  4 nodes.
* The SP cells with the #956/#957 strict DSA: item 35's SP chain has only the portable
  DSA. The SM90 round covers every other cell kind on 1 and 2 H100 nodes.
* The item 22 SiTU-GLU MXFP4 kernel (the `sm90mx` experts are its DSv4 stand-in).
