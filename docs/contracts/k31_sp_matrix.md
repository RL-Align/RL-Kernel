# Kimi-K3.1 sequence-parallel contract (`rlkernel.k31.sp_matrix.v1`)

This contract covers [RFC #924][rfc] work item 35 (`sequence_parallel`) for
`moonshotai/Kimi-K3.1-Pro` on CUDA: the sequence-sharded layout, where the all-gather and the
reduce-scatter sit, and a fixed reduction order around RMSNorm, AttnRes and the selected-token
logp path. It qualifies SP only on layouts that pass in items 31 (TP), 32 (EP) and 33 (PP), on
the 4-layer and 13-layer fixtures. Full-model cells follow item 29. CP (item 34) is not qualified
(see below).

## Layout

SP runs on the item 31 TP group, so the SP size equals the TP size (2, 4 or 8, inside one node).
Rank `r` of a group of `n` holds rows `[r T/n, (r+1) T/n)` of every residual-stream tensor:
contiguous, rank-major, and across packed-sequence boundaries. `T % n != 0` fails closed.

| Tensor family | Placement |
| --- | --- |
| `hidden`, `prefix` (residual stream) | token shard `[T/n, H]` |
| AttnRes `block_residual` | token shard `[T/n, k, H]` |
| AttnRes mix, input/post-attention/final RMSNorm, MoE router | row-local kernels on the shard |
| KDA, DSA, dense and shared-expert MLP internals | item 31 TP placement on the gathered rows |
| routed experts (EP family) | #984 EP layer, dispatched from the shard, EP = SP group |
| `lm_head` + selected logp | gathered rows, item 31 vocab-parallel 64-tile logp |
| PP boundary | token shard of `hidden` and `block_residual`, same `sp_rank` on both stages |

## Where the collectives sit

Per TP region (attention, then MLP) of every layer:

```
shard --mix/norm (rows)--> all-gather (rank order) --> TP region --> partial [T, H]
      --> reduce-scatter --> shard --> + prefix (FP32 add, one BF16 rounding)
```

and once at the end: final mix + norm on the shard, all-gather, `lm_head`, logp. For the EP
family the MoE MLP has no all-gather / reduce-scatter: #984 dispatches each rank's own tokens.
`sp_comm_schedule` lists every collective; per rank, all-gather + reduce-scatter move the same
bytes as the ring all-reduce they replace, plus one all-gather before `lm_head`, and the live
residual stream is `1/n` of the non-SP size.

## Reduction order

| Point | Order |
| --- | --- |
| reduce-scatter | NCCL all-to-all (transport) + rank-ascending balanced tree, FP32 add and BF16 rounding at every node (`fixed_tree_fp32_rank_asc`) |
| residual add | after the reduce-scatter, never folded into the tree |
| RMSNorm / AttnRes / router | row-local; a row's bytes do not depend on how many rows the rank holds |
| selected logp | all-gather first, then item 31's 64 global vocab tiles in tile order |
| PP handoff | point-to-point copy, no arithmetic |

The tree is the arithmetic of item 31's IPC fixed-tree all-reduce (`software_fixed_tree`), so a
rank receives exactly its rows of the TP all-reduce, which item 31 showed equal TP1's whole-K
tree. The matrix checks the reduce-scatter against the IPC collective on every TP size
(`collective_check`).

## Fail-closed rules (`SPLayoutError.code`)

| Code | Rule |
| --- | --- |
| `sp_requires_tp` | SP needs TP > 1 (same rule as #977's `K31ParallelTopology`) |
| `tp_not_qualified` | TP outside {1, 2, 4, 8} or misaligned geometry (item 31) |
| `tp_group_crosses_node` | an SP group must fit in one node |
| `sp_tokens_not_divisible` | `T % n != 0` |
| `sp_cp_not_qualified`, `cp_not_in_harness` | any CP > 1 |
| `ep_needs_sp_token_layout` | EP > 1 without SP (TP ranks would dispatch the same tokens) |
| `ep_must_equal_sp_group` | EP size != SP size |
| `ep_needs_full_geometry` | the #984 EP layer is built for hidden 7168 |
| `pp_not_qualified`, `pp_exceeds_layers` | PP outside {1, 2, 4, 8} or more stages than layers |
| `pp_wire_mismatch` | adjacent stages declare different SP layouts, entries or a layer gap |

## CP

#976 (item 34) provides the CP zigzag index map, the exact cross-CP top-2048 merge and the KDA
state handoff kernels, but no CP chain. SP x CP therefore fails closed. `sp_cp_layout` only checks
the layout: SP split inside each #976 zigzag shard covers every token of the fixture exactly once
for CP 2/4/8 x SP 2/4/8. Qualifying SP x CP needs the CP chain.

## Controls

| Case | What changes | Expected |
| --- | --- | --- |
| `nc_rs_rotated` | tree starts at the receiving rank (ring-like) | caught at SP >= 4; SP2 is two commuting operands |
| `nc_residual_fused` | residual enters the first tree leaf | caught at the first fused `layer_out` |
| `nc_norm_split` | RMSNorm sum of squares split into SP chunks | caught at the first norm |
| `nc_rank_lse` | per-rank LSE merge in the logp | caught at `selected_logp` |
| `nc_fault_rs_row` | one bit of one reduce-scatter row on the last rank | localized to layer 1 `kda.o_proj_reduced`, that row, that SP rank |
| `pa_nccl_rs` | `torch.distributed.reduce_scatter_tensor` (the call Megatron-Core SP uses) | measured |
| `pa_975_fp32_tree` | #975 fixed tree: one FP32 tree, one rounding (measured with #975's kernel; `fp32_tree` gives the same bits) | measured |

## Hardware

No kernel in the SP path is SM90-gated: det_gemm runs the sm_100a TMA tree on B200, DSA is item
31's portable per-head path, the experts are #984's reference path. The SM90-only strict kernels
(#956/#957 DSA, #960 MXFP4 experts) stay in the item 31 and item 32 H100 runbooks.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
