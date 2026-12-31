# Nemotron-3-Nano TP-Invariance Contract

Status: dense, embedding, LM head and MoE merged; attention and benchmark in review; Mamba
mixer validated, PR waits for #450.

Tracking:

- [#434: Nemotron-3-Nano RFC, `tp_invariance` row](https://github.com/RL-Align/RL-Kernel/issues/434)
- [#108: WS1 numerical contract](https://github.com/RL-Align/RL-Kernel/issues/108)

## Guarantee

For Nemotron-3-Nano on CUDA, a layer run at tensor-parallel (TP) degree 2, 4 or 8 gives the
same bits as the same layer at TP1:

- the forward output;
- the gradient of the layer input;
- every weight gradient, where each rank's gradient equals its slice of the TP1 gradient;
- the decode caches (attention KV, Mamba convolution and scan states), where each rank's cache
  equals its slice of the TP1 cache.

"Same bits" means equal integer views of the tensors, so `-0.0` and `+0.0` differ. TP1 is the
oracle: every TP degree slices its weights from the same full tensors.

The guarantee holds on one GPU type with one software stack (PyTorch, Triton, driver). It
needs the strict Triton GEMM (`deterministic_gemm_triton`) and the fixed-tree collective
(`create_deterministic_collective`). TP degrees are 1, 2, 4 and 8.

### Not guaranteed

- **Batch invariance.** Results may change with the batch or sequence composition. The
  routing, attention and Mamba cores below are torch references; the strict kernels of the
  operator rows add batch invariance when they are swapped in.
- **Other paths.** cuBLAS and NCCL are not TP-invariant. The SM90 `det_gemm` kernel and its
  cuBLASLt path are not either: on H100 they are not TP-split invariant (see #1163).
- **Across hardware or software versions.**
- **NaN payloads.** A NaN stays NaN, but its payload bits may change.
- **TP combined with CP or EP.** Those rows build on this contract and are not covered here.

## Rules

Each layer meets the guarantee by following six rules.

### 1. A sharded reduction is a whole subtree of the TP1 tree

The strict GEMM sums over K with a midpoint-bisection tree. Its leaves hold at most 32
values (`_BLOCK_K` in `det_gemm`). When TP splits a reduced dimension into `tp` equal
contiguous shards, each shard must be one node of that tree at depth `log2(tp)`. The rank's
local GEMM then computes exactly that subtree.

This applies to:

- K of a row-parallel GEMM, reduced in the forward pass;
- N of a column-parallel GEMM, reduced by the input gradient in the backward pass.

`check_tp_aligned(size, tp)` in `rl_engine/distributed/algorithms/tp_linear.py` fails closed
when a dimension does not split on tree nodes. `column_parallel_linear` and
`row_parallel_linear` call it on every use.

| Dimension | Size | Per rank at TP8 |
| --- | ---: | ---: |
| Shared-expert intermediate | 3712 | 464 |
| Routed-expert intermediate | 1856 | 232 |
| Attention query heads x 128 | 4096 | 512 |
| Mamba `in_proj` output | 10304 | 1288 |
| Mamba inner width | 4096 | 512 |
| Vocabulary | 131072 | 16384 |

### 2. Ranks merge with the remaining top levels of the same tree

The fixed-tree collective adds rank partials on a balanced binary tree, lower subtree before
upper. TP 2, 4 and 8 use nested prefixes of that tree. Its additions are therefore the levels
of the TP1 tree above the rank subtrees, in the same order.

### 3. A rank with nothing to contribute sends `-0.0`

`-0.0` is the additive identity: `x + (-0.0) == x` for every `x`, including `-0.0`. `+0.0`
would turn an owned `-0.0` into `+0.0`. The rule applies wherever only some ranks hold the
value:

- the vocab-parallel embedding (rows the rank does not own);
- replicated KV heads (the input gradient from repeat holders, and the K/V gradient of heads
  the rank does not hold).

### 4. Rank-local work sees the same shapes at every TP

Work between the projections runs at the granularity of the TP8 slice, on freshly allocated
tensors, so every op, including the reductions autograd adds, sees the same shapes and
alignment at every TP:

- Mamba: one B/C group with its eight heads (a *unit*);
- attention: chunks of four query heads.

When several chunks feed one tensor, their gradients are summed on a fixed balanced tree.
Rule 2 then continues that tree across ranks.

### 5. Gradients are concatenated, not accumulated with zeros

The Mamba and attention slices split each tensor once with `torch.split`; its backward
is a single concatenation.
Separate slices would make autograd add zero-filled gradients, which turns `-0.0` into
`+0.0`. Where autograd does add, it adds exactly two terms, and two-term addition is
commutative. The input of the attention layer is one example: query path plus KV path.

### 6. Fixed-precision parts ignore autocast

Parts that choose their own dtypes run with autocast disabled: the MoE router, the Mamba unit
math and the attention core. Under BF16 autocast their bits stay the same. The strict GEMM is
a custom autograd function, so autocast does not change it either.

## Layers

| Layer | Sharding | Cross-rank reduction | Status |
| --- | --- | --- | --- |
| Embedding (131072 x 2688) | vocab rows | forward: one owner per token, others `-0.0`; weight gradient is rank-local | [#1163](https://github.com/RL-Align/RL-Kernel/pull/1163), merged |
| LM head + logprob | vocab columns | `VocabParallelLogprobOp` with 64 fixed vocab tiles, so each rank holds whole tiles | #1163, merged |
| Dense projections, shared expert | column then row parallel | row-parallel output; column-parallel input gradient | #1163, merged |
| MoE (128 experts, top-6) | expert intermediate: up column, down row parallel | per-expert down output, before the router weight | [#1273](https://github.com/RL-Align/RL-Kernel/pull/1273), merged |
| NoPE GQA attention | 32/tp query heads; KV heads owned at TP2, replicated at TP4/8 | `o_proj` output; query and KV input gradients; replicated K/V gradient | [#1748](https://github.com/RL-Align/RL-Kernel/pull/1748), in review |
| Mamba-2 mixer | whole B/C-group units (TP <= 8) | `out_proj` output; `in_proj` input gradient | validated on 8 x B200; PR waits for [#450](https://github.com/RL-Align/RL-Kernel/pull/450) |

### MoE

- **Router:** replicated, FP32, autocast disabled. Every rank sees the same hidden states and
  takes the same top-6.
- **Experts:** each expert's down output is all-reduced before the router weight is applied,
  so each expert output already equals TP1.
- **Combine:** FP32 in top-k slot order. The routed sum stays FP32 until the shared expert is
  added, then rounds once.

### Attention

- **Ownership:** follows `NoPEGQAAttentionContract` of the `nope_gqa` row (#1376). Rank `r`
  owns query heads `[r * 32/tp, (r + 1) * 32/tp)` and KV heads from
  `first_kv_head = r * (32/tp) // 16`.
- **`kv_proj` layout:** columns are head-major, `[k_0 v_0 | k_1 v_1]`, so a TP2 shard is a
  subtree (rule 1).
- **Replicated KV heads (TP4/8):** every holder computes the head, so the copies are equal.
  Only the lowest holder sends its input gradient; the others send `-0.0`.
- **KV gradient:** a head sums the gradients of its query chunks locally, then across
  holders.
- **KV cache:** `[B, S, kv_heads_local, 2, 128]`, replicated like the heads.

### Mamba-2

- **Unit:** one of the 8 B/C groups with its 8 heads: 512 `z`, 512 `x`, 128 `B` and 128 `C`
  channels, 8 `dt` heads, and one 512-wide group of the gated RMSNorm. Nothing crosses a
  unit between the projections.
- **`in_proj` layout:** the checkpoint orders the outputs `[z | x | B | C | dt]`. The TP
  layout is unit-major, `[z_g x_g B_g C_g dt_g]` for `g = 0..7`, so each rank's columns are
  contiguous and the input gradient follows rule 1. TP1 uses the same layout: the layout is
  part of the contract.
- **Caches:** the convolution state (raw `xBC`, BF16) is `[B, 3, units * 768]` and the scan
  state (FP32) is `[B, heads, 64, 128]`. Both are sharded by unit.

## Validation

Each slice has a CPU test and an 8-GPU test under `tests/distributed/tp/`. The 8-GPU tests
compare TP2/4/8 with TP1 as raw bits:

- outputs, input gradients and every weight-gradient shard, at 1 to 130 tokens;
- the MoE, attention and Mamba layers also under CUDA BF16 autocast;
- attention and Mamba also through prefill followed by token-by-token decode, comparing
  outputs and cache slices.

```bash
python -m pytest -q tests/distributed/tp/test_nemotron_dense_tp_invariance.py
python -m pytest -q tests/distributed/tp/test_nemotron_moe_tp_invariance.py
```

The tests spawn their own eight workers; run them with plain `pytest`, not `torchrun`. On
8 x B200 every slice is bitwise equal at TP2, TP4 and TP8. On 4 x H100 the dense slice passed
at TP1/2/4 on an earlier head of #1163, compared with `torch.equal`. TP8 and the other slices
have not been run on H100.

## Cost

[#1749](https://github.com/RL-Align/RL-Kernel/pull/1749) measures the TP-invariant path
against cuBLAS and NCCL on 8 x B200. Almost all of the cost is the strict Triton GEMM, which
reaches about 9 TFLOPS there. The fixed-tree all-reduce is about even with NCCL at TP2, up to
3.2x slower at TP8 for large messages, and faster for a single token.

## Open Items

- **#450:** fixes the strict GEMM's tree reduction above CUDA's grid.y limit. The Mamba TP1
  weight gradient (2688 x 10304) needs it.
- **Strict kernels to swap in:** the routing, attention and Mamba cores are torch references
  until these rows land; each slice's test reruns then:
  - `nope_gqa` (#1376);
  - `mamba2_ssd_mixer` (#1423);
  - the MoE router-dispatch and expert-combine rows.
- **SM90 `det_gemm`:** not TP-invariant on H100; only the Triton strict GEMM is covered.
- **Strict GEMM speed** dominates the cost of TP invariance.
