# Muse Glimmer WS2: Canonical TP Tree

Status: `tp_canonical_tree` row of [RFC #501](https://github.com/RL-Align/RL-Kernel/issues/501)

Code: `rl_engine/models/muse_glimmer/tp_canonical_tree.py`
Validation: `tools/validation/models/museglimmer_tp_canonical_tree.py`
Tests: `tests/models/muse_glimmer/test_museglimmer_tp_canonical_tree.py`

## Scope

Every TP reduction in a Muse Glimmer decoder layer, evaluated so that physical TP 2, 4 and 8
reproduce the single-GPU projection (`dense_gemm`, i.e. the [G] fixed-leaf tree) byte for byte:

| Projection | Parallel | Reduced dim | Canonical shard (1 of 8) | [G] leaves per shard |
| --- | --- | --- | --- | --- |
| `self_attn.o_proj` | row | 4,096 | 512 (4 Q heads) | 16 |
| `mlp.down_proj` | row | 19,968 | 2,496 | 78 |
| `self_attn.q_proj`, `self_attn.gate_proj` | column (input grad) | 4,096 | 512 | 16 |
| `mlp.gate_proj`, `mlp.up_proj` | column (input grad) | 19,968 | 2,496 | 78 |

Not covered: K/V input gradients and the KV ownership map (`kv_head_replication`), the vocabulary
tree (`vocab_parallel_softcap_logp`), and sequence-parallel reduce-scatter.

## Reduction order

The [G] fixed-leaf tree (#739, gold `DetGemmTreeReferenceOp`) accumulates each 32-term leaf in
FP32, rounds it to BF16 (RNE), and merges leaves in a mid-split tree in leaf space, rounding every
merge to BF16.

Canonical TP is frozen at 8 (`workload.CANONICAL_TP`). The reduced dimension is cut into 8
contiguous canonical shards `s0 … s7`, each a whole number of 32-term leaves. The mid-split tree
over `8·L` leaves splits at `4·L`, `2·L` and `L`, so for every physical TP in {1, 2, 4, 8} the
contiguous shard a rank owns is exactly one subtree of the single-GPU tree:

```
G(s0..s7) = ((G(s0) + G(s1)) + (G(s2) + G(s3))) + ((G(s4) + G(s5)) + (G(s6) + G(s7)))
```

Physical TP rank `r` owns canonical shards `[r·8/tp, (r+1)·8/tp)` and runs [G] once on its
contiguous K slice, which yields its subtree root in BF16. The fixed-tree collective
(`cuda_ipc_fixed_tree`, `rocm_ipc_fixed_tree` or `torch_distributed_balanced_tree`) folds the
rank roots in the balanced order; every node adds in FP32 and rounds to BF16, which is the top of
the same tree. No new kernel is needed.

A column group (attention `q_proj` + `gate_proj`; MLP `gate_proj` + `up_proj`) reduces each
lane's input gradient on its own rank tree (lanes are packed into one collective call), then adds
the lanes left to right **in FP32 and rounds to BF16 once**. The order is the #558 trace order:
`q, k, v, attn_gate` for attention and `mlp_gate, up` for the MLP. K and V join the attention
group with `kv_head_replication`; until then the group is `q, attn_gate`.

## Precision and cast points

- Inputs, weights and gradients: BF16. Any other dtype fails closed.
- Every GEMM goes through one [G] linear `linear(a, w) = a @ w.T`: forward, input gradient
  (`linear(g, w.T)`) and weight gradient (`linear(g.T, x.T)`).
  - CUDA: `fixed_leaf_linear(backend="cuda")`; ROCm: `backend="triton"`.
  - CPU: `DetGemmTreeReferenceOp`.
- Leaves and every merge, inside the GEMM and in the collective: BF16 RNE.
- Row-parallel input/weight gradients, column-parallel outputs and column-parallel weight
  gradients do not reduce across TP; each shard is the matching slice of the single-GPU [G]
  result.

Shard K values (2,048, 9,984, …) currently take [G]'s general fixed-leaf kernels; tiled fast
paths for them can be added on the [G] side without changing this contract.

## Fails closed

- `RL_KERNEL_STRICT_CANONICAL_TP` set to anything but 8.
- Physical TP outside {1, 2, 4, 8}.
- A collective whose `backend_id` is not a fixed-tree collective (any native reducing
  collective).
- A fused projection (`qkv_proj`, `qkvg_proj`, `linear_qkv`, `gate_up_proj`, `linear_fc1`) or a
  projection that is not on the tree.
- A canonical shard that is not a whole number of 32-term [G] leaves.
- A non-BF16 input, a tree linear that does not return BF16 of the expected shape, or shard
  shapes that are not the TP-local slice.

## Provenance

`tp_canonical_provenance(collective)` records:

- physical and canonical TP, the TP rank and its owned canonical shards;
- the collective backend, the reduction order, the node dtype and rounding points;
- the [G] linear id;
- the column groups and the lane-sum rule;
- the canonical shard width of each projection.

## Validation

```bash
# CPU, no GPU needed (one thread per rank on Windows, Gloo processes elsewhere)
python tools/validation/models/museglimmer_tp_canonical_tree.py --device cpu --shapes muse --tokens 8

# One 8-GPU node, with the strict vs native benchmark
torchrun --nproc-per-node 8 tools/validation/models/museglimmer_tp_canonical_tree.py \
    --device cuda --tp 2 4 8 --shapes muse --tokens 4096 --bench \
    --report museglimmer_tp_canonical_tree.json
```

For each TP, every rank compares its output, input-gradient and weight-gradient slices with the
locally recomputed TP1 result, which is one [G] call on the full weight, using `torch.equal`. TP1
is also checked against FP64, for repeat-run determinism and for batch invariance. On GPU:

- **Acceptance:** at Muse shapes, TP1 equals single-GPU `dense_gemm` on the full shapes:
  outputs and, through `dense_gemm`'s own autograd, input and weight gradients of every
  projection, column lanes one at a time included. With the cross-TP checks, TP2/4/8 therefore
  equal `dense_gemm`.
- A column group's input gradient is not a `dense_gemm` output: it is the declared lane sum
  (#558 trace order, FP32, one rounding) chosen in the RFC. The group check confirms that rule
  is applied to the `dense_gemm` lanes. A decoder that lets autograd accumulate the lanes in
  BF16, in engine order, is a different expression and is not what this row promises.
- Forward outputs and input gradients are compared with `DetGemmTreeReferenceOp` for the first
  8 tokens.
