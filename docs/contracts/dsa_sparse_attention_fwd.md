# DSA sparse attention forward strict contract

This contract covers [RFC #924][rfc] work item 17 (`dsa_sparse_attention_fwd`) for
`moonshotai/Kimi-K3.1-Pro`: attention of each query row over exactly the keys that the
top-2048 selection (item 16) names, in the selection's slot order, with a fixed FP32
reduction order. Numeric profile: `k31-sparse-attn-tree-fp32-v1`. It does not cover the
output gate (item 14), the backward (item 18), CP/TP index mapping (item 34) or ROCm.

## Definition

Inputs:

- `q [T, H, Dq]`, `k [S, Hkv, Dq]`, `v [S, Hkv, Dv]`: one dtype out of BF16, FP16 and FP32,
  last dim contiguous. Other strides are free, so `k` and `v` may be views of one cache.
- `topk_indices [T, K]`: integer key ids in slot order. `-1` marks a padding slot, which may
  sit anywhere in the row. Ids outside `[-1, S)` are rejected, and so is a key id repeated within one row.
- `scale`: always passed explicitly. K3.1 uses `192 ** -0.5` in both layouts.

Head `h` reads kv head `h // (H // Hkv)`. Two K3.1 layouts:

| Layout | `Hkv` | `Dq` | `Dv` | `k`, `v` |
| --- | --- | --- | --- | --- |
| non-absorbed | `H` | 192 (128 NoPE + 64 RoPE) | 128 | per-head expanded K/V |
| absorbed latent | 1 | 576 (512 latent + 64 RoPE) | 512 | `latent_kv(latent)` views of the `[S, 576]` cache |

Outputs: the pre-gate attention output `o` FP32 `[T, H, Dv]` and `lse` FP32 `[T, H]`.
These are the `pre_gate_o` and `lse` inputs of the item 18 backward.

## Arithmetic

`tree_n(x)` is the fold-halves tree: zero pad to `next_pow2(n)`, then
`x[i] = x[i] + x[i + m/2]` for `i < m/2` at each level, until one element is left.

For each row `(t, h)`, with `id = topk_indices[t, slot]` and `hk = h // (H // Hkv)`:

```text
s[slot]  = tree_Dq(q[t, h, :] * k[id, hk, :]) * scale     FP32 products (exact for BF16)
           -inf for a padding slot
m        = max_slot s[slot]                               exact
p[slot]  = exp(s[slot] - m)                               +0 for a padding slot
denom    = tree_K(p)
num[d]   = tree_K(p[slot] * v[id, hk, d])                 +0 for a padding slot
o[d]     = num[d] / denom                                 IEEE division
lse      = m + log(denom)
```

A row with no valid slot gives `o = 0` and `lse = -inf`.

Each row's bits depend only on its query row, its index row and the selected key and value
rows. They do not depend on:

- the batch, the row's position in it, or the number of rows;
- the key-table capacity, or the content of any unselected row;
- the padding width `K`, because zero padding a fold-halves tree adds an exact `+0`.

Slot order is part of the contract. Permuting the selected keys changes the reduction order,
so the result moves within FP32 rounding, not bit for bit.

For `Hkv == H`, the CUDA kernel uses one CTA per `(t, h)` row and no atomics:

- **Scores:** one warp per slot. Each lane folds its 32-strided head-dim elements, then a
  five-step `__shfl_xor` tree combines the lanes.
- **Denominator:** a shared-memory fold.
- **Numerators:** each slot tree is split as `slot = g + G c`. A thread streams its `c` leaves
  in bit-reversed order through a pairwise stack, then the `G` partials are folded in shared
  memory.

When several heads share a kv head (`H / Hkv >= 2`, which includes the absorbed latent
layout), and `next_pow2(K) >= 32`, a head-shared path runs instead. It does the same
arithmetic in the same trees, so the bits do not change. Only the data reuse changes: each
gathered key or value row is read once per head block, not once per head.

Slots are visited in bit-reversed order `jj` (`slot = bitrev(jj)`). In that order the
fold-halves tree over slots is the adjacent-pair tree over `jj`, so every aligned `jj` range
is a subtree and the work can be split along `jj` without changing the tree.

- **Score kernel:** one CTA per (token, kv head, head block, `jj` range). One warp holds a
  key row in registers and scores every head of the block from it. The `+0` padding columns
  of the head-dim tree are still added, but never loaded or multiplied.
- **Softmax kernel:** one CTA per `(t, h)` row. It computes `m` and `p`, then folds the
  denominator in place (stride doubling, which is the adjacent-pair tree over `jj`).
- **Numerator kernel:** one CTA per (token, kv head, 16 heads, 128 dims, `jj` range). Value
  rows are staged in tiles of 32 consecutive `jj` and shared by all heads, and the next tile
  is prefetched while the current one is reduced. A tile is an aligned 32-leaf subtree, and
  tile results are combined by a binary-counter carry.
- **Combine kernel:** runs only for small `T`, where the `jj` range is split to fill the
  GPU. It folds the range partials in order with the same carry.
- **Token chunks:** the score/`p` scratch buffer is capped at 256 MiB, so long inputs run in token
  chunks. The tests check chunk boundaries against single-row calls.

Every operation is `__fmul_rn`, `__fadd_rn` or `__fdiv_rn`, plus the accurate `expf` and
`logf`. Fast math is rejected at compile time. On one GPU the kernel gives the same bits as
the PyTorch golden run on CUDA tensors.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.ops.attention.k31_dsa_sparse_fwd.dsa_sparse_attention_fwd(q, k, v, topk_indices, *, scale, impl="cuda", check_indices=True)` | Strict forward; `impl="golden"` runs the PyTorch golden |
| `latent_kv(latent, kv_lora_rank=512)` | Absorbed-layout `(k, v)` views of the latent cache (no copy) |
| `rl_engine.reference.attention.dsa_sparse_attention.dsa_sparse_attention_golden` | Gather-form PyTorch golden |
| `dsa_sparse_attention_masked_reference` | Dense scores and one-hot masks, never indexes with the ids; bitwise equal to the golden |
| `dsa_sparse_attention_dense_fp64` | Textbook FP64 masked softmax over the whole key table (tolerance only) |
| `rl_engine._C.k31_dsa_sparse_fwd(q, k, v, idx_int32, scale)` | CUDA entry point (also built standalone by JIT) |

The forward is forward-only. With grad enabled it raises if `q`, `k` or `v` requires grad;
training goes through the item 18 autograd function. `topk_indices` must be an integer
tensor without grad, the same frozen-indexer policy as item 18.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
