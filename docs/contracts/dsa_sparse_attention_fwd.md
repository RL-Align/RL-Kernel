# DSA sparse attention forward strict contract

This contract covers [RFC #924][rfc] work item 17 (`dsa_sparse_attention_fwd`) for
`moonshotai/Kimi-K3.1-Pro`: attention of each query row over exactly the keys that the
top-2048 selection (item 16) names, with a fixed FP32 reduction order. Numeric profile:
`k31-sparse-attn-tree-fp32-v2`. It does not cover the output gate (item 14), the backward
(item 18), CP/TP index mapping (item 34) or ROCm.

## Definition

Inputs:

- `q [T, H, Dq]`, `k [S, Hkv, Dq]`, `v [S, Hkv, Dv]`: one dtype out of BF16, FP16 and FP32,
  last dim contiguous. Other strides are free, so `k` and `v` may be views of one cache.
- `topk_indices [T, K]`: integer key ids in any order. `-1` marks a padding slot, which may
  sit anywhere in the row. Ids outside `[-1, S)` are rejected, and so is a key id repeated
  within one row (`check_indices=True`; with it off, out-of-range ids are padding).
- `scale`: always passed explicitly. K3.1 uses `192 ** -0.5` in both layouts.

Head `h` reads kv head `h // (H // Hkv)`. Two K3.1 layouts:

| Layout | `Hkv` | `Dq` | `Dv` | `k`, `v` |
| --- | --- | --- | --- | --- |
| non-absorbed | `H` | 192 (128 NoPE + 64 RoPE) | 128 | per-head expanded K/V |
| absorbed latent | 1 | 576 (512 latent + 64 RoPE) | 512 | `latent_kv(latent)` views of the `[S, 576]` cache |

Paged absorbed cache: `kv_cache [num_blocks, block_size, 576]` (or `[..., 1, 576]`),
`block_table [R, max_blocks]` physical block ids, `token_req [T]` the request of each query
row, and `topk_indices` holding logical ids (positions in that request's sequence). The
cache is read through a flat `[num_blocks * block_size, 576]` view, with no gather copy.

Outputs: the pre-gate attention output `o` FP32 `[T, H, Dv]` and `lse` FP32 `[T, H]`.
These are the `pre_gate_o` and `lse` inputs of the item 18 backward.

## Arithmetic

`tree_n(x)` is the fold-halves tree: zero pad to `next_pow2(n)`, then
`x[i] = x[i] + x[i + m/2]` for `i < m/2` at each level, until one element is left.
`pair_L(x)` is the adjacent-pair tree over `L` leaves (`L` a power of two):
`x[i] = x[2i] + x[2i + 1]` at each level. It equals the fold-halves tree over the
bit-reversed leaf order.

For each token `t`, the slots are put in canonical order first. The valid ids of the row are
sorted ascending (repeats kept), with padding last. `n` is the number of valid ids, and
`L = max(32, next_pow2(n))` is the row's slot-tree width. Slot `j < n` holds the `j`-th
smallest valid id `id_j`; slots `n..L-1` are padding. Paged mode sorts the logical ids
first and only then maps each one to its physical row, so the block placement never reaches
the arithmetic.

For each row `(t, h)`, with `hk = h // (H // Hkv)`:

```text
s[j]     = tree_Dq(q[t, h, :] * k[id_j, hk, :]) * scale    FP32 products (exact for BF16)
m        = max_{j < n} s[j]                                exact
p[j]     = exp(s[j] - m) for j < n, else +0
denom    = pair_L(p)
num[d]   = pair_L(p[j] * v[id_j, hk, d])                   +0 for j >= n
o[d]     = num[d] / denom                                  IEEE division
lse      = m + log(denom)
```

A row with no valid slot gives `o = 0` and `lse = -inf`.

Each row's bits depend only on its query row, the multiset of its valid ids and the selected
key and value rows. They do not depend on:

- the batch, the row's position in it, or the number of rows;
- the order of the ids in the row, or where the `-1` padding sits;
- the padding width `K`;
- the key-table capacity, or the content of any unselected row;
- for a paged cache, which physical blocks hold the keys.

`L` is part of the definition. Leaves past `n` are `+0`, so a wider zero-padded tree gives
the same value, except that it turns a `-0` root into `+0`. Fixing `L` per row fixes the
signed zeros too. Because `L` follows the valid count and not `K`, a short context folds
only its own slots: `n = 100` folds 128 slots, not 2048.

Compared with `k31-sparse-attn-tree-fp32-v1`, v2 adds the canonical sort and folds over `L`
instead of `next_pow2(K)`. In v1 the caller's slot order was kept, so permuting the ids
moved the result within FP32 rounding. The score tree, the max, `exp`, the division and
`log` are unchanged.

## CUDA kernels

A canonicalize kernel (one CTA per token) sorts the row and counts the valid ids. For
`K <= 4096` it uses a CUB block radix sort over only the bits of the row's largest id (padding
gets the sentinel `max_id + 1`); wider rows use a bitonic network in shared memory. Any
correct sort gives the same sorted row. In paged mode it then maps the sorted logical ids to
physical rows. The count stays on the device, and every later kernel reads it there, so no
length crosses to the host.

For `Hkv == H`, the CUDA kernel uses one CTA per `(t, h)` row and no atomics:

- **Scores:** one warp per valid slot. Each lane folds its 32-strided head-dim elements, then
  a five-step `__shfl_xor` tree combines the lanes.
- **Denominator:** a shared-memory fold over the `L` slots (stride doubling, which is the
  adjacent-pair tree).
- **Numerators:** each slot tree is split into `G` aligned blocks of `L / G` slots. A thread
  folds its block in order through a pairwise stack, then the `G` block roots are folded in
  shared memory by stride doubling.

When several heads share a kv head (`H / Hkv >= 2`, which includes the absorbed latent
layout), a head-shared path runs instead. It does the same arithmetic in the same trees, so
the bits do not change. Only the data reuse changes: each gathered key or value row is read
once per head block, not once per head.

Every aligned range of canonical slots is a subtree of the adjacent-pair tree, so the work
can be split along slots without changing the tree. All heads of a CTA belong to one token,
so `n` and `L` are the same for the whole CTA, and the work past `L` is skipped.

- **Score kernel:** one CTA per (token, kv head, head block, slot range); ranges past `L` exit
  at once. One warp holds a key row in registers and scores every head of the block from
  it. The `+0` padding columns of the head-dim tree are still added, but never loaded or
  multiplied.
- **Softmax kernel:** one CTA per `(t, h)` row. It computes `m` and `p` over the row's `L`
  slots, then folds the denominator in place (stride doubling).
- **Numerator kernel:** one CTA per (token, kv head, 16 heads, 128 dims, slot range). Value
  rows are staged in tiles of 32 consecutive slots and shared by all heads, and the next tile
  is prefetched while the current one is reduced. A tile is an aligned 32-leaf subtree, and
  tile results are combined by a binary-counter carry. Only the `L / 32` tiles of the row
  are visited.
- **Combine kernel:** runs only for small `T`, where the slot range is split to fill the GPU.
  It folds the range partials that hold the row's tree, in order and with the same carry.
- **Token chunks:** the score/`p` scratch buffer is capped at 256 MiB, so long inputs run in
  token chunks. The tests check chunk boundaries against single-row calls.

Every operation is `__fmul_rn`, `__fadd_rn` or `__fdiv_rn`, plus the accurate `expf` and
`logf`. Fast math is rejected at compile time. On one GPU the kernel gives the same bits as
the PyTorch golden run on CUDA tensors.

**CUDA graphs.** Pass `check_indices=False`, int32 contiguous ids, a workspace from
`sparse_attention_workspace` and `out=(o, lse)`. A call set up this way allocates nothing
and never synchronizes with the host. A captured graph can be replayed after the query rows
and the ids are changed in place, including a change in the number of valid ids per row.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.ops.attention.k31_dsa_sparse_fwd.dsa_sparse_attention_fwd(q, k, v, topk_indices, *, scale, impl="cuda", check_indices=True, workspace=None, out=None)` | Strict forward; `impl="golden"` runs the PyTorch golden |
| `dsa_sparse_attention_fwd_paged(q, kv_cache, topk_indices, block_table, token_req, *, scale, kv_lora_rank=512, ...)` | Absorbed forward over a paged latent cache, no gather copy |
| `latent_kv(latent, kv_lora_rank=512)` | Absorbed-layout `(k, v)` views of the latent cache (no copy) |
| `paged_latent_view(kv_cache)` | Flat zero-copy view of a paged cache, and its block size |
| `sparse_attention_workspace(tokens, heads, kv_heads, topk, dv, device)` | Preallocated workspace (CUDA graphs) |
| `rl_engine.reference.attention.dsa_sparse_attention.dsa_sparse_attention_golden` | Gather-form PyTorch golden |
| `dsa_sparse_attention_masked_reference` | Dense scores, a key mask and one-hot slot moves; never indexes with the ids; bitwise equal to the golden when no id repeats within a row |
| `dsa_sparse_attention_dense_fp64` | Textbook FP64 masked softmax over the whole key table (tolerance only) |
| `rl_engine._C.k31_dsa_sparse_fwd(q, k, v, idx_int32, scale, block_table, token_req, block_size, workspace, out_o, out_lse)` | CUDA entry point (also built standalone by JIT) |
| `rl_engine._C.k31_dsa_sparse_fwd_workspace_bytes(T, H, Hkv, K, Dv)` | Workspace size on the current device |

The forward is forward-only. With grad enabled it raises if `q`, `k` or `v` requires grad;
training goes through the item 18 autograd function. `topk_indices` must be an integer
tensor without grad, the same frozen-indexer policy as item 18.

Four engineering ideas come from the alternative item 17 implementation (#1249): the
canonical ordering, the valid-length tree width, the zero-copy paged view and the
graph-safe workspace. The arithmetic still follows the FP32 golden contract.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
