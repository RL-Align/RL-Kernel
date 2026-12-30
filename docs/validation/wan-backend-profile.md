# Wan backend profiles

**Row 27** of [RFC #1352](https://github.com/RL-Align/RL-Kernel/issues/1352)
validates each `(site, kernel, rows)` record from the injected provider.
`WanBackendReadback` rejects missing or unexpected sites, nonpositive row
counts, reported fallbacks and profile mismatches before trajectory comparison.

`profile_id` pins the environment and each site's kernel ID, `feature_shape`,
dtype, topology and compile state. Batching and CFG packing can change
`row_counts` and `call_counts` without changing the ID.

## Block dimensions

Use the forward dimensions for both forward and backward records. For batch
size `B`, let `Sq` and `Skv` be the query and key/value lengths. They are equal
in self-attention. The hidden width is `W = heads × head_dim` and the FFN
intermediate width is `F`. Linear layers report `(input_width, output_width)`.

| Operator | `feature_shape` | `rows` |
| --- | --- | --- |
| Query and output projections | `(W, W)` | `B × Sq` |
| Key and value projections | `(W, W)` | `B × Skv` |
| FFN up with GELU / down | `(W, F)` / `(F, W)` | `B × Sq` |
| Q / K RMSNorm | `(W,)` | `B × Sq` / `B × Skv` |
| Affine LayerNorm and gated residual | `(W,)` | `B × Sq` |
| AdaLN modulation | `(6, W)` | `B × Sq` |
| RoPE on self-attention Q and K | `(heads, head_dim)` | `B × Sq` |
| [Self- and cross-attention](../operators/wan-attention-fa4.md) | `(heads, head_dim)` | `B × Sq` |

## Row 14 provider requirements

**Attention layout.** One sequence of 1,024 tokens and two independent
sequences of 512 both report 1,024 rows. At dispatch, the provider must check
each sample's Q/KV lengths and boundaries against the declared input layout.

**Launch coverage.** Row 27 cannot detect a fallback that the provider omits
at a repeated site. A single call can launch several kernels. Before grouping
by site, compare individual launches against an independent trace of the same
run to detect missing, duplicate or reordered launches within each stream.
