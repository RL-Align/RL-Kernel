# Qwen4 QSA sparse attention (CUDA)

`rl_engine.ops.attention.qsa_sparse_attention` implements GQA with 16 query heads,
2 KV heads and head dimension 256. Each KV head serves 8 consecutive query heads.

| CUDA input | Shape and semantics |
| --- | --- |
| `q`, `gate` | BF16 `[N, 16, 256]`. Queries after QK normalization and RoPE, gate logits before sigmoid |
| `block_ids` | int32 `[N, 512]`. Unique request-local IDs in [selection order](qsa_block_select.md), padded with -1 |
| `query_positions` | int32 `[N]`. Zero-based positions within each request, -1 for padding |

Both paths visit the selected four-token blocks in column order, then the visible
tokens of the partial block. They return BF16 output `[N, 16, 256]` and non-differentiable
FP32 log-sum-exp `[N, 16]` (natural log). Padding rows return zero and −∞.

## Packed training and prefill

`qwen4_qsa_sparse_attention` reads BF16 `k` and `v` of shape `[T, 2, 256]`.
Each entry in the int32 vector `seq_starts` of length `N` points to the first KV
token of a request. Different requests must occupy disjoint token ranges.
Active queries must have unique packed positions (`seq_starts + query_positions`).
Backward computes dQ, dK, dV and dGate. Each selected four-token KV block has one
writer per KV head. It reduces query tiles in packed position order and masks the
tail at each query's visible end. Unselected tokens receive zero gradients.

## Paged decode

`qwen4_qsa_paged_decode` reads dequantized BF16 `k_pages` and `v_pages` of shape
`[P, S, 2, 256]`, where the page size `S` is a multiple of four. For token `t` of
query `i`, the physical page is `page_table[request_ids[i], t // S]`. The table is
int32 `[requests, logical_pages]` and `request_ids` is int32 `[N]`. A missing page
for any selected block or the partial block raises `ValueError`.
Validation synchronizes one CUDA scalar, so decode requires eager execution.

## Numerical contract

Packed and paged forward use the same schedule for each row. For up to 64
visible selected tokens, they sum QK products in FP64 and convert the result
to FP32 before scaling and softmax. Longer rows share KV across eight query
heads, reduce four 64-channel QK products in a fixed tree, and compute the
weighted value sum in FP32. Two contiguous ranges of 16-token tiles compute
partial softmax statistics and numerators. A fixed merge rescales both ranges
to the same maximum before normalization.

Attention rounds to BF16 before multiplication by the FP32 sigmoid, then rounds
to BF16 again. Backward matrix products with softmax weights or score gradients
use three BF16 terms obtained by successive residual rounding.
Backward uses the unrounded attention for the softmax derivative. Bitwise parity
requires identical queries, gate logits, positions, block order and
[dequantized K/V](nvfp4_kv_quant.md).

## Benchmark

```bash
python -m benchmarks.operators.attention.benchmark_qsa_sparse_attention --context 4099 --chunk 256 --compare
```

The benchmark checks the last query of each request against paged decode, then reports
median wall time, queries per second and peak additional CUDA allocation. Timings include
device synchronization and page validation. Block selection and cache setup run before timing.
`--compare` also checks outputs and gradients against grouped PyTorch eager attention
and times the eager prefill and training paths.
