# DSA exact top-k selection contract

This contract covers [RFC #924][rfc] work item 16 (`dsa_topk_exact`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. The ablation counterpart
(native vs strict selection) and the performance evidence are produced by
`benchmarks/benchmark_kimi_k31_dsa_topk.py` into `docs/assets/validation/kimi-k31-dsa-topk/`.
It qualifies the single-GPU CUDA path (H100, sm_90). It does not cover ROCm, multi-GPU TP/CP
execution, or a vLLM/Megatron adapter.

## Why a fixed tie rule

The K3.1 indexer scores every visible key as `sum_h relu(q_h . k) * w_h` and keeps the top 2048
per query. `relu` makes exact-zero scores common, so ties at the top-k cutoff are the rule, not
the exception. `torch.topk` leaves tie order unspecified, and the NeMo reference
(`KimiDSAIndexer.select`) calls it on 2048-query chunks, while a rollout engine selects one row
per decode token. The rollout engine we match (vLLM `ds4_bi` batch-invariant selector) breaks
ties toward the **larger** index, whereas `torch.topk` on this stack (torch 2.9.1, H100) picks the
**smaller** one, so a trainer using `torch.topk` trains on a different key set than the one the
rollout sampled from, for most queries with more than 2048 visible keys (see the benchmark).

## Contract

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.dsa_topk.DSATopKContract` | `top_k` in (0, 2048], `tie_rule="larger_index"`, profile `dsa-topk-stable-v1`; `validate()` |
| `kimi_k31_dsa_topk_contract(text_config)` | Builds it from the pinned `dsa_config` (`index_topk=2048`); rejects `index_topk_freq != 1` |
| `rl_engine.ops.attention.dsa_topk.dsa_topk_select` | FP32 `scores [R, W]` + per-row `[row_start, row_end)` -> int32 `[R, top_k]` local indices |
| `packed_causal_ranges`, `dsa_topk_prefill` | Causal document ranges from `cu_seqlens`, with optional query shard `[query_start, query_end)` |
| `dsa_topk_decode` | One query row per sequence over its history `[0, context_len)` |
| `to_global_indices`, `sort_indices_ascending` | Local -> global key index (`-1` kept); optional position-order output |

Selection rule. Row `r` ranks the columns `[row_starts[r], row_ends[r])`. A candidate's id is its
request-local index `column - row_starts[r]`. Candidates are ordered by the unique key
`(ordered_bits(score), local_index)` descending, so higher score first and, on equal score bits,
the larger local index first. `ordered_bits` is a total order on FP32 bit patterns: `-0.0` ranks
just below `+0.0`; positive NaN ranks above `+inf` and negative NaN below `-inf`. The output is the
first `min(top_k, n_visible)` keys in this order, then `-1`. With at most `top_k` visible keys all
of them are selected.

Masking is expressed by the row range, never by writing `-inf` into the scores. A `-inf` inside a
range is an ordinary (lowest) candidate; the NeMo reference drops non-finite picks, so callers
must not rely on `-inf` masking. Output order is rank order (score descending); NeMo's
short-sequence path emits positions ascending, so use `sort_indices_ascending` when position
order is required.

Packed varlen. Query `i` of the sequence starting at `s` sees keys `[s, i]` (itself included).
Score columns are packed global key positions. Local indices are in-sequence positions;
`to_global_indices` adds the sequence start. Invalid inputs fail closed with `ValueError`: shape,
dtype and device, `top_k`, `cu_seqlens`, and rows not satisfying `0 <= start <= end <= W`
(`check_ranges=False` skips the last, which needs a device sync).

## Reuse statement

No new kernel was written. Selection dispatches to the existing CUDA
`csrc/cuda/topk/stable_topk.cu` through
`rl_engine.kernels.ops.cuda.topk.stable_topk_per_row_cuda`, which is byte-equal to the PyTorch
golden `rl_engine.kernels.ops.pytorch.topk.stable_topk_per_row` and to the ordering of vLLM's
`ds4_bi.top_k_per_row_prefill` (`ISEEKYAN/vllm@1a6542c`), the selector used for both prefill and
decode under `VLLM_BATCH_INVARIANT=1`. This item adds the K3.1 contract, packed-varlen ranges,
index mapping, decode entry, tests, ablation and benchmark. `impl="golden"` runs the reference.

The kernel is exact: the key is unique, so the launch shape (`threads` 256/512/1024) changes only
speed, never bytes (tested). The output of a row does not depend on other rows, the row's offset
in a packed buffer, or the grid, so it is batch-invariant by construction.

## Kernel change and performance

No new kernel, but `csrc/cuda/topk/stable_topk.cu` got two byte-preserving speed changes, found
by profiling the K3.1 shapes (H100, shared GPU, medians of CUDA-event timing):

1. **Plain shared atomics for the histogram** instead of the warp-aggregated
   `__match_any_sync` version. `match_any` dominated every pass over a long row.
2. **A 22-bit split pass** when the 11-bit bucket of the k-th key holds more than 2048 keys
   (rows around 128K and longer), replacing three extra global passes plus a tie search, and
   skipping index radix digits that are zero for short rows.

Before / after for `stable_topk`, decode, relu-tie scores (us; `torch.topk` in the last column):

| rows x width | before | after | torch.topk |
| --- | --- | --- | --- |
| 1 x 8K | 38 | 32 | 65 |
| 1 x 32K | 68 | 53 | 86 |
| 1 x 64K | 98 | 72 | 90 |
| 1 x 128K | 500 | 120 | 100 |
| 128 x 128K | 517 | 150 | 320 |
| 4096 x 8K | 498 | 459 | n/a |

Byte equality is unchanged: 224 randomized CUDA-vs-golden cases (8 score families including
ties, all-zero and shared-22-bit rows; widths 2049 to 1M; `threads` 0/256/512/1024; top_k 1, 17,
1000, 2048) plus the existing `tests/ops/topk` suites all pass; the wide-row cases are part of
`test_dsa_topk_k31.py`. The wrapper picks 512 threads for up to one row per SM with width below
32K (about 6% faster) and otherwise the kernel default.

Bound: the kernel runs one block per row and 2-3 passes over it, so it is limited by latency
and multi-pass overhead, not bandwidth. Against compulsory HBM traffic it reaches 0.1% (N=1) to
about 15% (N=128, 64K-128K) of the measured copy roof; `dsa-topk-roofline.png` and `summary.md`
have the full table. The remaining gain is a multi-block-per-row kernel for few-row decode, which
needs global scratch and cross-block synchronisation and was not attempted. `torch.topk` is still
faster than `stable_topk` for 1-8 rows at 128K and ties it on a 4096-row prefill; `stable_topk` is
1.2-4x faster in the other measured shapes
and is the only one with a defined tie rule.

## Guarantees

- Bitwise equal to the golden for any scores, including ties, all-equal rows, `+-0`, `+-inf`, NaN.
- A prefill row and a decode call for the same token give identical indices in identical order,
  for any padded width.
- Batch invariance: adding or removing neighbouring sequences, or reordering rows, does not change
  a row's output.
- Run-to-run determinism.
- A context-parallel query shard `[query_start, query_end)` produces the same global indices as the
  unsharded run, because ranges depend only on the query's own sequence.
- The decode hot path (`out=`, `zero_starts=`, `check_ranges=False`) allocates, copies and syncs
  nothing and is CUDA-graph capturable (tested, with changing `context_lens` on replay).

## Not claimed

- Bitwise equality of the *scores*. The scores come from the indexer GEMMs; this contract starts
  from FP32 scores and guarantees identical selection from identical scores.
- Equality to `torch.topk` or to cuDNN's indexer top-k order. They differ on ties by design.
- `index_skip_topk_offset` (1 in the pinned config): the NeMo reference model and config only
  store it and never read it, so it is out of scope here.
- Multi-GPU TP/CP. Only the single-GPU index mapping (a query shard with a global key offset must
  give the same global indices) is qualified; multi-GPU qualification is out of scope.

## Tests

| File | Device |
| --- | --- |
| `tests/contracts/operators/test_dsa_topk_contract.py` | CPU (contract, ranges, golden prefill/decode parity, CP mapping, validation) |
| `tests/ops/attention/test_dsa_topk_k31.py` | GPU (`ws1`, `cuda_only`) |

The GPU tests check CUDA against the golden and an independent sort oracle on random, relu-tie,
few-value, all-zero and all-equal scores; rows with fewer than 2048 visible keys; smaller `top_k`;
single sequences of 4096 and 8192 tokens (more than 2048 valid keys); packed multi-document
batches; prefill vs token-by-token and batched decode; neighbours added or removed and reordered
rows; CP query shards; NaN/inf policy; run-to-run determinism; launch-shape invariance; CUDA graph
capture; and fail-closed inputs.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
