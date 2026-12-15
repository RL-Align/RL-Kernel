# DSA top-k train / rollout ablation (RFC #924 item 47, `ablation_dsa_topk`)

This item ablates the Kimi-K3.1 DSA selection path one factor at a time, with a fixed replay, using
the #230 taxonomy (`rl_engine/contracts/diagnostics/modules.py`, `attention_matrix.py`). It depends
on items 15-19 and #230. The strict selector it exercises is item 16
([dsa_topk.md](dsa_topk.md)). Evidence is produced by
`benchmarks/benchmark_kimi_k31_abl_dsa_topk.py` into
`docs/assets/validation/kimi-k31-abl-dsa-topk/` (PNGs, `summary.md`, `ablation.json`,
`perf.json`). It qualifies a single NVIDIA H20 (sm_90) with DeepGEMM
`vllm-project/DeepGEMM@e21c821`; it does not cover ROCm or multi-GPU CP.

## Stand-ins (items 15, 17, 18 are other people's work)

| Stage | Used here | Real operator |
| --- | --- | --- |
| Indexer scores, rollout | the repo's DeepGEMM FP8 MQA logits: `indexer_logits_prefill` (contiguous K) and `indexer_logits_decode` (paged cache) | item 15 |
| Indexer scores, training reference | BF16 `q`, `k` with an FP32 matmul and `sum_h relu(q_h . k) * w_h` | item 15 |
| K projection | `bf16(x @ Wk + bias)`, one-shot vs chunked | the model's K projection |
| Sparse attention | `reference_sparse_attention`: FP32, gathers the latent KV in the order of the indices, every reduction a fixed pairwise tree (`tree_sum`) | items 17, 18 |
| Selection | `stable_topk` through `dsa_topk_select` / `_prefill` / `_decode` | item 16 |

No indexer or attention operator is implemented by this item. The fixed-order reference attention
exists so that "downstream output" is a bitwise-checkable quantity: the tree sum depends on the
order of the gathered slots, but not on batch size, chunking or launch shape (tested).

## Method

Fixture (`build_fixture`): 32 heads x 128, top-k 2048, synthetic activations with the ReLU tie
structure of the real indexer: a share of keys is "relevant" (every head fires), the rest sit far
below zero on every head, so about 69% of the visible scores are exactly 0 and the 2048/2049 cutoff
is an exact tie for most queries with more than 2048 visible keys.

Two layouts, 8192 tokens each: `long` (one sequence) and `packed` (sequences of 3000, 1500, 2600
and 1092 tokens; one is shorter than top-k).

* **Training** is the packed causal prefill of whole sequences: DeepGEMM logits over all keys, then
  `dsa_topk_prefill`.
* **Rollout** processes each sequence as a request: the first 75% in chunked prefill (1536 queries,
  contiguous K slice), the last 25% token by token (one query, one sequence) from a shuffled
  paged FP8 cache, on the same tokens.

Each row changes one factor against the strict replay and reports, through the new locator
kernel: the share of queries whose top-2048 SET differs and whose ORDER differs; the **first
divergent token** (query position), and for it the first divergent rank and the key at that rank on
both sides; the first query whose set differs; the score gap at the 2048/2049 cutoff of the
flipped queries (0 = exact tie); and `max_abs` of the downstream sparse-attention output over all
queries.

| Row | Configuration | Required |
| --- | --- | --- |
| A0 | strict everywhere: FP8 logits, `stable_topk`, rank-order gather | indices bitwise equal, output bitwise 0 |
| A1 | indexer precision: rollout FP8 DeepGEMM vs training BF16/FP32 reference scores | drift signature |
| A2 | tie order: `torch.topk` (masked row) vs `stable_topk` on identical scores | drift signature |
| A3a | paged-cache decode vs contiguous prefill logits (and chunked vs full prefill) | report |
| A3b | prefix-cache hit (prefix K from the one-shot projection) vs recompute (chunked projection) | report |
| A4 | gather order: rank order vs `sort_indices_ascending` into the reference attention | drift signature (same set) |
| C0 | batch / row position: permuted query batches of sizes 1, 17, 333, 1500, rest; standalone sequences vs packed; attention chunking | bitwise 0 |
| C1 | CP query shards (`query_start/query_end`, uneven, arrival reversed) | bitwise 0 |
| C2 | run-to-run: repeat training and rollout; `stable_topk` threads 256/512/1024; repeat attention | bitwise 0 |

`check_row` encodes the required signature of each row; the benchmark and the tests use it, and
every row passes it. Axes and rows are declared in
`rl_engine/contracts/diagnostics/k31_dsa_topk.py` (a new module; `modules.py` is untouched).

## Results (H20, DeepGEMM e21c821, top-k 2048)

Set / order = share of ALL queries whose top-2048 set / sequence differs (the `long` layout has
6144 queries with more than 2048 visible keys, `packed` has 1504, the others select everything).
First divergence = (query position, rank, key A vs key B), A = training side.

`long` [8192]:

| Row | bitwise | set | order | first divergent token / rank / keys | first set-diff token | ties among flips | out max_abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | yes | 0 | 0 | - | - | - | 0 |
| A1 | no | 42.1% | 99.6% | 31 / 4 / 30 vs 17 | 2110 | 60% (n=3452) | 4.7e-2 |
| A2 | no | 56.8% | 88.4% | 1 / 0 / 1 vs 0 | 2048 | 100% (n=4652) | 1.8e-1 |
| A3a | yes | 0 | 0 | - | - | - | 0 |
| A3b | yes | 0 | 0 | - | - | - | 0 |
| A4 | no | 0 | 100.0% | 1 / 0 / 1 vs 0 | - | - | 3.6e-7 |
| C0, C1, C2 | yes | 0 | 0 | - | - | - | 0 |

`packed` [3000, 1500, 2600, 1092]:

| Row | bitwise | set | order | first divergent token / rank / keys | first set-diff token | ties among flips | out max_abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | yes | 0 | 0 | - | - | - | 0 |
| A1 | no | 2.2% | 98.2% | 31 / 4 / 30 vs 17 | 2110 | 100% (n=180) | 2.1e-2 |
| A2 | no | 18.4% | 100.0% | 1 / 0 / 1 vs 0 | 2048 | 100% (n=1504) | 1.8e-1 |
| A3a | yes | 0 | 0 | - | - | - | 0 |
| A3b | yes | 0 | 0 | - | - | - | 0 |
| A4 | no | 0 | 100.0% | 1 / 0 / 1 vs 0 | - | - | 3.6e-7 |
| C0, C1, C2 | yes | 0 | 0 | - | - | - | 0 |

Drift signatures:

* **A1 (precision)** reorders almost every row (the FP8 scores are different numbers) and flips the
  set of 42% of queries on one long sequence. Flips are mostly *not* exact ties in the reference
  scores: 40% of them have a positive gap (median 0, p90 1.04 in score units), because FP8 turns
  tiny positive BF16 scores into exact zeros and the zero group is then cut by the tie rule. On
  average 3.6 keys are swapped per flipped query (max 18). The output differs by up to 4.7e-2.
* **A2 (tie order)** flips the set of every selectable query whose cutoff is a tie
  (56.8% of all, 75.7% of the selectable queries on `long`, 100% on `packed`), 100% of the flips
  being exact ties; on average 526 keys are swapped per flipped query (max 1071 of 2048). Even the
  short rows (at most 2048 visible keys select everything) differ in ORDER from query 1 on, since
  `torch.topk` ranks equal scores by smaller index and `stable_topk` by larger index. The output
  differs by 0.18.
* **A4 (gather order)** keeps the set, changes the order of every row and, through the fixed-order
  FP32 reduction, the bits of the output (3.6e-7 max_abs, a few ulps). It is the cheapest
  drift to remove: use one gather order on both sides.
* **A3 (cache hit / miss)** is bitwise on this stack. Paged-cache decode logits equal the
  contiguous prefill logits for every entry of 2048 decoded tokens (0 mismatching entries, max_abs
  0), chunked prefill logits equal the full prefill logits, and the chunked bf16 K projection
  reproduces the one-shot projection bytes (0 of 4096 prefix rows differ), so a prefix-cache hit
  and a recompute select the same keys. This is a measured property of DeepGEMM e21c821 and
  cuBLAS here, not a guarantee: the row stays in the matrix as a gate, with the first divergence
  reported if it ever breaks (for example a different DeepGEMM build, a K projection that picks a
  split-K kernel for a chunk shape).
* **C0 / C1 / C2** and **A0** are bitwise 0 for indices and output, including DeepGEMM prefill vs
  decode and its batch size 1 vs 4096 queries.

## New CUDA kernel: first-divergence locator

`csrc/cuda/topk/topk_divergence.cu`, `topk_divergence_out`, wrapped by
`rl_engine.kernels.ops.cuda.topk.topk_divergence_cuda`, with the golden
`rl_engine.kernels.ops.pytorch.topk.topk_divergence`. It compares two int32 `[R, K]` index tensors
(`K <= 2048`, any negative value is padding) and returns per row `first_rank` (`-1` = equal),
`a_only` and `b_only` (entries of one row absent from the other, so the set difference), and over
all rows `summary = [first differing row, first row whose set differs, #differing rows, #rows with
a different set]`.

One block (256 threads) per row. Equal rows exit after a block-min reduction of the first differing
rank. Otherwise membership is tested with a shared-memory bitmap when the caller promises
`max_key < 2^18` (`max_key=` argument, as `fx.total - 1` in the harness), else with a CUB
block-radix sort of the other row and a binary search. A promised range that is broken makes the
affected keys count as absent (fails closed, no out-of-bounds access); `check_max_key=True`
verifies the promise. Everything is integer math, and the cross-row results are integer
`atomicMin` / `atomicAdd`, so the kernel is deterministic and byte-equal to the torch golden
(tests: -1 padding, rows shorter than 2048, identical rows, duplicates, non-contiguous inputs,
widths 1 to 2048, key spaces up to 2^31 - 2).

Timing on the H20 (median ms, `flock`ed, R rows x 2048):

| R | rows identical | order only (every row) | set differs (every row) | torch golden |
| --- | --- | --- | --- | --- |
| 1024 | 0.026 | 0.034 (bitmap) / 0.23 (sort) | 0.034 / 0.23 | 0.65 |
| 8192 | 0.075 | 0.125 / 1.60 | 0.126 / 1.61 | 4.18 |
| 32768 | 0.207 | 0.430 / 6.31 | 0.432 / 6.31 | 15.96 |

At R = 32768 it is 77x (identical rows) and 37x (every row differs, bitmap path) faster than the
torch reference; the sort path (full 32-bit keys) is 2.5x faster.

## Performance of the other kernels (H20)

Indexer logits (DeepGEMM, ms): contiguous prefill vs paged decode. With one query the paged
decode kernel is 4-43x faster (history 4K-64K: 0.010-0.014 ms vs 0.043-0.59 ms), at 4096
queries they tie (e.g. 8.28 vs 7.81 ms at 64K history). Decode batches here share one cache
(bounds memory), so batched decode benefits from L2 reuse. `stable_topk` vs `torch.topk`
(ms, `[Q, H]` scores with ReLU ties): 1.6-2.7x faster from 64 queries up, 1.9x / 2.4x / 1.15x at one query (4K / 16K /
 64K history), with a defined tie rule. Full tables are in `summary.md` and `perf.json`.

Roofline (compulsory HBM bytes; H20 4.0 TB/s, measured copy 3.35 TB/s; the FP8 tensor roof of
296 TFLOP/s is added locally in the benchmark because `roofline.py` has no FP8 row):

| kernel | % of roof |
| --- | --- |
| indexer logits prefill / decode, 4096 queries, 16K-64K history | 89-90% / 95% (FP8 tensor bound) |
| indexer logits prefill / decode, 64 queries, 16K | 19% / 69% |
| `stable_topk` / `torch.topk`, 4096 x 16K | 7.9% / 3.7% (memory bound, 9.5% / 4.4% of measured copy) |
| `stable_topk` / `torch.topk`, 1 x 64K | 0.1% / 0.1% (latency bound) |
| locator, 32768 rows identical | 64.8% (77% of measured copy roof) |
| locator, 32768 rows, set differs | 31.1% |
| locator torch golden | 0.8% |

## Reused vs written new

Reused unchanged: `stable_topk` and the item 16 API (`dsa_topk_select`, `dsa_topk_prefill`,
`dsa_topk_decode`, `packed_causal_ranges`, `to_global_indices`, `sort_indices_ascending`), the
DeepGEMM FP8 indexer logits (`indexer_logits_prefill`, `indexer_logits_decode`), the roofline
helpers in `benchmarks/common/roofline.py`, and the `ModuleDebugAxis` type.

New: the locator kernel, its binding (`topk_divergence_out`, registered right after
`stable_topk_per_row_out`) and golden; the harness `rl_engine/ops/attention/dsa_topk_ablation.py`
(fixture, FP8 quantization, BF16/FP32 reference scores, native `torch.topk` selector, paged cache
builder, chunked-prefill + decode rollout, fixed-order reference sparse attention, cutoff gaps,
row runners, `check_row`); the axes/rows module; tests; the benchmark.

## Tests

| File | Covers |
| --- | --- |
| `tests/ops/topk/test_topk_divergence.py` | locator CUDA vs torch golden: padding, short rows, identical rows, duplicates, widths, key spaces, `max_key` bitmap and sort paths, out-of-promise keys, fail-closed inputs |
| `tests/ops/attention/test_dsa_topk_ablation.py` | A0/C0/C1/C2 bitwise on a small fixture and a full-size one (8K tokens, top-2048), drift signature of A1/A2/A4, A3 report consistency, first-divergence fields, reference attention invariance, config / row / layout fail-closed, `check_row` on wrong signatures, DeepGEMM unavailable |
| `tests/contracts/test_k31_dsa_topk_axes.py` | axes and rows (CPU) |

The ablation tests skip with a reason when DeepGEMM, SM90 or the extension is missing. They need
the pinned DeepGEMM (`pip install -e ".[dsv4]"`) and `CUDA_HOME` pointing at a CUDA 12.8+ toolkit
for its JIT.

## Not claimed

* Item 15/17/18 numerics: the drift sizes of A1 and A4 are those of the stand-ins (a different
  indexer or attention kernel shifts `max_abs`, not the signatures).
* A3 bitwise equality beyond this DeepGEMM build, GPU and K projection shape.
* Multi-GPU TP/CP; ROCm.
* The fixture is synthetic: the share of zero scores and of ties at the cutoff follows the
  `relevant_frac` setting (0.3 here), not a measured K3.1 activation distribution.
