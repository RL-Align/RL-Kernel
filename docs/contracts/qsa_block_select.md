# QSA block selection contract (QW4-23)

This contract covers the selection half of [RFC #923][rfc] work item **QW4-23**
(`qwen4_qsa_block_select_replay`) for `Qwen/Qwen4-35B-A3B`. Selection export and replay between
rollout and training follow in a separate PR. The CUDA path is tested on an RTX 4090 (SM89);
ROCm and the indexer score kernel itself (QW4-22) are not covered.

## Why the tie rule matters

Qwen4 QSA layers compress every 4 tokens into one block, score the blocks with
`sum_h relu(q_h · k_block)` (4 query heads, 1 key head, `head_dim = 128`), and attend to the
**512 best complete blocks** (2048 tokens) plus the query's **open block** (0 to 3 tokens): at
most 2051 tokens. Because of the `relu`, many scores are exactly zero, and tie groups often
straddle the 512th place. `torch.topk` (VeOmni) and vLLM's selectors (`gvr2`,
`cooperative_topk`, `persistent_topk`) do not promise the same order inside a tie, so training
and rollout can attend to different blocks from identical scores.

Both sides get the same blocks when they select through the existing `stable_topk` kernel,
whose order is total: higher score bits first, and equal bits keep the **larger** block ID.

## Contract

`qwen4_qsa_block_select_contract(config)` reads `indexer_budget = 2048` and
`indexer_compress_ratio = 4` from the HF `config.json` (or its `text_config`), giving
`block_topk = 512` and `selection_width = 512 * 4 + 4 - 1 = 2051`, the width of vLLM's
`qsa_selection_width` (vllm-project/vllm#71659, `90d317c0`).

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.qsa_block_select.QSABlockSelectContract` | `block_topk`, `compress_ratio`, `selection_width` |
| `rl_engine.ops.attention.qsa_block_select.qsa_select_blocks` | Request-local scores `[N, W]` + query positions -> `int32 [N, 512]` block IDs in `stable_topk` order, `-1` padded; fails closed on undersized `W`, CUDA-graph capturable with host `max_position` (or `check_width=False`) |
| `qsa_packed_causal_block_ranges` | Per-query block ranges, positions and document starts of a packed batch from CPU `cu_seqlens`, optionally for one query shard `[query_start, query_end)` |
| `qsa_select_blocks_packed` | Packed scores `[Q, W]` + those ranges -> `int32 [Q, 512]` document-local block IDs in `stable_topk` order, `-1` padded |
| `expand_qsa_selected_tokens` | Ordered block IDs -> `int32 [Q, 2051]` token indices preserving column order verbatim, matching vLLM's `qsa_selected_tokens` |

### Visible blocks and the open block

For a query at position `p` inside its document (`seq_len = p + 1`; `-1` marks padding):

- It can select from complete blocks `[0, seq_len // 4)` of its own document. Masking is a row
  range, never a `-inf` score.
- Its open block holds tokens `[4 * (seq_len // 4), p]`, that is `seq_len % 4` tokens, and is
  always kept.
- The expanded row lists the selected blocks' tokens in the exact column order supplied in
  `block_ids`, then the open block's tokens in ascending position order, then `-1`. When
  `seq_len <= 2048`, the row covers every token `[0, p]`.

### Selection order

Order is part of the result: sparse attention that accumulates in column order is only bitwise
reproducible when both sides iterate over the same block order, not merely the same block set.
This contract **preserves the producer's emitted column order** across the selection -> expansion ->
attention boundary rather than canonicalizing by sorting block IDs ascending in QW4-24:

- **Consumers (`expand_qsa_selected_tokens`, QW4-24)** accept any valid ordered sequence of block
  IDs (valid entries first, `-1` padded) and expand/attend to them in that exact column order,
  without assuming descending-score ("best-first") order.
- **Replay (QW4-23 follow-up)** records and replays the rollout's exact emitted column order so
  training matches native vLLM selectors (`gvr2`, `cooperative_topk`, `persistent_topk`) bitwise;
  vLLM's `qsa_selected_tokens` and Triton QSA attention (`ops/qsa.py`, `ops/qsa_fp8.py`) already
  consume `block_indices` in emitted order without an extra sort, so sorting ascending only in
  QW4-24 would break replay parity unless vLLM also added a sort.
- **`stable_topk` producers (`qsa_select_blocks`, `qsa_select_blocks_packed`)** emit
  `(ordered_bits(score), local_block_id)` descending as one deterministic order when both sides run
  `stable_topk`, including `+0.0 > -0.0`. That ordering is a producer property of `stable_topk`,
  not an invariant downstream consumers may rely on.

### Score layouts

The indexer (QW4-22) may write its scores in either layout:

- **Request-local** (`qsa_select_blocks`): row `r` holds the blocks of its own request from
  column 0, as vLLM lays out both prefill and decode. `W` must cover `(p + 1) // 4` blocks for
  every row. By default (`max_position=None, check_width=None`), `qsa_select_blocks` validates `W`
  against `query_positions` on both `impl="cuda"` and `impl="golden"` (free on CPU; one scalar
  host sync on CUDA) so undersized `W` fails closed instead of silently clamping. For CUDA graph
  capture or zero-sync hot paths, pass a host `max_position` (checked on the host with no device
  sync, mirroring `qsa_select_blocks_packed`) or `check_width=False`; pass `check_width=True` to
  force per-row checking even when `max_position` is provided. Positions can be absolute, so
  chunked prefill and cached prefixes work.
- **Packed** (`qsa_select_blocks_packed`): the blocks of every document side by side in
  `cu_seqlens` order, as DeepGEMM's MQA logits give them for DSv4. `W` must cover all blocks of
  the batch, which is checked on the host with no device sync. Every document starts at position 0.

`PackedQSABlockRanges.query_positions` and `seq_starts` serve both layouts; `seq_starts` turns
document-local token indices into packed ones.

### Reuse

No new CUDA kernel. Selection calls `rl_engine.kernels.ops.cuda.topk.stable_topk_per_row_cuda`
(`csrc/cuda/topk/stable_topk.cu`), which writes the same bytes as the PyTorch golden
`rl_engine.kernels.ops.pytorch.topk.stable_topk_per_row` (`impl="golden"`).
`qsa_select_blocks_packed` never synchronizes with the host; `qsa_select_blocks` avoids host sync
when called with a host `max_position` or `check_width=False`.

The expansion is a plain PyTorch reference that materializes `[Q, 2051]` int32; a sparse
attention kernel can instead expand block IDs on the fly with the arithmetic of vLLM's
`qsa_selected_tokens` Triton helper. `scripts/check_qsa_selected_tokens_vllm_parity.py` compares
`expand_qsa_selected_tokens` and `selection_width` directly against the unmodified vLLM
`qsa_indexer.py` source at commit `90d317c0`. Invalid input never yields a future or wrapped token:
block IDs the query cannot see yet, and rows whose document would run past `INT32_MAX`, become `-1`.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/923
