# Chunked strict top-k (`stable_topk_merge`, RFC #924 item 61)

Top-2048 selection for the Kimi-K3.1 sparse attention over very long histories. The key axis is
split into chunks, `stable_topk` runs on each chunk, and `stable_topk_merge` merges the candidate
lists. The score matrix never has to exist as a whole, and the indices are byte-identical to
one-shot `stable_topk`.

## Kernel

Implemented in `csrc/cuda/topk/stable_topk_merge.cu`, wrapped by
`rl_engine.kernels.ops.cuda.topk.stable_topk_merge` (`stable_topk_merge_cuda`,
`stable_topk_merge_step_out`) and `rl_engine.ops.attention.dsa_topk_long.dsa_topk_select_chunked`,
with PyTorch golden `rl_engine.kernels.ops.pytorch.topk.stable_topk_merge`.

### Numerical & ordering contract
- Matches `stable_topk`'s total order on `(score, index)` bit-for-bit:
  `E = (ordered_bits(score) << 32) | (index + 1)`, sorted descending (`-0.0` just below `+0.0`,
  NaNs ordered by sign bit, `-inf` an ordinary finite-order value, equal raw score bits break ties
  to the **larger** index; padding key `0` maps to `-1`).
- Because the global top-`k` is a subset of the union of per-chunk top-`k` lists and `E` is unique
  per element, merging per-chunk `stable_topk` outputs is **byte-identical** to one-shot
  `stable_topk` over the full row, independent of `chunk_keys`.
- Two entry points:
  1. `stable_topk_merge_out(cand_scores, cand_idx, out, top_k)`: folds `[R, N_lists, top_k]`
     sorted candidate lists in one block per row via bitonic top-`S` merge (`S = nextpow2(top_k)`),
     skipping any list whose head key is below `acc[top_k - 1]`.
  2. `stable_topk_merge_step_out(tile, local, lo, shift, acc, out, top_k, first, finalize)`:
     streaming step that reads the chunk's `stable_topk` output directly against the `[R, chunk_keys]`
     score tile into a persistent `[R, top_k]` int64 accumulator — no candidate score buffer is
     materialized, keeping memory `O(R * (chunk_keys + top_k))`.
- **Fail closed:** invalid `top_k` (`<= 0` or `> 2048`), shape/dtype/device mismatches, bad chunk
  sizes, out-of-range row bounds, or unknown `impl` raise `ValueError`/`TypeError`.

## Measured results (NVIDIA H20 96GB)

- **Same indices:** over 2,048 to 1,048,576 keys, one-shot `stable_topk`, the PyTorch golden and the
  chunked and streaming CUDA paths are byte-identical, for score plateaus with many ties and for
  dense scores. `torch.topk` breaks ties to the smaller index and fails on every plateau case.
- **Memory:** a prefill chunk of 256 rows over 1M keys (`key_chunk = 262,144`) takes 14.62 ms
  streamed against 14.15 ms in one shot (+3.3%), and the peak GPU allocation drops from 1026 MB to
  521 MB.
- **Merge kernel (`K = 2048`):** 0.163 ms against 2.665 ms for the golden at `256 x 16` lists
  (16.4x), and 0.536 ms against 9.346 ms at `1024 x 16` (17.4x).

Tests: `tests/ops/topk/test_stable_topk_merge.py`.
