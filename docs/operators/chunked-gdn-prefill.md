# Chunked GDN prefill

[Task 24 of RFC #642](https://github.com/RL-Align/RL-Kernel/issues/642) starts
with a PyTorch fallback for post-convolution packed QKV. It uses the
[task 20 profile](https://github.com/RL-Align/RL-Kernel/pull/660) and runs
the same recurrent step for each valid token. The chunk size sets the
checkpoint interval. It never changes the state rounding interval.

```python
from rl_engine.ops.linear_attn.chunked_prefill import chunked_gdn_prefill

result = chunked_gdn_prefill(
    mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens,
    contract=contract, chunk_size=64, valid_lengths=(5, 0, 3),
    checkpoint_chunks=True,
)
```

For CPU offsets `[0, 6, 8, 12]`, the example consumes rows 0 through 4
and 8 through 10. Rows 5, 6, 7 and 11 stay zero even with NaN padding.
Each sequence selects a distinct slot, including slot zero. Empty sequences
and unrelated bank slots retain their previous values. The caller can pass
`result.state` to the next partition with no cast or detach.

The input uses logical Q, K, V sections after causal convolution. The caller
owns projection, convolution history and cross-rank transport. Internally a
single-slot call avoids copying the entire paged bank for every token. State
is written back to a fresh bank once. With checkpointing, backward replays
the recurrent steps within each chunk.

This fallback still runs a serial recurrence with host-side validation.
Chunk-parallel acceleration, multi-node qualification and end-to-end
performance measurements remain open.

```bash
python -m pytest -q tests/ops/linear_attn/test_chunked_prefill.py
```
