# Local gated attention (Muse Glimmer)

RFC #501 F3 covers local attention with the sigmoid output gate. Use local F2
output as input. This implements the `attention_local` and `output_gate_local`
trace nodes. The 2048-token window includes the current token. See the
[numerical and eviction contract](../contracts/local-gated-attention.md).

```python
from rl_engine.ops.attention.local_gated_attention import (
    LocalKVCache,
    local_gated_attention,
    local_gated_attention_paged,
)

y = local_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend="cuda")
cache = LocalKVCache(device=q.device, backend="cuda", max_append=512)
with torch.no_grad():
    for start in range(0, q.shape[0], 512):  # one sequence
        rows = slice(start, start + 512)
        y_chunk = cache.append(q[rows], k[rows], v[rows], gate[rows])
```

Training uses packed Q [T,32,128], K/V [T,2,128], gate [T,4096] in BF16
and contiguous int32 cumulative offsets. Both strict backends (`cuda`,
`triton`) share the [global](global-gated-attention.md) layout, validation,
page writer and scheduling rules. Rebuild the extension when applying F3,
as forward and backward now take a local flag. The F4 API remains global.

Both local entry points accept only `layer_kind="sliding_attention"` (the default).
For external paged caches, `local_gated_attention_paged` takes the F4 paged
arguments. Leave `kv_origin` unset for untrimmed tables. If you trim a table,
pass the absolute post-append lengths in `seq_lens` and the absolute token
position of column zero in `kv_origin` (contiguous int32 `[B]` on the query
device). Replace any previously rebased lengths with absolute lengths.
For example, dropping 32 pages of 16 tokens gives an origin of 512.
The earliest new query must still have its entire window available.

Split decode bounds its partial buffers to five chunks even for an untrimmed
page table. Use inference tensors without gradients. The registry name
is `local_gated_attention`. CPU dispatch uses the eager reference.

Layers using the same untrimmed table can share a
[step snapshot](global-gated-attention.md#sharing-page-metadata-across-layers)
with global attention. For cropped tables, pass `kv_origin` at preparation
and call `local_gated_attention_paged` with `metadata=step`. Any snapshot
prepared with an explicit origin is restricted to local reads. Keep separate
snapshots for different layouts.

## Validation

```bash
python -m pytest -q tests/ops/attention/test_local_gated_attention.py tests/validation/operators/test_ws1_gtest_gpu.py
python -m tools.validation.operators.check_local_gated_attention --out runs/local-check
```

The second command traces both backends and benchmarks training, including
backward. SDPA uses a prebuilt dense boolean mask with GQA. Timings depend on
the selected SDPA backend and do not measure a specialized window kernel.

For long single-sequence training, the two FP32 dK/dV partial buffers share
a 1 GiB combined limit. Packed multi-sequence inputs retain the standard
full-size allocation. LocalKVCache reuses a cyclic page table and keeps
its length on the host. All live IDs are checked on raw calls or once when preparing a snapshot.
