# Gemma 4 hybrid attention diagnostics

These two [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415)
probes use the [existing overlay](gemma4-ablation.md). They replay an
unpadded text prefix on CPU, CUDA or ROCm. See [comparing captures](gemma4-captures.md)
for shared options and capture metadata.
Use zero-based positions and layer indices from the pinned Gemma 4 manifest.
The [reference model](https://github.com/huggingface/transformers/blob/4626421dc6b741a329300682a6408246ee465490/src/transformers/models/gemma4/modeling_gemma4.py#L1068-L1163)
uses unit attention scale. Supply Q and K after normalization and RoPE and V
after its own normalization. Raw K=V sharing in a full layer does not imply
equal cached K and V.

| Layer family | Tail Q | Complete K and V including the tail | Active text keys |
| --- | --- | --- | --- |
| Sliding | `[32, 256]` | `[T, 16, 256]` | Last min(T, 1024) |
| Full | `[32, 512]` | `[T, 4, 512]` | All T |

For a local C2, pass the cache probe **all** T queries as `[T, 32, D]`.
All three tensors must be finite and share a device and dtype (BF16, FP16 or
FP32). Pass `captured_layer_index` from the original capture to detect a
different layer with the same geometry. Otherwise the caller vouches for its
identity. Use a complete prefix starting at zero, before any window eviction.

## Layer identity and visibility

```python
import torch
from rl_engine.validation.ablation.gemma4_hybrid import (
    run_hybrid_kv_cache_ablation as cache,
    run_hybrid_layer_type_ablation as layer,
)

tail = torch.zeros(32, 256)
keys = torch.zeros(1025, 16, 256)
values = torch.zeros_like(keys)
values[0, :, 0] = 1
result = layer(tail, keys, values, layer_index=4, captured_layer_index=4)
gate = result["arms"]["wrong_layer_geometry"]
assert gate["captured_layer_index"] == gate["requested_layer_index"]
assert result["arms"]["sliding_vs_full_attention"]["mismatches"]["allowed"] == 1
```

- **A4** `wrong_layer_geometry` reports the observed and expected head
  shapes and the two layer indices. An absent source index stays `None`.
  Invalid inputs raise before scoring, even when the gate report is omitted.
  Select only this name in `checks` to skip attention.
- **A3** `sliding_vs_full_attention` changes only the visible text prefix,
  keeping scores, KV ownership and reduction length fixed. For external
  comparison use `allowed` (boolean, T keys), `lse` (32 FP32 values)
  and/or `output` (FP32, same shape as the tail Q).

## Cache copy and the prefill/decode handoff

```python
copy = cache(tail, keys, values, layer_index=4, prefill_chunk_size=257)
assert copy["cache_copy"]["bitwise_equal"]
assert "cache_prefill_decode_tail" not in copy["arms"]
assert copy["arms"]["sliding_vs_full_cache_layout"]["first_drift"] == "position"

q = torch.zeros(7, 32, 256)
k, v = keys[:7], values[:7]
full = cache(q, k, v, layer_index=4, block_size=3, prefill_chunk_size=2)
handoff = full["arms"]["cache_prefill_decode_tail"]
assert handoff["prefill_queries"] == 7 and handoff["decode_queries"] == 1
assert handoff["control_passed"]
```

- **`cache_copy`** compares the same single query on direct and cached K/V.
  The repository's `StatefulKVCache` receives T−1 tokens in writes of up to
  `prefill_chunk_size` followed by a one-token append. Check `key`, `value`,
  `lse` and `output`. This control replaces the former tail-only C2 label.
- **C2** `cache_prefill_decode_tail` runs all queries together with a causal
  mask and the layer's sliding rule. It compares the last row to one decode
  query using the cache readback. The tail uses the same key block boundaries.
  `checks=["C2"]` requires all T queries or a saved C2 pair and selects both
  when both are present. The chunk setting controls cache writes only.
  Full prefill has quadratic compute cost. Prefer small prefixes for diagnosis.
- **A5** `sliding_vs_full_cache_layout` deliberately uses the wrong reader
  on a **hypothetical** local ring or linear layout. The position mismatch
  counts describe this fixture. They are not observations of a faulty
  RL-Kernel cache reader.
- **A7** `cache_block_plan` doubles `block_size` (default 128), while
  `cache_merge_order` merges the original blocks in reverse order. Use
  `checks=["cache_merge_order"]` to run just that experiment.

The FP32 reference disables TF32 and autocast locally. The prefill and
decode shapes may still select different reduction paths. Investigate
any failed control before attributing differences to a single intervention.

## External comparison and saved runs

The cache probe compares a runtime output with direct tail attention. Use
`positions` (active absolute int64 positions), `key`, `value` (active ordered
K/V rows), `lse` or `output`. Clone the original reference prefix before
any in-place cache update. Clone the returned K/V when capturing them.
A detached view still shares memory. The probe rejects overlapping byte
ranges between each runtime K/V tensor and its reference, including window
offsets. Disjoint regions of a shared allocation are accepted. For interleaved
views, use separate copies. Cloning after a write cannot recover old values.

Keep `layer_index` in saved records and use
the same field shapes as a local comparison. Here a local C1 example
compares the last row of a sample run alone and as part of a batch.

```python
def sample(batch_size):
    # Zero Q/K gives uniform weights over the seven visible keys.
    weights = torch.zeros(batch_size, 32, 7).softmax(-1)
    output = torch.bmm(weights, v[:, 0].expand(batch_size, -1, -1))
    return dict(replay_id="uniform", sample_id=0, position=6, layer_index=4,
                batch_size=batch_size, output=output[0].clone())

pair = {"alone": sample(1), "batch": sample(2)}
saved = cache(control_pairs={"C1": pair})
assert saved["control_pairs"]["C1"]["bitwise_equal"]
combined = cache(q, k, v, layer_index=4, runtime_outputs={"output": pair["alone"]["output"]},
                 control_pairs={"C1": pair})
assert combined["runtime_outputs"]["bitwise_equal"]
```

```bash
python -m pytest -q -rs tests/validation/ablation/test_gemma4_hybrid.py tests/validation/ablation/test_gemma4_replay.py
```
