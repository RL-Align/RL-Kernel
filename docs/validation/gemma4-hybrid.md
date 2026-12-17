# Gemma 4 hybrid attention diagnostics

These two [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415)
probes use the [existing overlay](gemma4-ablation.md). They replay one
text query at the end of an unpadded sequence on CPU, CUDA or ROCm.
Use zero-based positions and layer indices from the pinned Gemma 4 manifest.
The [reference model](https://github.com/huggingface/transformers/blob/4626421dc6b741a329300682a6408246ee465490/src/transformers/models/gemma4/modeling_gemma4.py#L1068-L1163)
uses unit attention scale. Supply Q and K after normalization and RoPE and V
after its own normalization. Raw K=V sharing in a full layer does not imply
equal cached K and V.

| Layer family | Tail Q | Complete K and V including the tail | Active text keys |
| --- | --- | --- | --- |
| Sliding | `[32, 256]` | `[T, 16, 256]` | Last min(T, 1024) |
| Full | `[32, 512]` | `[T, 4, 512]` | All T |

All three tensors must be finite and share a device and dtype (BF16, FP16 or
FP32). Pass `captured_layer_index` from the original capture to detect a
different layer with the same geometry. Otherwise the caller vouches for its
identity. Use a complete prefix starting at zero, before any window eviction.

```python
import torch

from rl_engine.validation.ablation.gemma4_hybrid import (
    run_hybrid_kv_cache_ablation,
    run_hybrid_layer_type_ablation,
)

q = torch.zeros(32, 256)
k = torch.zeros(1025, 16, 256)
v = torch.zeros_like(k)
v[0, :, 0] = 1
layer = run_hybrid_layer_type_ablation(q, k, v, layer_index=4, captured_layer_index=4)
assert layer["arms"]["wrong_layer_geometry"]["rejected"]
assert layer["arms"]["sliding_vs_full_attention"]["mismatches"]["allowed"] == 1

cache = run_hybrid_kv_cache_ablation(q, k, v, layer_index=4, prefill_chunk_size=257)
assert cache["arms"]["cache_prefill_decode_tail"]["control_passed"]
assert cache["arms"]["sliding_vs_full_cache_layout"]["first_drift"] == "position"
```

## Reading the report

- **A4** rejects a foreign layer or incompatible Q/K/V geometry before
  scoring. The injected opposite geometry uses the same shape check. There
  is no numerical score between different head geometries.
- **A3** switches only the visible text prefix. Both policies use the same
  grouped query scores, KV ownership, reduction length and values. The
  report counts changed key positions once, then FP32 LSE and output elements.
- **C2** requires at least one prefill token and one decode token. The
  repository's `StatefulKVCache` receives the prefix in one write by default,
  or in chunks of `prefill_chunk_size`, followed by the last token. Compare the
  aligned active positions, K, V, LSE and output with the direct tail. A false
  `control_passed` invalidates the replay for attribution.
- **A5** materializes the active cache in a local fixture. Sliding uses
  absolute positions modulo 1024 and full uses linear storage. Read the
  same storage with the opposite addressing rule. After a wrap a linear
  reader can rotate a sliding suffix, while a ring reader can alias old
  full-cache slots. Even identical K/V contents can hide a position error.
- **A7** compares two independent changes with the original active keys.
  One doubles `block_size` (default 128). The other merges the original
  blocks in reverse order, leaving a short final block intact. Each block
  contributes a maximum, an exponential sum and a weighted value sum.
  Merging rescales both sums to the new maximum. A diagnostic may show zero
  bit differences.

This is a PyTorch single-device diagnostic. The active layout is a synthetic
reader/writer experiment. Production page allocation, serving integration,
multimodal spans, distributed Split-KV and full-model parity remain outside
this check. Memory scales with the complete prefix and its cache copies.

```bash
python -m pytest -v -rs tests/validation/ablation/test_gemma4_hybrid.py
```

Look for actual passes tagged `[cuda...]` or `[rocm...]` on the target device.
