# GLM-5.4 MLA Norms + Interleaved RoPE (RFC #1388 row 14)

## Summary

The MLA front end of one GLM-5.4 decoder layer visit: low-rank Q/KV
projections with full-latent RMSNorm, the 192 (nope) + 64 (RoPE) QK split,
GPT-J interleaved rotation at explicit positions, and a latent KV cache whose
reconstruction is bitwise identical to the direct call for matching shapes.
The DSA indexer
rotation is a deliberately separate entry point. This is the strict reference
path that candidate kernels are qualified against; there is no silent
fallback to a different kernel.

## Entry Point

```python
import torch
from rl_engine.models.glm_loop.config import GlmMlaConfig, GlmMlaWeights
from rl_engine.models.glm_loop.mla import (
    build_mla_kv_cache,
    mla_qkv_rope,
    reconstruct_mla_kv,
)

config = GlmMlaConfig()  # released GLM-5.4 values, asserted by tests
weights = GlmMlaWeights(
    q_a_proj=..., q_a_norm=..., q_b_proj=...,
    kv_a_proj=..., kv_a_norm=..., kv_b_proj=...,
)
hidden = torch.randn(8, config.hidden_size, dtype=torch.bfloat16, device="cuda")
positions = torch.arange(8, dtype=torch.long, device="cuda")

out = mla_qkv_rope(hidden, positions, weights, config)
# out.q_nope [8, 64, 192], out.q_rope [8, 64, 64], out.k_nope [8, 64, 192],
# out.k_rope [8, 1, 64] (shared), out.v [8, 64, 256]

cache = build_mla_kv_cache(hidden, positions, weights, config)  # latent form
rebuilt = reconstruct_mla_kv(cache, weights, config)            # bitwise equal
```

An expanded cache (`store_expanded=True`) snapshots the explicit table rows it
used and the `kv_b_proj` identity/version; in-place table updates or projection
updates invalidate the stored expansion and trigger recomputation.

Standalone rotations:

```python
from rl_engine.models.glm_loop.config import IndexerRoPEConfig
from rl_engine.models.glm_loop.rope import apply_indexer_rope, apply_interleaved_rope

q_rope = apply_interleaved_rope(q_rope_raw, positions, rope_dim=64,
                                theta=8_000_000.0)      # attention path
idx = apply_indexer_rope(x_idx, positions, IndexerRoPEConfig())  # DSA indexer
```

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| PyTorch strict reference | `rl_engine.models.glm_loop.mla` | — | Reference of record (this row) |
| CUDA | — | — | Qualified via rows 12/13 hooks, downstream integration |
| ROCm | — | — | Pending (RFC order: CUDA first, ROCm next) |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `hidden` | `[T, 6144]` | float | 2-D, same device as weights |
| `positions` | `[T]` | integer | non-negative, `< table max_len` |
| `q_a_proj` | `[2048, 6144]` | float | rows = Q LoRA rank |
| `q_a_norm` | `[2048]` | float | full latent width |
| `q_b_proj` | `[64*256, 2048]` | float | fused nope+rope rows |
| `kv_a_proj` | `[512+64, 6144]` | float | latent + k_rope rows |
| `kv_a_norm` | `[512]` | float | full latent width |
| `kv_b_proj` | `[64*(192+256), 512]` | float | fused nope+V rows |
| `cos_sin_cache` | `[max_len, 64]` | FP32 | optional; BF16 tables rejected; required beyond `max_position` |

Outputs: `q_nope [T,64,192]`, `q_rope [T,64,64]`, `k_nope [T,64,192]`,
`k_rope [T,1,64]`, `v [T,64,256]` plus the latent diagnostics
(`q_latent`, `q_norm`, `kv_latent`, `k_rope_raw`, `positions`).

## Dispatch Behavior

No registry dispatch: callers import the module directly. Invalid shapes,
devices, dtypes, positions and table types raise before any compute
(fail-closed). `out_dtype=torch.float32` exposes the value before the single
final rounding; BF16 input arithmetic and BF16 tables are contract
violations covered by negative controls.

## Accuracy

The test oracle is an independent FP64 CPU implementation
(`tests/models/glm_loop/test_mla_rope.py::_ref_mla_fp64`):

- GEMM and norm outputs: `2e-5 + 2e-5*|ref|` (worst measured ratio 0.166 on
  H100, 3 seeds at real shapes).
- Rope outputs: the oracle shares the module's FP32 table (the declared
  contract) and the rotation is compared with the envelope
  `2e-5 + 2e-5*|ref| + pos * 2^-22 * row_max(|ref|)`, bounding the FP32
  `inv_freq` divergence (up to 1.82 ULP between CPU and CUDA `pow` on 4/32
  pairs) whose angle error grows linearly with position (measured table
  deviation 4.5e-5 at pos 4,095, 1.56e-2 at the 1M config limit). The trig
  itself is correctly rounded on both platforms. Small-position rotation
  checks hold a tight 1e-5; same-shape cache/decode checks are bitwise
  candidate-vs-candidate, while the cross-batch packed-prefill vs cached-decode
  comparison uses FP32 tolerance (1e-5) because GEMM tiling may reorder rows.
- Backward of the rotation is the inverse rotation, checked against the FP64
  oracle.

## Performance Notes

Reference path only; not benchmarked. The latent cache stores `[T, 512] +
[T, 64]` per token instead of the expanded `[T, 64, 448]`.

## Tests

```bash
python -m pytest tests/models/test_glm54_mla_rope.py -q            # all
python -m pytest tests/models/test_glm54_mla_rope.py -q -m ws1     # CUDA real shapes
```

## Known Limitations

- PyTorch strict reference only; no CUDA kernel in this row.
- SM90 (H100) validated; ROCm pending.
- Vision (`mrope_section`), MTP and long-context paths out of scope.
- FP64 oracle runs on CPU by design (independence from the trig
  implementation under test).
