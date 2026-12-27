# Wan FA4 Attention

## Summary

Non-causal self-attention and text cross-attention for Wan 2.1/2.2 DiT blocks
(RFC #1352 row 12). Wan uses MHA with `H ∈ {12, 24}`, `head_dim = 128`, BF16
Q/K/V, `softmax_scale = 1/sqrt(128)`, and no mask or dropout. Q/K RMSNorm and
RoPE are applied before this operator and are owned by other rows; this page
covers the attention arithmetic and its strict execution contract only.

The wrapper executes the shared `StrictFlashAttention4Core` (FA4 CuTe,
`num_splits = 1`, `deterministic = True`, FP32 accumulation, final-write
downcast) and validates the result provenance before returning any tensor.
There is no SDPA or materializing-reference fallback.

## Entry Point

```python
from rl_engine.backends.cuda.model_specific.wan.fa4_attention import (
    WanAttentionFA4,
    attention,
    forward_with_lse,
    readback,
)

wrapper = WanAttentionFA4()
out = wrapper(q, k, v)                       # BF16 [B, Sq, H, 128]
result = wrapper.forward_with_lse(q, k, v)   # out + FP32 [B, H, Sq] LSE
info = wrapper.readback()                    # static strict configuration
```

Module-level `attention`, `forward_with_lse`, and `readback` lazily create one
default `WanAttentionFA4` instance.

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| CUDA | `WanAttentionFA4` → `StrictFlashAttention4Core` | `flash_attn.cute.interface.flash_attn_func` or `vllm.vllm_flash_attn.cute.interface.flash_attn_func` | Strict production path |
| ROCm | — | — | Out of scope for this row (row 31 re-certifies on AITER/CK) |
| PyTorch fallback | — | — | None; missing FA4 raises `StrictFlashAttentionUnavailable` |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `q` | `[B, Sq, H, 128]` | BF16, CUDA | `B ≥ 1`, `Sq ≥ 1`, `H ∈ {12, 24}`, contiguous or strided (wrapper calls `.contiguous()`) |
| `k` | `[B, Skv, H, 128]` | BF16, CUDA | Same batch/heads/head_dim as `q`; `Skv ≥ 1`; may equal or differ from `Sq` |
| `v` | `[B, Skv, H, 128]` | BF16, CUDA | Same shape/dtype/device as `k` |
| `out` | `[B, Sq, H, 128]` | BF16, CUDA | Differentiable; matches `q` shape/dtype/device |
| `lse` | `[B, H, Sq]` | FP32, CUDA | Returned by `forward_with_lse`; non-differentiable |

Fixed semantics: `causal = False`, MHA (`Hq = Hkv = H`), `scale = 1/sqrt(128)`,
`pack_gqa = False`, `return_lse = True`, `num_splits = 1`,
`deterministic_backward = True`, `split_kv` disabled.

## Dispatch Behavior

Fail-closed validation happens before any kernel launch and again on the
returned provenance:

- Requesting `SplitKVSpec.fixed(...)` or `SplitKVSpec.auto()` raises
  `ValueError`; `split_kv=None` is normalized to `SplitKVSpec.disabled()`.
- Either `WanAttentionFA4(deterministic=...)` with a value other than `True`
  or a mutated core control (`num_splits != 1`, `deterministic_backward is not
  True`, Split-KV enabled, fallback/reference-only set) is rejected.
- The returned provenance must report the production core/schedule/backend,
  disabled Split-KV with a single `[[0, Skv]]` boundary, FP32 accumulation,
  final-write downcast, and no fallback/reference-only markers.
- Missing FA4 CuTe packages or API signatures raise
  `StrictFlashAttentionUnavailable`; no alternative kernel is selected.
- Inputs with other head counts (such as 40-head 14B models), non-BF16 dtypes,
  GQA, masks, or non-CUDA tensors are rejected with `ValueError`.

## Accuracy

Black-box accuracy uses the WS1 `attention` tolerance rows from
`rl_engine/contracts/profiles/precision/ws1.json` through
`resolve_tolerance` (BF16 `atol = 5e-2`, `rtol = 2e-2` for forward and gradient
judgments, checked independently for `out`, `dQ`, `dK`, and `dV`). Inputs and
upstream gradients are generated in FP32 with a per-shape seed, RMS-calibrated
so the FP32 reference `out/dQ/dK/dV` RMS is near 1, and only then cast to BF16
so candidate and reference see the same quantized values.

The 32,760-token checks use the query-chunked FP32 reference in
`rl_engine/validation/operators/wan_attention_fa4.py` (`chunk_size = 256`),
which is first cross-checked against `NativeAttentionOp.forward_fp32` at FP32
attention tolerance on self and `Sq != Skv` shapes.

Determinism is checked by raw-bit (`uint8` view) comparison of `out`, `dQ`,
`dK`, and `dV`: exact repeats (forward-only and forward+backward, same and new
wrapper instances, and `no_grad` vs grad forward) and alone-vs-batch equality
for per-sample independent K/V rows, including batch permutations. Shared K/V
leaf gradients are handled separately because `dK/dV` then sum across the
batch.

The bitwise and timing claims are only valid for the GPU architecture, driver,
PyTorch/CUDA, and FA4 package version actually recorded in the qualification
JSON. CUDA and ROCm conclusions are independent.

## Performance Notes

The mandatory GPU qualification command runs the six 32,760-token shapes
(`self` 12/24 heads; `cross` 12/24 heads × 512/1024 text tokens), each with
accuracy, exact repeats, alone-vs-batch, and timing/peak memory:

```bash
python benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify --json \
  --output artifacts/wan-attention-fa4/h20-results.json
```

Timing follows the RFC protocol: 5 warm-ups, 20 timed iterations per block,
3 alternating `forward-only` / `forward+backward` rounds, median of round
means, `torch.cuda.Event` timing around the wrapper call, and independent
`reset_peak_memory_stats()` blocks per mode.

## Tests

```bash
python -m pytest tests/ops/attention/test_wan_attention_fa4.py -q
python -m pytest tests/validation/operators/test_wan_attention_fa4_reference.py -q
python -m pytest tests/backends/cuda/test_flashinfer_pr7_attention.py -q
```

The CPU-only portions run contract, negative/provenance, fake-FA4, and
chunked-reference parity tests without a GPU. The accuracy/repeat/batch tests
and `--qualify` require CUDA and an installed FA4 CuTe package.

## Known Limitations

- Only Wan 2.1/2.2 12- and 24-head shapes are accepted; 14B 40-head models are
  out of scope (row 26/36).
- I2V image K/V cross-attention (row 37), Q/K RMSNorm (row 06), RoPE (row 05),
  and projections (row 07) are separate operators.
- ROCm/AITER/CK re-certification is owned by row 31.
- H20 timing/peak-memory evidence and bitwise claims must be produced by the
  `--qualify` command on the target GPU; this page does not predetermine those
  results.
