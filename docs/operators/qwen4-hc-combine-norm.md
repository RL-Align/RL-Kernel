# Qwen4 HC Combine and Grouped RMSNorm

QW4-12 applies a pending sublayer update to four residual streams and
normalizes each stream before the next Qwen4 sublayer.

```python
from rl_engine.models.qwen4.hc import hc_combine_norm

residual_next, normalized = hc_combine_norm(residual, pending, alpha, weight)
```

## Tensor and dispatch contract

| Tensor | Shape | Dtype |
| --- | --- | --- |
| Residual `R` | `[T, 4, H]` | BF16 |
| Pending update `u` | `[T, H]` | BF16 |
| Gain `alpha` | `[T, 4]` | FP32 |
| Raw norm weight `w` | `[4, H]` | BF16 or FP32 |
| Updated residual `Rnext`, normalized output `N` | `[T, 4, H]` | BF16 |

Inputs share a device. Packed column `s * H + h` follows checkpoint stream
order. Strided inputs are supported. Passing `None` for both `u` and `alpha`
selects norm-only. Empty inputs return empty outputs and zero local gradients.

For nonempty H2048 inputs on CUDA (SM80+) and ROCm, dispatch uses Triton.
The default `unfused` provider launches update and grouped norm separately.
`fused` performs both in one launch after packing. Norm-only runs grouped
norm directly. Other unfused inputs use PyTorch, with FP64 and
`torch.nextafter` required for software FMA.

Local validation covers CPU eager and CUDA SM86. H100 (SM90) and
MI350X/MI355X (gfx950) await target qualification. Other eager devices and
ROCm architectures are unverified.

## Numerical contract

```text
Rnext = BF16_RNE(FMA_FP32(alpha, FP32(u), FP32(R)))
x = FP32(Rnext)
rstd = rsqrt(sum_H(x * x) / H + eps)
N = BF16_RNE((x * rstd) * (1 + FP32(w)))
```

Each residual element has one FP32 FMA and one BF16 round-to-nearest-even
cast. RMSNorm consumes that rounded value. Its statistics and affine
arithmetic use FP32 and `eps=1e-6` by default. Each Triton path uses the same
H2048 four-warp row reduction on a given backend, with implicit FP contraction
disabled in forward. The CPU path uses software FP32 FMA rounding.
The maintainer approved explicit FP32 FMA and a single BF16 residual store.
Folded affine `(x * rstd) * (1 + FP32(w))` is the local QW4-12 contract.
Report native affine drift separately, including expanded affine paths.
[Maintainer decision](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7477406220)

The local backward forms `D = FP32(dRnext) + RMSNorm_VJP_FP32(dN)` from the
cotangents present. The RMSNorm VJP separates an input-parallel component
from the affine-scaled cotangent in FP32. Its contribution retains the
`eps * rstd * rstd` factor explicitly, and the remainder uses the fixed H-axis
projection. The split avoids losing the small gradient for parallel cotangents.

| Gradient | FP32 computation and final cast |
| --- | --- |
| `dR` | `D`, cast to BF16 |
| `du` | Left-fold `D * alpha` in stream order, cast to BF16 |
| `dalpha` | Sum `D * FP32(u)` over H with the selected backend's fixed row reduction, return FP32 |
| `dw` | Left-fold `FP32(dN) * (x * rstd)` in input token order, cast to the weight dtype |

CUDA can use the existing native left-fold extension. ROCm and
extension-free CUDA use the ordered PyTorch fold.

## Integration boundary

The adapter consumes each pending update once, at the next combine+norm or
at a standalone write-back flush. A flush feeds the next normalization in
norm-only mode. QW4-13 can retain its packed `[T,4H]` raw-logit entry point.
Decoder integration with #946 owns the flush sites, FP32 gain and gain VJP,
shared reduction schedule, and PDL chain. Standalone write-back widens
its BF16 cotangent to FP32. A split forward used for strict training needs
the joint VJP to avoid rounding the combined cotangent through an
intermediate BF16 gradient. [QW4-13](https://github.com/RL-Align/RL-Kernel/pull/946)

Local `dw` is defined for one call. Chunked model backward can submit FP32
row contributions with logical token keys to `CanonicalBackwardSession`
before folding and casting. Cross-rank merging and coordination across
backward lifetimes belong to model integration.

## Validation

```bash
python -m pytest -q -o junit_family=xunit1 tests/models/qwen4/test_hc_combine_norm.py
python -m benchmarks.operators.norm.benchmark_qwen4_hc_combine_norm --device cuda
```

The gate checks independent FMA and FP64 norm/VJP oracles, distinct
fused/unfused launches, same-device byte parity, packing invariance, and
canonical row aggregation.
The H2048 GPU matrix requires byte equality for both outputs and all local
gradients and exact residual agreement with the FMA oracle. An independent
exact affine fixture distinguishes folded and expanded rounding for the fused,
unfused, and norm-only paths. The QW4-12 H2048 FP64 accuracy limits
(`rtol=8e-3, atol=1e-4`) retain the pre-qualification test thresholds for BF16
rounding and FP32 reductions. The test module defines the accuracy thresholds.

The shared Triton RMSNorm row helper retains the existing formula, layout
and launch configuration for ordinary RMSNorm. The gate reruns its existing
accuracy, repeat and layout regression tests.

The benchmark reports synchronized eager latency, token throughput, and
PyTorch allocator peaks. Forward compares the benefit of fusing update
and norm. Both providers use the same joint backward implementation.
