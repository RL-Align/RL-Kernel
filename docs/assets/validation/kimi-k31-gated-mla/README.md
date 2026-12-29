# Kimi-K3.1 gated MLA validation on Hopper

The review run used NVIDIA H100 NVL (SM90), PyTorch 2.14.0+cu130
and Triton 3.8.0. Both linear and per-head projections share one no-Split-K
fixed-tile Triton GEMM (`triton_sm90_fixed_tile`) that retains FP32
accumulation across the entire K dimension and uses 64-bit input and output
address offsets.

## Correctness

| Check | Result |
| --- | --- |
| Hopper `pytest -q tests/ops/attention/test_gated_mla_k31.py` | 58 passed |
| CPU-only run of the same file | 13 passed, 45 Hopper skips |
| CPU and Hopper canonical embedding regression suite (`test_canonical_lm_head_backward.py`) | 12 passed on each |
| Public full-shape `1 + 2^-10 - 1` cancellation check (`q_lora[0, 0]`) | Exact raw-bit match (`0.30859375`, no mid-reduction BF16 rounding) |
| Short-sequence full-shape WS1 FP32 (TF32 disabled) & independent FP64 (`T=5, 17, 64`, seeds `92414, 92415, 2026`, unscaled unit-RMS cotangents) | 0 out-of-tolerance elements in all 4 outputs and all 10 gradients under unmodified WS1 tolerances (`atol=0.1`, `rtol=0.02`) |
| Long-sequence full-shape WS1 FP32 (TF32 disabled) & independent FP64 (`T=128, 512`, seed `92414`, test-side `1 / sqrt(T)` variance-normalized BF16 cotangents) | 0 out-of-tolerance elements in all 4 outputs and all 10 gradients under unmodified WS1 tolerances |
| Grad-enabled vs `no_grad` | All four outputs identical by raw bits for trainable and frozen weights, BF16 and FP32 latent inputs, full geometry at T=1 and 64 and reduced geometry at T=17 |
| FP32 latent handoff | Output and five input/parameter gradients match explicit BF16 rounding including ties. Only the latent gradient is widened to FP32. |
| Trusted logical keys | Captured forward and backward matched checked eager execution in all eight parameter gradients after two changes of key order and padding positions. |
| BF16 gate forward and ATen VJP vs native ATen | 0 raw-bit differences for 513 logits at each of three cotangents (`0.75`, `1.0`, `1.25`). The unit-cotangent gradients at logits `8` and `-0.375` are `0.0` and `0.2421875`. |
| NoPE extra channels with distinct position IDs | 0 raw-bit differences in both 64-wide slices |
| Full-shape singleton vs packed rows at 17, 64, 512, and 2,048 tokens | 0 raw-bit differences in all forward outputs, `v_out`, `d_q_nope`, `d_latent_out`, and `dX` |
| All eight parameter gradients via canonical session | 0 raw-bit differences for both key widths, a singleton vs permuted padded batches of 17, 64, 512, and 2,048 tokens, and permutation and 1/17/46 chunking of 64 active rows |
| Session failures | Missing keys, within-chunk duplicates, cross-chunk duplicates, and late registration all rejected |
| SM90 64-bit addressing | The above-INT32 offset and K-tile advance test passed. An earlier LLVM IR audit confirmed `i64` address arithmetic and no TF32 instructions. |
| Static checks | Black, isort, Flake8, Ruff, and mypy passed for the changed Python files. `git diff --check` passed.  |

## Saved query rows and backward precision

All three diagnostics used the same BF16 forward, inputs and cotangents. With
T=64, the four forward outputs matched by raw bits. The table counts individual
gradient elements outside the WS1 FP32 reference tolerance (`atol=0.1`,
`rtol=0.02`). Each row holds the gradient reduction order and the input sample
fixed for a given seed.

| Saved query values | Internal query cotangents | Seed 92414 | Seed 92415 | Seed 2026 |
| --- | --- | ---: | ---: | ---: |
| Pre-round FP32 as proposed | FP32 | 0 | 0 | 0 |
| Executed BF16 rows widened to FP32 | FP32 | 10 | 13 | 12 |
| Executed BF16 rows | BF16 | 176,889 | 181,549 | 181,214 |

The middle row recomputes the reciprocal RMS from rounded `q_a`, saves
the actual BF16 normalized rows for the `q_b_proj` weight gradient and
the BF16 per-head query for the `w_kc` weight gradient. The first two rows
have the same counts against the independent FP64 reference. The differences
explain why the proposed VJP saves pre-round values. Approval of this rule
is a separate RFC #924 decision.

## Unscaled long-sequence stress

The T=128 and 512 accuracy tests use `1/sqrt(T)` cotangents to normalize
parameter-gradient variance. An extra diagnostic kept the original unit-RMS
cotangents at those lengths under the proposed VJP. All four forward outputs
passed. Some gradient elements exceeded the same tolerance. Counts include
all ten gradients, with no double counting across the two halves of `kv_b_proj`.
Each run checks 239,405,056 gradient elements at T=128 and 261,031,936 at T=512.

| T | Seed | Outside tolerance vs FP32 | Outside tolerance vs FP64 |
| ---: | ---: | ---: | ---: |
| 128 | 92414 | 39 | 39 |
| 128 | 92415 | 38 | 38 |
| 128 | 2026 | 43 | 43 |
| 512 | 92414 | 30,782 | 30,776 |
| 512 | 92415 | 30,940 | 30,937 |
| 512 | 2026 | 31,130 | 31,129 |

For example, at T=512 and seed 92414 the FP32 comparison flagged 14,095
`w_kc`, 50 `w_vc`, 699 `kv_a_proj_with_mqa` and 15,938 `o_proj` elements.
The declared accuracy result covers only the cotangent scales in the tests.
To reproduce a stress case, run the same full-geometry inputs and references
as `test_forward_and_all_vjps_ws1_and_fp64` with `cotangent_scale=1.0`
and count `~torch.isclose` over each gradient at the stated tolerances.

## Forward benchmark on an exclusive H100 NVL

See the [earlier H100 NVL benchmark summary](h100-nvl-benchmark-table.md) for comparison.

Each sample runs both projection operators with a supplied BF16 latent tensor.
The table reports medians of 20 CUDA-event samples after five warmups. Peak
memory is the maximum live PyTorch allocation above the resident baseline.

| Tokens | Strict (ms) | Native (ms) | Strict peak (MiB) | Native peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.784 | 0.536 | 0.32 | 0.24 |
| 8 | 0.819 | 0.561 | 2.56 | 1.92 |
| 64 | 0.810 | 0.552 | 20.63 | 15.39 |
| 512 | 2.731 | 0.815 | 165.06 | 123.25 |
| 2,048 | 12.224 | 2.859 | 656.38 | 492.62 |
| 4,096 | 27.406 | 5.620 | 1,312.50 | 985.00 |

```bash
python -m pytest -q tests/ops/attention/test_gated_mla_k31.py
python -m pytest -q tests/ops/embedding/test_canonical_lm_head_backward.py
PYTHONPATH=. python benchmarks/benchmark_kimi_k31_gated_mla.py --output gated-mla.json
```
