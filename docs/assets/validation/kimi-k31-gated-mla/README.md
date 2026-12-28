# Kimi-K3.1 gated MLA validation on Hopper

Measured December 6, 2026 on NVIDIA H100 NVL (SM90), node `cn273`,
Slurm job `19711824` (steps `36`, `44`, `50`). The environment used PyTorch 2.14.0+cu130
and Triton 3.8.0. Both linear and per-head projections share one no-Split-K
fixed-tile Triton GEMM (`triton_sm90_fixed_tile`) that retains FP32
accumulation across the entire K dimension and uses 64-bit input and output
address offsets.

## Correctness

| Check | Result |
| --- | --- |
| Hopper `pytest -q tests/ops/attention/test_gated_mla_k31.py` | 44 passed (step `50`) |
| CPU-only run of the same file | 13 passed, 31 Hopper skips |
| CPU canonical embedding regression suite (`test_canonical_lm_head_backward.py`) | 12 passed |
| Public full-shape `1 + 2^-10 - 1` cancellation check (`q_lora[0, 0]`) | Exact raw-bit match (`0.30859375`, no mid-reduction BF16 rounding) |
| Short-sequence full-shape WS1 FP32 (TF32 disabled) & independent FP64 (`T=5, 17, 64`, seeds `92414, 92415, 2026`, unscaled unit-RMS cotangents) | 0 out-of-tolerance elements in all 4 outputs and all 10 gradients under unmodified WS1 tolerances (`atol=0.1`, `rtol=0.02`) |
| Long-sequence full-shape WS1 FP32 (TF32 disabled) & independent FP64 (`T=128, 512`, seed `92414`, test-side `1 / sqrt(T)` variance-normalized BF16 cotangents) | 0 out-of-tolerance elements in all 4 outputs and all 10 gradients under unmodified WS1 tolerances |
| All four forward outputs vs `990f1d34` at the same shapes and seeds | BF16 with 0 raw-bit differences, with gradients enabled and disabled |
| BF16 gate forward and ATen VJP vs native ATen | 0 raw-bit differences for 513 logits at each of three cotangents (`0.75`, `1.0`, `1.25`). The unit-cotangent gradients at logits `8` and `-0.375` are `0.0` and `0.2421875`. |
| NoPE extra channels with distinct position IDs | 0 raw-bit differences in both 64-wide slices |
| Full-shape singleton vs packed rows at 17, 64, 512, and 2,048 tokens | 0 raw-bit differences in all forward outputs, `v_out`, `d_q_nope`, `d_latent_out`, and `dX` |
| All eight parameter gradients via canonical session | 0 raw-bit differences for both key widths, a singleton vs permuted padded batches of 17, 64, 512, and 2,048 tokens, and permutation and 1/17/46 chunking of 64 active rows |
| Session failures | Missing keys, within-chunk duplicates, cross-chunk duplicates, and late registration all rejected |
| SM90 64-bit addressing | The above-INT32 offset and K-tile advance test passed. The step `36` LLVM IR audit confirmed `i64` address arithmetic and no TF32 instructions. |
| Static checks | Black, isort, Flake8, Ruff, and mypy passed for the changed Python files. `git diff --check` passed. Repository-wide mypy reproduced the same 133 errors in 17 files as `990f1d34`. |

At 64 tokens, carrying `dQ_nope` in FP32 cleared the query down-projection
failures. The `q_b_proj` weight gradient uses query RMSNorm rows computed from
the unrounded down-projection, and the RMSNorm VJP uses those FP32 inputs and
statistics. The key-absorption half of `kv_b_proj` uses the unrounded query
up-projection rows for its weight gradient. The value-projection half already
passed the audit.

## Forward benchmark (H100 NVL, exclusive GPU)

Each sample runs both projection operators with a supplied latent tensor.
There were five warmups and 20 CUDA-event samples per shape and route,
measured via the managed foreground session. Incremental peak memory is the
maximum live PyTorch allocation above the route's resident baseline. The table
and raw samples below are from step `36`.
[Raw samples and absolute allocator peaks](h100-nvl-benchmark-table.md)

| Tokens | Strict median (ms) | Native median (ms) | Strict incremental peak (MiB) | Native incremental peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.533 | 0.338 | 0.32 | 0.24 |
| 8 | 0.554 | 0.355 | 2.56 | 1.92 |
| 64 | 0.609 | 0.348 | 20.63 | 15.39 |
| 512 | 2.648 | 0.785 | 165.06 | 123.25 |
| 2,048 | 12.141 | 2.771 | 656.38 | 492.62 |
| 4,096 | 27.033 | 5.831 | 1,312.50 | 985.00 |

In the step `44` rerun, strict/native median times in ms were `0.532 / 0.338`,
`0.546 / 0.356`, `0.609 / 0.344`, `2.717 / 0.813`, `12.087 / 2.824`, and
`27.473 / 5.834` for the same token counts, respectively. Incremental peak
bytes matched step `36` for both routes at every shape. The session restored
`sol-perf-background` as step `45`.
