# Kimi-K3.1 gated MLA validation on Hopper

Measured December 6, 2026 on NVIDIA H100 NVL (SM90), node `cn273`,
Slurm job `19711824`, step `36`. The environment used PyTorch 2.14.0+cu130
and Triton 3.8.0. Both linear and per-head projections share one no-Split-K
fixed-tile Triton GEMM (`triton_sm90_fixed_tile`) that retains FP32
accumulation across the entire K dimension and uses 64-bit input and output
address offsets.

## Correctness

| Check | Result |
| --- | --- |
| Hopper `pytest -q tests/ops/attention/test_gated_mla_k31.py` | 34 passed |
| CPU-only run of the same file | 13 passed, 21 Hopper skips |
| CPU canonical embedding regression suite (`test_canonical_lm_head_backward.py`) | 12 passed |
| Public full-shape `1 + 2^-10 - 1` cancellation check (`q_lora[0, 0]`) | Exact raw-bit match (`0.30859375`, no mid-reduction BF16 rounding) |
| Full-shape WS1 FP32 (TF32 disabled) & FP64 audits with **unscaled unit-RMS** cotangents | 0 out-of-tolerance elements across all 4 forward outputs, `dX`, `d_latent_out`, and all 8 parameter gradients |
| BF16 gate forward and ATen VJP vs native ATen | 0 raw-bit differences for 513 logits at each of three cotangents (`0.75`, `1.0`, `1.25`) |
| NoPE extra channels with distinct position IDs | 0 raw-bit differences in both 64-wide slices |
| Full-shape singleton vs packed rows at 17, 64, 512, and 2,048 tokens | 0 raw-bit differences in all forward outputs, `v_out`, `d_q_nope`, `d_latent_out`, and `dX` |
| All eight parameter gradients via canonical session | 0 raw-bit differences under permutation and chunking, with both key widths and padding |
| Session failures | Missing keys, within-chunk duplicates, cross-chunk duplicates, and late registration all rejected |
| SM90 LLVM IR 64-bit addressing audit | All generic stride arguments extended to `i64` before address arithmetic; BF16 MMA uses FP32 accumulation, mixed-dtype uses IEEE FP32 FMA, no TF32 emitted |

## Forward benchmark (H100 NVL, exclusive GPU)

Each sample runs both projection operators with a supplied latent tensor.
There were five warmups and 20 CUDA-event samples per shape and route,
measured via the managed foreground session (`sol-perf-background` stopped
for measurement and restored immediately afterward). Incremental peak memory
is the maximum live PyTorch allocation above the route's resident baseline.
[Raw samples and absolute allocator peaks](h100-nvl-benchmark.json)

| Tokens | Strict median (ms) | Native median (ms) | Strict incremental peak (MiB) | Native incremental peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.533 | 0.338 | 0.32 | 0.24 |
| 8 | 0.554 | 0.355 | 2.56 | 1.92 |
| 64 | 0.609 | 0.348 | 20.63 | 15.39 |
| 512 | 2.648 | 0.785 | 165.06 | 123.25 |
| 2,048 | 12.141 | 2.771 | 656.38 | 492.62 |
| 4,096 | 27.033 | 5.831 | 1,312.50 | 985.00 |
