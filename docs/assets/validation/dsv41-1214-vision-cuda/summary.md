# DSv4.1-1214 CUDA Vision Tower Promotion (H20 96GB HBM3, #1125 Task 24)

Real weights: `deepseek-ai/DeepSeek-V4.1-Flash-1214 (8108c1f4, 266 tensors / 34 shards)`, strict GEMM backend: `deepgemm`, measured copy bandwidth: `3336 GB/s`.

## Consistency Trace (#230, 35 Stages x 6 Images = 210 Cells)

| row | expect | divergent cells | images divergent | max abs diff | ok |
|---|---|---|---|---|---|
| `A0_packed_vs_rollout` | bitwise | **0/210** | 0/6 | 0.000e+00 | True |
| `C0_alone_vs_packed` | bitwise | **0/210** | 0/6 | 0.000e+00 | True |
| `C1_pack_order_reversed` | bitwise | **0/210** | 0/6 | 0.000e+00 | True |
| `C2_repeat_run` | bitwise | **0/210** | 0/6 | 0.000e+00 | True |
| `A1_cublas_default_drift` | drift | **128/210** | 4/6 | 2.188e-01 | True |

## Real-Weight Encoder Throughput (32-Layer ViT + 3x Aligner)

| image set | images | patch tokens | official eager img/s | strict Triton img/s | strict deepgemm img/s | speedup vs official |
|---|---|---|---|---|---|---|
| 4 x 588x588 | 4 | 7056 | 15.98 | 64.27 | **60.34** | **3.78x** |
| mixed 6-image (OSWorld/GUI) | 6 | 9695 | 18.04 | 72.85 | **66.25** | **3.67x** |

## Fused Triton Vision Glue Kernels

| kernel | torch eager ms | Triton ms | speedup | achieved GB/s |
|---|---|---|---|---|
| `rmsnorm` | 0.211 | 0.031 | **6.77x** | 1272 |
| `rope_split_qkv` | 0.494 | 0.046 | **10.74x** | 2160 |
| `silu_mul` | 0.247 | 0.068 | **3.63x** | 2412 |
| `gelu` | 0.015 | 0.026 | **0.59x** | 841 |
| `aligner_3x3` | 0.052 | 0.029 | **1.77x** | 213 |

## Numerical Agreement vs Official `1214` `inference/vision.py` (Real Weights)

| image | ViT grid | LLM tokens | rel Frobenius | max abs diff |
|---|---|---|---|---|
| img 0 | 39x39 | 169 | 0.0793 | 0.0337 |
| img 1 | 34x45 | 180 | 0.0328 | 0.0322 |
| img 2 | 36x50 | 204 | 0.0275 | 0.0198 |
| img 3 | 55x28 | 190 | 0.0249 | 0.0182 |
| img 4 | 28x55 | 190 | 0.0295 | 0.0312 |
| img 5 | 42x42 | 196 | 0.0212 | 0.0151 |

## Roofline

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| triton_rmsnorm | 1.25 | 1589.3 | 1271.6 | memory | 31.8% | 38.1% |
| triton_rope_split_qkv | 0.6 | 1296.3 | 2160.4 | memory | 54.0% | 64.8% |
| triton_silu_mul | 1 | 2412.3 | 2412.3 | memory | 60.3% | 72.3% |
| triton_gelu | 2 | 1681.2 | 840.6 | memory | 21.0% | 25.2% |
| triton_aligner_3x3 | 0.25 | 53.2 | 212.8 | memory | 5.3% | 6.4% |
| triton_varlen_attn | 812 | 113822.0 | 140.1 | compute | 76.9% | 76.9% |
| BI GEMM (deepgemm) ViT patch_embed (K=640) | 378 | 126025.8 | 333.0 | compute | 85.2% | 85.2% |
| BI GEMM (deepgemm) ViT wqkv (1024->3072) | 712 | 134328.0 | 188.8 | compute | 90.8% | 90.8% |
| BI GEMM (deepgemm) ViT wo (1024->1024) | 486 | 130225.8 | 267.8 | compute | 88.0% | 88.0% |
| BI GEMM (deepgemm) ViT mlp_w1 (1024->5632) | 795 | 135311.1 | 170.1 | compute | 91.4% | 91.4% |
| BI GEMM (deepgemm) ViT mlp_w2 (2816->1024) | 697 | 135752.6 | 194.8 | compute | 91.7% | 91.7% |
| BI GEMM (deepgemm) Aligner w1 (9216->5120) | 811 | 125551.5 | 154.7 | compute | 84.8% | 84.8% |
| BI GEMM (deepgemm) Aligner w2 (5120->5120) | 758 | 124396.0 | 164.1 | compute | 84.1% | 84.1% |
