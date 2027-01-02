# Kimi-K3.1 MXFP4 / MXFP8 Quantization Ablation (`mx_ablation`)

- **RFC / Issue:** [#924](https://github.com/RL-Align/RL-Kernel/issues/924) item `49` `ablation_mxfp4_mxfp8` (ablation P1, CUDA; ROCm is a separate item and is **not** covered here)
- **Depends on:** item 10 (MXFP4 weight dequant), item 25 (unmerged LoRA, PR #968, the base of this branch)
- **Taxonomy:** #230 (A0 strict baseline, A1..An one factor changed at a time, C0..C2 invariance controls)
- **Code:** `rl_engine/ops/quant/mx_ablation.py` (harness + `check_row`), `rl_engine/contracts/diagnostics/k31_mx_ablation.py` (axes and rows), `rl_engine/ops/quant/k31_mx_epilogue.py` + `csrc/cuda/quant/k31_mx_epilogue.cu` (new kernel)
- **Tests:** `tests/ops/quant/test_k31_mx_epilogue.py`, `tests/ops/quant/test_k31_mx_ablation.py`, `tests/contracts/test_k31_mx_ablation_axes.py`
- **Benchmark / assets:** `benchmarks/benchmark_kimi_k31_abl_mxfp.py`, `docs/assets/validation/kimi-k31-abl-mxfp/`

## 1. What is and is not claimed

Kimi-K3.1 stores expert weights as MXFP4 (E2M1, 32-element blocks, E8M0 scales) and quantizes activations to MXFP8 (E4M3, 32-element blocks, E8M0 scales). A *contract* here is the tuple of numeric choices below. **Two paths that use different contracts are not expected to match, and this document never claims a zero mismatch across contracts.** The claims are:

1. Under ONE strict contract, train and rollout are bitwise identical (A0), including when the rollout runs a different batch split and a different (golden) implementation of the fused steps, and in the batch, reorder and run-to-run controls (C0, C1, C2).
2. Every factor row (A1..A6) changes exactly one choice and is *measured*: first divergent (token, element), `max_abs`, ULP distance, relative-error histogram, selected-token logp drift on a tiny LM-head stand-in, and how many MXFP8 bytes of the output the next layer would see differently. The expected outcome of these rows is drift, and `check_row` fails if a row shows none ("the fixture does not expose this factor").

| choice | strict contract (`STRICT`) | varied in |
|---|---|---|
| activation precision into the GEMM | MXFP8 (E4M3, block 32) quantize -> exact FP32 dequant | A2 (BF16) |
| E8M0 shared-exponent rule of the activation quant | OCP floor: `floor(log2 amax) - emax` | A4a (ceil), A4b (round to nearest) |
| E8M0 rule the MXFP4 weights were quantized with | OCP floor | A4c (ceil) |
| weight path and GEMM | dequant to FP32 + batch-invariant FP32 row-wise GEMM | A1 (dequant to BF16 + BF16 tensor-core GEMM) |
| epilogue | accumulate + LoRA + scale in FP32, ONE BF16 rounding (`k31_mx_epilogue`) | A3 (round GEMM to BF16, then add LoRA) |
| LoRA delta | FP32 delta, ascending `r`, added inside the FP32 epilogue | A5 (separate BF16-output GEMM) |
| backward of the activation quant | straight-through estimator (dX of the quantizer = identity) | A6 (BF16 forward and backward) |

## 2. Targets and fixture

- **`expert_mlp`**: `x -> MXFP8 act quant -> gate/up (MXFP4 weight, N = 2*moe_intermediate) + LoRA -> SwiGLU stand-in -> MXFP8 act quant -> down (MXFP4 weight, N = hidden) + LoRA -> BF16 out + MXFP8 re-quant for the next layer`.
- **`dense_proj`**: one dense all-linear projection `7168 -> 2048` with LoRA and the same epilogue.
- Widths: hidden 7168, `moe_intermediate_size = 3072` (public Kimi-K3.1-Pro HF config: hidden_size 7168, moe_intermediate_size 3072, dense intermediate_size 33792), LoRA rank 16 / alpha 32 (scale 2.0, the item-25 benchmark default). 96 tokens routed over 4 of the 896 experts (the rows are expert-local, so materializing 4 experts exercises the grouped dispatch without 1.5 TB of weights); the dense target uses one adapter.
- Weights are synthetic and heavy tailed: Gaussian times a log-normal gain per (row, 32-block) (sigma 1.0) times 20 on 0.1% outlier elements; activations are Gaussian times a log-normal per-channel-block gain (sigma 1.0) times 30 on 0.05% outliers. About 0.8% of activation elements and 18-19% of activation blocks saturate at 448 under the OCP floor rule, so the scale-rule rows have something to find.
- LoRA input is always the BF16 activation (the adapter is never quantized); `A` and `B` are BF16 and never merged into the frozen base (item 25 contract).

## 3. Stand-ins for operators that belong to other items

Items 10 and 22 are unfinished and owned elsewhere, so **no production MXFP4 dequant or grouped expert GEMM is implemented here**:

- **Item 10 (MXFP4 weight dequant):** weights are quantized and dequantized with the repo's `rl_engine.moe.mx_format` (`mx_quantize`, `mx_dequantize`, E2M1 nibble codes, E8M0 scales). The dequant is exact in FP32 and, for this fixture, also in BF16 (reported in `meta.weight_dequant_bf16_exact`).
- **Item 22 (MXFP4 grouped expert GEMM):** the GEMM is the repo's batch-invariant FP32 row-wise kernel (`lm_head_sm90_forward_fp32`, one output element per CTA, fixed reduction order) run per expert on the dequantized weights. A1's alternative is `torch.mm` on BF16 operands with FP32 output on tensor cores.
- **Item 23 (SiTU-GLU):** `BF16(silu(gate) * up)` in FP32.
- **Item 26 (LM-head selected logp):** the same FP32 row-wise GEMM and a log-softmax; a random vocabulary-2048 head scaled to unit-ish logits, used only to turn output drift into a logp drift.

Reused unchanged: `mx_format`, the CUDA `mxfp8_act_quant_forward`, the item-25 `grouped_expert_lora_down` and `lora_epilogue_add`.

## 4. New kernel: `k31_mx_epilogue`

One pass over the FP32 (or BF16) GEMM result `acc [M, N]` (N a multiple of 32):

```text
y   = acc
y  *= 2^(row_scale[m] - 127)          optional E8M0 per-row pre-scale
y  *= 2^(col_scale[n] - 127)          optional E8M0 per-column pre-scale
y   = y + lora_scale * delta[m, n]    optional FP32 (or BF16) LoRA delta, IEEE mul then add
y  *= out_scale
out = BF16_rne(y)                     the only rounding of the value
codes, scales = MXFP8(out)            optional fused re-quant, block 32, OCP floor E8M0
```

- Every FP32 step is an explicit `__fmul_rn` / `__fadd_rn`, so there is no FMA contraction; the build refuses `--use_fast_math`. BF16 rounding is done on the bit pattern, NaN -> `0x7FFF` as torch's CUDA cast does (the CPU cast would give `0x7FC0`; only NaN payloads differ).
- The re-quant is byte-identical to `csrc/cuda/moe/mxfp8_act_quant.cu` (its helpers are copied) and quantizes the BF16-rounded value, exactly what the next layer's quant sees. Non-finite output reaching the quantizer is fail-closed (`ValueError`) unless `check_finite=False`, in which case the bytes equal the existing quant kernel's.
- Layout: 8 lanes own one MX block (16-byte FP32 / 8-byte BF16 loads, coalesced across the warp, integer-bit amax with xor shuffles). A row's bytes depend only on that row, so batch size, row order and grid shape cannot move a byte.
- Python wrapper `rl_engine/ops/quant/k31_mx_epilogue.py`: fail-closed validation (device, dtype, rank, `N % 32`, delta shape/dtype, finite scalars, uint8 scale shapes, E8M0 NaN code 255), no silent fallback (`impl="cuda"` raises if the extension lacks the symbol; the golden is `impl="torch"` / `k31_mx_epilogue_reference`, one torch op per step plus `mx_quantize`). Non-contiguous inputs are copied; misaligned storage is copied inside the kernel launcher.
- Registered after `compress_indexer_fp8` in `csrc/bindings/ops.cpp` and after `prefix_shared_attention.cu` in `build_tools/extensions.py` (CUDA-only block); ROCm is not covered.

## 5. Rows

| row | factor | probe | required |
|---|---|---|---|
| A0 | none | train (batched, CUDA epilogue and quant) vs rollout (row chunks 5,1,7,3,11 replayed last-first, torch golden quant and epilogue), one contract; forward BF16 bytes, MXFP8 output bytes, selected logp, dX gradients | bitwise 0 |
| A1 | weight path | dequant-to-BF16 + BF16 tensor-core GEMM (FP32 out) vs dequant-to-FP32 + strict FP32 GEMM | drift |
| A2 | activation precision | MXFP8 activations vs BF16 activations into the same FP32 GEMM | drift |
| A3 | epilogue | FP32 single rounding vs round GEMM to BF16, then BF16 LoRA add (`lora_epilogue_add`) | drift |
| A4a | E8M0 rule (activations) | OCP floor vs smallest non-saturating exponent | drift |
| A4b | E8M0 rule (activations) | OCP floor vs round-to-nearest `log2 amax` | drift |
| A4c | E8M0 rule (weights) | MXFP4 weights quantized with floor vs ceil | drift |
| A5 | LoRA placement | FP32 delta inside the FP32 epilogue vs delta from a separate BF16-output GEMM | drift |
| A6 | act-quant backward | dX of the MXFP8 forward with STE vs dX of the BF16 forward (FP32 grads) | reported |
| C0 | batch / row position | rows alone (M=1), half batch, vs full batch; dX alone vs batched | bitwise 0 |
| C1 | row reorder | permuted rows give the permuted outputs and gradients | bitwise 0 |
| C2 | run-to-run | repeat forward (twice) and backward | bitwise 0 |

The backward is the input gradient dX only: `dY @ W + scale * (dY @ B) @ A` on the strict FP32 row-wise GEMM through the SwiGLU stand-in, with the quantizer as an STE. Weight gradients of the LoRA adapters (reduction over tokens, so batch dependent by construction) are item 25 / item 50 territory and are not part of A0.

## 6. Results (NVIDIA H20, torch 2.8.0+cu128; see `docs/assets/validation/kimi-k31-abl-mxfp/summary.md` for the full tables)

Run `PYTHONPATH=. python benchmarks/benchmark_kimi_k31_abl_mxfp.py` (charts: `mx-ablation-consistency.png`, `mx-ablation-perf.png`, `mx-ablation-roofline.png`). It also writes `results.json` and `perf.json`, which are not committed.

Consistency (96 tokens, hidden 7168; first divergent is (token, element) of the first differing BF16 output; `%` is the share of output elements that differ):

| row | expert_mlp | dense_proj |
|---|---|---|
| A0 | bitwise 0 (out, MXFP8 bytes, logp, dX) | bitwise 0 |
| A1 | 0.066%, first (0, 1623), max_abs 8, logp 1.4e-3 | 0.016%, first (0, 723), max_abs 0.125, logp 6e-4 |
| A2 | 97%, first (0, 0), max_abs 2.8e3, logp 3.62 | 93%, max_abs 32, logp 1.27 |
| A3 | 79%, first (0, 0), max_abs 368, logp 0.35 | 29%, first (0, 2), max_abs 8, logp 0.16 |
| A4a | 95%, max_abs 1.66e3, logp 1.5 | 79%, max_abs 16, logp 0.26 |
| A4b | 95%, max_abs 1.66e3, logp 1.5 | 79%, max_abs 16, logp 0.26 |
| A4c | 99%, max_abs 1.11e4, logp 5.79 | 97%, max_abs 93.5, logp 1.23 |
| A5 | 64%, first (0, 0), max_abs 256, logp 0.074 | 19%, first (0, 11), max_abs 0.25, logp 0.015 |
| A6 (dX) | differs, max_abs 272 (FP32 grads) | bitwise 0 |
| C0, C1, C2 | bitwise 0 | bitwise 0 |

Reading the rows (these are properties of this fixture, not universal constants):

- **A1** is the mildest factor: dequantizing MXFP4 to BF16 is exact here (E2M1 x power of two fits BF16), so the drift is only the tensor-core accumulation order versus the strict FP32 reduction (and, because the BF16 output rounding hides most of it, it touches 0.066% / 0.016% of outputs, in outlier-heavy rows). It shows up as ULP-level changes (median 1 ULP) and ~1e-3 logp. If `torch.mm` lacks `out_dtype` the harness falls back to a BF16 GEMM output and records that in `meta.tc_gemm_out_dtype_fp32`.
- **A2** (BF16 vs MXFP8 activations) and **A4c** (weights quantized with another E8M0 rule, i.e. a different checkpoint) are the largest: they change the quantized operands themselves, not just rounding.
- **A4a / A4b**: because E8M0 is a power of two and E4M3 has its own exponent, changing the shared exponent changes the dequantized value only through (i) saturation, the OCP floor rule clamps the block maximum at 448 whenever its mantissa exceeds 1.75 (~19% of blocks here), and (ii) underflow of tiny elements into subnormals. Ceil and round-to-nearest both avoid the saturation and therefore agree with each other almost everywhere (they differ from each other in a handful of outputs only, from underflow), while both differ from floor. The ceil rule is verified to saturate nothing, the floor rule is verified to saturate.
- **A6**: for a single linear layer dX does not depend on the forward activations at all, so STE equals the BF16 backward bitwise on `dense_proj`; on the expert MLP the SwiGLU backward reads the forward gate/up values, which differ between the MXFP8 and BF16 forwards, so dX drifts.
- ULP distances are BF16 ordered-integer distances; values that straddle zero give ULP ~3e4, so the median ULP is reported next to the maximum (for the FP32 gradients of A6 the maximum is a sign-flip artifact of the same kind).

Kernel performance (`k31_mx_epilogue`, FP32 acc + FP32 delta in, BF16 + MXFP8 out, byte-equal to the torch golden and to the existing CUDA chain `lora_epilogue_add` + `mxfp8_act_quant` in every benchmarked case); full table and roofline in `summary.md`:

| M x N | fused kernel | CUDA chain (2 kernels) | torch golden | speedup vs chain / golden | % of measured copy roof |
|---|---|---|---|---|---|
| 64 x 7168 | 0.0090 ms | 0.0105 ms | 0.467 ms | 1.17x / 52x | launch bound |
| 4096 x 7168 | 0.110 ms | 0.127 ms | 1.997 ms | 1.16x / 18x | 88.1% |
| 16384 x 7168 | 0.417 ms | 0.468 ms | 6.895 ms | 1.12x / 16.5x | 92.7% |

The kernel is HBM-bandwidth bound (about 1.09 FLOP per compulsory byte, far left of the FP32 ridge at ~11): 3.1 TB/s at 16384 x 7168, 77.7% of the 4.0 TB/s datasheet HBM roof and 92.7% of the 3.35 TB/s measured copy bandwidth. The gain over the best existing chain is modest by construction (the chain already runs at ~83% of the copy roof; fusing removes the intermediate BF16 write and re-read, 13 vs 11 bytes per element) and the large win is over the unfused torch golden.

## 7. Scope limits

- CUDA only (SM90, built and run on one H20); ROCm is a separate item and has no `k31_mx_epilogue` build.
- Single GPU, single process. No multi-rank / NCCL path is exercised and no expert-parallel dispatch; only 4 of the 896 experts are materialized.
- Stand-ins for items 10, 22, 23 and 26 as listed in section 3; results say nothing about those operators' numerics.
- Weights are synthetic (heavy tailed) MXFP4 quantized by the repo's codec, not the released Kimi-K3.1 checkpoint; the absolute drift magnitudes depend on the fixture, the *signatures* (what moves, what does not) are the result.
- The backward covers dX only; LoRA dW is not part of the strict backward row.
- No zero-mismatch claim is made across contracts; A1..A6 are expected to differ and are reported as measured.
- The A1 alternative path is cuBLAS tensor-core BF16 with FP32 output; other BF16 GEMM backends would have different drift.
