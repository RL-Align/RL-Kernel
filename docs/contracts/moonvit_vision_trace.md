# Kimi-K3.1 MoonViT-V2 vision trace (`moonvit_vision_trace`)

RFC #924 item 58, Phase B (multimodal, P2, CUDA first). Scope: processor image -> `pixel_values` /
`grid_thws` -> MoonViT-V2 encoder -> 2x2 / temporal merge -> patch-merger projector. The output
stops at the projected features `[num_soft_tokens, 7168]` plus the per-image soft-token counts.
The merge of those tokens into the text stream is item 59 and is not implemented here. Phase B
evidence is separate from the text closeout.

## Sources and equivalence evidence

Public third-party code, read and transcribed, never imported or executed.

| Source | Used for |
|---|---|
| `moonshotai/Kimi-K3` `modeling_kimi_k3.py` | encoder / projector math (the K3.1-Pro repo ships no modeling file) |
| `moonshotai/Kimi-K3.1-Pro` `kimi_k3_vision_processing.py`, `media_utils.py`, `kimi_k3_processor.py`, `preprocessor_config.json` | processor rules |
| `moonshotai/Kimi-K3.1-Pro` `config.json` `vision_config`, shards 95 and 96 | config and the real weights |

Why the Kimi-K3 modeling code applies to K3.1-Pro (checked on the downloaded files):

* `vision_config` of K3.1-Pro and Kimi-K3 are textually identical;
* `kimi_k3_vision_processing.py` is byte-identical in both repos (`diff` empty);
* the 168 `vision_tower.*` / `mm_projector.*` weight keys of the two indexes are identical;
* `MoonViTConfig.from_model_config` re-reads the real `config.json` and fails closed on any
  difference from the transcribed constants; `load_vision_weights` checks every key and shape.

The 168 tensors hold 447,358,976 parameters (BF16, 894,737,680 shard bytes).

## Processor rules (transcribed, `rl_engine/reference/multimodal/moonvit3d.py`)

* `navit_resize_image`: `s1 = sqrt(in_patch_limit / (max(1, w // 14) * max(1, h // 14)))`,
  `s2 = 512 * 14 / w`, `s3 = 512 * 14 / h`, `scale = min(1, s1, s2, s3)`,
  `new = max(1, int(dim * scale))` clamped to `512 * 14`; pad right / bottom to a multiple of
  `2 * 14 = 28`. `in_patch_limit = 65536`.
* PIL `BICUBIC` resize; the RGBA chessboard composite (`after_resize`); zero pad of the uint8
  image *before* normalisation, so padded pixels become -1.0.
* `normalize`: `(u / 255.0)` in float64 stored as float32, minus mean 0.5 and times 1/std = 2.0
  with float64 intermediates, stored float32. The model then casts to BF16 (`.to(conv dtype)`),
  i.e. `bf16(float32(...))`: two roundings, reproduced by a 256-entry per-channel LUT.
* `navit_patchify`: patch rows ordered `(t, gh, gw)`, each row `(c, py, px)` = 588 values.
* Soft tokens per image = `(gh / 2) * (gw / 2)` = the processor's `num_tokens`
  (`token_height * token_width`). The prompt carries a single `<|media_pad|>` which the
  merge step expands to that many tokens (`_merge_input_ids_with_image_features`, item 59).
* The released processor builds **images only** (`t == 1`; any other media type raises). The
  encoder supports `t > 1` (time weight + temporal mean) and is transcribed, kernel-covered and
  traced with a synthetic 3-frame grid, but no video processor path exists to transcribe.

## Encoder contract (config of K3.1-Pro)

hidden 1024, 27 layers, 12 heads, `qkv_hidden_size` 1536 (head_dim 128), MLP2 1024-4096-1024,
no biases anywhere, RMSNorm, GELU-tanh in the MLP, `patch_size` 14, `merge_type = sd2_tpool`.

* patch embed: `Conv2d(3, 1024, 14, stride 14, bias=False)` = a `[L, 588] x [588, 1024]` GEMM.
* divided fixed pos-emb: `weight [64, 64, 1024]` bilinearly interpolated (`align_corners=False`)
  to `(h, w)`, BF16; for `t > 1` plus the BF16 sin/cos time table (`t <= 4`), then added in BF16.
* 2D RoPE: head_dim 128 -> 64 complex pairs, pair `2i` rotates by the x position and `2i + 1`
  by the y position with `f_i = 10000^(-4i/128)`, `i < 32`, tables up to 512 x 512.
* per layer: `x += wo(attn(rope(wqkv(rms(x)))))`, `x += fc1(gelu_tanh(fc0(rms(x))))`; attention
  is full (non-causal) inside one image (varlen over the packed images); `final_layernorm`.
* merge: `(t, h/2, 2, w/2, 2, C) -> (h/2 * w/2, 4 * C)` blocks in `(ky, kx)` order, mean over `t`.
* projector `PatchMergerMLPV2`: `Linear(4096, 4096) -> GELU (exact erf) -> Linear(4096, 7168)`
  -> `RMSNorm(7168, eps = 1e-5)`; no pre-norm.

### Ambiguities (see the module docstring, with line numbers)

1. `get_rope_shape` is `torch.compile(dynamic=True)` in HF; the reference runs the eager
   `F.interpolate`. Not measured against the compiled version.
2. `nn.RMSNorm(hidden)` has `eps=None`. The documentation says `finfo(x.dtype).eps` (2^-7 for BF16),
   but PyTorch 2.8 measurably runs 2^-23 (the FP32 opmath epsilon) for BF16 inputs; using 2^-7
   gives 1.4% error after layer 0. Both paths use 2^-23; a test pins the behaviour, so a torch
   upgrade that changes it is caught.
3. The HF attention is `flash_attn_varlen_func`, absent here; the reference uses per-image SDPA.
4. The strict path's 2D RoPE is byte-equal to its own explicit-FP32 golden; against the HF
   `complex64` multiply it differs in a handful of elements (FMA contraction inside the complex
   multiply; 1 of ~30k elements in the checks).

## Strict path (`k31-moonvit-strict-v1`)

`rl_engine/ops/multimodal/moonvit3d.py`, contract `rl_engine/contracts/operators/k31_moonvit.py`.
The bytes of an image's features are independent of the pack (composition, order, count) and of
the run.

| Stage | Implementation | Invariance argument |
|---|---|---|
| patchify, pos-emb, 2D RoPE, merge pool | new CUDA kernels `csrc/cuda/multimodal/k31_moonvit.cu` | gathers / elementwise; the temporal sum is a fixed ascending loop |
| GEMMs | `det_gemm_linear` (cuBLASLt no-split-K, `CUBLAS_WORKSPACE_CONFIG=:16:8`, `CUBLASLT_WORKSPACE_SIZE=1`) | proven by test; see below |
| RMSNorm | `_C.rmsnorm_forward` | one block per row, fixed block reduction |
| attention (default `flash`) | per-image `F.scaled_dot_product_attention` on `[1, H, S, 128]`, backend pinned with `sdpa_kernel([SDPBackend.FLASH_ATTENTION])` (fails closed: bf16 only, no dropout, no fallback) | image-local, so packing cannot change the result; proven by A0 and C0-C2 over 5 repeats; no query chunking |
| attention (alternative `deterministic`) | `_C.deterministic_attention_forward`, per image, queries chunked by 1024 when S > 1024 | FP32 scores, scalar kernels, ~0.6% of peak; kept as an alternative backend (row A5 reports its drift vs flash) |
| GELU, residual | torch elementwise | row-local |

No new GEMM or attention kernel was written (item 09 is owned elsewhere); flash attention is torch's own kernel, pinned. One finding about the
reused GEMM: **cuBLASLt no-split-K is not M-invariant for K = 588** (the patch embedding; 359
mismatching elements between M = 4096 and smaller M in the probe), but is for every aligned K of this
model (1024, 1536, 4096, plus the 640-padded patch embed) over M in 1..299 and large M. The strict
path therefore zero-pads K 588 -> 640 (adds exact zero products) and `strict_linear` refuses any K not a
multiple of 8.

### Glue kernels (numeric profile `k31-moonvit-glue-cuda-v1`)

| Kernel | Golden | Result |
|---|---|---|
| `k31_moonvit_patchify` (LUT gather) | processor numpy path then `.to(bf16)` | byte-equal, incl. odd sizes / padding / t = 3 |
| `k31_moonvit_pos_add` (bilinear + time weight + add) | `F.interpolate(bilinear)` BF16 + add | byte-equal on 17 grids (identity, odd, 1 x 2, 2 x 512, t = 2..4); `align_corners=True` also byte-equal |
| `k31_moonvit_rope2d` (+ head-major repack) | explicit FP32 `a*c - b*s` ops | byte-equal; vs HF complex multiply see ambiguity 4 |
| `k31_moonvit_merge_pool` | `tpool_patch_merger` (`.mean(0)`) | byte-equal for t = 1..4 |

The bilinear formula is ATen's opmath with its FMA contraction (`fmaf(l0, a, l1 * b)` pattern), found
by matching torch bit-for-bit.

## Trace harness (`rl_engine/validation/k31_vision/moonvit_trace.py`)

Real weights, 9 deterministic synthetic images: 1 x 1 (min), 28 x 28, 37 x 100 and 513 x 1023 (odd,
rounding), 2000 x 37 (tall), 100 x 20000 (side limit: width clamps to 512 patches), 640 x 480,
448 x 448, plus a 3-frame 112 x 112 grid (encoder capability; the processor has no video). Per image
and per boundary (patch embed, 27 layers, final norm, projector = 30) it records shape, dtype,
sha256 and the first divergent element. Rows are in `rl_engine/contracts/diagnostics/k31_moonvit.py`.

## Results (H20, torch 2.8.0+cu128; `docs/assets/validation/kimi-k31-moonvit/`)

### Consistency (9 images x 30 boundaries = 270 cells per row)

| Row | Train vs rollout | Expect | Divergent cells | Images divergent |
|---|---|---|---|---|
| A0 | strict packed vs strict per request | bitwise | 0 | 0/9 |
| A1 | cuBLAS GEMMs (train) vs strict | drift (detected) | 210 | 7/9 |
| A1b | cuBLAS both sides, packed vs per request | report | 270 | 9/9 |
| A2 | pos-emb `align_corners=True` | drift (detected) | 270 | 9/9 |
| A3 | FP32 pos-emb interpolation + single-rounding add | drift (detected) | 270 | 9/9 |
| A4 | merge blocks in (kx, ky) order | drift (detected) | 9 (final projector only) | 9/9 |
| A5 | deterministic-core attention (train) vs flash (rollout) | report | 261 | 9/9 |
| C0 | image alone vs inside other packs | bitwise | 0 | 0/9 |
| C1 | pack order reversed | bitwise | 0 | 0/9 |
| C2 | run-to-run | bitwise | 0 | 0/9 |

Control (a), cuBLAS default GEMMs in a child process without the no-split-K environment: alone vs
packed differs for 4 of 9 images (`min_1x1`, `tiny_28x28`, `odd_37x100`, `multiframe_t3`) and the
reversed pack differs for the same 4, so cuBLAS does drift on the H20 for this model's small packs; the larger
images happened to agree on these compositions (not a guarantee). The first divergence of A1 / A1b is
`patch_embed` (K = 588).

Soft-token counts equal the processor's `num_tokens` for all 8 processor images
(1, 1, 8, 703, 144, 512, 414, 256 tokens; the 3-frame grid gives 16).

### Strict vs HF-transcription reference (different contracts, not zero)

Per-image relative Frobenius error of the projected features is 1.6% to 4.8% (max abs 0.002 to
0.123 on features with RMS ~0.036); every boundary differs in bytes (different GEMM kernels and summation orders; the flash backend matches the reference SDPA math
but not its launch shapes). After layer 0 the relative error is 0.2%; it grows to ~0.7% by layer
10-17 and ~2.5% after the large-activation layers 19-26, as expected for a BF16 27-layer stack of
two different summation orders. `summary.md` has the per-image table.

### Performance and roofline

New kernels, 7408 rows (4 x 32 x 32 + 2 x 36 x 46 patch grids), median of 50, byte-equal to the golden first:

| Kernel | torch golden | kernel | speedup | GB/s | % of measured copy BW (3.35 TB/s) |
|---|---|---|---|---|---|
| patchify | 0.317 ms | 0.022 ms | 14.1x | 582 | 17% |
| pos_add | 13.2 ms | 0.029 ms | 453x | 1332 | 40% |
| rope2d (+ repack) | 0.807 ms | 0.061 ms | 13.2x | 2241 | 67% |
| merge_pool | 0.131 ms | 0.017 ms | 7.9x | 1820 | 54% |

The pos_add golden is slow because the per-image `F.interpolate` on a channels-last BF16 view is
slow in torch; the others are dominated by launch / latency at this small size, so these kernels
sit at 17-67% of the copy roof (patchify: byte-granular gathers, 17%; rope2d was 0.140 ms / 29% before it was rewritten to one 16-byte vector per item, byte-equal, now 0.061 ms / 67%; a shared-memory LUT variant of patchify was slower and was reverted. rope2d writes its
head-major layout). They are far from the encoder's cost, but not at HBM roofline.

Encoder (27 layers + projector, full pipeline, wall clock):

| Set | strict, flash (default) | strict, deterministic core | reference (SDPA + cuBLAS) | flash / reference time |
|---|---|---|---|---|
| 4 x 448 x 448 (4096 tokens) | 86.9 images/s | 4.9 images/s | 65.4 images/s | 0.75x |
| mixed 8 images (8156 tokens) | 81.3 images/s | 2.6 images/s | 67.8 images/s | 0.83x |

With pinned flash the strict path is faster than the reference (which is unpinned SDPA plus default
cuBLAS GEMMs) and 17-31x faster than the deterministic-core backend. Attention reaches 32% (S = 1024)
and 56% (S = 4096) of the 148 TFLOP/s BF16 peak, against 34% / 58% for unpinned SDPA, and 0.6% for
the deterministic core. The strict GEMMs run at 78-91% of peak (wqkv 91%, mlp fc0 87%, fc1 82%, wo 78%,
projector 90%); the K-padded patch embed 49%.

### Attention backends

`flash` is the default because A0 and C0/C1/C2 are 0 differing cells of 270 with it, and the
5-repeat test (packed, alone, reversed, repeated) is byte-identical. `deterministic` is also internally
strict (same rows, same test). The two backends differ from each other (A5: 261 of 270 cells differ),
so train and rollout must use the same backend. Versus the HF-transcription reference, the flash
backend's drift is 0 to 5.2% relative Frobenius (see `summary.md`), tiny images being bit-equal.
Flash batch invariance is a property of torch 2.8 / this GPU's flash kernel when each image is its own
call; it is covered by the test and the rows, not by a vendor guarantee.

## Caveats

* No text merge / injection here (item 59). The output is `[N, 7168]` features and counts.
* Images beyond ~8k patch tokens were not pushed through the full 27-layer encoder with the
  `deterministic` backend (~1 TFLOP/s attention), so a 65536-token
  image (the processor maximum: 256 x 256 patches) would need minutes per layer. The processor bounds
  themselves are tested analytically.
* Single GPU (H20). The strict GEMM contract needs the two cuBLASLt environment variables before CUDA
  starts; without them (and without a `KERNEL_ALIGN_DET_GEMM_SM90=1` build) the strict path fails
  closed. ROCm / Ascend are not covered (CUDA-only kernels, no HIP port).
* The cuBLAS-default control runs in a child process without that environment; whether cuBLAS drifts
  depends on shapes, so the result is reported, not assumed.
* Strict vs HF-transcription drift is a different-contract comparison and is not zero (below).
* No flash_attn (varlen) comparison (not installed); torch's pinned flash SDPA backend stands in.
* Weights: the K3.1-Pro vision tower is 447.4M parameters (the task text said 401M).
