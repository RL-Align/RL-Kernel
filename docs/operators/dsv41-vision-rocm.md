# DSv4.1 ROCm: vision (M5)

Roadmap module M5, item 26: the frozen ViT and aligner, and the image path through the text
backbone, for the ROCm port of DeepSeek-V4.1-Flash-1017. The CUDA release on `main` is text
only (its D10), so the reference is DeepSeek's official inference code at revision
`08c8657f02291e11b6f6b63e0e16014f8e748518` (`inference/vision.py`, `image_processor.py`,
`model.py`; MIT License). Decided 2026-12-03: implement M5 as the roadmap describes,
multimodal off by default.

## Pipeline

```mermaid
flowchart LR
    I["image"] --> P["preprocess (host)<br/>pad to 14 px multiples,<br/>patches [n_h*n_w, 3, 14, 14]"]
    P --> V["ViT, 32 blocks<br/>RMSNorm, QKV+bias, 2D RoPE,<br/>attention inside the image,<br/>SwiGLU MLP"]
    V --> A["aligner<br/>3x3 unfold, linear, GELU, linear"]
    A --> M["merge into inputs_embeds<br/>IMAGE rows + start / newline / end"]
    T["input_ids"] --> E["embedding"] --> M
    M --> X["mHC expand, backbone"]
    T --> R["image_mask = id == 129264<br/>router: bias_vl; Engram: off"]
    R --> X
```

## Files

| Piece | File |
| :--- | :--- |
| Triton ops: RMSNorm, 2D RoPE, varlen bidirectional attention, SiLU-mul, GELU, linear with bias | `rl_engine/backends/rocm/vision/dsv41_vision_ops.py` |
| Vision tower: loading, one varlen ViT pass over several images, aligner, merge | `rl_engine/models/deepseek_v41/vision_rocm.py` |
| Image preprocessing and the span layout (`build_vl_inputs` takes token ids, no tokenizer) | `rl_engine/models/deepseek_v41/image_processor_rocm.py` |
| Golden (the official modules, op for op) | `rl_engine/reference/vision/dsv41_vision.py` |
| Router image bias (`bias_vl`), opt-in loading | `rl_engine/backends/rocm/moe/dsv41_router.py`, `rl_engine/models/deepseek_v41/moe_rocm.py` |
| Model: `vision=True`, `forward(..., image_embeds=merge)` | `rl_engine/models/deepseek_v41/model.py` |
| Router golden with `bias_vl` | `rl_engine/reference/moe/dsv41_router_vl.py` |

## Semantics (as the official code)

- An image becomes `n_vit_h x n_vit_w` patches and, after the 3x3 aligner, an
  `n_llm_h x n_llm_w` token grid. The prompt holds the span
  `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`; every
  position of it carries `image_token_id` (129264) in `input_ids`.
- IMAGE slots take the aligner rows in reading order; the delimiters take the learned
  `image_start`, `image_newline`, `image_end` embeddings. The merge happens after the
  embedding lookup and before the mHC expansion, at `start_pos` 0 only (prefill in one
  chunk), on the first pipeline stage only.
- `image_mask = input_ids == image_token_id`. Image tokens:
  - choose experts with `gate.bias_vl` instead of `gate.bias` (the bias only selects; the
    routing weights come from the unbiased scores);
  - take no part in an Engram n-gram (their compressed id is DEAD, which blocks every n-gram
    reaching them) and get no Engram contribution (gate 0, the stream passes through).
- The ViT, the aligner, the delimiter embeddings and `bias_vl` are frozen; the tower runs
  without autograd. Rollout and training each run the tower; they agree at `inputs_embeds`
  because the kernels are deterministic and batch-invariant.

## Numerics (`dsv41-triton-vision-v1`)

BF16 in and out, FP32 math, fixed block sizes, no atomics, no split-K, no contracted
multiply-add (`enable_fp_fusion=False`).

| Op | Rule |
| :--- | :--- |
| RMSNorm | `bf16(w * (x * (1 / sqrt(mean(x^2) + eps))))`, FP32 weight, eps `1e-6`, correctly rounded sqrt and divide |
| 2D RoPE | official cos / sin tables; `x1*cos - x2*sin`, `x2*cos + x1*sin` in FP32 |
| Attention | per image (`cu_seqlens`), scale `1/8`, online softmax over key blocks of 64 in ascending order, FP32 accumulator, probabilities rounded to BF16 for the PV product; one program per (query block, head, image) |
| Linear | batch-invariant BF16 GEMM (`dsv41_bf16_linear.gemm`) to FP32, bias added in FP32, one rounding; the residual added after it (`x + attn(x)` order) |
| SiLU-mul, GELU | `bf16(bf16(silu(gate)) * up)` as the eager official code; exact-erf GELU |

Not byte-equal to the official PyTorch code (cuBLAS / SDPA reduction orders differ): against
the golden at the real widths, one ViT block has a max relative error of 6.8e-3, two blocks
plus the aligner about 1e-2.

## Batch invariance

An image's embedding is byte-identical whether it is encoded alone or packed with other
images of other sizes, before or after it, and run to run. This is what the roadmap's
"ViT across batches and image counts" acceptance needs; the GEMMs are row-local with fixed
tiles and the attention never reads another image.

## Tests

```bash
python -m pytest -q tests/ops/vision/test_dsv41_vision_rocm.py \
    tests/ops/moe/test_dsv41_router_vl_rocm.py \
    tests/models/deepseek_v41/test_vision_wiring_rocm.py \
    tests/models/deepseek_v41/test_vision_e2e_rocm.py
```

- Kernels against FP64 references and the golden; tower and aligner against the golden;
  batch invariance and determinism; grids that are not multiples of 3; merge placement and
  fail-closed errors.
- Router: image rows route by `bias_vl`, text rows by `bias`; text-only routing byte-equal to
  the M3 golden.
- Model: with no images every output is byte-identical to the text-only model; merged rows at
  `inputs_embeds`; Engram masked; images refused at `start_pos > 0` or later stages.
- Preprocessing (needs Pillow): `load_image` gives patches byte-identical to the official
  `load_image` on random images (including padding and the wide-image branch), and the same
  grids; set `DSV41_OFFICIAL_IMAGE_PROCESSOR` to the official `inference/image_processor.py`
  to run that comparison (it skips otherwise).

## Not done

- No test loads the real vision weights; MI300X runs pending.
- `vision_max_wh_ratio` is absent from the released config, so the wide-image resize branch is
  off, as in the release.
- The image span must fit in the first prefill chunk (the official constraint).
