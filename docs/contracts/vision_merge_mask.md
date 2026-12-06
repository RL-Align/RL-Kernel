# Kimi-K3.1 vision soft-token merge (`vision_merge_mask`, RFC #924 item 59)

Phase B (multimodal, P2, CUDA first). Gates here have their own evidence and do not block the
text closeout. Depends on item 58 (MoonViT-V2 encoder trace), which is **not** implemented here:
the vision features in every test and benchmark are a deterministic **stand-in** (a seeded FP32
linear projector 1024 -> 7168 rounded once to BF16, or plain random BF16 of the right shape).

Code: contract `rl_engine/contracts/operators/k31_vision_merge.py`; ops
`rl_engine/ops/multimodal/k31_vision_merge.py`; faithful HF transcription
`rl_engine/reference/multimodal/k31_hf_merge.py`; kernel
`csrc/cuda/multimodal/k31_vision_merge.cu` (`_C.k31_vision_merge_forward/backward`); alignment
harness `rl_engine/validation/k31_vision/merge_alignment.py`; axes
`rl_engine/contracts/diagnostics/k31_vision_merge.py`; benchmark
`benchmarks/benchmark_kimi_k31_vision_merge.py`.

## Sources (public Hugging Face files, read and re-implemented, never imported)

* `moonshotai/Kimi-K3.1-Pro`: `media_utils.py` (`navit_resize_image`, `navit_patchify`),
  `kimi_k3_vision_processing.py` (`KimiK3VisionProcessor`), `kimi_k3_processor.py`
  (`make_image_prompt`), `preprocessor_config.json`, `config.json`, `tokenizer_config.json`.
* Sibling repo `moonshotai/Kimi-K3` (same vision_config, identical vision processor, same 168
  vision weight keys), `modeling_kimi_k3.py`: `tpool_patch_merger` (l.621),
  `MoonViT3dPretrainedModel.forward` (l.694), `PatchMergerMLPV2` (l.783),
  `KimiK3ForConditionalGeneration._merge_input_ids_with_image_features` (l.958-1090), call site in
  `forward` (l.1146-1170), generation-time placeholder check (l.1284).

## Contract

1. **Placeholder.** `<|media_pad|>`, id 163605 (`config.media_placeholder_token_id`,
   tokenizer_config). The processor emits **one** placeholder per image, inside
   `<|media_begin|>image {W}x{H}<|media_content|><|media_pad|><|media_end|>`
   (`make_image_prompt`). `[PAD]` is 163839, `ignore_index` -100.
2. **Grid.** `navit_resize_image` (reimplemented line for line, int() truncation, floor `//`):
   scale `= min(1, sqrt(65536 / (max(1, W//14) * max(1, H//14))), 7168/W, 7168/H)`;
   `new = max(1, int(size * scale))`; pad each side up to a multiple of 28; the processor's
   `grid_thws` row is `(1, (new_h+pad_h)/14, (new_w+pad_w)/14)`.
3. **Soft-token count.** `(h/2) * (w/2)` for any `t` (`tpool_patch_merger` averages the `t` frames
   and emits `(h/2*w/2, 4, 1024)` rows; `PatchMergerMLPV2` maps each `4*1024` row to one 7168-d
   feature). Examples: 224x224 -> grid (1,16,16) -> 64; 100x50 -> (1,4,8) -> 8; 1x1 -> (1,2,2) -> 1;
   29x29 -> (1,4,4) -> 4 (a `floor(size/28)` count would give 1); 4000x3000 -> (1,216,286) -> 15444;
   8000x8000 -> `int(8000*0.448..)=3586` (round() would give 3587) -> 16641. The shipped processor
   only emits images (t=1); `preprocess_medias` raises on other media. `t != 1` is accepted by the
   contract (count independent of `t`) but is unexercised by the processor.
4. **Expansion (HF merge time).** The prompt keeps one placeholder per image; at merge time the
   placeholder of image `i` occupies `feature_length_i` slots (`_token_occupation_table`, l.992-998).
   Images are consumed in row-major (batch, position) order of the placeholders. #placeholders !=
   #feature groups, or #soft-token slots != #feature rows, fails closed (we raise
   `K31VisionMergeError`; HF raises `RuntimeError`/`ValueError`).
5. **Interleaving.** Soft tokens of image `i` are contiguous; features are written to the non-text
   slots in row-major order (l.1060-1074): feature rows `0..N_0-1` to image 0, and so on.
6. **Mask / labels / padding.** `attention_mask` is True on every soft token (l.1077); labels of soft
   tokens are `ignore_index`; padded slots (`input_ids == [PAD]`) get a zero embedding (l.1085) and
   mask 0. Soft tokens attend like text: **causal**, no bidirectional image block (the language
   model receives only `attention_mask`/`position_ids`; there is no image-specific mask).
7. **Position ids.** `cumsum(attention_mask) - 1`, 1 where masked out (l.1078): sequential over the
   expanded sequence, no restart per image, no pooling. Trainer packed layout: `arange(len)` per
   request. Packed multi-sample batches: `cu_seqlens` over the expanded lengths, soft-token runs never
   cross a request boundary, no cross-request attention (golden `dense_attention_mask`).
8. **Cast.** Text embeddings are cast to the feature dtype before the merge (l.1157); there is no
   other cast. Our op requires the same dtype for text rows and features (no implicit cast; a
   mismatch fails closed). The contract feature tensor is BF16, rounded once (RNE) at the projector
   output.
9. **Train / rollout alignment.** The rollout and the trainer must expand each placeholder to the
   same count; equal feature bytes must give equal embedding bytes; position ids and masks must be
   equal per request. This is tested for a trainer packed batch vs rollout per-request prefill, chunked
   prefill (chunks of 1/2/3/5 rows split image runs at every offset) and prefix-cache hits
   (suffix merged from a cached prefix of 1, half, all-but-one token).

### What is and is not assumed

The modeling code is public, so injection, positions and masks are **transcribed, not assumed**.
Remaining assumptions / scope limits:

* The language-model decoder consumes `position_ids` as given (1-D rotary over the expanded
  sequence; `text_config` has no mrope field). The decoder itself is not run here.
* The **trainer packed layout** is our own: HF merge works on padded `[B, L, H]` batches, a trainer
  uses packed varlen. Equality is *tested* (A0 `hf_padded_batch_vs_packed`), not derived.
* HF quirk reproduced bit for bit, but outside the contract: `left_padding` is inferred from the
  batch (`not any(row ends with [PAD])`), and with **right** padding a shorter row that contains an
  image gets its soft tokens scattered to the wrong slots (`image_to_overwrite` skips the first
  `nb_image_pad` non-text slots, which are the image slots). Example in the tests:
  `right_pad_image_row_shorter`. The contract therefore requires left-padded batches (or the packed
  layout) for rollout.
* Video / temporal pooling is not exercised (no processor path).
* The HF padded merge is bit-reproduced for any batch the reference accepts; batches the reference
  rejects are rejected too.

## Operator

A merge is a pure row permutation: every output row is a text row, a feature row or a zero row.
`k31_vision_merge_forward(text_rows[N,H], vision_feats[F,H], src_map int32[R])` computes
`out[r] = src_map[r] in [0,N) ? text[src_map[r]] : in [N,N+F) ? feats[src_map[r]-N] : 0`. The map
is built once per batch on the CPU (`pack_batch.src_map` for the packed layout, `hf_merge_layout`
for the HF padded layout; identity on text rows and `T + f` on soft tokens in the packed layout,
so the result equals `masked_scatter` there). Backward is the same gather with the inverse maps:
`grad_text[i] = grad_out[inv_text[i]]`, `grad_feats[j] = grad_out[inv_feat[j]]`, -1 gives zero.

* One CTA (128 threads) per output row; 16-byte `ld.global.cs` / `st.global.cs`; 8 independent
  loads in flight per thread; dtype agnostic (rows must be a multiple of 16 B, tensors 16 B aligned).
* No atomics, no scatter, no masked_scatter order dependence; the result does not depend on grid
  shape. Each output row has exactly one writer.
* Fail closed (`validate_src_map`, one host sync, on by default): entries in range, **injective**
  (sort + adjacent compare), and for a full batch every feature row injected. Chunk / prefix-cache
  slices pass `complete=False`. The raw kernel additionally ignores out-of-range entries (zero
  row) so it never reads or writes out of bounds, and rejects CPU maps, non-contiguous tensors,
  dtype/hidden mismatches and misaligned rows.
* Inverse maps (`inverse_maps`) are a deterministic unique-index `index_put`; a trainer builds
  them once per batch next to the forward map (cost shown in the benchmark as "kernel + inverse").

## Matrix (`rl_engine/validation/k31_vision/merge_alignment.py`)

| row | factor | expectation |
|---|---|---|
| A0 | none: trainer packed vs rollout (HF merge transcription) per request, chunked prefill, prefix-cache hit, left-padded HF batch vs packed | bitwise zero (embeddings, position ids, masks) |
| A1 | masked_scatter with feature groups concatenated in the wrong image order | detected |
| A2 | soft-token count from `floor(size/28)` instead of the pad-up grid | detected (count differs, feature count mismatch fails closed) |
| A3 | positions restart per image | detected |
| A4 | FP32 projector output injected into an FP32 stream vs the single BF16 cast | detected (values differ; mixed dtype rejected) |
| C0 | request alone vs inside packed batches of different composition | bitwise zero |
| C1 | request order permuted (features permuted with their requests) | bitwise zero |
| C2 | repeated runs (forward x5, backward x3), kernel vs torch golden | bitwise zero |

Tests: `tests/ops/multimodal/test_k31_vision_merge.py` (kernel forward and backward byte-equal to
the index golden, `masked_scatter` and its autograd, and to the transcription of the HF function
including labels, left/right padding, 0 images, image at start/end, consecutive images, 16384-token
grid, T=1, dtypes, fail-closed), `tests/ops/multimodal/test_k31_vision_expand.py` (CPU: processor
geometry and rounding cases, expansion, positions, masks, HF layout hand cases),
`tests/validation/test_k31_vision_merge_alignment.py`, `tests/contracts/test_k31_vision_merge_axes.py`.

## Results (H20)

See `docs/assets/validation/kimi-k31-vision-merge/summary.md`, `results.json`,
`vision-merge-consistency.png`, `vision-merge-perf.png`, `vision-merge-roofline.png`.

Alignment: all 8 rows pass (A0, C0-C2 bitwise zero; A1-A4 defects detected).

Kernel vs torch (median ms, byte-equal outputs asserted before timing, H=7168 BF16, T=65536):
forward 0.534 ms regardless of image fraction vs `masked_scatter` 6.4-6.6 ms (12.0-12.4x) and
clone+index_copy 0.56-2.6 ms; backward 0.534-0.761 ms vs masked_scatter autograd 12.4-25.6 ms
(23-34x). The inverse-map build adds ~0.085 ms (built once per batch).

Roofline (H20, memory bound, copy kernel): forward 3.52 TB/s = 88% of the 4.0 TB/s datasheet HBM
and ~105% of the measured device copy bandwidth (3.35 TB/s; the streaming kernel slightly exceeds
that probe); backward 87-89.5% of datasheet. Bottleneck: HBM bandwidth (pure row copy, no
arithmetic); the remaining gap to the datasheet is the practical HBM ceiling. At small T (4096)
the kernel is launch bound (0.039 ms).

## Scope limits

Single GPU, no multi-GPU. Stand-in features (item 58 encoder not implemented, projector not
implemented; `PatchMergerMLPV2` only used to derive the feature count). The decoder is not run:
the evidence is on the merged embedding stream, position ids and masks, which is where train and
rollout can diverge. The kernel is generic CUDA (no SM90-specific instruction) and is built in the
default CUDA source list; it is not built for ROCm.
