# QW4-56 requirements / evidence / remaining gaps

Paste-ready table for a PR against #923. Do not treat live vLLM preprocess,
ROCm, or full WS1/WS2 multimodal chain as closed by this row.

Pinned model: `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`.

Issue row: *verl image/video data (geo3k path), processor (patch 16, temporal 2)
identical inputs for vLLM rollout* · *Extend verl VLM path*.

| Requirement | Actual change | Check / evidence and result | Remaining gap |
| --- | --- | --- | --- |
| Processor pin `patch_size=16` / `temporal_patch_size=2` / `merge_size=2` | [`vision_preprocess.py`](../../rl_engine/models/qwen4/vision_preprocess.py) | `test_processor_config_pins_patch16_temporal2` → pass; drift copy+ tamper → fail closed | none |
| HF class pins used by vLLM HF path (`Qwen2VLImageProcessorFast` / `Qwen3VLVideoProcessor`) | `assert_subprocessor_class_pins` (config JSON + runtime; Fast→non-Fast accepted) | config + runtime class checks → pass | none at processor layer |
| HF revision digests (configs + `processing_qwen4.py` / encoding / tokenization / `config.json`) | `assert_hf_revision_artifacts` + `assert_vision_config_matches_profile` | `test_hf_revision_artifact_digests_and_vision_config`, `test_hf_revision_artifact_digests_reject_tamper`, `test_revision_marker_mismatch_rejected`, `test_vision_config_profile_reject_drift` → pass | hub download into `.tmp_qwen4_upstream` still manual |
| Video fps pin (= released processor `fps=2`, not 24) | `DEFAULT_VIDEO_FPS`, `assert_fps_matches_pin`, `assert_video_fps_pin`, `assert_video_metadata_pins`, single `_derive_video_metadata` | metadata drift + **absolute** `fps=` kwarg override (`test_process_paths_reject_fps_kwarg_override`) → pass | none |
| Video metadata semantics (`total_num_frames` = source length, `frames_indices` = absolute, `duration` = source seconds) | `make_video_metadata` (+ explicit validation) | `test_make_video_metadata_source_frame_semantics` + 9 negative params → pass | duration of a *sub-sampled* subset still supplied by the caller |
| Image preprocess + tower consume | `process_images` | fixture + tower smoke, `test_process_image_fixture_shapes_and_tower_consume` → pass | none |
| Smart-resize / aspect-ratio path | large + tiny + wide images | `test_smart_resize_min_pixels_and_aspect_ratio` → pass | none |
| Video temporal contract | reject `n<2`; odd frames `T=ceil(n/2)` | `test_video_rejects_shorter_than_temporal_patch_and_pads_odd_frames`, `test_process_videos_rejects_short_clip_and_heterogeneous_fps` → pass | none |
| Train / rollout helper SSOT determinism (separate processor instances) | `process_for_train` / `process_for_vllm_rollout` (same helper; **not** live vLLM) | `test_ssot_train_and_rollout_helpers_deterministic_*` → pass | live vLLM is the `_call_hf_processor` gate |
| geo3k / verl schema (`data_source`, `<image>` count) | `assert_geo3k_verl_sample` | happy path + reward/extra/message/images drift → pass | corpus not vendored |
| geo3k media encodings (PIL / `str` / `Path` / `{"bytes"}` / `{"image"}` / `{"path"}`) | `_load_geo3k_image` | `test_load_geo3k_image_accepts_all_verl_encodings` + rejects bad entries → pass | none |
| geo3k → verl `_build_messages` (string **and** structured content, multi-image, `<video>`) | `build_verl_vlm_messages` + AST bridge to FinAgent/verl | placeholder order + **upstream ``RLHFDataset._build_messages`` type-sequence golden** → pass | does not patch verl itself |
| geo3k → full processor, single **and** multi image | `process_geo3k_verl_sample_full` | pixels ≡ vision-only, `input_ids` / `mm_token_type_ids` image-token count → pass | image-only (video rejected by design here) |
| Full `Qwen4VLProcessor` related outputs | loader + fail-closed glue shim | image/video full vs sub-processor, glue idempotence, missing-`video_metadata` reject → pass | stock `AutoProcessor.from_pretrained` still needs shim |
| Single video-metadata derivation for both paths | `_derive_video_metadata` | `test_full_and_subprocessor_derive_identical_video_metadata` (field-by-field) → pass | none |
| Fail-closed without processor checkout | `test_processor_checkout_required_fail_closed` | pass when checkout present; **fails** CI if missing | none |
| Fail-closed when tokenizer present but xgrammar missing | `test_full_processor_deps_fail_closed_when_tokenizer_present` | pass with `.[qwen4-vision]` | none |
| pyproject `transformers==5.13.1` (repo pin; no fleet downgrade) | pin + runtime assert + `ci/scripts/run_gpu_ci.sh` | `test_transformers_runtime_matches_pyproject_pin` → pass | HF≥5.26 gold stays in isolated `.venv_hf526` |
| Live vLLM preprocess pixel parity | `_live_vllm_preprocess_check.py` via `RL_KERNEL_VLLM_PYTHON` (ours ≡ Auto* ≡ vLLM HF classes) | `test_live_vllm_preprocess_parity` → skip unless env set | none at processor-class layer |
| Live vLLM `_call_hf_processor` inputs | `_live_vllm_call_hf_processor_check.py` via `RL_KERNEL_VLLM_PYTHON` (**no 35B weights**) | pixels/grids/**expanded `input_ids`** vs `Qwen3VLMultiModalProcessor` | full LLM / tower features are QW4-57+ |
| geo3k `fetch_image` uses Qwen4 `patch_size=16` (factor 32) | `_smart_resize_like_verl(..., image_patch_size=16)` | `test_prepare_geo3k_image_for_processor_applies_verl_smart_resize` asserts verl formula; 2048×1536 stays 2048×1536 (factor 28 would yield 2044×1540) | none |
| Platform ROCm | — | hip unset → **INCONCLUSIVE** | MI35x smoke |
| mRoPE / ViT / merger / full VLM GRPO | out of scope | — | QW4-59 / 57 / 58 / 60 |

## Dual path contract (must say in PR)

1. **Vision SSOT:** pinned `AutoImageProcessor` / `AutoVideoProcessor`.
2. **verl geo3k path:** schema → `_build_messages`-compatible structured content → optional full processor; pixels must match SSOT.
3. **vLLM-facing:** same SSOT helper with independent processor instances. **Live vLLM engine bitmap identity is not claimed** until the engine-level gate passes.

## Audit follow-up (this revision)

Fixed after the first strict review:

1. **fps drift bug:** a caller-supplied `VideoMetadata(fps=24)` used to be accepted
   silently by `process_videos` / `process_conversation_with_full_processor`. Now
   `assert_video_metadata_pins` rejects any clip whose fps != `DEFAULT_VIDEO_FPS`,
   whose `frames_indices` are missing / shorter than one temporal patch / not
   monotonic / out of range, whose `total_num_frames` < `temporal_patch_size`, or
   whose `duration` != `total_num_frames / fps`.
2. **duplicated derivation:** the video-metadata loop existed twice (sub-processor
   path and full-processor path). Extracted `_derive_video_metadata` so the two
   paths cannot diverge; a test compares every metadata field across both paths.
3. **`total_num_frames` semantics:** it is the *source* clip length, not the
   sampled count, and `duration` is source seconds. `make_video_metadata` now
   takes `total_num_frames=`/`duration=` and validates the invariants.
4. **structured content ignored sample media:** `build_verl_vlm_messages` skipped
   pre-structured `content` lists, then failed with a confusing unbalanced-offset
   error. It now binds bare `{"type": "image"}` / `{"type": "video"}` parts to the
   sample media in reading order, and leaves already-bound parts untouched.
5. **test isolation break (pre-existing, found by the audit):** `hf526_env.restore_interpreter()`
   deleted *every* module imported inside the 5.26 venv. That dropped
   `torchvision` (whose Meta kernel registration is global) and the venv's
   `kernels` package, so the next module failed with
   `already a kernel registered ... roi_align` or `Either a revision or a version
   must be specified`. It now only tears down the venv-owned import roots
   (`transformers`, `huggingface_hub`, `tokenizers`, `kernels`, `hf_xet`).
   `tests/models/qwen4` now passes as a directory (135 passed) and not only per file.

Test count: `tests/models/qwen4/test_vision_preprocess56.py` = 81 tests
(80 passed + 1 ROCm skip); whole `tests/models/qwen4/` = 142 passed, 5 skipped.

Follow-ups closed in the final pass:

9. **verl `_build_messages` golden:** AST-loads FinAgent/verl
   ``RLHFDataset._build_messages`` via :mod:`rl_engine.models.qwen4.verl_bridge`
   (no ``ray``/``datasets`` import) and asserts type-sequence + PIL binding parity
   for single- and multi-image geo3k-style rows.
10. **vLLM `_call_hf_processor` inputs:** live script drives the real
    ``Qwen3VLMultiModalProcessor._call_hf_processor`` (image + video branches)
    with a lite ``InputProcessingContext`` stand-in — **no 35B weights** — and
    proves bitwise pixel/grid identity vs our SSOT.

Final-review regressions (caught on the last pass):

6. **`fps=` kwarg could retarget the pin:** `process_for_train(..., fps=24)` used to
   build metadata at 24 and validate *relative to 24*, so train/rollout could still
   diverge. Now `assert_fps_matches_pin` rejects any rate other than
   `DEFAULT_VIDEO_FPS=2.0` at every entry (sub-processor, full processor, metadata pins).
7. **Empty media batches:** `process_images([])` previously bubbled an HF
   `IndexError`; both image and video empty batches now fail closed with a clear
   `ValueError`.
8. **CI pin drift (reverted):** do **not** downgrade the repo-wide pin to fleet
   `5.12.1`. Keep `transformers==5.13.1` in pyproject + `run_gpu_ci.sh`; HF≥5.26
   gold remains an isolated `.venv_hf526`. geo3k rows require `qwen-vl-utils`
   (`fetch_image` / smart_resize) via the `qwen4-vision` extra.

## Explicit non-claims

- Live vLLM **tower features** / full LLM rollout (QW4-57–60); preprocess + `_call_hf_processor` **inputs** are gated
- Vendored full Geometry3k corpus (schema + fixture path only; optional parquet smoke remains optional)
- In-tree patch of verl itself (we golden-test against FinAgent/verl source, we do not modify it)
- ROCm MI350X/MI355X parity
- QW4-59/60 chain
- Video samples through the geo3k/verl row schema (geo3k ships images only; the video
  fixtures are synthetic and driven through `process_videos` / `_call_hf_processor`)
