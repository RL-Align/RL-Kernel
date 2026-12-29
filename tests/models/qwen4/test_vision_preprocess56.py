# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-56 vision preprocess gates: pin + geo3k VLM path + train≡vLLM + resize."""

from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import transformers
from PIL import Image

from rl_engine.models.qwen4.spec import HF_REVISION, VISION_PROFILE
from rl_engine.models.qwen4.vision_merger import (
    Qwen4VisionTower,
    merged_token_count,
)
from rl_engine.models.qwen4.vision_preprocess import (
    DEFAULT_VIDEO_FPS,
    EXPECTED_IMAGE_PROCESSOR_TYPE,
    EXPECTED_VIDEO_PROCESSOR_TYPE,
    GEO3K_DATA_SOURCE,
    PYPROJECT_TRANSFORMERS_PIN,
    assert_batches_bitwise_equal,
    assert_geo3k_verl_sample,
    assert_hf_revision_artifacts,
    assert_processor_config_pins,
    assert_subprocessor_class_pins,
    assert_video_fps_pin,
    assert_vision_config_matches_profile,
    batch_to_mapping,
    build_verl_vlm_messages,
    expected_temporal_grid_t,
    load_image_processor,
    load_qwen4_vl_processor,
    load_video_processor,
    make_video_metadata,
    process_conversation_with_full_processor,
    process_for_train,
    process_for_vllm_rollout,
    process_geo3k_verl_sample,
    process_geo3k_verl_sample_full,
    process_images,
    process_videos,
    summarize_processor_pins,
    tokenizer_assets_present,
)
from tests.models.qwen4.processor_compat import (
    live_vllm_preprocess_status,
    load_qwen4_vl_processor_with_compat_glue,
    resolve_vllm_python,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROCESSOR_DIR = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
_LIVE_VLLM_PREPROCESS = Path(__file__).resolve().parent / "_live_vllm_preprocess_check.py"
HAS_PROCESSOR = (PROCESSOR_DIR / "preprocessor_config.json").is_file()
HAS_TOKENIZER = HAS_PROCESSOR and tokenizer_assets_present(PROCESSOR_DIR)
try:
    import qwen_vl_utils  # noqa: F401

    HAS_QWEN_VL_UTILS = True
except Exception:  # pragma: no cover
    HAS_QWEN_VL_UTILS = False


def _tokenizer_importable() -> bool:
    if not HAS_TOKENIZER:
        return False
    try:
        import xgrammar  # noqa: F401
    except ImportError:
        return False
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(str(PROCESSOR_DIR), trust_remote_code=True)
    except Exception:
        return False
    return True


HAS_FULL_PROCESSOR = _tokenizer_importable()


def test_processor_checkout_required_fail_closed() -> None:
    """CI without ``.tmp_qwen4_upstream`` must fail this row, not skip-green."""
    assert HAS_PROCESSOR, (
        "QW4-56 requires pinned processor checkout at "
        f"{PROCESSOR_DIR} (HF Qwen/Qwen4-35B-A3B@{HF_REVISION}: "
        "preprocessor_config.json, video_preprocessor_config.json, "
        "processing_qwen4.py, …). Populate the dir before claiming this row."
    )


def test_full_processor_deps_fail_closed_when_tokenizer_present() -> None:
    """Tokenizer in checkout ⇒ xgrammar + AutoTokenizer must work (no skip-green)."""
    if not HAS_TOKENIZER:
        pytest.skip("tokenizer artifacts not present in processor checkout")
    assert HAS_FULL_PROCESSOR, (
        "tokenizer assets exist under "
        f"{PROCESSOR_DIR} but Qwen4Tokenizer/xgrammar failed to load. "
        "Install optional extra: pip install -e '.[qwen4-vision]'"
    )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_processor_config_pins_patch16_temporal2() -> None:
    pins = assert_processor_config_pins(PROCESSOR_DIR)
    assert pins["image"]["patch_size"] == VISION_PROFILE["patch_size"]
    assert pins["image"]["temporal_patch_size"] == VISION_PROFILE["temporal_patch_size"]
    assert pins["image"]["merge_size"] == VISION_PROFILE["spatial_merge_size"]
    assert pins["video"]["patch_size"] == VISION_PROFILE["patch_size"]
    assert pins["video"]["temporal_patch_size"] == VISION_PROFILE["temporal_patch_size"]
    classes = assert_subprocessor_class_pins(PROCESSOR_DIR)
    assert classes["image_processor_type"] == EXPECTED_IMAGE_PROCESSOR_TYPE
    assert classes["video_processor_type"] == EXPECTED_VIDEO_PROCESSOR_TYPE
    # transformers≥5.12 drops the Fast suffix at runtime; config JSON still says Fast.
    assert classes["image_processor_runtime"] in {
        "Qwen2VLImageProcessorFast",
        "Qwen2VLImageProcessor",
    }
    assert classes["video_processor_runtime"] == EXPECTED_VIDEO_PROCESSOR_TYPE
    summary = summarize_processor_pins()
    assert summary["patch_size"] == 16
    assert summary["temporal_patch_size"] == 2
    assert summary["default_video_fps"] == DEFAULT_VIDEO_FPS
    assert summary["geo3k_data_source"] == GEO3K_DATA_SOURCE


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_hf_revision_artifact_digests_and_vision_config() -> None:
    checked = assert_hf_revision_artifacts(PROCESSOR_DIR, require_tokenizer=HAS_TOKENIZER)
    assert "preprocessor_config.json" in checked
    assert "processing_qwen4.py" in checked
    assert "config.json" in checked
    assert "encoding_qwen4.py" in checked
    vision = assert_vision_config_matches_profile(PROCESSOR_DIR)
    assert vision["patch_size"] == 16
    marker = PROCESSOR_DIR / "QW4_HF_REVISION.txt"
    if marker.is_file():
        assert marker.read_text(encoding="utf-8").strip() == HF_REVISION


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_video_fps_matches_released_processor_default() -> None:
    fps = assert_video_fps_pin(PROCESSOR_DIR)
    assert fps == DEFAULT_VIDEO_FPS == 2.0


def test_transformers_runtime_matches_pyproject_pin() -> None:
    """Runtime transformers must match pyproject pin (5.13.1)."""
    runtime = transformers.__version__
    summary = summarize_processor_pins()
    assert summary["pyproject_transformers_pin"] == PYPROJECT_TRANSFORMERS_PIN
    assert runtime == PYPROJECT_TRANSFORMERS_PIN, (
        f"transformers runtime={runtime} != pinned {PYPROJECT_TRANSFORMERS_PIN}; "
        "install the pyproject pin (transformers==5.13.1)"
    )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_image_fixture_shapes_and_tower_consume() -> None:
    image = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    batch = process_images([image], processor_dir=PROCESSOR_DIR)
    assert batch.modality == "image"
    assert batch.pixel_values is not None and batch.image_grid_thw is not None
    assert batch.pixel_values.ndim == 2
    patch = (
        3
        * int(VISION_PROFILE["temporal_patch_size"])
        * int(VISION_PROFILE["patch_size"])
        * int(VISION_PROFILE["patch_size"])
    )
    assert batch.pixel_values.shape[1] == patch
    grid = batch.tower_grid_thw()
    n_tokens = int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum().item())
    assert batch.pixel_values.shape[0] == n_tokens
    merge_unit = int(VISION_PROFILE["spatial_merge_size"]) ** 2
    assert merged_token_count(grid) == n_tokens // merge_unit

    # Shape smoke only: use HF-eager backend so preprocess tests stay
    # independent of DetGemmOp / bf16 requirements.
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch").eval()
    with torch.no_grad():
        out = tower(batch.tower_pixel_values(), grid)
    assert out.pooler_output.shape[0] == merged_token_count(grid)
    assert out.pooler_output.shape[1] == int(VISION_PROFILE["out_hidden_size"])


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_smart_resize_min_pixels_and_aspect_ratio() -> None:
    """Exercise HF smart-resize: tiny inputs upscale; aspect changes grid."""
    tiny = Image.new("RGB", (16, 16), (1, 2, 3))
    wide = Image.new("RGB", (256, 128), (4, 5, 6))
    large = Image.new("RGB", (2048, 1536), (7, 8, 9))
    b_tiny = process_images([tiny], processor_dir=PROCESSOR_DIR)
    b_wide = process_images([wide], processor_dir=PROCESSOR_DIR)
    b_large = process_images([large], processor_dir=PROCESSOR_DIR)
    assert b_tiny.image_grid_thw is not None
    # shortest_edge=65536 forces upscale far beyond native 16×16 patches.
    assert int(b_tiny.image_grid_thw[0, 1].item()) >= 16
    assert int(b_tiny.image_grid_thw[0, 2].item()) >= 16
    assert b_wide.image_grid_thw is not None and b_large.image_grid_thw is not None
    assert not torch.equal(b_wide.image_grid_thw, b_large.image_grid_thw)
    # train≡vLLM on a resize-heavy image with separate processor instances
    train_proc = load_image_processor(PROCESSOR_DIR)
    rollout_proc = load_image_processor(PROCESSOR_DIR)
    train = process_for_train(images=[large], image_processor=train_proc)
    rollout = process_for_vllm_rollout(images=[large], image_processor=rollout_proc)
    assert_batches_bitwise_equal(train, rollout)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_video_temporal_patch2_grid_with_pinned_metadata() -> None:
    frames = _synthetic_video_frames(n_frames=4)
    meta = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS, height=64, width=64)
    batch = process_videos(
        [frames],
        processor_dir=PROCESSOR_DIR,
        video_metadata=[meta],
        do_sample_frames=False,
        return_metadata=True,
    )
    assert batch.modality == "video"
    assert batch.pixel_values_videos is not None and batch.video_grid_thw is not None
    assert batch.video_metadata is not None
    assert float(batch.video_metadata[0].fps) == DEFAULT_VIDEO_FPS
    grid = batch.tower_grid_thw()
    assert int(grid[0, 0].item()) == expected_temporal_grid_t(4)
    n_tokens = int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum().item())
    assert batch.pixel_values_videos.shape[0] == n_tokens

    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch").eval()
    with torch.no_grad():
        out = tower(batch.tower_pixel_values(), grid)
    assert out.last_hidden_state.shape[0] == n_tokens


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_video_rejects_shorter_than_temporal_patch_and_pads_odd_frames() -> None:
    with pytest.raises(ValueError, match="temporal_patch_size"):
        process_videos(
            [_synthetic_video_frames(n_frames=1, height=32, width=32)],
            processor_dir=PROCESSOR_DIR,
        )
    # Odd length is accepted by HF via temporal padding; T == ceil(n/temporal).
    frames = _synthetic_video_frames(n_frames=3, height=32, width=32)
    batch = process_videos([frames], processor_dir=PROCESSOR_DIR)
    assert batch.video_grid_thw is not None
    assert int(batch.video_grid_thw[0, 0].item()) == expected_temporal_grid_t(3)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_ssot_train_and_rollout_helpers_deterministic_image_separate_processors() -> None:
    """SSOT/determinism: two independent processor instances, same helper path.

    This is **not** a live vLLM comparison — both entries call the same
    pinned HF sub-processor helper. External vLLM parity is
    ``test_live_vllm_call_hf_processor_parity``.
    """
    image = Image.open(FIXTURES / "qw4_56_rect_48x80.png").convert("RGB")
    train_proc = load_image_processor(PROCESSOR_DIR)
    rollout_proc = load_image_processor(PROCESSOR_DIR)
    assert train_proc is not rollout_proc
    train = process_for_train(images=[image], image_processor=train_proc)
    rollout = process_for_vllm_rollout(images=[image], image_processor=rollout_proc)
    assert_batches_bitwise_equal(train, rollout)
    mapping = batch_to_mapping(train)
    assert "pixel_values" in mapping and "image_grid_thw" in mapping


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_ssot_train_and_rollout_helpers_deterministic_video_separate_processors() -> None:
    """SSOT/determinism for video; live vLLM is a separate env-gated check."""
    frames = _synthetic_video_frames(n_frames=2, height=48, width=48)
    meta = make_video_metadata(n_frames=2, fps=DEFAULT_VIDEO_FPS, height=48, width=48)
    train_proc = load_video_processor(PROCESSOR_DIR)
    rollout_proc = load_video_processor(PROCESSOR_DIR)
    assert train_proc is not rollout_proc
    train = process_for_train(videos=[frames], video_processor=train_proc, video_metadata=[meta])
    rollout = process_for_vllm_rollout(
        videos=[frames], video_processor=rollout_proc, video_metadata=[meta]
    )
    assert_batches_bitwise_equal(train, rollout)
    mapping = batch_to_mapping(train)
    assert "pixel_values_videos" in mapping and "video_grid_thw" in mapping


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_multi_image_batch_grid_rows() -> None:
    images = [
        Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB"),
        Image.open(FIXTURES / "qw4_56_rect_48x80.png").convert("RGB"),
    ]
    batch = process_images(images, processor_dir=PROCESSOR_DIR)
    assert batch.image_grid_thw is not None
    assert batch.image_grid_thw.shape[0] == 2
    n_tokens = int(
        (batch.image_grid_thw[:, 0] * batch.image_grid_thw[:, 1] * batch.image_grid_thw[:, 2])
        .sum()
        .item()
    )
    assert batch.pixel_values is not None
    assert batch.pixel_values.shape[0] == n_tokens


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_rejects_both_or_neither_modality() -> None:
    image = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    with pytest.raises(ValueError, match="exactly one"):
        process_for_train(processor_dir=PROCESSOR_DIR)
    with pytest.raises(ValueError, match="exactly one"):
        process_for_train(
            images=[image],
            videos=[_synthetic_video_frames(2)],
            processor_dir=PROCESSOR_DIR,
        )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
@pytest.mark.skipif(not HAS_QWEN_VL_UTILS, reason="qwen-vl-utils missing")
def test_geo3k_verl_sample_schema_and_ssot_determinism() -> None:
    """geo3k schema + SSOT determinism across train/rollout helper aliases."""
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    meta = assert_geo3k_verl_sample(sample)
    assert meta["data_source"] == GEO3K_DATA_SOURCE
    assert meta["n_image_placeholders"] == meta["n_images"] == 1
    train = process_geo3k_verl_sample(
        sample, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES, path="train"
    )
    rollout = process_geo3k_verl_sample(
        sample, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES, path="vllm"
    )
    assert_batches_bitwise_equal(train, rollout)
    assert train.extra["ground_truth"] == "42"


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
@pytest.mark.skipif(not HAS_QWEN_VL_UTILS, reason="qwen-vl-utils missing")
def test_geo3k_verl_build_messages_matches_placeholder_order() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    messages, images, videos = build_verl_vlm_messages(sample, fixture_dir=FIXTURES)
    assert videos == []
    assert len(images) == 1
    content = messages[0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "image"
    assert any(part.get("type") == "text" for part in content)


def test_geo3k_verl_sample_rejects_bad_schema() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        assert_geo3k_verl_sample({"prompt": [], "images": []})
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    bad = dict(sample)
    bad["data_source"] = "not-geo3k"
    with pytest.raises(ValueError, match="data_source"):
        assert_geo3k_verl_sample(bad)
    bad2 = dict(sample)
    bad2["prompt"] = [{"role": "user", "content": "no placeholder"}]
    with pytest.raises(ValueError, match="placeholder"):
        assert_geo3k_verl_sample(bad2)


@pytest.mark.skipif(
    not HAS_FULL_PROCESSOR,
    reason="full Qwen4VLProcessor needs tokenizer assets + xgrammar",
)
@pytest.mark.skipif(not HAS_QWEN_VL_UTILS, reason="qwen-vl-utils missing")
def test_geo3k_verl_full_processor_pixels_match_vision_only() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    vision = process_geo3k_verl_sample(
        sample, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES, path="train"
    )
    full = process_geo3k_verl_sample_full(sample, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES)
    assert full.pixel_values is not None and vision.pixel_values is not None
    assert torch.equal(full.pixel_values, vision.pixel_values)
    assert torch.equal(full.image_grid_thw, vision.image_grid_thw)
    assert full.input_ids is not None and full.mm_token_type_ids is not None
    assert int((full.mm_token_type_ids == 1).sum().item()) > 0


@pytest.mark.skipif(
    not HAS_FULL_PROCESSOR,
    reason="full Qwen4VLProcessor needs tokenizer assets + xgrammar",
)
def test_full_processor_image_pixels_match_subprocessor() -> None:
    image = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    vision_only = process_images([image], processor_dir=PROCESSOR_DIR)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe the figure."},
            ],
        }
    ]
    full_a = process_conversation_with_full_processor(
        messages, images=[image], processor_dir=PROCESSOR_DIR
    )
    full_b = process_conversation_with_full_processor(
        messages,
        images=[image],
        processor=load_qwen4_vl_processor_with_compat_glue(PROCESSOR_DIR),
    )
    assert full_a.pixel_values is not None and vision_only.pixel_values is not None
    assert torch.equal(full_a.pixel_values, vision_only.pixel_values)
    assert torch.equal(full_a.image_grid_thw, vision_only.image_grid_thw)
    assert torch.equal(full_a.pixel_values, full_b.pixel_values)
    merge = int(VISION_PROFILE["spatial_merge_size"]) ** 2
    n_mm = int((full_a.mm_token_type_ids == 1).sum().item())
    expected = int(vision_only.image_grid_thw[0].prod().item()) // merge
    assert n_mm == expected


@pytest.mark.skipif(
    not HAS_FULL_PROCESSOR,
    reason="full Qwen4VLProcessor needs tokenizer assets + xgrammar",
)
def test_full_processor_video_pixels_match_subprocessor() -> None:
    frames = _synthetic_video_frames(n_frames=4, height=48, width=48)
    meta = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS, height=48, width=48)
    vision_only = process_videos(
        [frames],
        processor_dir=PROCESSOR_DIR,
        video_metadata=[meta],
        do_sample_frames=False,
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": "What happens?"},
            ],
        }
    ]
    full = process_conversation_with_full_processor(
        messages,
        videos=[frames],
        video_metadata=[meta],
        do_sample_frames=False,
        processor_dir=PROCESSOR_DIR,
    )
    assert full.pixel_values_videos is not None
    assert torch.equal(full.pixel_values_videos, vision_only.pixel_values_videos)
    assert torch.equal(full.video_grid_thw, vision_only.video_grid_thw)
    assert set(torch.unique(full.mm_token_type_ids).tolist()) <= {0, 2}


def test_live_vllm_preprocess_parity() -> None:
    """Live vLLM-env: ours ≡ Auto*Processor ≡ vLLM's HF image/video classes."""
    status = live_vllm_preprocess_status()
    vpy = status.get("python") or resolve_vllm_python()
    if not status["available"] or vpy is None:
        pytest.skip(
            "live vLLM preprocess INCONCLUSIVE: "
            f"{status['reason']}. Set RL_KERNEL_VLLM_PYTHON to an interpreter "
            "that can `import vllm, torch`."
        )
    assert _LIVE_VLLM_PREPROCESS.is_file(), _LIVE_VLLM_PREPROCESS
    from tests.models.qwen4.processor_compat import _vllm_ld_library_path

    env = {
        **os.environ,
        "LD_LIBRARY_PATH": _vllm_ld_library_path(vpy),
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }
    proc = subprocess.run(
        [vpy, str(_LIVE_VLLM_PREPROCESS)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0 or "PASS" not in proc.stdout:
        pytest.fail(
            f"live vLLM preprocess check failed (python={vpy}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


def test_rocm_track_marked_inconclusive_without_hip() -> None:
    if getattr(torch.version, "hip", None):
        pytest.skip("HIP present; ROCm smoke belongs on MI35x runners")
    pytest.skip(
        "ROCm track INCONCLUSIVE: torch.version.hip is unset on this host; "
        "QW4-56 CUDA processor pins are gated above"
    )


def _synthetic_video_frames(
    n_frames: int = 4, height: int = 64, width: int = 64
) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for index in range(n_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = (index * 40) % 256
        frame[..., 1] = np.arange(width, dtype=np.uint8)[None, :]
        frame[..., 2] = np.arange(height, dtype=np.uint8)[:, None]
        frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# QW4-56 audit follow-up: pinned video metadata + fail-closed negative paths.
# ---------------------------------------------------------------------------


def test_make_video_metadata_source_frame_semantics() -> None:
    """``total_num_frames`` is the source length; ``duration`` is source seconds."""
    meta = make_video_metadata(n_frames=4, fps=2.0, height=32, width=48)
    assert meta.total_num_frames == 4
    assert meta.frames_indices == [0, 1, 2, 3]
    assert meta.fps == 2.0
    assert meta.duration == 2.0
    assert (meta.height, meta.width) == (32, 48)

    # Pre-sampled subset of a longer clip: keep source length and indices.
    sampled = make_video_metadata(
        n_frames=4, fps=2.0, frames_indices=[0, 12, 24, 36], total_num_frames=40
    )
    assert sampled.total_num_frames == 40
    assert sampled.frames_indices == [0, 12, 24, 36]
    assert sampled.duration == 20.0
    assert sampled.timestamps == [0.0, 6.0, 12.0, 18.0]
    assert sampled.sampled_fps == 4 / 40 * 2.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_frames": 0}, "n_frames must be"),
        ({"n_frames": 2, "fps": 0.0}, "fps must be positive"),
        ({"n_frames": 2, "fps": None}, "fps must be positive"),
        ({"n_frames": 2, "frames_indices": [0]}, "frames_indices length"),
        ({"n_frames": 3, "frames_indices": [0, 2, 1]}, "non-decreasing"),
        ({"n_frames": 2, "frames_indices": [-1, 0]}, "out of range"),
        (
            {"n_frames": 2, "frames_indices": [0, 9], "total_num_frames": 8},
            "out of range",
        ),
        ({"n_frames": 2, "total_num_frames": 1}, "total_num_frames"),
        (
            {"n_frames": 2, "total_num_frames": 10},
            "frames_indices required",
        ),
    ],
)
def test_make_video_metadata_rejects_bad_inputs(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_video_metadata(**kwargs)


def test_assert_video_metadata_pins_rejects_drift() -> None:
    from rl_engine.models.qwen4.vision_preprocess import assert_video_metadata_pins

    good = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    assert assert_video_metadata_pins([good]) == (good,)

    fps24 = make_video_metadata(n_frames=4, fps=24.0)
    with pytest.raises(ValueError, match="pinned fps"):
        assert_video_metadata_pins([fps24], fps=DEFAULT_VIDEO_FPS)

    no_fps = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(no_fps, "fps", None)
    with pytest.raises(ValueError, match="fps is None"):
        assert_video_metadata_pins([no_fps])

    no_indices = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(no_indices, "frames_indices", None)
    with pytest.raises(ValueError, match="frames_indices is None"):
        assert_video_metadata_pins([no_indices])

    empty_indices = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(empty_indices, "frames_indices", [])
    with pytest.raises(ValueError, match="frames_indices is empty"):
        assert_video_metadata_pins([empty_indices])

    short = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(short, "total_num_frames", 1)
    with pytest.raises(ValueError, match="temporal_patch_size"):
        assert_video_metadata_pins([short])

    clipped = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(clipped, "total_num_frames", 3)
    with pytest.raises(ValueError, match="keeps 4 frames"):
        assert_video_metadata_pins([clipped])

    short_indices = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(short_indices, "frames_indices", [0])
    with pytest.raises(ValueError, match="frames_indices has 1"):
        assert_video_metadata_pins([short_indices])

    bad_duration = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(bad_duration, "duration", 99.0)
    with pytest.raises(ValueError, match="duration"):
        assert_video_metadata_pins([bad_duration])

    with pytest.raises(ValueError, match="must not be empty"):
        assert_video_metadata_pins([])


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_videos_rejects_unpinned_metadata() -> None:
    """A caller-supplied fps=24 metadata must fail, not silently ship 24 fps."""
    frames = _synthetic_video_frames(n_frames=4, height=32, width=32)
    proc = load_video_processor(PROCESSOR_DIR)
    fps24 = make_video_metadata(n_frames=4, fps=24.0, height=32, width=32)
    with pytest.raises(ValueError, match="pinned fps"):
        process_videos([frames], video_processor=proc, video_metadata=[fps24])

    with pytest.raises(ValueError, match="video_metadata length"):
        process_videos(
            [frames],
            video_processor=proc,
            video_metadata=[
                make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS, height=32, width=32),
                make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS, height=32, width=32),
            ],
        )

    # Non-contiguous source indices at the pinned fps stay accepted.
    sampled = make_video_metadata(
        n_frames=4,
        fps=DEFAULT_VIDEO_FPS,
        height=32,
        width=32,
        frames_indices=[0, 2, 4, 6],
        total_num_frames=8,
    )
    batch = process_videos([frames], video_processor=proc, video_metadata=[sampled])
    assert batch.video_metadata is not None
    assert batch.video_metadata[0].frames_indices == [0, 2, 4, 6]
    assert batch.video_grid_thw is not None
    assert int(batch.video_grid_thw[0, 0].item()) == expected_temporal_grid_t(4)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_videos_rejects_short_clip_and_heterogeneous_fps() -> None:
    proc = load_video_processor(PROCESSOR_DIR)
    with pytest.raises(ValueError, match="temporal_patch_size"):
        process_videos(
            [_synthetic_video_frames(n_frames=1, height=32, width=32)],
            video_processor=proc,
        )

    clip_a = _synthetic_video_frames(n_frames=2, height=32, width=32)
    clip_b = _synthetic_video_frames(n_frames=4, height=32, width=32)
    meta_a = make_video_metadata(n_frames=2, fps=DEFAULT_VIDEO_FPS, height=32, width=32)
    meta_b = make_video_metadata(n_frames=4, fps=24.0, height=32, width=32)
    with pytest.raises(ValueError, match="pinned fps"):
        process_videos(
            [clip_a, clip_b],
            video_processor=proc,
            video_metadata=[meta_a, meta_b],
        )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_videos_accepts_pil_frame_sequences() -> None:
    proc = load_video_processor(PROCESSOR_DIR)
    frames = [Image.new("RGB", (32, 32), (index * 10, 0, 0)) for index in range(4)]
    batch = process_videos([frames], video_processor=proc)
    assert batch.pixel_values_videos is not None
    assert batch.video_grid_thw is not None
    assert batch.video_metadata is not None
    # PIL frames have no ``shape``; height/width must come from the image attrs.
    assert (batch.video_metadata[0].height, batch.video_metadata[0].width) == (32, 32)


@pytest.mark.skipif(not HAS_FULL_PROCESSOR, reason="needs tokenizer + xgrammar")
def test_full_and_subprocessor_derive_identical_video_metadata() -> None:
    """One derivation function -> the two paths cannot drift on fps/indices."""
    frames = _synthetic_video_frames(n_frames=4, height=32, width=32)
    full = process_conversation_with_full_processor(
        [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": "Describe the clip."},
                ],
            }
        ],
        videos=[frames],
        processor_dir=PROCESSOR_DIR,
        add_generation_prompt=False,
    )
    sub = process_videos([frames], processor_dir=PROCESSOR_DIR)
    assert full.video_metadata is not None and sub.video_metadata is not None
    assert len(full.video_metadata) == len(sub.video_metadata) == 1
    for left, right in zip(full.video_metadata, sub.video_metadata, strict=True):
        assert left.total_num_frames == right.total_num_frames
        assert left.fps == right.fps
        assert left.frames_indices == right.frames_indices
        assert left.duration == right.duration
        assert (left.height, left.width) == (right.height, right.width)
    assert full.pixel_values_videos is not None and sub.pixel_values_videos is not None
    assert torch.equal(full.pixel_values_videos, sub.pixel_values_videos)


@pytest.mark.skipif(not HAS_FULL_PROCESSOR, reason="needs tokenizer + xgrammar")
def test_full_processor_rejects_both_or_neither_modality() -> None:
    image = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    with pytest.raises(ValueError, match="exactly one"):
        process_conversation_with_full_processor(messages, processor_dir=PROCESSOR_DIR)
    with pytest.raises(ValueError, match="exactly one"):
        process_conversation_with_full_processor(
            messages,
            images=[image],
            videos=[_synthetic_video_frames(2, 32, 32)],
            processor_dir=PROCESSOR_DIR,
        )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_mixed_size_image_batch_keeps_grid_rows_aligned() -> None:
    images = [
        Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB"),
        Image.open(FIXTURES / "qw4_56_rect_48x80.png").convert("RGB"),
    ]
    batch = process_images(images, processor_dir=PROCESSOR_DIR)
    assert batch.image_grid_thw is not None
    assert batch.image_grid_thw.shape[0] == len(images)
    n_tokens = int(
        (batch.image_grid_thw[:, 0] * batch.image_grid_thw[:, 1] * batch.image_grid_thw[:, 2])
        .sum()
        .item()
    )
    assert batch.pixel_values is not None
    assert batch.pixel_values.shape[0] == n_tokens
    assert batch.image_grid_thw.dtype == torch.int32
    assert batch.pixel_values.dtype == torch.float32
    assert batch.pixel_values.is_contiguous()


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_resolve_processor_dir_explicit_and_missing() -> None:
    from rl_engine.models.qwen4.vision_preprocess import resolve_processor_dir

    assert resolve_processor_dir(PROCESSOR_DIR) == PROCESSOR_DIR
    with pytest.raises(FileNotFoundError, match="processor_dir not found"):
        resolve_processor_dir(FIXTURES / "definitely-not-a-processor")


def test_expected_temporal_grid_t_rejects_short() -> None:
    assert expected_temporal_grid_t(2) == 1
    assert expected_temporal_grid_t(3) == 2
    assert expected_temporal_grid_t(4) == 2
    with pytest.raises(ValueError, match="temporal_patch_size"):
        expected_temporal_grid_t(1)


def test_as_int32_grid_rejects_bad_shape() -> None:
    from rl_engine.models.qwen4.vision_preprocess import _as_int32_grid

    assert _as_int32_grid(torch.tensor([[1, 2, 3]], dtype=torch.int64)).dtype == torch.int32
    with pytest.raises(ValueError, match="grid_thw"):
        _as_int32_grid(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="grid_thw"):
        _as_int32_grid(torch.zeros((1, 4), dtype=torch.int64))


# ---------------------------------------------------------------------------
# Pins must fail closed when the checkout drifts (copy + tamper, never mutate).
# ---------------------------------------------------------------------------


def _copy_processor_dir(tmp_path: Path) -> Path:
    """Copy only the small config/glue artifacts (never the 13 GiB weights)."""
    import shutil

    dst = tmp_path / "processor"
    dst.mkdir(parents=True, exist_ok=True)
    for path in PROCESSOR_DIR.iterdir():
        if not path.is_file():
            continue
        if path.suffix == ".safetensors" or path.name.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(path, dst / path.name)
    return dst


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_processor_config_pins_reject_drift(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    cfg_path = root / "preprocessor_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["patch_size"] = 14
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="patch_size=14"):
        assert_processor_config_pins(root)

    root2 = _copy_processor_dir(tmp_path / "b")
    video_cfg_path = root2 / "video_preprocessor_config.json"
    video_cfg = json.loads(video_cfg_path.read_text())
    video_cfg["temporal_patch_size"] = 4
    video_cfg_path.write_text(json.dumps(video_cfg))
    with pytest.raises(ValueError, match="temporal_patch_size=4"):
        assert_processor_config_pins(root2)

    root3 = _copy_processor_dir(tmp_path / "c")
    image_cfg_path = root3 / "preprocessor_config.json"
    image_cfg = json.loads(image_cfg_path.read_text())
    image_cfg["merge_size"] = 4
    image_cfg_path.write_text(json.dumps(image_cfg))
    with pytest.raises(ValueError, match="merge_size=4"):
        assert_processor_config_pins(root3)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_subprocessor_class_pins_reject_drift(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    path = root / "preprocessor_config.json"
    cfg = json.loads(path.read_text())
    cfg["image_processor_type"] = "Qwen2VLImageProcessorSlow"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="image_processor_type"):
        assert_subprocessor_class_pins(root)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_hf_revision_artifact_digests_reject_tamper(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    target = root / "preprocessor_config.json"
    original = target.read_bytes()
    target.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="sha256"):
        assert_hf_revision_artifacts(root)
    target.write_bytes(original)
    assert_hf_revision_artifacts(root)  # restored -> passes

    missing = _copy_processor_dir(tmp_path / "b")
    (missing / "encoding_qwen4.py").unlink()
    with pytest.raises(FileNotFoundError, match="missing pinned artifact"):
        assert_hf_revision_artifacts(missing)

    tok = _copy_processor_dir(tmp_path / "c")
    (tok / "tiktoken.model").unlink()
    assert_hf_revision_artifacts(tok)
    with pytest.raises(FileNotFoundError, match="tiktoken.model"):
        assert_hf_revision_artifacts(tok, require_tokenizer=True)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_revision_marker_mismatch_rejected(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    (root / "QW4_HF_REVISION.txt").write_text("deadbeef")
    with pytest.raises(ValueError, match="QW4_HF_REVISION.txt"):
        assert_hf_revision_artifacts(root)
    (root / "QW4_HF_REVISION.txt").write_text(HF_REVISION)
    assert_hf_revision_artifacts(root)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_vision_config_profile_reject_drift(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    (root / "config.json").write_text(json.dumps({"vision_config": {}}))
    with pytest.raises(ValueError, match="vision_config"):
        assert_vision_config_matches_profile(root)


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_video_fps_pin_rejects_drift() -> None:
    proc = load_video_processor(PROCESSOR_DIR)
    assert assert_video_fps_pin(video_processor=proc) == DEFAULT_VIDEO_FPS

    class _Drift:
        fps = 24.0

    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        assert_video_fps_pin(video_processor=_Drift())

    class _NoFps:
        pass

    with pytest.raises(ValueError, match="missing fps"):
        assert_video_fps_pin(video_processor=_NoFps())


def test_assert_batches_bitwise_equal_rejects_divergence() -> None:
    from rl_engine.models.qwen4.vision_preprocess import Qwen4VisionPreprocessBatch

    pix = torch.zeros((2, 3), dtype=torch.float32)
    grid = torch.tensor([[1, 1, 2]], dtype=torch.int32)
    left = Qwen4VisionPreprocessBatch(pixel_values=pix, image_grid_thw=grid)
    right = Qwen4VisionPreprocessBatch(pixel_values=pix.clone(), image_grid_thw=grid.clone())
    assert_batches_bitwise_equal(left, right)

    with pytest.raises(AssertionError, match="modality mismatch"):
        assert_batches_bitwise_equal(
            left,
            Qwen4VisionPreprocessBatch(pixel_values=pix, image_grid_thw=grid, modality="video"),
        )

    with pytest.raises(AssertionError, match="one side is None"):
        assert_batches_bitwise_equal(left, Qwen4VisionPreprocessBatch())

    drifted = pix.clone()
    drifted[0, 0] = 1.0
    with pytest.raises(AssertionError, match="not bitwise equal"):
        assert_batches_bitwise_equal(
            left,
            Qwen4VisionPreprocessBatch(pixel_values=drifted, image_grid_thw=grid),
        )


def test_batch_to_mapping_includes_only_present_fields() -> None:
    from rl_engine.models.qwen4.vision_preprocess import Qwen4VisionPreprocessBatch

    empty: dict[str, object] = {}
    assert batch_to_mapping(Qwen4VisionPreprocessBatch()) == empty

    video = torch.zeros((1, 3))
    vgrid = torch.tensor([[1, 1, 1]], dtype=torch.int32)
    ids = torch.tensor([[1, 2]])
    mask = torch.tensor([[1, 1]])
    mm = torch.tensor([[0, 1]])
    video_batch = Qwen4VisionPreprocessBatch(
        pixel_values_videos=video,
        video_grid_thw=vgrid,
        modality="video",
        input_ids=ids,
        attention_mask=mask,
        mm_token_type_ids=mm,
        video_metadata=(make_video_metadata(n_frames=2),),
    )
    mapping = batch_to_mapping(video_batch)
    assert set(mapping) == {
        "pixel_values_videos",
        "video_grid_thw",
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "video_metadata",
    }
    assert "pixel_values" not in mapping


def test_geo3k_verl_sample_rejects_reward_and_extra_drift() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())

    bad_reward = dict(sample)
    bad_reward["reward_model"] = {"style": "rule"}
    with pytest.raises(ValueError, match="ground_truth"):
        assert_geo3k_verl_sample(bad_reward)

    bad_extra = dict(sample)
    bad_extra["extra_info"] = "not-a-mapping"
    with pytest.raises(ValueError, match="extra_info"):
        assert_geo3k_verl_sample(bad_extra)

    bad_msg = dict(sample)
    bad_msg["prompt"] = ["not-a-message"]
    with pytest.raises(ValueError, match="invalid geo3k prompt message"):
        assert_geo3k_verl_sample(bad_msg)

    no_message = dict(sample)
    no_message["prompt"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        assert_geo3k_verl_sample(no_message)

    no_images = dict(sample)
    no_images["images"] = []
    with pytest.raises(ValueError, match="non-empty images list"):
        assert_geo3k_verl_sample(no_images)


def test_geo3k_verl_sample_rejects_non_mapping_message_field() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    bad = dict(sample)
    bad["prompt"] = [{"role": "user"}]  # missing content key
    with pytest.raises(ValueError, match="invalid geo3k prompt message"):
        assert_geo3k_verl_sample(bad)


# ---------------------------------------------------------------------------
# geo3k media loading + multi-image / video placeholder wiring.
# ---------------------------------------------------------------------------


def test_load_geo3k_image_accepts_all_verl_encodings() -> None:
    from rl_engine.models.qwen4.vision_preprocess import _load_geo3k_image

    path = FIXTURES / "qw4_56_solid_64.png"
    pil = Image.open(path).convert("RGB")
    raw = path.read_bytes()

    from_pil = _load_geo3k_image(pil, fixture_dir=None)
    from_str = _load_geo3k_image(str(path), fixture_dir=None)
    from_path = _load_geo3k_image(path, fixture_dir=None)
    from_bytes = _load_geo3k_image({"bytes": raw}, fixture_dir=None)
    from_wrapped = _load_geo3k_image({"image": {"bytes": raw}}, fixture_dir=None)
    from_rel = _load_geo3k_image({"path": "qw4_56_solid_64.png"}, fixture_dir=FIXTURES)
    for image in (from_pil, from_str, from_path, from_bytes, from_wrapped, from_rel):
        assert image.mode == "RGB"
        # Message-stage load mirrors verl ``_build_messages`` (no smart_resize yet).
        assert image.size == pil.size

    # A non-RGB PIL image must be converted, not passed through.
    rgba = Image.open(path).convert("RGBA")
    assert _load_geo3k_image(rgba, fixture_dir=None).mode == "RGB"


def _verl_qwen4_smart_resize_hw(height: int, width: int, *, patch_size: int = 16) -> tuple[int, int]:
    """Independent verl/Qwen4 resize: factor = merge(2) * patch_size, min/max pixels.

    Mirrors ``qwen_vl_utils.smart_resize`` without calling ``fetch_image``, so
    the gate is not self-referential. Defaults match qwen-vl-utils 0.0.14
    (IMAGE_MIN_TOKEN_NUM=4, IMAGE_MAX_TOKEN_NUM=16384).
    """
    import math

    factor = 2 * int(patch_size)
    min_pixels = 4 * factor * factor
    max_pixels = 16384 * factor * factor

    def _round(n: int) -> int:
        return max(factor, int(round(n / factor) * factor))

    def _floor(n: float) -> int:
        return max(factor, int(math.floor(n / factor) * factor))

    def _ceil(n: float) -> int:
        return max(factor, int(math.ceil(n / factor) * factor))

    h_bar = _round(height)
    w_bar = _round(width)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor(height / beta)
        w_bar = _floor(width / beta)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil(height * beta)
        w_bar = _ceil(width * beta)
    return h_bar, w_bar


@pytest.mark.skipif(not HAS_QWEN_VL_UTILS, reason="qwen-vl-utils missing")
def test_prepare_geo3k_image_for_processor_applies_verl_smart_resize() -> None:
    """Processor stage must use Qwen4 patch-16 / factor-32 smart_resize.

    2048×1536 is the factor-28 vs factor-32 discriminator: default
    ``fetch_image`` (patch 14) yields 2044×1540; verl/Qwen4 keeps 2048×1536.
    Expected size comes from the verl formula, not from ``fetch_image``.
    """
    from rl_engine.models.qwen4.vision_preprocess import (
        EXPECTED_PATCH_SIZE,
        _load_geo3k_image,
        _prepare_geo3k_image_for_processor,
    )

    assert EXPECTED_PATCH_SIZE == 16
    big = Image.new("RGB", (2048, 1536), (7, 8, 9))
    loaded = _load_geo3k_image(big, fixture_dir=None)
    assert loaded.size == (2048, 1536)
    prepared = _prepare_geo3k_image_for_processor(loaded)
    exp_h, exp_w = _verl_qwen4_smart_resize_hw(1536, 2048, patch_size=EXPECTED_PATCH_SIZE)
    assert (exp_h, exp_w) == (1536, 2048)
    assert prepared.size == (exp_w, exp_h)
    # Guard: a silent fall-back to qwen-vl-utils default patch 14 would fail.
    wrong_h, wrong_w = _verl_qwen4_smart_resize_hw(1536, 2048, patch_size=14)
    assert (wrong_w, wrong_h) == (2044, 1540)
    assert prepared.size != (wrong_w, wrong_h)


def test_load_geo3k_image_rejects_bad_entries() -> None:
    from rl_engine.models.qwen4.vision_preprocess import _load_geo3k_image

    with pytest.raises(FileNotFoundError, match="geo3k image not found"):
        _load_geo3k_image("does_not_exist.png", fixture_dir=FIXTURES)
    with pytest.raises(FileNotFoundError, match="geo3k image not found"):
        _load_geo3k_image({"path": "nope.png"}, fixture_dir=FIXTURES)
    with pytest.raises(TypeError, match="unsupported geo3k image entry"):
        _load_geo3k_image(12345, fixture_dir=None)


def test_build_verl_vlm_messages_multi_image_order() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    multi = dict(sample)
    multi["images"] = ["qw4_56_solid_64.png", "qw4_56_rect_48x80.png"]
    multi["prompt"] = [{"role": "user", "content": "First <image> then <image> done"}]
    messages, images, videos = build_verl_vlm_messages(multi, fixture_dir=FIXTURES)
    assert videos == []
    # Fixture names are HxW; PIL exposes (width, height). Message stage is pre-resize.
    assert [(image.height, image.width) for image in images] == [(64, 64), (48, 80)]
    kinds = [part["type"] for part in messages[0]["content"]]
    assert kinds == ["text", "image", "text", "image", "text"]
    assert messages[0]["content"][0]["text"] == "First "
    assert messages[0]["content"][2]["text"] == " then "
    assert messages[0]["content"][4]["text"] == " done"
    # Placeholder order must be preserved exactly.
    assert messages[0]["content"][1]["image"] is images[0]
    assert messages[0]["content"][3]["image"] is images[1]


def test_build_verl_vlm_messages_rejects_unbalanced_placeholders() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())

    too_few_images = dict(sample)
    too_few_images["prompt"] = [{"role": "user", "content": "<image> and <image>"}]
    with pytest.raises(ValueError, match="image_offset"):
        build_verl_vlm_messages(too_few_images, fixture_dir=FIXTURES)

    unused_image = dict(sample)
    unused_image["images"] = ["qw4_56_solid_64.png", "qw4_56_rect_48x80.png"]
    with pytest.raises(ValueError, match="image_offset .* != len\\(images\\)"):
        build_verl_vlm_messages(unused_image, fixture_dir=FIXTURES)

    extra_video = dict(sample)
    extra_video["videos"] = [["frame"]]
    with pytest.raises(ValueError, match="video_offset .* != len\\(videos\\)"):
        build_verl_vlm_messages(extra_video, fixture_dir=FIXTURES)

    missing_video = dict(sample)
    missing_video["prompt"] = [{"role": "user", "content": "<video>"}]
    with pytest.raises(ValueError, match="video_offset .* >= len\\(videos\\)"):
        build_verl_vlm_messages(missing_video, fixture_dir=FIXTURES)


def test_build_verl_vlm_messages_interleaves_video_parts() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    with_video = dict(sample)
    with_video["prompt"] = [{"role": "user", "content": "<image> then <video> end"}]
    with_video["videos"] = ["clip-0"]
    messages, images, videos = build_verl_vlm_messages(with_video, fixture_dir=FIXTURES)
    assert len(images) == 1 and videos == ["clip-0"]
    kinds = [part["type"] for part in messages[0]["content"]]
    assert kinds == ["image", "text", "video", "text"]
    assert messages[0]["content"][2]["video"] == "clip-0"


def test_build_verl_vlm_messages_binds_structured_image_parts() -> None:
    """Pre-structured content gets sample images bound in reading order."""
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    structured = dict(sample)
    structured["prompt"] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "already structured"},
                {"type": "image"},
            ],
        }
    ]
    messages, images, _ = build_verl_vlm_messages(structured, fixture_dir=FIXTURES)
    content = messages[0]["content"]
    assert content[0] == {"type": "text", "text": "already structured"}
    assert content[1]["type"] == "image"
    assert content[1]["image"] is images[0]

    # An already-bound part must not consume an extra entry.
    prefilled = dict(sample)
    prefilled["prompt"] = [
        {
            "role": "user",
            "content": [{"type": "image", "image": images[0]}],
        }
    ]
    messages2, images2, _ = build_verl_vlm_messages(prefilled, fixture_dir=FIXTURES)
    assert messages2[0]["content"][0]["image"].size == images2[0].size
    assert len(images2) == 1

    # Unbalanced structured parts must still fail closed.
    extra = dict(sample)
    extra["prompt"] = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "image"}],
        }
    ]
    with pytest.raises(ValueError, match="image_offset 1 >= len\\(images\\) 1"):
        build_verl_vlm_messages(extra, fixture_dir=FIXTURES)


def test_process_geo3k_verl_sample_rejects_bad_path() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    with pytest.raises(ValueError, match="path must be 'train' or 'vllm'"):
        process_geo3k_verl_sample(
            sample,
            processor_dir=PROCESSOR_DIR,
            fixture_dir=FIXTURES,
            path="eval",
        )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
@pytest.mark.skipif(not HAS_QWEN_VL_UTILS, reason="qwen-vl-utils missing")
def test_geo3k_multi_image_train_vllm_and_full_paths_agree() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    multi = dict(sample)
    multi["images"] = ["qw4_56_solid_64.png", "qw4_56_rect_48x80.png"]
    multi["prompt"] = [{"role": "user", "content": "Compare <image> with <image>"}]
    assert_geo3k_verl_sample(multi)
    train = process_geo3k_verl_sample(
        multi, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES, path="train"
    )
    rollout = process_geo3k_verl_sample(
        multi, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES, path="vllm"
    )
    assert_batches_bitwise_equal(train, rollout)
    assert train.image_grid_thw is not None
    assert train.image_grid_thw.shape[0] == 2

    if HAS_FULL_PROCESSOR:
        full = process_geo3k_verl_sample_full(
            multi, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES
        )
        assert torch.equal(full.pixel_values, train.pixel_values)
        assert torch.equal(full.image_grid_thw, train.image_grid_thw)
        assert full.input_ids is not None
        assert full.mm_token_type_ids is not None
        n_image_tokens = int((full.mm_token_type_ids == 1).sum().item())
        assert n_image_tokens > 0
        expected = int(
            (full.image_grid_thw[:, 0] * full.image_grid_thw[:, 1] * full.image_grid_thw[:, 2])
            .sum()
            .item()
        ) // (2 * 2)
        assert n_image_tokens == expected


def test_process_geo3k_verl_sample_full_rejects_videos() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    with_video = dict(sample)
    with_video["prompt"] = [{"role": "user", "content": "<image> <video>"}]
    with_video["videos"] = ["clip-0"]
    # Schema gate rejects geo3k rows that carry <video> / videos=.
    with pytest.raises(ValueError, match="image-only"):
        process_geo3k_verl_sample_full(
            with_video, processor_dir=PROCESSOR_DIR, fixture_dir=FIXTURES
        )


def test_geo3k_verl_sample_rejects_video_placeholders() -> None:
    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    with_video = dict(sample)
    with_video["prompt"] = [{"role": "user", "content": "<image> then <video>"}]
    with pytest.raises(ValueError, match="image-only"):
        assert_geo3k_verl_sample(with_video)
    with_videos_key = dict(sample)
    with_videos_key["videos"] = ["clip-0"]
    with pytest.raises(ValueError, match="unexpected non-empty 'videos'"):
        assert_geo3k_verl_sample(with_videos_key)


# ---------------------------------------------------------------------------
# Remaining fail-closed / glue branches.
# ---------------------------------------------------------------------------


def test_batch_accessors_reject_missing_tensors() -> None:
    from rl_engine.models.qwen4.vision_preprocess import Qwen4VisionPreprocessBatch

    with pytest.raises(ValueError, match="image batch missing pixel_values"):
        Qwen4VisionPreprocessBatch(modality="image").tower_pixel_values()
    with pytest.raises(ValueError, match="video batch missing pixel_values_videos"):
        Qwen4VisionPreprocessBatch(modality="video").tower_pixel_values()
    with pytest.raises(ValueError, match="image batch missing image_grid_thw"):
        Qwen4VisionPreprocessBatch(modality="image").tower_grid_thw()
    with pytest.raises(ValueError, match="video batch missing video_grid_thw"):
        Qwen4VisionPreprocessBatch(modality="video").tower_grid_thw()

    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    batch = Qwen4VisionPreprocessBatch(pixel_values=torch.zeros((4, 3)), image_grid_thw=grid)
    assert batch.tower_grid_thw().dtype == torch.int32


def test_vision_config_missing_mapping_rejected(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"text_config": {}}))
    with pytest.raises(ValueError, match="vision_config mapping"):
        assert_vision_config_matches_profile(root)


def test_hf_revision_artifacts_missing_config_file(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    with pytest.raises(FileNotFoundError, match="preprocessor_config.json"):
        assert_hf_revision_artifacts(root)


def test_make_video_metadata_rejects_total_below_sampled() -> None:
    with pytest.raises(ValueError, match="total_num_frames=1 < sampled n_frames=2"):
        make_video_metadata(n_frames=2, total_num_frames=1)


def test_assert_video_metadata_pins_rejects_indices_above_total() -> None:
    from rl_engine.models.qwen4.vision_preprocess import assert_video_metadata_pins

    meta = make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS)
    object.__setattr__(meta, "frames_indices", [0, 1, 2, 9])
    with pytest.raises(ValueError, match="out of range"):
        assert_video_metadata_pins([meta])


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_videos_wraps_processor_value_error() -> None:
    class _Exploding:
        def __call__(self, **kwargs):
            raise ValueError("boom")

    with pytest.raises(ValueError, match="video processor failed"):
        process_videos([_synthetic_video_frames(2, 32, 32)], video_processor=_Exploding())


def test_load_qwen4_vl_processor_requires_tokenizer_assets(tmp_path: Path) -> None:
    root = _copy_processor_dir(tmp_path)
    if (root / "tiktoken.model").is_file():
        (root / "tiktoken.model").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer assets missing"):
        load_qwen4_vl_processor(root)


def test_tokenizer_assets_present_reports_false(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    assert tokenizer_assets_present(root) is False


@pytest.mark.skipif(not HAS_FULL_PROCESSOR, reason="needs tokenizer + xgrammar")
def test_glue_install_is_idempotent_and_video_requires_metadata() -> None:
    from tests.models.qwen4.processor_compat import install_qwen4_processor_glue

    proc_cls = type(load_qwen4_vl_processor_with_compat_glue(PROCESSOR_DIR))
    assert install_qwen4_processor_glue(proc_cls) is proc_cls
    assert install_qwen4_processor_glue(proc_cls) is proc_cls

    proc = load_qwen4_vl_processor_with_compat_glue(PROCESSOR_DIR)
    with pytest.raises(ValueError, match="requires video_metadata"):
        proc._process_videos(
            videos=[[np.zeros((32, 32, 3), dtype=np.uint8)] * 4],
            do_sample_frames=False,
            return_metadata=False,
        )


def test_live_vllm_preprocess_status_shape() -> None:
    status = live_vllm_preprocess_status()
    assert set(status) >= {"available", "python", "reason", "status"}
    if not status["available"]:
        assert status["python"] is None
        assert status["status"] == "INCONCLUSIVE"


def test_resolve_vllm_python_skips_missing_candidates(monkeypatch) -> None:
    import tests.models.qwen4.processor_compat as vp

    monkeypatch.delenv("RL_KERNEL_VLLM_PYTHON", raising=False)
    monkeypatch.setattr(vp.sys, "executable", "/nonexistent/python")
    # Missing env + missing sys.executable must not invent a path.
    result = vp.resolve_vllm_python()
    assert result is None


def test_patch_batch_feature_skip_tensor_conversion_fallback() -> None:
    from tests.models.qwen4.processor_compat import (
        patch_batch_feature_skip_tensor_conversion,
    )
    from transformers.feature_extraction_utils import BatchFeature

    patch_batch_feature_skip_tensor_conversion()
    patch_batch_feature_skip_tensor_conversion()  # idempotent

    held = BatchFeature(
        data={"a": [[1, 2]], "b": "keep"},
        skip_tensor_conversion=["b"],
    )
    assert held["b"] == "keep"
    assert held["a"] is not None


def test_summarize_processor_pins_contains_profile() -> None:
    pins = summarize_processor_pins()
    assert pins["patch_size"] == 16
    assert pins["temporal_patch_size"] == 2
    assert pins["merge_size"] == 2
    assert pins["default_video_fps"] == DEFAULT_VIDEO_FPS
    assert pins["geo3k_data_source"] == GEO3K_DATA_SOURCE


# ---------------------------------------------------------------------------
# Final-review regressions: absolute fps pin + empty media fail-closed.
# ---------------------------------------------------------------------------


def test_assert_fps_matches_pin_rejects_override() -> None:
    from rl_engine.models.qwen4.vision_preprocess import assert_fps_matches_pin

    assert assert_fps_matches_pin(DEFAULT_VIDEO_FPS) == DEFAULT_VIDEO_FPS
    assert assert_fps_matches_pin(2.0) == 2.0
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        assert_fps_matches_pin(24.0)
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        assert_fps_matches_pin(None)  # type: ignore[arg-type]


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_paths_reject_fps_kwarg_override() -> None:
    """``fps=24`` must not retarget the pin on either entry helper."""
    frames = _synthetic_video_frames(n_frames=4, height=32, width=32)
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        process_videos([frames], processor_dir=PROCESSOR_DIR, fps=24.0)
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        process_for_train(videos=[frames], processor_dir=PROCESSOR_DIR, fps=24.0)
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        process_for_vllm_rollout(videos=[frames], processor_dir=PROCESSOR_DIR, fps=24.0)


@pytest.mark.skipif(not HAS_FULL_PROCESSOR, reason="needs tokenizer + xgrammar")
def test_full_processor_rejects_fps_kwarg_override() -> None:
    frames = _synthetic_video_frames(n_frames=4, height=32, width=32)
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_FPS"):
        process_conversation_with_full_processor(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "x"},
                    ],
                }
            ],
            videos=[frames],
            processor_dir=PROCESSOR_DIR,
            fps=24.0,
        )


@pytest.mark.skipif(not HAS_PROCESSOR, reason="processor checkout missing")
def test_process_images_and_videos_reject_empty_batch() -> None:
    with pytest.raises(ValueError, match="images must be a non-empty"):
        process_images([], processor_dir=PROCESSOR_DIR)
    with pytest.raises(ValueError, match="videos must be a non-empty"):
        process_videos([], processor_dir=PROCESSOR_DIR)


# ---------------------------------------------------------------------------
# verl _build_messages golden + live vLLM _call_hf_processor gate.
# ---------------------------------------------------------------------------


def test_build_verl_vlm_messages_matches_upstream_rlhf_dataset() -> None:
    """Structural parity vs FinAgent/verl ``RLHFDataset._build_messages``."""
    from rl_engine.models.qwen4.verl_bridge import (
        content_type_sequence,
        load_verl_build_messages,
        make_verl_build_messages_self,
        resolve_verl_rl_dataset_path,
    )

    path = resolve_verl_rl_dataset_path()
    verl_fn = load_verl_build_messages()
    if path is None or verl_fn is None:
        pytest.skip(
            "verl rl_dataset.py not found; set RL_KERNEL_VERL_RL_DATASET; "
            "set up FinAgent/verl or extend the candidate list"
        )

    sample = json.loads((FIXTURES / "qw4_56_geo3k_verl_sample.json").read_text())
    # Feed PIL so both paths bind an Image (verl keeps paths as strings otherwise).
    pil = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    sample_pil = dict(sample)
    sample_pil["images"] = [pil]

    ours_messages, ours_images, ours_videos = build_verl_vlm_messages(
        sample_pil, fixture_dir=FIXTURES
    )
    assert ours_videos == []

    verl_self = make_verl_build_messages_self()
    verl_example = {
        "prompt": copy.deepcopy(sample_pil["prompt"]),
        "images": [pil],
    }
    verl_messages = verl_fn(verl_self, verl_example, "prompt")

    assert content_type_sequence(ours_messages) == content_type_sequence(verl_messages)
    # First user content: image part must carry a PIL RGB image on both sides.
    ours_img_part = next(part for part in ours_messages[0]["content"] if part["type"] == "image")
    verl_img_part = next(part for part in verl_messages[0]["content"] if part["type"] == "image")
    assert isinstance(ours_img_part["image"], Image.Image)
    assert isinstance(verl_img_part["image"], Image.Image)
    assert ours_img_part["image"].size == verl_img_part["image"].size == pil.size
    assert ours_img_part["image"].mode == verl_img_part["image"].mode == "RGB"
    assert len(ours_images) == 1


def test_build_verl_vlm_messages_matches_upstream_multi_image() -> None:
    from rl_engine.models.qwen4.verl_bridge import (
        content_type_sequence,
        load_verl_build_messages,
        make_verl_build_messages_self,
        resolve_verl_rl_dataset_path,
    )

    if resolve_verl_rl_dataset_path() is None or load_verl_build_messages() is None:
        pytest.skip("verl rl_dataset.py not available")

    verl_fn = load_verl_build_messages()
    assert verl_fn is not None
    a = Image.open(FIXTURES / "qw4_56_solid_64.png").convert("RGB")
    b = Image.open(FIXTURES / "qw4_56_rect_48x80.png").convert("RGB")
    sample = {
        "prompt": [{"role": "user", "content": "X <image> Y <image> Z"}],
        "images": [a, b],
    }
    ours_messages, _, _ = build_verl_vlm_messages(sample, fixture_dir=FIXTURES)
    verl_messages = verl_fn(
        make_verl_build_messages_self(),
        {"prompt": copy.deepcopy(sample["prompt"]), "images": [a, b]},
        "prompt",
    )
    assert content_type_sequence(ours_messages) == content_type_sequence(verl_messages)
    assert content_type_sequence(ours_messages)[0] == [
        "text",
        "image",
        "text",
        "image",
        "text",
    ]


def test_live_vllm_call_hf_processor_parity() -> None:
    """Live vLLM ``Qwen3VLMultiModalProcessor``: pixels/grids/expanded ids ≡ SSOT."""
    status = live_vllm_preprocess_status()
    vpy = status.get("python") or resolve_vllm_python()
    if not status["available"] or vpy is None:
        pytest.skip(
            "live vLLM _call_hf_processor INCONCLUSIVE: "
            f"{status['reason']}. Set RL_KERNEL_VLLM_PYTHON."
        )
    script = Path(__file__).resolve().parent / "_live_vllm_call_hf_processor_check.py"
    assert script.is_file(), script
    from tests.models.qwen4.processor_compat import _vllm_ld_library_path

    env = {
        **os.environ,
        "LD_LIBRARY_PATH": _vllm_ld_library_path(vpy),
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }
    proc = subprocess.run(
        [vpy, str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0 or "PASS" not in proc.stdout:
        pytest.fail(
            f"live vLLM _call_hf_processor check failed (python={vpy}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
