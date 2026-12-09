# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-56: Qwen4 vision preprocess — processor-identical train / vLLM inputs.

Pins the released ``Qwen4VLProcessor`` image/video sub-processors
(``patch_size=16``, ``temporal_patch_size=2``, ``merge_size=2``) and exposes a
shared batch so the **train path** and the **vLLM-facing path** consume the
same ``pixel_values`` / ``*_grid_thw`` tensors (bitwise).

When the tokenizer is available (``tiktoken.model`` + ``xgrammar``), this module
also loads the full ``Qwen4VLProcessor`` (with a fail-closed shim for glue that
the released ``processing_qwen4.py`` references but does not define under
current transformers) and proves that conversation / chat-pad expansion yields
**identical** vision tensors to the sub-processor path.

geo3k / verl: :func:`assert_geo3k_verl_sample` / :func:`process_geo3k_verl_sample`
accept the parquet-row schema produced by verl's ``geo3k.py`` preprocess
(``prompt`` / ``images`` / ``reward_model`` / …) without vendoring the corpus.

Out of scope: mRoPE position ids (QW4-59), ViT/merger arithmetic (QW4-57/58),
full multimodal WS1/WS2 chain (QW4-60).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from rl_engine.models.qwen4.spec import HF_MODEL_ID, HF_REVISION, VISION_PROFILE

# Default checkout used by QW4-56/57/58 tests when HF Hub is unavailable.
_DEFAULT_LOCAL_PROCESSOR_DIR = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"

EXPECTED_PATCH_SIZE = int(VISION_PROFILE["patch_size"])
EXPECTED_TEMPORAL_PATCH_SIZE = int(VISION_PROFILE["temporal_patch_size"])
EXPECTED_MERGE_SIZE = int(VISION_PROFILE["spatial_merge_size"])

# SHA-256 of processor artifacts at HF_REVISION (fail-closed revision gate).
_PINNED_ARTIFACT_SHA256: dict[str, str] = {
    "preprocessor_config.json": (
        "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"
    ),
    "video_preprocessor_config.json": (
        "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a"
    ),
    "processor_config.json": ("7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af"),
    "tokenizer_config.json": ("905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"),
    "tiktoken.model": ("0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"),
    # Glue / config that the shim and VISION_PROFILE depend on.
    "processing_qwen4.py": ("8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8"),
    "tokenization_qwen4.py": ("ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18"),
    "encoding_qwen4.py": ("65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"),
    "config.json": ("14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"),
}

# Default video sampling pin used when callers pass pre-sampled frames.
# Matches released ``Qwen3VLVideoProcessor.fps`` on this HF revision (not 24).
DEFAULT_VIDEO_FPS = 2.0

# Sub-processor class names expected by the Qwen3-VL / Qwen4 vLLM HF path.
# The pinned ``preprocessor_config.json`` still names the Fast class; under
# transformers≥5.12 the runtime symbol is ``Qwen2VLImageProcessor`` (Fast
# suffix removed). Both strings are accepted for the runtime class check.
EXPECTED_IMAGE_PROCESSOR_TYPE = "Qwen2VLImageProcessorFast"
EXPECTED_IMAGE_PROCESSOR_RUNTIME_TYPES: tuple[str, ...] = (
    "Qwen2VLImageProcessorFast",
    "Qwen2VLImageProcessor",
)
EXPECTED_VIDEO_PROCESSOR_TYPE = "Qwen3VLVideoProcessor"

# pyproject.toml pin; must match the bring-up vLLM env (vllm 0.23 → tf 5.12.1).
PYPROJECT_TRANSFORMERS_PIN = "5.12.1"

# Interpreters known to carry a working ``import vllm, torch`` on this fleet.
VLLM_PYTHON_CANDIDATES: tuple[str, ...] = (
    "/mnt/2/44/dxsam/envs/vllm/bin/python",
    "/mnt/2/hc/envs/vllm/bin/python",
)

# verl geo3k parquet-row keys (examples/data_preprocess/geo3k.py).
GEO3K_REQUIRED_KEYS: tuple[str, ...] = (
    "data_source",
    "prompt",
    "images",
    "ability",
    "reward_model",
    "extra_info",
)
GEO3K_DATA_SOURCE = "hiyouga/geometry3k"


@dataclass(frozen=True)
class Qwen4VisionPreprocessBatch:
    """Processor outputs shared by train and vLLM-facing callers.

    Field names align with HF / verl multimodal batches:

    - images: ``pixel_values``, ``image_grid_thw``
    - videos: ``pixel_values_videos``, ``video_grid_thw``
    - optional full-processor fields: ``input_ids``, ``attention_mask``,
      ``mm_token_type_ids``, ``video_metadata``

    Exactly one vision modality is populated per batch (image XOR video).
    """

    pixel_values: Tensor | None = None
    image_grid_thw: Tensor | None = None
    pixel_values_videos: Tensor | None = None
    video_grid_thw: Tensor | None = None
    modality: str = "image"
    input_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    mm_token_type_ids: Tensor | None = None
    video_metadata: tuple[Any, ...] | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def tower_pixel_values(self) -> Tensor:
        """Packed Conv3d patches expected by ``Qwen4VisionTower`` / ViT."""
        if self.modality == "image":
            if self.pixel_values is None:
                raise ValueError("image batch missing pixel_values")
            return self.pixel_values
        if self.pixel_values_videos is None:
            raise ValueError("video batch missing pixel_values_videos")
        return self.pixel_values_videos

    def tower_grid_thw(self) -> Tensor:
        if self.modality == "image":
            if self.image_grid_thw is None:
                raise ValueError("image batch missing image_grid_thw")
            return self.image_grid_thw.to(dtype=torch.int32)
        if self.video_grid_thw is None:
            raise ValueError("video batch missing video_grid_thw")
        return self.video_grid_thw.to(dtype=torch.int32)


def resolve_processor_dir(processor_dir: str | Path | None = None) -> Path:
    """Prefer an explicit dir, then the local upstream checkout, else fail closed."""
    if processor_dir is not None:
        path = Path(processor_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"processor_dir not found: {path}")
        return path
    if (
        _DEFAULT_LOCAL_PROCESSOR_DIR.is_dir()
        and (_DEFAULT_LOCAL_PROCESSOR_DIR / "preprocessor_config.json").is_file()
    ):
        return _DEFAULT_LOCAL_PROCESSOR_DIR
    raise FileNotFoundError(
        "Qwen4 processor configs not found. Pass processor_dir=... or populate "
        f"{_DEFAULT_LOCAL_PROCESSOR_DIR} (HF {HF_MODEL_ID}@{HF_REVISION})."
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_processor_config_pins(processor_dir: str | Path | None = None) -> dict[str, Any]:
    """Fail closed unless image/video configs match the Qwen4-35B-A3B vision pin."""
    root = resolve_processor_dir(processor_dir)
    image_cfg = _load_json(root / "preprocessor_config.json")
    video_cfg = _load_json(root / "video_preprocessor_config.json")
    for label, cfg in (("image", image_cfg), ("video", video_cfg)):
        patch = int(cfg.get("patch_size", -1))
        temporal = int(cfg.get("temporal_patch_size", -1))
        merge = int(cfg.get("merge_size", -1))
        if patch != EXPECTED_PATCH_SIZE:
            raise ValueError(f"{label} patch_size={patch}, expected {EXPECTED_PATCH_SIZE}")
        if temporal != EXPECTED_TEMPORAL_PATCH_SIZE:
            raise ValueError(
                f"{label} temporal_patch_size={temporal}, expected {EXPECTED_TEMPORAL_PATCH_SIZE}"
            )
        if merge != EXPECTED_MERGE_SIZE:
            raise ValueError(f"{label} merge_size={merge}, expected {EXPECTED_MERGE_SIZE}")
    return {"image": image_cfg, "video": video_cfg, "processor_dir": str(root)}


def assert_hf_revision_artifacts(
    processor_dir: str | Path | None = None,
    *,
    require_tokenizer: bool = False,
) -> dict[str, str]:
    """Fail closed unless pinned processor artifacts match ``HF_REVISION`` digests.

    Always checks image/video/processor configs plus ``processing_qwen4.py``,
    ``encoding_qwen4.py``, ``tokenization_qwen4.py``, and ``config.json``.
    Tokenizer weight files are required when ``require_tokenizer=True``.
    Also checks ``QW4_HF_REVISION.txt`` when present.
    """
    root = resolve_processor_dir(processor_dir)
    marker = root / "QW4_HF_REVISION.txt"
    if marker.is_file():
        got = marker.read_text(encoding="utf-8").strip()
        if got != HF_REVISION:
            raise ValueError(f"QW4_HF_REVISION.txt={got!r} != pinned HF_REVISION={HF_REVISION!r}")

    checked: dict[str, str] = {}
    required = [
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "processing_qwen4.py",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "config.json",
    ]
    if require_tokenizer:
        required.extend(["tokenizer_config.json", "tiktoken.model"])
    for name in required:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(
                f"missing pinned artifact {path} for {HF_MODEL_ID}@{HF_REVISION}"
            )
        digest = _sha256_file(path)
        want = _PINNED_ARTIFACT_SHA256[name]
        if digest != want:
            raise ValueError(
                f"{name} sha256={digest} != pinned {want} ({HF_MODEL_ID}@{HF_REVISION})"
            )
        checked[name] = digest
    return checked


def assert_vision_config_matches_profile(
    processor_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fail closed unless checkout ``config.json`` vision pins match ``VISION_PROFILE``."""
    root = resolve_processor_dir(processor_dir)
    cfg = _load_json(root / "config.json")
    vision = cfg.get("vision_config")
    if not isinstance(vision, Mapping):
        raise ValueError("config.json missing vision_config mapping")
    expected = {
        "patch_size": EXPECTED_PATCH_SIZE,
        "temporal_patch_size": EXPECTED_TEMPORAL_PATCH_SIZE,
        "spatial_merge_size": EXPECTED_MERGE_SIZE,
        "depth": int(VISION_PROFILE["depth"]),
        "hidden_size": int(VISION_PROFILE["hidden_size"]),
        "out_hidden_size": int(VISION_PROFILE["out_hidden_size"]),
    }
    for key, want in expected.items():
        got = vision.get(key)
        if got != want:
            raise ValueError(f"vision_config.{key}={got!r} != pinned {want!r}")
    return dict(vision)


def assert_subprocessor_class_pins(
    processor_dir: str | Path | None = None,
    *,
    check_runtime: bool = True,
) -> dict[str, str]:
    """Fail closed unless image/video processor class names match the vLLM HF path.

    Always checks the pinned config JSON type strings. When ``check_runtime`` is
    True, also loads the image/video processors and requires the runtime class
    name to be in :data:`EXPECTED_IMAGE_PROCESSOR_RUNTIME_TYPES` /
    ``EXPECTED_VIDEO_PROCESSOR_TYPE`` (the Fast→non-Fast rename under
    transformers 5.12).
    """
    pins = assert_processor_config_pins(processor_dir)
    image_type = str(pins["image"].get("image_processor_type", ""))
    video_type = str(pins["video"].get("video_processor_type", ""))
    if image_type != EXPECTED_IMAGE_PROCESSOR_TYPE:
        raise ValueError(
            f"image_processor_type={image_type!r} != {EXPECTED_IMAGE_PROCESSOR_TYPE!r}"
        )
    if video_type != EXPECTED_VIDEO_PROCESSOR_TYPE:
        raise ValueError(
            f"video_processor_type={video_type!r} != {EXPECTED_VIDEO_PROCESSOR_TYPE!r}"
        )
    out: dict[str, str] = {
        "image_processor_type": image_type,
        "video_processor_type": video_type,
    }
    if check_runtime:
        image_proc = load_image_processor(processor_dir)
        video_proc = load_video_processor(processor_dir)
        image_runtime = type(image_proc).__name__
        video_runtime = type(video_proc).__name__
        if image_runtime not in EXPECTED_IMAGE_PROCESSOR_RUNTIME_TYPES:
            raise ValueError(
                f"runtime image processor class={image_runtime!r} not in "
                f"{EXPECTED_IMAGE_PROCESSOR_RUNTIME_TYPES!r}"
            )
        if video_runtime != EXPECTED_VIDEO_PROCESSOR_TYPE:
            raise ValueError(
                f"runtime video processor class={video_runtime!r} != "
                f"{EXPECTED_VIDEO_PROCESSOR_TYPE!r}"
            )
        out["image_processor_runtime"] = image_runtime
        out["video_processor_runtime"] = video_runtime
    return out


def assert_video_fps_pin(
    processor_dir: str | Path | None = None,
    *,
    video_processor: Any | None = None,
) -> float:
    """Fail closed unless loaded video processor fps matches ``DEFAULT_VIDEO_FPS``."""
    proc = video_processor if video_processor is not None else load_video_processor(processor_dir)
    fps = getattr(proc, "fps", None)
    if fps is None:
        raise ValueError("video processor missing fps attribute")
    fps_f = float(fps)
    if fps_f != float(DEFAULT_VIDEO_FPS):
        raise ValueError(f"video processor fps={fps_f} != DEFAULT_VIDEO_FPS={DEFAULT_VIDEO_FPS}")
    return fps_f


def expected_temporal_grid_t(n_frames: int) -> int:
    """Temporal grid length after HF temporal_patch_size grouping (ceil division)."""
    if n_frames < EXPECTED_TEMPORAL_PATCH_SIZE:
        raise ValueError(
            f"n_frames={n_frames} < temporal_patch_size={EXPECTED_TEMPORAL_PATCH_SIZE}"
        )
    return (int(n_frames) + EXPECTED_TEMPORAL_PATCH_SIZE - 1) // EXPECTED_TEMPORAL_PATCH_SIZE


def resolve_vllm_python() -> str | None:
    """Return a Python that can ``import vllm, torch``, else None.

    Order: ``RL_KERNEL_VLLM_PYTHON`` → fleet candidates → ``sys.executable``.
    """
    import os
    import subprocess
    import sys

    candidates = (
        os.environ.get("RL_KERNEL_VLLM_PYTHON"),
        *VLLM_PYTHON_CANDIDATES,
        sys.executable,
    )
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_file():
            continue
        probe = subprocess.run(
            [str(path), "-c", "import vllm, torch; print(vllm.__version__)"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "LD_LIBRARY_PATH": _vllm_ld_library_path(str(path))},
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return str(path)
    return None


def _vllm_ld_library_path(python_bin: str) -> str:
    """Prepend torch's bundled CUDA 13 lib dir when present (QW4-58 pattern)."""
    import os
    import subprocess

    probe = subprocess.run(
        [
            python_bin,
            "-c",
            "import pathlib, torch; "
            "p=pathlib.Path(torch.__file__).resolve().parent.parent/"
            "'nvidia'/'cu13'/'lib'; print(p if p.is_dir() else '')",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    extra = probe.stdout.strip() if probe.returncode == 0 else ""
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    return f"{extra}{os.pathsep}{cur}" if extra else cur


def live_vllm_preprocess_status() -> Mapping[str, Any]:
    """Probe whether a usable live vLLM install can participate in pixel parity."""
    vpy = resolve_vllm_python()
    if vpy is None:
        return {
            "available": False,
            "python": None,
            "reason": (
                "no usable vLLM Python; set RL_KERNEL_VLLM_PYTHON or install under the fleet paths"
            ),
            "status": "INCONCLUSIVE",
        }
    return {
        "available": True,
        "python": vpy,
        "reason": f"vllm+torch importable via {vpy}",
        "status": "READY",
    }


def load_image_processor(processor_dir: str | Path | None = None) -> Any:
    """Load the pinned Qwen2-VL image processor from the processor checkout."""
    from transformers import AutoImageProcessor

    root = resolve_processor_dir(processor_dir)
    assert_processor_config_pins(root)
    return AutoImageProcessor.from_pretrained(str(root), trust_remote_code=True)


def load_video_processor(processor_dir: str | Path | None = None) -> Any:
    """Load the pinned Qwen3-VL video processor from the processor checkout."""
    from transformers import AutoVideoProcessor

    root = resolve_processor_dir(processor_dir)
    assert_processor_config_pins(root)
    return AutoVideoProcessor.from_pretrained(str(root), trust_remote_code=True)


def tokenizer_assets_present(processor_dir: str | Path | None = None) -> bool:
    """True when local checkout has tokenizer files needed by Qwen4VLProcessor."""
    root = resolve_processor_dir(processor_dir)
    return (root / "tiktoken.model").is_file() and (root / "tokenizer_config.json").is_file()


def _patch_batch_feature_skip_tensor_conversion() -> None:
    """Compat: transformers<5 BatchFeature lacks ``skip_tensor_conversion``."""
    from transformers.feature_extraction_utils import BatchFeature

    if getattr(BatchFeature, "_qwen4_skip_patch", False):
        return
    orig_init = BatchFeature.__init__

    def _init(
        self,
        data=None,
        tensor_type=None,
        skip_tensor_conversion=None,
        **kwargs,
    ):
        skip = set(skip_tensor_conversion or [])
        held: dict[str, Any] = {}
        if data is not None and skip:
            for key in list(data.keys()):
                if key in skip:
                    held[key] = data.pop(key)
        try:
            orig_init(self, data=data, tensor_type=tensor_type, **kwargs)
        except TypeError:
            # Older signature without kwargs.
            orig_init(self, data=data, tensor_type=tensor_type)
        if held:
            self.update(held)

    BatchFeature.__init__ = _init  # type: ignore[method-assign]
    BatchFeature._qwen4_skip_patch = True  # type: ignore[attr-defined]


def _install_qwen4_processor_glue(processor_cls: type) -> type:
    """Install missing multimodal glue referenced by released processing_qwen4.py.

    The HF checkpoint's ``Qwen4VLProcessor.__call__`` calls ``_process_images``,
    ``_process_videos``, and ``create_mm_token_type_ids``, but the shipped file
    does not define them. We bind the contract documented by
    ``replace_image_token`` / ``replace_video_token`` onto the class once.
    """
    if getattr(processor_cls, "_qwen4_glue_installed", False):
        return processor_cls

    processor_cls.attributes = ["image_processor", "tokenizer", "video_processor"]
    processor_cls.image_processor_class = "AutoImageProcessor"
    processor_cls.video_processor_class = "AutoVideoProcessor"
    processor_cls.tokenizer_class = "AutoTokenizer"

    def _process_images(self, images, **kwargs):
        image_inputs = self.image_processor(images=images, **kwargs)
        n_images = len(image_inputs["image_grid_thw"])
        repls = [self.replace_image_token(image_inputs, idx) for idx in range(n_images)]
        return image_inputs, repls

    def _process_videos(self, videos, **kwargs):
        video_inputs = self.video_processor(videos=videos, **kwargs)
        if "video_metadata" not in video_inputs:
            raise ValueError(
                "Qwen4 video pad expansion requires video_metadata; pass "
                "video_metadata=... (and prefer do_sample_frames=False for "
                "pre-sampled frames)."
            )
        n_videos = len(video_inputs["video_grid_thw"])
        repls = [self.replace_video_token(video_inputs, idx) for idx in range(n_videos)]
        return video_inputs, repls

    def create_mm_token_type_ids(self, input_ids):
        rows: list[list[int]] = []
        for ids in input_ids:
            row: list[int] = []
            for token in ids:
                token_id = int(token)
                if token_id == self.image_token_id:
                    row.append(1)
                elif token_id == self.video_token_id:
                    row.append(2)
                else:
                    row.append(0)
            rows.append(row)
        return rows

    processor_cls._process_images = _process_images  # type: ignore[attr-defined]
    processor_cls._process_videos = _process_videos  # type: ignore[attr-defined]
    processor_cls.create_mm_token_type_ids = create_mm_token_type_ids  # type: ignore[attr-defined]
    processor_cls._qwen4_glue_installed = True  # type: ignore[attr-defined]
    return processor_cls


def load_qwen4_vl_processor(processor_dir: str | Path | None = None) -> Any:
    """Load full ``Qwen4VLProcessor`` with tokenizer + image/video sub-processors.

    Requires tokenizer assets and ``xgrammar``. Applies a fail-closed glue shim
    for methods the released ``processing_qwen4.py`` calls but does not define.
    """
    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = resolve_processor_dir(processor_dir)
    if not tokenizer_assets_present(root):
        raise FileNotFoundError(
            f"tokenizer assets missing under {root}; need tiktoken.model + "
            "tokenizer_config.json for full Qwen4VLProcessor"
        )
    assert_processor_config_pins(root)
    assert_hf_revision_artifacts(root, require_tokenizer=True)
    _patch_batch_feature_skip_tensor_conversion()

    processor_cls = get_class_from_dynamic_module("processing_qwen4.Qwen4VLProcessor", str(root))
    processor_cls = _install_qwen4_processor_glue(processor_cls)

    tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(str(root), trust_remote_code=True)
    video_processor = AutoVideoProcessor.from_pretrained(str(root), trust_remote_code=True)
    processor = processor_cls(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )
    # transformers≥5.12: unused_input_names / skip_tensor_conversion are
    # read-only properties. Default skip already includes video_metadata.
    skip = list(getattr(processor, "skip_tensor_conversion", []) or [])
    if "video_metadata" not in skip:
        # Older transformers only: try to extend; ignore if property is frozen.
        try:
            processor.skip_tensor_conversion = skip + ["video_metadata"]
        except AttributeError:
            pass
    return processor


def make_video_metadata(
    *,
    n_frames: int,
    fps: float = DEFAULT_VIDEO_FPS,
    height: int | None = None,
    width: int | None = None,
    frames_indices: Sequence[int] | None = None,
    total_num_frames: int | None = None,
    duration: float | None = None,
) -> Any:
    """Build pinned ``VideoMetadata`` for pre-sampled frame sequences.

    Field meanings follow ``transformers.video_utils.VideoMetadata``:

    - ``total_num_frames``: frames in the **source** clip (not the sampled count).
      Defaults to ``n_frames`` when the clip is passed pre-sampled with every
      frame present.
    - ``frames_indices``: indices of the kept frames inside the source clip.
      Defaults to contiguous ``range(n_frames)``.
    - ``fps``: source sampling rate, pinned to ``DEFAULT_VIDEO_FPS``.
    - ``duration``: source clip length in seconds. Defaults to
      ``total_num_frames / fps``; the sampled video processor never reads it
      when ``do_sample_frames=False``, so it is metadata only.

    ``n_frames`` is the number of frames actually handed to the processor and
    must equal ``len(frames_indices)``.
    """
    from transformers.video_utils import VideoMetadata

    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if fps is None or float(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    total = int(n_frames) if total_num_frames is None else int(total_num_frames)
    if total < int(n_frames):
        raise ValueError(f"total_num_frames={total} < sampled n_frames={n_frames}")
    if total < EXPECTED_TEMPORAL_PATCH_SIZE:
        raise ValueError(
            f"total_num_frames={total} < temporal_patch_size={EXPECTED_TEMPORAL_PATCH_SIZE}"
        )
    if frames_indices is None:
        if total != int(n_frames):
            raise ValueError(
                f"frames_indices required when total_num_frames={total} != n_frames={n_frames}"
            )
        indices = list(range(int(n_frames)))
    else:
        indices = [int(x) for x in frames_indices]
        if len(indices) != int(n_frames):
            raise ValueError(f"frames_indices length {len(indices)} != n_frames {n_frames}")
        if any(prev > cur for prev, cur in zip(indices, indices[1:], strict=False)):
            raise ValueError(f"frames_indices must be non-decreasing, got {indices}")
        if indices[0] < 0 or indices[-1] >= total:
            raise ValueError(f"frames_indices out of range for total_num_frames={total}: {indices}")
    if duration is None:
        duration = float(total) / float(fps)
    return VideoMetadata(
        total_num_frames=total,
        fps=float(fps),
        duration=float(duration),
        frames_indices=indices,
        height=height,
        width=width,
    )


def assert_fps_matches_pin(fps: float) -> float:
    """Fail closed unless ``fps`` equals the absolute QW4-56 pin ``DEFAULT_VIDEO_FPS``.

    The ``fps=`` kwarg on process helpers must not silently retarget the pin;
    otherwise train can call ``fps=2`` and rollout ``fps=24`` and both would
    "pass" their relative checks while diverging.
    """
    if fps is None or float(fps) != float(DEFAULT_VIDEO_FPS):
        raise ValueError(
            f"fps={fps!r} != DEFAULT_VIDEO_FPS={DEFAULT_VIDEO_FPS}; QW4-56 pins "
            "video sampling to the released processor rate and rejects overrides"
        )
    return float(fps)


def assert_video_metadata_pins(
    video_metadata: Sequence[Any],
    *,
    fps: float = DEFAULT_VIDEO_FPS,
) -> tuple[Any, ...]:
    """Fail closed unless every ``VideoMetadata`` matches the QW4-56 sampling pin.

    The released ``Qwen3VLVideoProcessor`` silently defaults to ``fps=24`` when
    metadata carries no fps, and never validates a caller-supplied fps. That is
    exactly the train↔rollout drift QW4-56 must prevent, so a batch is rejected
    when (a) any clip's fps differs from the absolute pin ``DEFAULT_VIDEO_FPS``
    (and the caller-supplied ``fps`` must itself equal that pin),
    (b) ``frames_indices`` is missing/misaligned/out of range, or
    (c) ``total_num_frames`` is below one temporal patch.
    """
    want = assert_fps_matches_pin(fps)
    metas = tuple(video_metadata)
    if not metas:
        raise ValueError("video_metadata must not be empty")
    for idx, meta in enumerate(metas):
        got_fps = getattr(meta, "fps", None)
        if got_fps is None:
            raise ValueError(
                f"video_metadata[{idx}].fps is None; the HF video processor "
                f"would silently fall back to fps=24. Set fps={want}"
            )
        if float(got_fps) != want:
            raise ValueError(
                f"video_metadata[{idx}].fps={float(got_fps)} != pinned fps={want}; "
                "train and vLLM rollout must sample at the same rate"
            )
        total = getattr(meta, "total_num_frames", None)
        if not isinstance(total, int) or total < EXPECTED_TEMPORAL_PATCH_SIZE:
            raise ValueError(
                f"video_metadata[{idx}].total_num_frames={total!r} must be an int "
                f">= temporal_patch_size={EXPECTED_TEMPORAL_PATCH_SIZE}"
            )
        indices = getattr(meta, "frames_indices", None)
        if indices is None:
            raise ValueError(
                f"video_metadata[{idx}].frames_indices is None; Qwen3VL video "
                "timestamps cannot be derived"
            )
        indices = list(indices)
        if not indices:
            raise ValueError(f"video_metadata[{idx}].frames_indices is empty")
        if len(indices) < EXPECTED_TEMPORAL_PATCH_SIZE:
            raise ValueError(
                f"video_metadata[{idx}].frames_indices has {len(indices)} frame(s); "
                f"need >= temporal_patch_size={EXPECTED_TEMPORAL_PATCH_SIZE}"
            )
        if len(indices) > int(total):
            raise ValueError(
                f"video_metadata[{idx}] keeps {len(indices)} frames but total_num_frames={total}"
            )
        if any(prev > cur for prev, cur in zip(indices, indices[1:], strict=False)):
            raise ValueError(
                f"video_metadata[{idx}].frames_indices must be non-decreasing, got {indices}"
            )
        if indices[0] < 0 or indices[-1] >= int(total):
            raise ValueError(
                f"video_metadata[{idx}].frames_indices out of range for "
                f"total_num_frames={total}: {indices}"
            )
        # ``duration`` is the *source* clip length in seconds, not the span
        # covered by the kept frames (a pre-sampled subset may stop early).
        expected_duration = float(total) / want
        duration = getattr(meta, "duration", None)
        if duration is not None and abs(float(duration) - expected_duration) > 1e-6:
            raise ValueError(
                f"video_metadata[{idx}].duration={float(duration)} != source clip "
                f"total_num_frames/fps={expected_duration}"
            )
    return metas


def _derive_video_metadata(
    videos: Sequence[Sequence[Any]],
    *,
    fps: float = DEFAULT_VIDEO_FPS,
    video_metadata: Sequence[Any] | None = None,
) -> tuple[Any, ...]:
    """Single derivation used by both the sub-processor and full-processor paths.

    Keeping one implementation is what makes the two paths provably identical
    instead of merely similar. ``fps`` is validated against the absolute pin
    before any metadata is built or accepted.
    """
    fps = assert_fps_matches_pin(fps)
    video_list = list(videos)
    if video_metadata is None:
        derived: list[Any] = []
        for frames in video_list:
            first = frames[0] if len(frames) else None
            height = width = None
            if first is not None:
                shape = getattr(first, "shape", None)
                if shape is not None and len(shape) >= 2:
                    height, width = int(shape[0]), int(shape[1])
                else:
                    height = getattr(first, "height", None)
                    width = getattr(first, "width", None)
            derived.append(
                make_video_metadata(n_frames=len(frames), fps=fps, height=height, width=width)
            )
        metas = tuple(derived)
    else:
        metas = tuple(video_metadata)
    if len(metas) != len(video_list):
        raise ValueError(f"video_metadata length {len(metas)} != videos {len(video_list)}")
    return assert_video_metadata_pins(metas, fps=fps)


def _as_int32_grid(grid: Tensor) -> Tensor:
    if grid.ndim != 2 or grid.shape[-1] != 3:
        raise ValueError(f"expected grid_thw [N,3], got {tuple(grid.shape)}")
    return grid.to(dtype=torch.int32)


def process_images(
    images: Sequence[Any],
    *,
    processor_dir: str | Path | None = None,
    image_processor: Any | None = None,
) -> Qwen4VisionPreprocessBatch:
    """Run the pinned image processor → shared train/vLLM vision batch."""
    image_list = list(images)
    if not image_list:
        raise ValueError("images must be a non-empty sequence")
    proc = image_processor if image_processor is not None else load_image_processor(processor_dir)
    out = proc(images=image_list, return_tensors="pt")
    return Qwen4VisionPreprocessBatch(
        pixel_values=out["pixel_values"].contiguous(),
        image_grid_thw=_as_int32_grid(out["image_grid_thw"]),
        modality="image",
    )


def process_videos(
    videos: Sequence[Any],
    *,
    processor_dir: str | Path | None = None,
    video_processor: Any | None = None,
    fps: float = DEFAULT_VIDEO_FPS,
    video_metadata: Sequence[Any] | None = None,
    do_sample_frames: bool = False,
    return_metadata: bool = True,
) -> Qwen4VisionPreprocessBatch:
    """Run the pinned video processor (temporal_patch_size=2) → shared batch.

    Pre-sampled frame sequences must pass ``do_sample_frames=False`` and a
    pinned ``video_metadata`` (default: fps=2.0, contiguous frame indices) so
    train and vLLM-facing paths cannot silently diverge on fps defaults.
    """
    proc = video_processor if video_processor is not None else load_video_processor(processor_dir)
    video_list = list(videos)
    if not video_list:
        raise ValueError("videos must be a non-empty sequence")
    for frames in video_list:
        n_frames = len(frames)
        if n_frames < EXPECTED_TEMPORAL_PATCH_SIZE:
            raise ValueError(
                f"video has {n_frames} frame(s); need >= temporal_patch_size="
                f"{EXPECTED_TEMPORAL_PATCH_SIZE} (HF rejects shorter clips)"
            )
    metas = _derive_video_metadata(video_list, fps=fps, video_metadata=video_metadata)

    try:
        out = proc(
            videos=video_list,
            return_tensors="pt",
            video_metadata=list(metas),
            do_sample_frames=do_sample_frames,
            return_metadata=return_metadata,
        )
    except ValueError as exc:
        raise ValueError(
            f"video processor failed (temporal_patch_size="
            f"{EXPECTED_TEMPORAL_PATCH_SIZE}, fps={fps}): {exc}"
        ) from exc
    meta_out = out.get("video_metadata")
    meta_tuple = tuple(meta_out) if meta_out is not None else metas
    return Qwen4VisionPreprocessBatch(
        pixel_values_videos=out["pixel_values_videos"].contiguous(),
        video_grid_thw=_as_int32_grid(out["video_grid_thw"]),
        modality="video",
        video_metadata=meta_tuple,
    )


def process_for_train(
    *,
    images: Sequence[Any] | None = None,
    videos: Sequence[Any] | None = None,
    processor_dir: str | Path | None = None,
    image_processor: Any | None = None,
    video_processor: Any | None = None,
    fps: float = DEFAULT_VIDEO_FPS,
    video_metadata: Sequence[Any] | None = None,
) -> Qwen4VisionPreprocessBatch:
    """Train-path entry: identical implementation to the vLLM-facing helper."""
    return _process_shared(
        images=images,
        videos=videos,
        processor_dir=processor_dir,
        image_processor=image_processor,
        video_processor=video_processor,
        fps=fps,
        video_metadata=video_metadata,
    )


def process_for_vllm_rollout(
    *,
    images: Sequence[Any] | None = None,
    videos: Sequence[Any] | None = None,
    processor_dir: str | Path | None = None,
    image_processor: Any | None = None,
    video_processor: Any | None = None,
    fps: float = DEFAULT_VIDEO_FPS,
    video_metadata: Sequence[Any] | None = None,
) -> Qwen4VisionPreprocessBatch:
    """vLLM-facing entry: must bitwise-match :func:`process_for_train`."""
    return _process_shared(
        images=images,
        videos=videos,
        processor_dir=processor_dir,
        image_processor=image_processor,
        video_processor=video_processor,
        fps=fps,
        video_metadata=video_metadata,
    )


def _process_shared(
    *,
    images: Sequence[Any] | None,
    videos: Sequence[Any] | None,
    processor_dir: str | Path | None,
    image_processor: Any | None,
    video_processor: Any | None,
    fps: float,
    video_metadata: Sequence[Any] | None,
) -> Qwen4VisionPreprocessBatch:
    if (images is None) == (videos is None):
        raise ValueError("pass exactly one of images= or videos=")
    if images is not None:
        return process_images(images, processor_dir=processor_dir, image_processor=image_processor)
    assert videos is not None
    return process_videos(
        videos,
        processor_dir=processor_dir,
        video_processor=video_processor,
        fps=fps,
        video_metadata=video_metadata,
    )


def process_conversation_with_full_processor(
    messages: Sequence[Mapping[str, Any]],
    *,
    images: Sequence[Any] | None = None,
    videos: Sequence[Any] | None = None,
    processor: Any | None = None,
    processor_dir: str | Path | None = None,
    fps: float = DEFAULT_VIDEO_FPS,
    video_metadata: Sequence[Any] | None = None,
    do_sample_frames: bool = False,
    add_generation_prompt: bool = True,
) -> Qwen4VisionPreprocessBatch:
    """Full ``Qwen4VLProcessor`` path: chat pads + vision tensors + mm ids.

    Vision tensors must bitwise-match :func:`process_images` /
    :func:`process_videos` on the same media.
    """
    proc = processor if processor is not None else load_qwen4_vl_processor(processor_dir)
    if (images is None) == (videos is None):
        raise ValueError(
            "pass exactly one of images= or videos= (QW4-56 vision batches are single-modality)"
        )
    input_ids = proc.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "return_tensors": "pt",
    }
    if images is not None:
        kwargs["images"] = list(images)
    if videos is not None:
        video_list = list(videos)
        for frames in video_list:
            n_frames = len(frames)
            if n_frames < EXPECTED_TEMPORAL_PATCH_SIZE:
                raise ValueError(
                    f"video has {n_frames} frame(s); need >= temporal_patch_size="
                    f"{EXPECTED_TEMPORAL_PATCH_SIZE} (HF rejects shorter clips)"
                )
        kwargs["videos"] = video_list
        metas = _derive_video_metadata(video_list, fps=fps, video_metadata=video_metadata)
        kwargs["video_metadata"] = list(metas)
        kwargs["do_sample_frames"] = do_sample_frames
        kwargs["return_metadata"] = True

    out = proc(**kwargs)
    modality = "video" if videos is not None else "image"
    meta = out.get("video_metadata")
    return Qwen4VisionPreprocessBatch(
        pixel_values=out["pixel_values"].contiguous() if "pixel_values" in out else None,
        image_grid_thw=_as_int32_grid(out["image_grid_thw"]) if "image_grid_thw" in out else None,
        pixel_values_videos=out["pixel_values_videos"].contiguous()
        if "pixel_values_videos" in out
        else None,
        video_grid_thw=_as_int32_grid(out["video_grid_thw"]) if "video_grid_thw" in out else None,
        modality=modality,
        input_ids=out.get("input_ids"),
        attention_mask=out.get("attention_mask"),
        mm_token_type_ids=out.get("mm_token_type_ids"),
        video_metadata=tuple(meta) if meta is not None else None,
    )


def assert_geo3k_verl_sample(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a verl geo3k-style parquet row (schema only; no corpus download)."""
    missing = [key for key in GEO3K_REQUIRED_KEYS if key not in sample]
    if missing:
        raise ValueError(f"geo3k/verl sample missing keys: {missing}")
    if sample["data_source"] != GEO3K_DATA_SOURCE:
        raise ValueError(f"data_source={sample['data_source']!r} != {GEO3K_DATA_SOURCE!r}")
    prompt = sample["prompt"]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("geo3k/verl prompt must be a non-empty list of messages")
    n_image_placeholders = 0
    n_video_placeholders = 0
    for message in prompt:
        if not isinstance(message, Mapping) or "role" not in message or "content" not in message:
            raise ValueError(f"invalid geo3k prompt message: {message!r}")
        content = message["content"]
        if isinstance(content, str):
            n_image_placeholders += content.count("<image>")
            n_video_placeholders += content.count("<video>")
    if n_video_placeholders:
        # geo3k.py is image-text only; video samples use process_videos fixtures.
        raise ValueError(
            f"geo3k/verl samples are image-only; found {n_video_placeholders} "
            "<video> placeholder(s)"
        )
    if sample.get("videos"):
        raise ValueError("geo3k/verl samples are image-only; unexpected non-empty 'videos' key")
    images = sample["images"]
    if not isinstance(images, list) or not images:
        raise ValueError("geo3k/verl sample requires a non-empty images list")
    if n_image_placeholders != len(images):
        raise ValueError(
            f"<image> placeholder count {n_image_placeholders} != len(images) {len(images)}"
        )
    reward = sample["reward_model"]
    if not isinstance(reward, Mapping) or "ground_truth" not in reward:
        raise ValueError("geo3k/verl reward_model must include ground_truth")
    extra = sample["extra_info"]
    if not isinstance(extra, Mapping):
        raise ValueError("geo3k/verl extra_info must be a mapping")
    return {
        "data_source": sample["data_source"],
        "n_images": len(images),
        "n_image_placeholders": n_image_placeholders,
        "n_prompt_messages": len(prompt),
        "ability": sample["ability"],
        "has_ground_truth": "ground_truth" in reward,
    }


def _load_geo3k_image(entry: Any, *, fixture_dir: Path | None) -> Any:
    from PIL import Image

    if isinstance(entry, Image.Image):
        return entry.convert("RGB")
    if isinstance(entry, Mapping):
        if "bytes" in entry:
            from io import BytesIO

            return Image.open(BytesIO(entry["bytes"])).convert("RGB")
        if "image" in entry:
            return _load_geo3k_image(entry["image"], fixture_dir=fixture_dir)
        if "path" in entry:
            entry = entry["path"]
    if isinstance(entry, (str, Path)):
        path = Path(entry)
        if not path.is_file() and fixture_dir is not None:
            path = fixture_dir / entry
        if not path.is_file():
            raise FileNotFoundError(f"geo3k image not found: {entry}")
        return Image.open(path).convert("RGB")
    raise TypeError(f"unsupported geo3k image entry type: {type(entry)}")


def build_verl_vlm_messages(
    sample: Mapping[str, Any],
    *,
    fixture_dir: str | Path | None = None,
    prompt_key: str = "prompt",
    image_key: str = "images",
    video_key: str = "videos",
) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
    """Mirror verl ``RLHFDataset._build_messages`` for ``<image>`` / ``<video>``.

    Returns ``(messages, images, videos)`` where message content is a structured
    list of parts (verl VLM processor input), and ``images`` / ``videos`` are the
    loaded media in placeholder order.
    """
    import copy
    import re

    fixtures = Path(fixture_dir) if fixture_dir is not None else None
    messages = copy.deepcopy(list(sample[prompt_key]))
    raw_images = list(sample.get(image_key) or [])
    raw_videos = list(sample.get(video_key) or [])
    images = [_load_geo3k_image(entry, fixture_dir=fixtures) for entry in raw_images]
    videos = list(raw_videos)  # frame lists / paths left to caller conventions

    image_offset = 0
    video_offset = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            # Already-structured content (verl passes it through to the
            # processor). Bare ``{"type": "image"}`` parts still have to be
            # bound to ``sample["images"]`` in reading order, otherwise the
            # processor would see a mismatch between pads and pixels.
            bound: list[Any] = []
            for part in content:
                if not isinstance(part, Mapping):
                    bound.append(part)
                    continue
                kind = part.get("type")
                if kind == "image" and "image" not in part:
                    if image_offset >= len(images):
                        raise ValueError(
                            f"image_offset {image_offset} >= len(images) {len(images)}"
                        )
                    bound.append({**part, "image": images[image_offset]})
                    image_offset += 1
                elif kind == "video" and "video" not in part:
                    if video_offset >= len(videos):
                        raise ValueError(
                            f"video_offset {video_offset} >= len(videos) {len(videos)}"
                        )
                    bound.append({**part, "video": videos[video_offset]})
                    video_offset += 1
                elif kind == "image":
                    image_offset += 1
                    bound.append(part)
                elif kind == "video":
                    video_offset += 1
                    bound.append(part)
                else:
                    bound.append(part)
            message["content"] = bound
            continue
        if not isinstance(content, str):
            continue
        if not images and not videos:
            continue
        content_list: list[dict[str, Any]] = []
        segments = [part for part in re.split(r"(<image>|<video>)", content) if part]
        for segment in segments:
            if segment == "<image>":
                if image_offset >= len(images):
                    raise ValueError(f"image_offset {image_offset} >= len(images) {len(images)}")
                content_list.append({"type": "image", "image": images[image_offset]})
                image_offset += 1
            elif segment == "<video>":
                if video_offset >= len(videos):
                    raise ValueError(f"video_offset {video_offset} >= len(videos) {len(videos)}")
                content_list.append({"type": "video", "video": videos[video_offset]})
                video_offset += 1
            else:
                content_list.append({"type": "text", "text": segment})
        message["content"] = content_list

    if image_offset != len(images):
        raise ValueError(
            f"image_offset {image_offset} != len(images) {len(images)}: every "
            "image in the sample must be bound to exactly one image part "
            "(<image> placeholder or {'type': 'image'} entry)"
        )
    if video_offset != len(videos):
        raise ValueError(
            f"video_offset {video_offset} != len(videos) {len(videos)}: every "
            "video must be bound to exactly one video part"
        )
    return messages, images, videos


def process_geo3k_verl_sample(
    sample: Mapping[str, Any],
    *,
    processor_dir: str | Path | None = None,
    fixture_dir: str | Path | None = None,
    image_processor: Any | None = None,
    path: str = "train",
) -> Qwen4VisionPreprocessBatch:
    """Preprocess a geo3k/verl sample's ``images`` through the shared vision path.

    ``path`` selects :func:`process_for_train` vs :func:`process_for_vllm_rollout`
    so callers can prove bitwise equality on the same parquet row.
    """
    assert_geo3k_verl_sample(sample)
    fixtures = Path(fixture_dir) if fixture_dir is not None else None
    images = [_load_geo3k_image(entry, fixture_dir=fixtures) for entry in sample["images"]]
    if path == "train":
        batch = process_for_train(
            images=images,
            processor_dir=processor_dir,
            image_processor=image_processor,
        )
    elif path == "vllm":
        batch = process_for_vllm_rollout(
            images=images,
            processor_dir=processor_dir,
            image_processor=image_processor,
        )
    else:
        raise ValueError(f"path must be 'train' or 'vllm', got {path!r}")
    return Qwen4VisionPreprocessBatch(
        pixel_values=batch.pixel_values,
        image_grid_thw=batch.image_grid_thw,
        modality=batch.modality,
        extra={
            "data_source": sample["data_source"],
            "ability": sample["ability"],
            "ground_truth": sample["reward_model"]["ground_truth"],
            "prompt": sample["prompt"],
            "extra_info": dict(sample["extra_info"]),
        },
    )


def process_geo3k_verl_sample_full(
    sample: Mapping[str, Any],
    *,
    processor_dir: str | Path | None = None,
    fixture_dir: str | Path | None = None,
    processor: Any | None = None,
) -> Qwen4VisionPreprocessBatch:
    """geo3k → verl ``_build_messages`` → full ``Qwen4VLProcessor`` (pads + pixels).

    Vision tensors must bitwise-match :func:`process_geo3k_verl_sample`.
    """
    assert_geo3k_verl_sample(sample)
    messages, images, videos = build_verl_vlm_messages(sample, fixture_dir=fixture_dir)
    if videos:
        raise ValueError("geo3k full path in QW4-56 expects image-only samples; found videos")
    # Chat template expects multimodal parts without nested PIL under "image"
    # for Qwen4 (type=image alone is enough when images= is passed separately).
    chat_messages: list[dict[str, Any]] = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image":
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            chat_messages.append({"role": message["role"], "content": parts})
        else:
            chat_messages.append(dict(message))
    batch = process_conversation_with_full_processor(
        chat_messages,
        images=images,
        processor=processor,
        processor_dir=processor_dir,
    )
    return Qwen4VisionPreprocessBatch(
        pixel_values=batch.pixel_values,
        image_grid_thw=batch.image_grid_thw,
        modality=batch.modality,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        mm_token_type_ids=batch.mm_token_type_ids,
        extra={
            "data_source": sample["data_source"],
            "ability": sample["ability"],
            "ground_truth": sample["reward_model"]["ground_truth"],
            "prompt": sample["prompt"],
            "extra_info": dict(sample["extra_info"]),
            "verl_messages": messages,
        },
    )


def assert_batches_bitwise_equal(
    left: Qwen4VisionPreprocessBatch, right: Qwen4VisionPreprocessBatch
) -> None:
    """Fail closed unless train and vLLM-facing batches are bitwise identical."""
    if left.modality != right.modality:
        raise AssertionError(f"modality mismatch: {left.modality!r} vs {right.modality!r}")
    pairs: list[tuple[str, Tensor | None, Tensor | None]] = [
        ("pixel_values", left.pixel_values, right.pixel_values),
        ("image_grid_thw", left.image_grid_thw, right.image_grid_thw),
        ("pixel_values_videos", left.pixel_values_videos, right.pixel_values_videos),
        ("video_grid_thw", left.video_grid_thw, right.video_grid_thw),
    ]
    for name, a, b in pairs:
        if a is None and b is None:
            continue
        if a is None or b is None:
            raise AssertionError(f"{name}: one side is None")
        if not torch.equal(a, b):
            raise AssertionError(f"{name}: tensors are not bitwise equal")


def batch_to_mapping(batch: Qwen4VisionPreprocessBatch) -> dict[str, Any]:
    """Export non-None fields (verl / HF BatchFeature-like dict)."""
    out: dict[str, Any] = {}
    if batch.pixel_values is not None:
        out["pixel_values"] = batch.pixel_values
    if batch.image_grid_thw is not None:
        out["image_grid_thw"] = batch.image_grid_thw
    if batch.pixel_values_videos is not None:
        out["pixel_values_videos"] = batch.pixel_values_videos
    if batch.video_grid_thw is not None:
        out["video_grid_thw"] = batch.video_grid_thw
    if batch.input_ids is not None:
        out["input_ids"] = batch.input_ids
    if batch.attention_mask is not None:
        out["attention_mask"] = batch.attention_mask
    if batch.mm_token_type_ids is not None:
        out["mm_token_type_ids"] = batch.mm_token_type_ids
    if batch.video_metadata is not None:
        out["video_metadata"] = batch.video_metadata
    return out


def summarize_processor_pins() -> Mapping[str, Any]:
    """Small dict for tests / PR evidence."""
    return {
        "hf_model_id": HF_MODEL_ID,
        "hf_revision": HF_REVISION,
        "patch_size": EXPECTED_PATCH_SIZE,
        "temporal_patch_size": EXPECTED_TEMPORAL_PATCH_SIZE,
        "merge_size": EXPECTED_MERGE_SIZE,
        "default_video_fps": DEFAULT_VIDEO_FPS,
        "expected_image_processor_type": EXPECTED_IMAGE_PROCESSOR_TYPE,
        "expected_video_processor_type": EXPECTED_VIDEO_PROCESSOR_TYPE,
        "pyproject_transformers_pin": PYPROJECT_TRANSFORMERS_PIN,
        "geo3k_data_source": GEO3K_DATA_SOURCE,
        "local_processor_dir": str(_DEFAULT_LOCAL_PROCESSOR_DIR),
        "pinned_artifact_files": sorted(_PINNED_ARTIFACT_SHA256),
        "live_vllm": dict(live_vllm_preprocess_status()),
    }
