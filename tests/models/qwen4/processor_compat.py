# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Test-only Qwen4 processor / vLLM bring-up helpers (QW4-56).

These helpers intentionally live under ``tests/`` — not under
``rl_engine.models.qwen4`` — because they:

* install temporary HF processor glue for incomplete upstream snapshots
* probe fleet interpreters via subprocess / ``LD_LIBRARY_PATH``
* are not part of the train↔vLLM numerical SSOT

Production library code must fail closed when the released processor is
missing methods, rather than silently re-implementing pad expansion.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping


def patch_batch_feature_skip_tensor_conversion() -> None:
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
            orig_init(self, data=data, tensor_type=tensor_type)
        if held:
            self.update(held)

    BatchFeature.__init__ = _init  # type: ignore[method-assign]
    BatchFeature._qwen4_skip_patch = True  # type: ignore[attr-defined]


def install_qwen4_processor_glue(processor_cls: type) -> type:
    """Install missing multimodal glue for local bring-up only."""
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


def load_qwen4_vl_processor_with_compat_glue(processor_dir: str | Path | None = None) -> Any:
    """Load ``Qwen4VLProcessor`` after applying test-only compat glue."""
    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from rl_engine.models.qwen4.vision_preprocess import (
        assert_hf_revision_artifacts,
        assert_processor_config_pins,
        resolve_processor_dir,
        tokenizer_assets_present,
    )

    root = resolve_processor_dir(processor_dir)
    if not tokenizer_assets_present(root):
        raise FileNotFoundError(
            f"tokenizer assets missing under {root}; need tiktoken.model + "
            "tokenizer_config.json for full Qwen4VLProcessor"
        )
    assert_processor_config_pins(root)
    assert_hf_revision_artifacts(root, require_tokenizer=True)
    patch_batch_feature_skip_tensor_conversion()

    processor_cls = get_class_from_dynamic_module(
        "processing_qwen4.Qwen4VLProcessor", str(root)
    )
    processor_cls = install_qwen4_processor_glue(processor_cls)

    tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(str(root), trust_remote_code=True)
    video_processor = AutoVideoProcessor.from_pretrained(str(root), trust_remote_code=True)
    processor = processor_cls(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )
    skip = list(getattr(processor, "skip_tensor_conversion", []) or [])
    if "video_metadata" not in skip:
        try:
            processor.skip_tensor_conversion = skip + ["video_metadata"]
        except AttributeError:
            pass
    return processor


def _vllm_ld_library_path(python_bin: str) -> str:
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


def resolve_vllm_python() -> str | None:
    """Return a Python that can ``import vllm, torch``, else None.

    Honors ``RL_KERNEL_VLLM_PYTHON`` only (no hard-coded fleet paths).
    """
    candidates = (
        os.environ.get("RL_KERNEL_VLLM_PYTHON"),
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


def live_vllm_preprocess_status() -> Mapping[str, Any]:
    """Probe whether a usable live vLLM install can participate in pixel parity."""
    vpy = resolve_vllm_python()
    if vpy is None:
        return {
            "available": False,
            "python": None,
            "reason": (
                "no usable vLLM Python; set RL_KERNEL_VLLM_PYTHON to an interpreter "
                "that can import vllm+torch"
            ),
            "status": "INCONCLUSIVE",
        }
    return {
        "available": True,
        "python": vpy,
        "reason": f"vllm+torch importable via {vpy}",
        "status": "READY",
    }
