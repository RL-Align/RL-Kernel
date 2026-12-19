# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Live vLLM-env preprocess parity for QW4-56 (run under a vLLM interpreter).

Compares, on the same PIL / video frames:

1. ``rl_engine`` :func:`process_images` / :func:`process_videos` (train/vLLM SSOT)
2. Fresh ``AutoImageProcessor`` / ``AutoVideoProcessor`` from the pinned checkout
3. The HF classes vLLM's Qwen3-VL path imports
   (``Qwen2VLImageProcessorFast`` / ``Qwen3VLVideoProcessor``)

All three must be bitwise-identical. Prints ``PASS`` on success.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))

    from rl_engine.models.qwen4.vision_preprocess import (
        DEFAULT_VIDEO_FPS,
        EXPECTED_IMAGE_PROCESSOR_TYPE,
        EXPECTED_VIDEO_PROCESSOR_TYPE,
        make_video_metadata,
        process_images,
        process_videos,
        resolve_processor_dir,
    )

    root = resolve_processor_dir(repo / ".tmp_qwen4_upstream")
    fixtures = Path(__file__).resolve().parent / "fixtures"
    image = Image.open(fixtures / "qw4_56_solid_64.png").convert("RGB")
    large = Image.new("RGB", (2048, 1536), (9, 10, 11))

    from transformers import AutoImageProcessor, AutoVideoProcessor

    # vLLM Qwen3-VL path imports these names (see vllm.model_executor.models.qwen3_vl).
    try:
        from transformers import Qwen2VLImageProcessorFast as VllmImageProc
    except ImportError:  # transformers>=5.12 renamed Fast away
        from transformers import Qwen2VLImageProcessor as VllmImageProc
    from transformers import Qwen3VLVideoProcessor as VllmVideoProc

    auto_img = AutoImageProcessor.from_pretrained(str(root), trust_remote_code=True)
    # Construct the same class vLLM binds, from the pinned configs.
    vllm_img = VllmImageProc.from_pretrained(str(root), trust_remote_code=True)
    assert type(auto_img).__name__ in (
        EXPECTED_IMAGE_PROCESSOR_TYPE,
        "Qwen2VLImageProcessor",
    ), type(auto_img)

    for label, pil in (("fixture", image), ("resize_2048", large)):
        ours = process_images([pil], processor_dir=root)
        a = auto_img(images=[pil], return_tensors="pt")
        b = vllm_img(images=[pil], return_tensors="pt")
        assert ours.pixel_values is not None
        if not torch.equal(ours.pixel_values, a["pixel_values"]):
            raise SystemExit(f"FAIL {label}: ours != AutoImageProcessor")
        if not torch.equal(ours.pixel_values, b["pixel_values"]):
            raise SystemExit(f"FAIL {label}: ours != vLLM HF image class")
        if not torch.equal(ours.image_grid_thw, a["image_grid_thw"].to(torch.int32)):
            raise SystemExit(f"FAIL {label}: grid ours != AutoImageProcessor")
        if not torch.equal(ours.image_grid_thw, b["image_grid_thw"].to(torch.int32)):
            raise SystemExit(f"FAIL {label}: grid ours != vLLM HF image class")
        print(f"OK image {label} tokens={ours.pixel_values.shape[0]}")

    frames = [
        np.zeros((48, 48, 3), dtype=np.uint8) + i * 20 for i in range(4)
    ]
    meta = make_video_metadata(
        n_frames=4, fps=DEFAULT_VIDEO_FPS, height=48, width=48
    )
    auto_vid = AutoVideoProcessor.from_pretrained(str(root), trust_remote_code=True)
    vllm_vid = VllmVideoProc.from_pretrained(str(root), trust_remote_code=True)
    assert EXPECTED_VIDEO_PROCESSOR_TYPE in type(auto_vid).__name__ or isinstance(
        auto_vid, VllmVideoProc
    ), type(auto_vid)

    ours_v = process_videos(
        [frames],
        processor_dir=root,
        video_metadata=[meta],
        do_sample_frames=False,
    )
    kwargs = dict(
        videos=[frames],
        return_tensors="pt",
        video_metadata=[meta],
        do_sample_frames=False,
    )
    a_v = auto_vid(**kwargs)
    b_v = vllm_vid(**kwargs)
    assert ours_v.pixel_values_videos is not None
    if not torch.equal(ours_v.pixel_values_videos, a_v["pixel_values_videos"]):
        raise SystemExit("FAIL video: ours != AutoVideoProcessor")
    if not torch.equal(ours_v.pixel_values_videos, b_v["pixel_values_videos"]):
        raise SystemExit("FAIL video: ours != vLLM HF video class")
    if not torch.equal(
        ours_v.video_grid_thw, a_v["video_grid_thw"].to(torch.int32)
    ):
        raise SystemExit("FAIL video grid: ours != AutoVideoProcessor")
    print(f"OK video tokens={ours_v.pixel_values_videos.shape[0]}")

    # Import path smoke: vLLM still exposes the Qwen3-VL processor wiring.
    import vllm.model_executor.models.qwen3_vl as vllm_qwen3_vl

    assert hasattr(vllm_qwen3_vl, "Qwen3VLMultiModalProcessor")
    assert hasattr(vllm_qwen3_vl, "Qwen3VLVideoProcessor")
    print(f"OK vllm.qwen3_vl wiring ({vllm_qwen3_vl.__file__})")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
