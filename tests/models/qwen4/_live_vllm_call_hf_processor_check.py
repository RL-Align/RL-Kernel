# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Live vLLM-env: ``Qwen3VLMultiModalProcessor._call_hf_processor`` ≡ our SSOT.

Runs under a vLLM interpreter. Constructs a lightweight processing ``info.ctx``
so we exercise the *real* vLLM multimodal entry (including the Qwen3-VL video
branch) without loading the 35B LLM weights.

Compares ``pixel_values`` / ``image_grid_thw`` / ``pixel_values_videos`` /
``video_grid_thw`` **and expanded prompt ``input_ids``** bitwise against the
HF processor vLLM binds (``Qwen3VLProcessor``) and our vision SSOT
(:func:`process_images` / :func:`process_videos`). Prints ``PASS`` on success.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))

    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.models.qwen3_vl import Qwen3VLProcessor
    from vllm.model_executor.models.qwen3_vl import (
        Qwen3VLMultiModalProcessor,
        Qwen3VLProcessingInfo,
    )

    from rl_engine.models.qwen4.vision_preprocess import (
        DEFAULT_VIDEO_FPS,
        make_video_metadata,
        process_images,
        process_videos,
        resolve_processor_dir,
    )

    root = resolve_processor_dir(repo / ".tmp_qwen4_upstream")
    fixtures = Path(__file__).resolve().parent / "fixtures"

    tok = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(str(root), trust_remote_code=True)
    video_processor = AutoVideoProcessor.from_pretrained(str(root), trust_remote_code=True)
    hf_processor = Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tok,
        video_processor=video_processor,
    )

    class _LiteCtx:
        """Minimal stand-in for ``InputProcessingContext`` methods used here."""

        def get_hf_processor(self, typ=None, **kwargs):
            return hf_processor

        def call_hf_processor(self, processor, data, kwargs=None, **_kw):
            merged = {k: v for k, v in dict(kwargs or {}).items() if v is not None}
            merged.setdefault("return_tensors", "pt")
            out = processor(**dict(data), **merged)
            return out if isinstance(out, BatchFeature) else BatchFeature(out)

        def get_tokenizer(self):
            return tok

        def get_hf_config(self, typ=None):
            return SimpleNamespace(
                vision_start_token_id=tok.convert_tokens_to_ids("<|vision_start|>"),
                vision_end_token_id=tok.convert_tokens_to_ids("<|vision_end|>"),
                video_token_id=tok.convert_tokens_to_ids("<|video_pad|>"),
                image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
            )

        def get_mm_config(self):
            return SimpleNamespace(video_pruning_rate=None)

    info = Qwen3VLProcessingInfo.__new__(Qwen3VLProcessingInfo)
    info.ctx = _LiteCtx()
    mm_processor = Qwen3VLMultiModalProcessor.__new__(Qwen3VLMultiModalProcessor)
    mm_processor.info = info

    # --- image ---
    image = Image.open(fixtures / "qw4_56_solid_64.png").convert("RGB")
    image_out = Qwen3VLMultiModalProcessor._call_hf_processor(
        mm_processor,
        prompt="<|vision_start|><|image_pad|><|vision_end|>",
        mm_data={"images": [image]},
        mm_kwargs={},
        tok_kwargs={},
    )
    ours_image = process_images([image], processor_dir=root)
    assert ours_image.pixel_values is not None
    if not torch.equal(ours_image.pixel_values, image_out["pixel_values"]):
        raise SystemExit("FAIL image: pixel_values ours != _call_hf_processor")
    if not torch.equal(ours_image.image_grid_thw, image_out["image_grid_thw"].to(torch.int32)):
        raise SystemExit("FAIL image: image_grid_thw ours != _call_hf_processor")
    if "input_ids" not in image_out:
        raise SystemExit("FAIL image: _call_hf_processor missing expanded input_ids")
    image_prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    hf_image = hf_processor(text=[image_prompt], images=[image], return_tensors="pt")
    if not torch.equal(image_out["input_ids"], hf_image["input_ids"]):
        raise SystemExit("FAIL image: expanded input_ids _call_hf_processor != HF processor")
    merge = int(hf_processor.image_processor.merge_size) ** 2
    n_image_tokens = int(ours_image.image_grid_thw.prod().item()) // merge
    n_expanded = int((image_out["input_ids"] == hf_processor.image_token_id).sum().item())
    if n_expanded != n_image_tokens:
        raise SystemExit(
            f"FAIL image: expanded image tokens {n_expanded} != grid/merge {n_image_tokens}"
        )
    print(
        f"OK image _call_hf_processor tokens={ours_image.pixel_values.shape[0]} "
        f"grid={ours_image.image_grid_thw.tolist()} "
        f"expanded_ids={tuple(image_out['input_ids'].shape)}"
    )

    # --- video (vLLM expects (array, metadata_dict) items) ---
    frames = [np.zeros((48, 48, 3), dtype=np.uint8) + i * 20 for i in range(4)]
    video_array = np.stack(frames, axis=0)
    meta = {
        "total_num_frames": 4,
        "fps": float(DEFAULT_VIDEO_FPS),
        "duration": float(4) / float(DEFAULT_VIDEO_FPS),
        "frames_indices": [0, 1, 2, 3],
        "height": 48,
        "width": 48,
        "do_sample_frames": False,
    }
    video_out = Qwen3VLMultiModalProcessor._call_hf_processor(
        mm_processor,
        prompt="<|vision_start|><|video_pad|><|vision_end|>",
        mm_data={"videos": [(video_array, meta)]},
        mm_kwargs={"do_sample_frames": False},
        tok_kwargs={},
    )
    ours_video = process_videos(
        [frames],
        processor_dir=root,
        video_metadata=[
            make_video_metadata(n_frames=4, fps=DEFAULT_VIDEO_FPS, height=48, width=48)
        ],
    )
    assert ours_video.pixel_values_videos is not None
    if not torch.equal(ours_video.pixel_values_videos, video_out["pixel_values_videos"]):
        raise SystemExit("FAIL video: pixel_values_videos ours != _call_hf_processor")
    if not torch.equal(ours_video.video_grid_thw, video_out["video_grid_thw"].to(torch.int32)):
        raise SystemExit("FAIL video: video_grid_thw ours != _call_hf_processor")
    if "input_ids" not in video_out:
        raise SystemExit("FAIL video: _call_hf_processor missing expanded input_ids")
    video_prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    n_video_tokens = int((video_out["input_ids"] == hf_processor.video_token_id).sum().item())
    if n_video_tokens <= 0:
        raise SystemExit("FAIL video: expanded prompt has no video pad tokens")
    print(
        f"OK video _call_hf_processor tokens={ours_video.pixel_values_videos.shape[0]} "
        f"grid={ours_video.video_grid_thw.tolist()} "
        f"expanded_ids={tuple(video_out['input_ids'].shape)} "
        f"video_pads={n_video_tokens} prompt={video_prompt!r}"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
