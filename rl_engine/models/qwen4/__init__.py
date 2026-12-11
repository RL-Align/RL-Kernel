# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B model package (QW4-01 fingerprint + QW4-57 vision ViT)."""

from rl_engine.models.qwen4.spec import (
    HF_MODEL_ID,
    HF_REVISION,
    MODELSCOPE_REVISION,
    MODEL_ID,
    REVISIONS,
    VISION_PROFILE,
    Qwen4Spec,
    Qwen4VisionSpec,
)
from rl_engine.models.qwen4.vision_vit import (
    Qwen4VisionBlock,
    Qwen4VisionLinear,
    Qwen4VisionViT,
    Qwen4VisionVitOutput,
    head_dim_note,
    make_synthetic_pixel_values,
)

__all__ = [
    "MODEL_ID",
    "REVISIONS",
    "HF_MODEL_ID",
    "HF_REVISION",
    "MODELSCOPE_REVISION",
    "VISION_PROFILE",
    "Qwen4Spec",
    "Qwen4VisionSpec",
    "Qwen4VisionBlock",
    "Qwen4VisionLinear",
    "Qwen4VisionViT",
    "Qwen4VisionVitOutput",
    "head_dim_note",
    "make_synthetic_pixel_values",
]
