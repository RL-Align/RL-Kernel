# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B model specification, operator qualification, vision transformer and merger."""

from rl_engine.models.qwen4.reuse_qualification import (
    COVERAGE,
    GEOMETRY,
    PROJECTION_MAP,
    PROJECTIONS,
    STATUSES,
    bitwise_equal,
    case_key,
    evaluate_release_gate,
    expected_case_keys,
)
from rl_engine.models.qwen4.spec import (
    HF_MODEL_ID,
    HF_REVISION,
    MODEL_ID,
    MODELSCOPE_REVISION,
    REVISIONS,
    VISION_PROFILE,
    Qwen4Spec,
    Qwen4VisionSpec,
)
from rl_engine.models.qwen4.vision_merger import (
    Qwen4VisionPatchMerger,
    Qwen4VisionTower,
    Qwen4VisionTowerOutput,
    merged_cu_seqlens,
    merged_token_count,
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
    "COVERAGE",
    "GEOMETRY",
    "PROJECTION_MAP",
    "PROJECTIONS",
    "STATUSES",
    "bitwise_equal",
    "case_key",
    "evaluate_release_gate",
    "expected_case_keys",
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
    "Qwen4VisionPatchMerger",
    "Qwen4VisionTower",
    "Qwen4VisionTowerOutput",
    "merged_cu_seqlens",
    "merged_token_count",
    "head_dim_note",
    "make_synthetic_pixel_values",
]
