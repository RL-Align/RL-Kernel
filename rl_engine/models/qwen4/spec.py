# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B vision fingerprint used by QW4-57 / QW4-58.

Pinned against HF revision ``849378c8db0d4537b7c6731738147378729d8920``
(``Qwen/Qwen4-35B-A3B``) and the matching ModelScope revision. Text-decoder
contracts live in QW4-01; this module only owns the vision tower profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

HF_MODEL_ID = "Qwen/Qwen4-35B-A3B"
HF_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
MODELSCOPE_REVISION = "04cbdb17f3178938b2528c7056c7115056fa285c"

# Released ``vision_config`` (byte-identical HF / ModelScope ``config.json``).
VISION_PROFILE: dict[str, Any] = {
    "model_type": "qwen4_moe_vision",
    "depth": 27,
    "hidden_size": 1152,
    "out_hidden_size": 2048,
    "intermediate_size": 4304,
    "num_heads": 16,
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "num_position_embeddings": 2304,
    "hidden_act": "gelu_pytorch_tanh",
    "initializer_range": 0.02,
    "deepstack_visual_indexes": (),
    # Transformers ``Qwen4MoeVisionConfig.default_rope_type = "axial"``.
    # Released config omits ``rope_parameters``; HF fills these defaults.
    "rope_parameters": {
        "rope_type": "axial",
        "rope_theta": 10000.0,
    },
    "interpolation_mode": "bilinear",
    "interpolation_align_corners": True,
}


@dataclass(frozen=True)
class Qwen4VisionSpec:
    """Fail-closed vision-tower dimensions for Qwen4-35B-A3B."""

    depth: int
    hidden_size: int
    out_hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    num_position_embeddings: int
    hidden_act: str
    rope_theta: float
    rope_type: str
    interpolation_mode: str
    interpolation_align_corners: bool

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} not divisible by num_heads {self.num_heads}"
            )
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        side = int(self.num_position_embeddings**0.5)
        if side * side != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings {self.num_position_embeddings} is not a square"
            )
        return side

    @property
    def spatial_merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @classmethod
    def from_profile(cls, profile: Mapping[str, Any] | None = None) -> Qwen4VisionSpec:
        p = dict(VISION_PROFILE if profile is None else profile)
        rope = dict(p.get("rope_parameters") or VISION_PROFILE["rope_parameters"])
        return cls(
            depth=int(p["depth"]),
            hidden_size=int(p["hidden_size"]),
            out_hidden_size=int(p["out_hidden_size"]),
            intermediate_size=int(p["intermediate_size"]),
            num_heads=int(p["num_heads"]),
            in_channels=int(p["in_channels"]),
            patch_size=int(p["patch_size"]),
            temporal_patch_size=int(p["temporal_patch_size"]),
            spatial_merge_size=int(p["spatial_merge_size"]),
            num_position_embeddings=int(p["num_position_embeddings"]),
            hidden_act=str(p["hidden_act"]),
            rope_theta=float(rope["rope_theta"]),
            rope_type=str(rope["rope_type"]),
            interpolation_mode=str(p.get("interpolation_mode", "bilinear")),
            interpolation_align_corners=bool(p.get("interpolation_align_corners", True)),
        )

    @classmethod
    def from_config_dict(cls, config: Mapping[str, Any]) -> Qwen4VisionSpec:
        vision = config.get("vision_config", config)
        merged = dict(VISION_PROFILE)
        merged.update(dict(vision))
        if not merged.get("rope_parameters"):
            merged["rope_parameters"] = dict(VISION_PROFILE["rope_parameters"])
        return cls.from_profile(merged)

    def validate_against(self, other: Mapping[str, Any], *, label: str = "config") -> None:
        expected = {
            "depth": self.depth,
            "hidden_size": self.hidden_size,
            "out_hidden_size": self.out_hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_heads": self.num_heads,
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "temporal_patch_size": self.temporal_patch_size,
            "spatial_merge_size": self.spatial_merge_size,
            "num_position_embeddings": self.num_position_embeddings,
            "hidden_act": self.hidden_act,
        }
        for key, want in expected.items():
            got = other.get(key)
            if got != want:
                raise ValueError(f"{label}.{key}={got!r} != pinned {want!r}")
