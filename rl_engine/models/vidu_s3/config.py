# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 backbone config (RFC #1015).

Two layers of information live here:

* :class:`ViduS3Config` holds the ``config.json`` fields the backbones read, with
  values for the four released BF16 backbones as presets.
* :class:`ViduS3Numerics` holds the numeric choices that are *not* in
  ``config.json`` but differ between variants in the released inference code
  (``shengshu-ai/Vidu-S3@8bbc0e7f``). Every strict operator reads these flags
  instead of hard-coding one variant's arithmetic.

Nothing in this module reads or stores weights.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field, replace
from typing import Literal

Variant = Literal["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"]
RopeMode = Literal["exp2", "pow", "exp"]

# ``config.json`` fields every released backbone carries, plus the Avatar and Pro extras.
_REQUIRED_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "num_layers",
    "video_channels",
    "text_dim",
    "caption_length",
    "ffn_hidden_size",
)
_AVATAR_FIELDS = (
    "dac_channels",
    "speech_channels",
    "reference_embeddings",
    "rope_interpolate_factor",
)
_PRO_FIELDS = ("num_experts", "expert_hidden_size", "top_k", "condition_ffn_hidden_size")

UPSTREAM_CODE_REVISION = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
UPSTREAM_WEIGHTS_REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"


@dataclass(frozen=True)
class ViduS3Numerics:
    """Per-variant numeric contract of the released inference code."""

    # Phase-table op order (``build_phases``): exp2 / pow / exp, all base 256.
    rope_mode: RopeMode
    # ``fused=True`` rotations use fp32 fma(own, cos, other*sin) (Editing Pro).
    rope_fused: bool
    # Mini: F.rms_norm(x.float(), weight.float()).to(bf16).
    # Pro:  (x32 * rsqrt(mean(x32^2) + eps)).to(bf16) * weight.to(bf16).
    rmsnorm_weight_in_fp32: bool
    # SiLU in fp32 then cast, for AdaLN and the timestep MLP (Mini Avatar only).
    fp32_silu: bool
    # Avatar Pro stores raw K (pre-norm) in history; Mini stores normed K.
    history_stores_raw_k: bool
    # Mini Avatar rounds the per-chunk fp32 noise draw to bf16.
    noise_bf16_round: bool
    # Mini Avatar computes caption/audio/reference streams once per chunk at t=0.
    conditions_once_per_chunk: bool
    sink_frames: int
    cache_frames: int
    chunk_frames: int
    timesteps: tuple[float, ...]
    # Explicit KV concatenation order for the video query.
    video_kv_order: tuple[str, ...]
    audio_kv_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class ViduS3Config:
    variant: Variant
    hidden_size: int = 4096
    num_attention_heads: int = 32
    num_layers: int = 24
    video_channels: int = 48
    text_dim: int = 3584
    caption_length: int = 4096
    ffn_hidden_size: int = 10880
    condition_ffn_hidden_size: int = 0
    num_experts: int = 0
    expert_hidden_size: int = 0
    top_k: int = 0
    dac_channels: int = 0
    speech_channels: int = 0
    reference_embeddings: int = 0
    rope_interpolate_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    numerics: ViduS3Numerics = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.numerics is None:
            object.__setattr__(self, "numerics", NUMERICS[self.variant])
        self.check_supported()

    # ------------------------------------------------------------------ derived
    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def is_avatar(self) -> bool:
        return self.variant.startswith("avatar")

    @property
    def is_pro(self) -> bool:
        return self.variant.endswith("pro")

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    def is_moe_layer(self, layer: int) -> bool:
        """Pro: block 0 is a dense GELU FFN, blocks 1.. are MoE."""
        return self.is_moe and layer > 0

    @property
    def video_rope_widths(self) -> tuple[int, int, int]:
        d = self.head_dim
        return (d // 4, 3 * d // 8, 3 * d // 8)

    @property
    def audio_rope_width(self) -> int:
        return self.head_dim // 4

    def with_layers(self, num_layers: int) -> ViduS3Config:
        """Reduced-depth fixture config; never a full-model claim."""
        return replace(self, num_layers=num_layers)

    # ------------------------------------------------------------------ checks
    def check_supported(self) -> None:
        """Fail closed on anything the strict contract does not cover."""
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must divide evenly into heads")
        if self.head_dim % 16:
            raise ValueError("head_dim must be divisible by 16 (3-axis video RoPE)")
        if self.is_moe:
            if not 0 < self.top_k <= self.num_experts:
                raise ValueError("top_k must be in [1, num_experts]")
            if not self.is_pro:
                raise ValueError("only Pro backbones carry MoE layers")
            if self.expert_hidden_size <= 0 or self.condition_ffn_hidden_size <= 0:
                raise ValueError("Pro needs expert_hidden_size and condition_ffn_hidden_size")
        elif self.is_pro:
            raise ValueError("Pro backbones must declare their MoE experts")
        if self.is_avatar and self.reference_embeddings < 4:
            raise ValueError("Avatar needs an identity row plus three reference rows")
        n = self.numerics
        if not 1 <= n.sink_frames < n.cache_frames:
            raise ValueError("cache must keep the sink and a nonempty window")
        if n.chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive")
        if (n.sink_frames - 1) % n.chunk_frames or (
            n.cache_frames - n.sink_frames
        ) % n.chunk_frames:
            raise ValueError("cache must hold the head frame plus whole chunks")
        ts = n.timesteps
        if len(ts) < 2 or ts[0] != 0.0 or ts[-1] != 1.0 or any(a >= b for a, b in zip(ts, ts[1:])):
            raise ValueError("timesteps must increase strictly from 0 to 1")

    @classmethod
    def from_json(cls, path: str | pathlib.Path, variant: Variant) -> ViduS3Config:
        """Read a released ``config.json``; unknown and missing fields fail closed."""
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__ if f not in ("variant", "numerics")}
        ignored = {"gemm_backend", "task"}
        unknown = set(raw) - known - ignored
        if unknown:
            raise ValueError(f"unsupported config fields: {sorted(unknown)}")
        required = set(_REQUIRED_FIELDS)
        if variant.startswith("avatar"):
            required |= set(_AVATAR_FIELDS)
        if variant.endswith("pro"):
            required |= set(_PRO_FIELDS)
        missing = required - set(raw)
        if missing:
            raise ValueError(f"missing config fields for {variant}: {sorted(missing)}")
        task = raw.get("task")
        if task is not None and not variant.startswith(task):
            raise ValueError(f"config task {task!r} does not match variant {variant!r}")
        return cls(variant=variant, **{k: v for k, v in raw.items() if k in known})


_AVATAR_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)
_EDITING_TIMESTEPS = (0.0, 0.75, 1.0)

NUMERICS: dict[str, ViduS3Numerics] = {
    "avatar-pro": ViduS3Numerics(
        rope_mode="exp",
        rope_fused=False,
        rmsnorm_weight_in_fp32=False,
        fp32_silu=False,
        history_stores_raw_k=True,
        noise_bf16_round=False,
        conditions_once_per_chunk=False,
        sink_frames=4,
        cache_frames=19,
        chunk_frames=3,
        timesteps=_AVATAR_TIMESTEPS,
        video_kv_order=("hist_video", "hist_audio", "refs", "video", "audio", "caption"),
        audio_kv_order=("hist_audio", "audio", "caption"),
    ),
    "avatar-mini": ViduS3Numerics(
        rope_mode="exp2",
        rope_fused=False,
        rmsnorm_weight_in_fp32=True,
        fp32_silu=True,
        history_stores_raw_k=False,
        noise_bf16_round=True,
        conditions_once_per_chunk=True,
        sink_frames=4,
        cache_frames=19,
        chunk_frames=3,
        timesteps=_AVATAR_TIMESTEPS,
        video_kv_order=("refs", "hist_video", "video", "audio", "caption"),
        audio_kv_order=("hist_audio", "audio", "caption"),
    ),
    "editing-pro": ViduS3Numerics(
        rope_mode="pow",
        rope_fused=True,
        rmsnorm_weight_in_fp32=False,
        fp32_silu=False,
        history_stores_raw_k=False,
        noise_bf16_round=False,
        conditions_once_per_chunk=False,
        sink_frames=1,
        cache_frames=7,
        chunk_frames=1,
        timesteps=_EDITING_TIMESTEPS,
        video_kv_order=("sink", "window", "target", "source", "ref", "caption"),
    ),
    "editing-mini": ViduS3Numerics(
        rope_mode="pow",
        rope_fused=False,
        rmsnorm_weight_in_fp32=True,
        fp32_silu=False,
        history_stores_raw_k=False,
        noise_bf16_round=False,
        conditions_once_per_chunk=True,
        sink_frames=1,
        cache_frames=7,
        chunk_frames=1,
        timesteps=_EDITING_TIMESTEPS,
        video_kv_order=("sink", "window", "ref", "caption", "target", "source"),
    ),
}


def preset(variant: Variant) -> ViduS3Config:
    """Released BF16 backbone geometry (``GensPI/Vidu-S3@7c4b7ba8``)."""
    common: dict = {}
    if variant.endswith("pro"):
        common.update(
            num_layers=29,
            ffn_hidden_size=24576,
            condition_ffn_hidden_size=16320,
            num_experts=256,
            expert_hidden_size=1920,
            top_k=8,
        )
    else:
        common.update(num_layers=24, ffn_hidden_size=10880)
    if variant.startswith("avatar"):
        common.update(
            dac_channels=64,
            speech_channels=768,
            reference_embeddings=8,
            rope_interpolate_factor=25 / 3,
        )
    return ViduS3Config(variant=variant, **common)
