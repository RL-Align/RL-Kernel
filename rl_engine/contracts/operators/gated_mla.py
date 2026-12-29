# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Geometry and numerical contract for the Kimi-K3.1 gated MLA projections."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, NamedTuple

import torch
from torch import Tensor

KIMI_K31_PRO_REVISION = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
GATED_MLA_CAST_PROFILE = "kimi_k31_bf16_fp32_accum_v1"

_MISSING = object()


class GatedMLAQKV(NamedTuple):
    q_lora: Tensor
    q_absorbed: Tensor
    kv_compressed: Tensor


def _config_field(cfg: object, name: str) -> Any:
    return cfg.get(name, _MISSING) if isinstance(cfg, Mapping) else getattr(cfg, name, _MISSING)


@dataclass(frozen=True)
class GatedMLAProjectionContract:
    """Pinned K3.1 defaults, with explicit dimensions for reduced fixtures."""

    hidden_size: int = 7168
    num_attention_heads: int = 96
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rms_norm_eps: float = 1e-5
    mla_use_nope: bool = True
    mla_use_output_gate: bool = True
    cast_profile: str = GATED_MLA_CAST_PROFILE

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.rms_norm_eps) not in (int, float)
            or not math.isfinite(self.rms_norm_eps)
            or self.rms_norm_eps <= 0
        ):
            raise ValueError("rms_norm_eps must be positive and finite")
        if self.mla_use_nope is not True:
            raise ValueError("strict Kimi-K3.1 requires mla_use_nope=True")
        if self.mla_use_output_gate is not True:
            raise ValueError("strict Kimi-K3.1 requires mla_use_output_gate=True")
        if self.cast_profile != GATED_MLA_CAST_PROFILE:
            raise ValueError(f"unsupported gated MLA cast profile {self.cast_profile!r}")

    @classmethod
    def kimi_k31(cls) -> GatedMLAProjectionContract:
        """Return the Kimi-K3.1-Pro geometry pinned to KIMI_K31_PRO_REVISION."""
        return cls()

    @classmethod
    def from_text_config(cls, text_config: object) -> GatedMLAProjectionContract:
        """Read checkpoint field names from a mapping or a config object."""
        values = {}
        for field in fields(cls):
            value = _config_field(text_config, field.name)
            if value is _MISSING:
                if field.name == "cast_profile":
                    continue
                raise ValueError(f"missing gated MLA config field {field.name!r}")
            values[field.name] = value
        return cls(**values)

    @classmethod
    def from_config(cls, cfg: object) -> GatedMLAProjectionContract:
        """Accept a nested release config or flattened architecture config."""
        text_config = _config_field(cfg, "text_config")
        return cls.from_text_config(cfg if text_config is _MISSING else text_config)

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def compressed_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def gate_dim(self) -> int:
        return self.num_attention_heads * self.v_head_dim

    @property
    def attention_scale(self) -> float:
        return self.q_head_dim**-0.5

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "q_a_proj": (self.q_lora_rank, self.hidden_size),
            "q_a_layernorm": (self.q_lora_rank,),
            "q_b_proj": (self.num_attention_heads * self.q_head_dim, self.q_lora_rank),
            "kv_a_proj_with_mqa": (self.compressed_dim, self.hidden_size),
            "kv_a_layernorm": (self.kv_lora_rank,),
            "kv_b_proj": (
                self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
                self.kv_lora_rank,
            ),
            "g_proj": (self.gate_dim, self.hidden_size),
            "o_proj": (self.hidden_size, self.gate_dim),
        }

    def validate_inputs(
        self,
        x: Tensor,
        weights: Mapping[str, Tensor],
        *,
        latent_out: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> None:
        if x.ndim != 2 or x.shape[1] != self.hidden_size:
            raise ValueError(f"x must have shape [T, {self.hidden_size}]")
        tensors = {"x": x, **weights}
        if latent_out is not None:
            expected = (x.shape[0], self.num_attention_heads, self.kv_lora_rank)
            if latent_out.shape != expected:
                raise ValueError(f"latent_out must have shape {expected}")
            tensors["latent_out"] = latent_out
        shapes = self.weight_shapes()
        for name, weight in weights.items():
            if weight.shape != shapes[name]:
                raise ValueError(f"{name} must have shape {shapes[name]}")
        for name, tensor in tensors.items():
            if tensor.layout != torch.strided:
                raise TypeError(f"{name} must be a strided tensor")
            if name == "latent_out":
                if tensor.dtype not in (torch.bfloat16, torch.float32):
                    raise TypeError("latent_out must be BF16 or FP32")
            elif tensor.dtype != torch.bfloat16:
                raise TypeError(f"{name} must be BF16")
            if tensor.device != x.device:
                raise ValueError(f"{name} must be on {x.device}")
        if position_ids is not None:
            if position_ids.shape != (x.shape[0],):
                raise ValueError("position_ids must have shape [T]")
            if position_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("position_ids must be int32 or int64")
