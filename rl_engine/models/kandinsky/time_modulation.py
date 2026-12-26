# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky 6.0 timestep embeddings and block modulation (RFC #1209 row 12).

This module ports the precision-sensitive time-conditioning path of the pinned
Diffusers ``Kandinsky6Transformer3DModel`` (commit
``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``):

* ``get_timestep_embedding`` computes FP32 sinusoidal embeddings with
  ``flip_sin_to_cos=True``, ``downscale_freq_shift=0`` and ``scale=1``.
* ``Kandinsky6TimeEmbeddings`` casts the FP32 sinusoidal embedding to the
  ``timestep_embedder`` parameter dtype before the two-layer SiLU MLP.  The
  cast order is observable for BF16 parameters and is preserved exactly.
* ``Kandinsky6TextEmbeddings`` projects pooled CLIP embeddings into the stream
  time-embedding width and applies LayerNorm.
* ``Kandinsky6Modulation`` casts its input to the ``out_layer`` parameter dtype
  before SiLU and the linear projection.
* ``KandinskyFusedBlockModulation`` mirrors the pinned fused decoder block's
  video/audio visual modulation and cross-modal modulation, including the
  ``fix_modulation`` input routing and ``cross_gates`` split sizes.
* ``modulated_norm`` and ``apply_gate_sum`` are the FP32 steps around every
  attention and feed-forward of a block.

All modules use device-agnostic PyTorch operations and preserve the pinned
state-dict suffixes (for example ``video_time_embeddings.timestep_embedder``
and ``va_modulation.out_layer``).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

# PyTorch's default. Every LayerNorm of the pinned transformer uses it.
LAYER_NORM_EPS = 1e-5


class TimeModulationError(ValueError):
    """Raised when time-modulation inputs or configuration are invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TimeModulationError(message)


def _require_positive_int(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{name} must be a positive integer, got {value!r}",
    )
    return value


def _require_finite_number(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite number, got {value!r}",
    )
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise TimeModulationError(f"{name} must be a finite number, got {value!r}") from exc
    _require(
        math.isfinite(normalized),
        f"{name} must be a finite number, got {value!r}",
    )
    return normalized


def _require_bool(value: Any, name: str) -> bool:
    _require(isinstance(value, bool), f"{name} must be a boolean, got {value!r}")
    return value


def _require_execution_dtype(execution_dtype: Any) -> torch.dtype:
    _require(
        isinstance(execution_dtype, torch.dtype) and execution_dtype.is_floating_point,
        f"execution_dtype must be a floating torch dtype, got {execution_dtype!r}",
    )
    return execution_dtype


def _parameter_dtype(module: nn.Module) -> torch.dtype:
    """Return the first floating parameter/buffer dtype, matching Diffusers."""

    last_dtype: torch.dtype | None = None
    for parameter in module.parameters():
        last_dtype = parameter.dtype
        if parameter.is_floating_point():
            return parameter.dtype
    for buffer in module.buffers():
        last_dtype = buffer.dtype
        if buffer.is_floating_point():
            return buffer.dtype
    if last_dtype is not None:
        return last_dtype
    return torch.float32


def _module_device(module: nn.Module) -> torch.device | None:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return None


def _validate_timestep_tensor(
    timesteps: Any,
    name: str,
    *,
    device: torch.device | None = None,
) -> Tensor:
    _require(isinstance(timesteps, torch.Tensor), f"{name} must be a torch.Tensor")
    # Pinned math casts the input with ``.float()``; integer timesteps from
    # torch.linspace/torch.tensor are accepted while complex inputs are not.
    _require(
        not timesteps.is_complex(),
        f"{name} must be real-valued, got {timesteps.dtype}",
    )
    _require(
        timesteps.dim() == 1,
        f"{name} must be a 1-D tensor, got shape {tuple(timesteps.shape)}",
    )
    if device is not None:
        _require(
            timesteps.device == device,
            f"{name} must be on {device}, got {timesteps.device}",
        )
    return timesteps


def _validate_feature_tensor(
    tensor: Any,
    feature_dim: int,
    name: str,
    *,
    device: torch.device | None = None,
) -> Tensor:
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(
        tensor.is_floating_point(),
        f"{name} must be floating point, got {tensor.dtype}",
    )
    _require(
        tensor.dim() >= 1,
        f"{name} must have at least one dimension, got shape {tuple(tensor.shape)}",
    )
    _require(
        tensor.shape[-1] == feature_dim,
        f"{name} last dimension must be {feature_dim}, got {tuple(tensor.shape)}",
    )
    if device is not None:
        _require(
            tensor.device == device,
            f"{name} must be on {device}, got {tensor.device}",
        )
    return tensor


def _validate_embedding_config(
    embedding_dim: Any,
    flip_sin_to_cos: Any,
    downscale_freq_shift: Any,
    scale: Any,
    max_period: Any,
) -> None:
    dim = _require_positive_int(embedding_dim, "embedding_dim")
    _require_bool(flip_sin_to_cos, "flip_sin_to_cos")
    shift = _require_finite_number(downscale_freq_shift, "downscale_freq_shift")
    _require_finite_number(scale, "scale")
    period = _require_finite_number(max_period, "max_period")
    _require(period > 0.0, f"max_period must be positive, got {max_period!r}")
    half_dim = dim // 2
    _require(half_dim > 0, f"embedding_dim must be at least 2, got {embedding_dim!r}")
    _require(
        half_dim - shift > 0.0,
        "half_dim - downscale_freq_shift must be positive, "
        f"got half_dim={half_dim}, downscale_freq_shift={downscale_freq_shift!r}",
    )


def get_timestep_embedding(
    timesteps: Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0,
    scale: float = 1,
    max_period: int = 10000,
) -> Tensor:
    """Create FP32 sinusoidal timestep embeddings using the pinned Diffusers math.

    The defaults match :class:`Kandinsky6TimeEmbeddings`: cosine frequencies
    first (``flip_sin_to_cos=True``), ``downscale_freq_shift=0`` and no scaling.
    The output is always ``torch.float32`` and lives on ``timesteps.device``.
    """

    _validate_embedding_config(
        embedding_dim,
        flip_sin_to_cos,
        downscale_freq_shift,
        scale,
        max_period,
    )
    _validate_timestep_tensor(timesteps, "timesteps")

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0,
        end=half_dim,
        dtype=torch.float32,
        device=timesteps.device,
    )
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    # scale embeddings
    emb = scale * emb

    # concat sine and cosine embeddings directly in the requested order
    if flip_sin_to_cos:
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
    else:
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class Timesteps(nn.Module):
    """Diffusers-compatible wrapper around :func:`get_timestep_embedding`."""

    def __init__(
        self,
        num_channels: int,
        flip_sin_to_cos: bool = True,
        downscale_freq_shift: float = 0,
        scale: float = 1,
    ) -> None:
        super().__init__()
        _validate_embedding_config(
            num_channels,
            flip_sin_to_cos,
            downscale_freq_shift,
            scale,
            10000,
        )
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps: Tensor) -> Tensor:
        return get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )


class TimestepEmbedding(nn.Module):
    """Pinned ``linear_1 -> SiLU -> linear_2`` timestep MLP."""

    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        _require_positive_int(in_channels, "in_channels")
        _require_positive_int(time_embed_dim, "time_embed_dim")
        _require(
            act_fn == "silu",
            f"only the pinned silu activation is supported, got {act_fn!r}",
        )
        self.in_channels = in_channels
        self.time_embed_dim = time_embed_dim
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample: Tensor) -> Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        sample = self.linear_2(sample)
        return sample


class Kandinsky6TimeEmbeddings(nn.Module):
    """Sinusoidal timestep embedding followed by the pinned projection MLP."""

    def __init__(self, model_dim: int, time_dim: int) -> None:
        super().__init__()
        _require_positive_int(model_dim, "model_dim")
        _require_positive_int(time_dim, "time_dim")
        if model_dim % 2:
            raise TimeModulationError("model_dim must be even")
        self.model_dim = model_dim
        self.time_dim = time_dim
        self.time_proj = Timesteps(model_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(model_dim, time_dim)

    def forward(self, timestep: Tensor) -> Tensor:
        _validate_timestep_tensor(
            timestep,
            "timestep",
            device=_module_device(self.timestep_embedder),
        )
        embed = self.time_proj(timestep)
        # Preserve the pinned cast order: FP32 sinusoid -> parameter dtype.
        embed = embed.to(_parameter_dtype(self.timestep_embedder))
        return self.timestep_embedder(embed)


class Kandinsky6TextEmbeddings(nn.Module):
    """Linear projection plus LayerNorm for pooled CLIP text embeddings."""

    def __init__(self, text_dim: int, model_dim: int) -> None:
        super().__init__()
        _require_positive_int(text_dim, "text_dim")
        _require_positive_int(model_dim, "model_dim")
        self.text_dim = text_dim
        self.model_dim = model_dim
        self.in_layer = nn.Linear(text_dim, model_dim)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=True)

    def forward(self, x: Tensor) -> Tensor:
        _validate_feature_tensor(
            x,
            self.text_dim,
            "pooled text embeddings",
            device=_module_device(self.in_layer),
        )
        return self.norm(self.in_layer(x))


class Kandinsky6Modulation(nn.Module):
    """AdaLN modulation projection with the pinned input cast before SiLU."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int) -> None:
        super().__init__()
        _require_positive_int(time_dim, "time_dim")
        _require_positive_int(model_dim, "model_dim")
        _require_positive_int(num_params, "num_params")
        self.time_dim = time_dim
        self.model_dim = model_dim
        self.num_params = num_params
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def forward(self, x: Tensor) -> Tensor:
        _validate_feature_tensor(
            x,
            self.time_dim,
            "modulation input",
            device=_module_device(self.out_layer),
        )
        x_for_layer = x.to(_parameter_dtype(self.out_layer))
        return self.out_layer(self.activation(x_for_layer))


class ModulationParams(NamedTuple):
    """One AdaLN shift/scale/gate triplet."""

    shift: Tensor
    scale: Tensor
    gate: Tensor


def apply_scale_shift(normed: Tensor, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Apply the pinned AdaLN affine in FP32 and cast back to ``x.dtype``.

    ``normed`` is computed by the caller as ``norm(x.float())``. ``scale`` and
    ``shift`` are cast to FP32 before the unit offset is added to ``scale``.
    """
    if x.ndim > 2 and scale.ndim == 2:
        shape = (scale.shape[0],) + (1,) * (x.ndim - 2) + (scale.shape[-1],)
        scale = scale.reshape(shape)
        shift = shift.reshape(shape)
    return (normed * (scale.float() + 1.0) + shift.float()).to(dtype=x.dtype)


def _describe(value: Any) -> str:
    if not isinstance(value, Tensor):
        return repr(value)
    return f"{value.dtype} with shape {tuple(value.shape)} on {value.device}"


def _require_tokens(x: Any, name: str) -> None:
    _require(
        isinstance(x, Tensor) and x.is_floating_point() and x.dim() == 3 and x.numel() > 0,
        f"{name} must be a non-empty floating point [B, T, C] tensor, got {_describe(x)}",
    )


def _require_like(value: Any, name: str, x: Tensor, shape: tuple[int, ...]) -> None:
    """Require this exact shape, and the dtype and device of ``x``: nothing may broadcast."""
    _require(
        isinstance(value, Tensor)
        and tuple(value.shape) == shape
        and value.dtype == x.dtype
        and value.device == x.device,
        f"{name} must be {x.dtype} with shape {shape} on {x.device}, got {_describe(value)}",
    )


def _require_per_sample(value: Any, name: str, x: Tensor) -> None:
    _require_like(value, name, x, (x.shape[0], x.shape[2]))


def modulated_norm(x: Tensor, params: ModulationParams) -> Tensor:
    """Normalize ``x`` and apply its shift and scale in FP32, then round once to ``x.dtype``.

    ``x`` is ``[B, T, C]``. Shift and scale are ``[B, C]`` in the dtype of ``x``. The gate is not
    looked at, because with ``cross_gates`` it has the width of the other stream. The caller must
    ensure that the values belong to this stream and sublayer. NaN and Inf are not checked.
    """
    _require_tokens(x, "x")
    _require_per_sample(params.shift, "shift", x)
    _require_per_sample(params.scale, "scale", x)
    normed = nn.functional.layer_norm(x.float(), (x.shape[-1],), eps=LAYER_NORM_EPS)
    return apply_scale_shift(normed, x, params.scale, params.shift)


def apply_gate_sum(x: Tensor, out: Tensor, gate: Tensor) -> Tensor:
    """Return ``x + gate * out``, computed in FP32 and rounded once to ``x.dtype``.

    ``x`` and ``out`` are ``[B, T, C]`` and ``gate`` is ``[B, C]``, all in the same dtype. NaN and
    Inf are not checked.
    """
    _require_tokens(x, "x")
    _require_like(out, "out", x, tuple(x.shape))
    _require_per_sample(gate, "gate", x)
    return (x.float() + gate[:, None].float() * out.float()).to(dtype=x.dtype)


class BlockModulationParams(NamedTuple):
    """Pinned decoder-block modulation groups for one stream."""

    self_attention: ModulationParams
    cross_attention: ModulationParams
    feed_forward: ModulationParams


class CrossModulationParams(NamedTuple):
    """Cross-modal VA and AV modulation parameters."""

    va: ModulationParams
    av: ModulationParams


class KandinskyFusedBlockModulationOutput(NamedTuple):
    """All modulation triplets produced by one fused decoder block."""

    video: BlockModulationParams
    audio: BlockModulationParams
    va: ModulationParams
    av: ModulationParams

    @property
    def video_self_attention(self) -> ModulationParams:
        return self.video.self_attention

    @property
    def video_cross_attention(self) -> ModulationParams:
        return self.video.cross_attention

    @property
    def video_feed_forward(self) -> ModulationParams:
        return self.video.feed_forward

    @property
    def audio_self_attention(self) -> ModulationParams:
        return self.audio.self_attention

    @property
    def audio_cross_attention(self) -> ModulationParams:
        return self.audio.cross_attention

    @property
    def audio_feed_forward(self) -> ModulationParams:
        return self.audio.feed_forward


class KandinskyDecoderBlockModulation(nn.Module):
    """The ``visual_modulation`` holder of one pinned decoder block."""

    def __init__(self, model_dim: int, time_dim: int) -> None:
        super().__init__()
        self.visual_modulation = Kandinsky6Modulation(time_dim, model_dim, 9)


class KandinskyFusedBlockModulation(nn.Module):
    """Pinned fused decoder block modulation for video and audio streams.

    The submodule names match the pinned state-dict suffixes:
    ``video_dec_block.visual_modulation.out_layer.*``,
    ``audio_dec_block.visual_modulation.out_layer.*``,
    ``va_modulation.out_layer.*`` and ``av_modulation.out_layer.*``.

    With ``fix_modulation=True`` the VA modulation reads the video time
    embedding and the AV modulation reads the audio time embedding; with
    ``fix_modulation=False`` the two inputs are exchanged, matching the pinned
    fused block source.

    When ``cross_gates=True`` the returned split layout is asymmetric: the
    video stream consumes ``av.gate`` (width ``model_dim``) and the audio
    stream consumes ``va.gate`` (width ``model_dim_a``), matching the pinned
    fused block's exchange of cross-modal gate sources. When ``cross_gates``
    is false, the video stream consumes ``va.gate`` and the audio stream
    consumes ``av.gate``.
    """

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        model_dim_a: int | None = None,
        time_dim_a: int | None = None,
        cross_gates: bool = False,
        fix_modulation: bool = False,
    ) -> None:
        super().__init__()
        if model_dim_a is None:
            model_dim_a = model_dim
        if time_dim_a is None:
            time_dim_a = time_dim
        _require_positive_int(model_dim, "model_dim")
        _require_positive_int(time_dim, "time_dim")
        _require_positive_int(model_dim_a, "model_dim_a")
        _require_positive_int(time_dim_a, "time_dim_a")
        _require_bool(cross_gates, "cross_gates")
        _require_bool(fix_modulation, "fix_modulation")

        self.model_dim = model_dim
        self.time_dim = time_dim
        self.model_dim_a = model_dim_a
        self.time_dim_a = time_dim_a
        self.cross_gates = cross_gates
        self.fix_modulation = fix_modulation

        self.video_dec_block = KandinskyDecoderBlockModulation(model_dim, time_dim)
        self.audio_dec_block = KandinskyDecoderBlockModulation(model_dim_a, time_dim_a)
        self.va_modulation = Kandinsky6Modulation(
            time_dim,
            model_dim if not cross_gates else model_dim * 2 + model_dim_a,
            1 if cross_gates else 3,
        )
        self.av_modulation = Kandinsky6Modulation(
            time_dim_a,
            model_dim_a if not cross_gates else model_dim_a * 2 + model_dim,
            1 if cross_gates else 3,
        )

    def video_modulation(self, t_v: Tensor) -> BlockModulationParams:
        _validate_feature_tensor(
            t_v,
            self.time_dim,
            "video time embedding",
            device=_module_device(self.video_dec_block),
        )
        params = self.video_dec_block.visual_modulation(t_v)
        groups = torch.chunk(params, 3, dim=-1)
        return BlockModulationParams(
            *(ModulationParams(*torch.chunk(group, 3, dim=-1)) for group in groups)
        )

    def audio_modulation(self, t_a: Tensor) -> BlockModulationParams:
        _validate_feature_tensor(
            t_a,
            self.time_dim_a,
            "audio time embedding",
            device=_module_device(self.audio_dec_block),
        )
        params = self.audio_dec_block.visual_modulation(t_a)
        groups = torch.chunk(params, 3, dim=-1)
        return BlockModulationParams(
            *(ModulationParams(*torch.chunk(group, 3, dim=-1)) for group in groups)
        )

    def _validate_cross_inputs(self, t_v: Tensor, t_a: Tensor) -> None:
        if not self.fix_modulation and self.time_dim != self.time_dim_a:
            raise TimeModulationError(
                "fix_modulation=False exchanges the video and audio time embeddings and "
                "requires time_dim == time_dim_a, got "
                f"time_dim={self.time_dim} and time_dim_a={self.time_dim_a}"
            )
        _validate_feature_tensor(
            t_v,
            self.time_dim,
            "video time embedding",
            device=_module_device(self.va_modulation),
        )
        _validate_feature_tensor(
            t_a,
            self.time_dim_a,
            "audio time embedding",
            device=_module_device(self.av_modulation),
        )

    def cross_modulation(self, t_v: Tensor, t_a: Tensor) -> CrossModulationParams:
        self._validate_cross_inputs(t_v, t_a)
        t_va_mod = t_a if not self.fix_modulation else t_v
        t_av_mod = t_v if not self.fix_modulation else t_a
        va_params = self.va_modulation(t_va_mod)
        av_params = self.av_modulation(t_av_mod)
        if self.cross_gates:
            va_shift, va_scale, va_gate = torch.split(
                va_params,
                [self.model_dim, self.model_dim, self.model_dim_a],
                dim=-1,
            )
            av_shift, av_scale, av_gate = torch.split(
                av_params,
                [self.model_dim_a, self.model_dim_a, self.model_dim],
                dim=-1,
            )
        else:
            va_shift, va_scale, va_gate = torch.chunk(va_params, 3, dim=-1)
            av_shift, av_scale, av_gate = torch.chunk(av_params, 3, dim=-1)
        return CrossModulationParams(
            va=ModulationParams(va_shift, va_scale, va_gate),
            av=ModulationParams(av_shift, av_scale, av_gate),
        )

    def cast_to_pinned_precision(self, execution_dtype: torch.dtype = torch.bfloat16) -> None:
        """Cast this module to ``execution_dtype`` under the released loader rule.

        The pinned loader matches ``time_embeddings`` and ``modulation`` against
        whole parts of a tensor name. No tensor in this module has a whole part
        equal to either string, so every tensor here follows ``execution_dtype``;
        the two FP32 output-head modulations live in the head modules.
        """
        execution_dtype = _require_execution_dtype(execution_dtype)
        self.to(dtype=execution_dtype)

    def forward(
        self,
        t_v: Tensor | tuple[Tensor, Tensor] | list[Tensor],
        t_a: Tensor | None = None,
    ) -> KandinskyFusedBlockModulationOutput:
        if t_a is None:
            _require(
                isinstance(t_v, (tuple, list)) and len(t_v) == 2,
                "fused block modulation forward requires (t_v, t_a) or a (t_v, t_a) pair",
            )
            t_v, t_a = t_v  # type: ignore[misc]
        _require(isinstance(t_a, torch.Tensor), "audio time embedding must be a torch.Tensor")
        video = self.video_modulation(t_v)  # type: ignore[arg-type]
        audio = self.audio_modulation(t_a)
        cross = self.cross_modulation(t_v, t_a)  # type: ignore[arg-type]
        return KandinskyFusedBlockModulationOutput(
            video=video,
            audio=audio,
            va=cross.va,
            av=cross.av,
        )


class KandinskyTimeModulationOutput(NamedTuple):
    """Per-stream time embeddings after adding the pooled text projection."""

    video: Tensor
    audio: Tensor

    @property
    def video_temb(self) -> Tensor:
        return self.video

    @property
    def audio_temb(self) -> Tensor:
        return self.audio


class KandinskyTimeModulation(nn.Module):
    """High-level video/audio timestep plus pooled-CLIP time conditioning.

    Submodule names and parameter layouts match the pinned transformer root:
    ``video_time_embeddings``, ``audio_time_embeddings``,
    ``video_pooled_text_embeddings`` and ``audio_pooled_text_embeddings``.
    """

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        model_dim_a: int | None = None,
        time_dim_a: int | None = None,
        in_text_dim2: int = 768,
        *,
        pooled_text_dim: int | None = None,
    ) -> None:
        super().__init__()
        if model_dim_a is None:
            model_dim_a = model_dim
        if time_dim_a is None:
            time_dim_a = time_dim
        if pooled_text_dim is not None:
            _require(
                in_text_dim2 == 768 or in_text_dim2 == pooled_text_dim,
                "in_text_dim2 and pooled_text_dim disagree: "
                f"{in_text_dim2!r} != {pooled_text_dim!r}",
            )
            in_text_dim2 = pooled_text_dim
        _require_positive_int(model_dim, "model_dim")
        _require_positive_int(time_dim, "time_dim")
        _require_positive_int(model_dim_a, "model_dim_a")
        _require_positive_int(time_dim_a, "time_dim_a")
        _require_positive_int(in_text_dim2, "in_text_dim2")

        self.model_dim = model_dim
        self.time_dim = time_dim
        self.model_dim_a = model_dim_a
        self.time_dim_a = time_dim_a
        self.in_text_dim2 = in_text_dim2

        self.video_time_embeddings = Kandinsky6TimeEmbeddings(model_dim, time_dim)
        self.audio_time_embeddings = Kandinsky6TimeEmbeddings(model_dim_a, time_dim_a)
        self.video_pooled_text_embeddings = Kandinsky6TextEmbeddings(in_text_dim2, time_dim)
        self.audio_pooled_text_embeddings = Kandinsky6TextEmbeddings(in_text_dim2, time_dim_a)

    @property
    def pooled_text_dim(self) -> int:
        return self.in_text_dim2

    def cast_to_pinned_precision(self, execution_dtype: torch.dtype = torch.bfloat16) -> None:
        """Cast this module to ``execution_dtype`` under the released loader rule.

        The pinned loader's FP32 keep-list matches whole name parts, so the
        timestep embeddings and pooled CLIP projections here are rounded to
        ``execution_dtype`` as well; only the output-head modulations stay FP32.
        """
        execution_dtype = _require_execution_dtype(execution_dtype)
        self.to(dtype=execution_dtype)

    def forward(
        self,
        timestep: Tensor,
        pooled_projections: Tensor,
    ) -> KandinskyTimeModulationOutput:
        _validate_timestep_tensor(timestep, "timestep")
        _validate_feature_tensor(
            pooled_projections,
            self.in_text_dim2,
            "pooled projections",
        )
        _require(
            pooled_projections.dim() == 2,
            "pooled projections must have shape [B, in_text_dim2], got "
            f"{tuple(pooled_projections.shape)}",
        )
        _require(
            pooled_projections.shape[0] == timestep.shape[0],
            "pooled projections batch "
            f"{pooled_projections.shape[0]} does not match timestep batch {timestep.shape[0]}",
        )
        video_temb = self.video_time_embeddings(timestep) + self.video_pooled_text_embeddings(
            pooled_projections
        )
        audio_temb = self.audio_time_embeddings(timestep) + self.audio_pooled_text_embeddings(
            pooled_projections
        )
        return KandinskyTimeModulationOutput(video=video_temb, audio=audio_temb)


__all__ = [
    "BlockModulationParams",
    "CrossModulationParams",
    "Kandinsky6Modulation",
    "Kandinsky6TextEmbeddings",
    "Kandinsky6TimeEmbeddings",
    "KandinskyDecoderBlockModulation",
    "KandinskyFusedBlockModulation",
    "KandinskyFusedBlockModulationOutput",
    "KandinskyTimeModulation",
    "KandinskyTimeModulationOutput",
    "LAYER_NORM_EPS",
    "ModulationParams",
    "TimeModulationError",
    "TimestepEmbedding",
    "Timesteps",
    "apply_gate_sum",
    "apply_scale_shift",
    "get_timestep_embedding",
    "modulated_norm",
]
