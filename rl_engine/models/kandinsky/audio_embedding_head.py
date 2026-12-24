# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky 6.0 Lite audio input projection, velocity head, and layout contract.

RFC #1209 row 11 covers the two pinned audio submodules of
``Kandinsky6Transformer3DModel``:

* ``audio_embeddings`` = ``Linear(in_audio_dim=40, model_dim_a=896)`` followed by
  ``LayerNorm(model_dim_a, elementwise_affine=True)`` operating on transformer
  channel-last audio latents ``[B, L, 40]``.
* ``audio_out_layer`` = ``Kandinsky6Modulation(time_dim_a=512, model_dim_a=896,
  num_params=2)`` -> ``chunk(..., 2, dim=-1)`` into shift and scale, then an
  AdaLN-style affine around a weightless LayerNorm, the same weightless
  LayerNorm a second time, and ``Linear(model_dim_a, out_audio_dim=40)``.

The audio latent layout contract from row 03 bridges pipeline channel-first
``[B, 40, L]`` latents and transformer channel-last ``[B, L, 40]`` latents.
All operations are plain device-agnostic PyTorch so the module runs unchanged on
CPU, NVIDIA CUDA, and AMD ROCm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from rl_engine.models.kandinsky.av_layout import KANDINSKY_LITE_AUDIO_SPEC, AudioLayoutSpec

IN_AUDIO_DIM = 40
OUT_AUDIO_DIM = 40
MODEL_DIM_A = 896
TIME_DIM_A = 512
NUM_MODULATION_PARAMS = 2
LAYER_NORM_EPS = 1e-5


class AudioEmbeddingHeadError(ValueError):
    """Raised when audio head shapes, dtypes, or configuration violate row 11."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AudioEmbeddingHeadError(message)


def _require_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AudioEmbeddingHeadError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_layout(layout: object, name: str = "audio_layout") -> AudioLayoutSpec:
    if not isinstance(layout, AudioLayoutSpec):
        raise AudioEmbeddingHeadError(f"{name} must be an AudioLayoutSpec, got {type(layout)!r}")
    return layout


def _require_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value)!r}")
    return value


def _require_floating(tensor: Tensor, name: str) -> None:
    _require(
        tensor.is_floating_point(),
        f"{name} must be floating point, got {tensor.dtype}",
    )


def _validate_positive_shape(
    shape: Sequence[int],
    *,
    rank: int,
    name: str,
) -> tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or len(shape) != rank:
        raise AudioEmbeddingHeadError(f"{name} must be a {rank}D shape, got {shape!r}")
    dims = tuple(shape)
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in dims):
        raise AudioEmbeddingHeadError(f"{name} entries must be positive integers, got {shape!r}")
    return dims  # type: ignore[return-value]


@dataclass(frozen=True)
class AudioEmbeddingHeadConfig:
    """Geometry of the pinned Kandinsky Lite audio embedding head.

    ``audio_layout`` defaults to the row 03 Lite layout for the pinned 40-channel
    geometry; reduced fixtures with equal input/output channels derive a matching
    layout automatically. Callers with distinct input/output channel counts must
    pass an explicit layout whose ``channels`` matches both.
    """

    in_audio_dim: int = IN_AUDIO_DIM
    out_audio_dim: int = OUT_AUDIO_DIM
    model_dim_a: int = MODEL_DIM_A
    time_dim_a: int = TIME_DIM_A
    audio_layout: AudioLayoutSpec | None = None

    def __post_init__(self) -> None:
        for name in ("in_audio_dim", "out_audio_dim", "model_dim_a", "time_dim_a"):
            _require_positive_int(getattr(self, name), name)

        if self.audio_layout is None:
            _require(
                self.in_audio_dim == self.out_audio_dim,
                "audio_layout is required when in_audio_dim and out_audio_dim differ, "
                f"got {self.in_audio_dim} and {self.out_audio_dim}",
            )
            layout = (
                KANDINSKY_LITE_AUDIO_SPEC
                if self.in_audio_dim == KANDINSKY_LITE_AUDIO_SPEC.channels
                else AudioLayoutSpec(channels=self.in_audio_dim)
            )
            object.__setattr__(self, "audio_layout", layout)
        else:
            layout = _require_layout(self.audio_layout)
            _require(
                self.in_audio_dim == layout.channels,
                f"in_audio_dim {self.in_audio_dim} does not match "
                f"audio_layout.channels {layout.channels}",
            )
            _require(
                self.out_audio_dim == layout.channels,
                f"out_audio_dim {self.out_audio_dim} does not match "
                f"audio_layout.channels {layout.channels}",
            )


KANDINSKY_LITE_AUDIO_HEAD_CONFIG = AudioEmbeddingHeadConfig()


def to_channel_last(
    audio_latents: Tensor,
    *,
    layout: AudioLayoutSpec = KANDINSKY_LITE_AUDIO_SPEC,
) -> Tensor:
    """Convert channel-first ``[B, C, L]`` audio latents to channel-last ``[B, L, C]``."""
    _require_layout(layout)
    _require_tensor(audio_latents, "audio channel-first latents")
    try:
        return layout.to_channel_last(audio_latents)
    except ValueError as exc:
        raise AudioEmbeddingHeadError(f"to_channel_last: {exc}") from exc


def to_channel_first(
    audio_latents: Tensor,
    *,
    layout: AudioLayoutSpec = KANDINSKY_LITE_AUDIO_SPEC,
) -> Tensor:
    """Convert channel-last ``[B, L, C]`` audio latents to channel-first ``[B, C, L]``."""
    _require_layout(layout)
    _require_tensor(audio_latents, "audio channel-last latents")
    try:
        return layout.to_channel_first(audio_latents)
    except ValueError as exc:
        raise AudioEmbeddingHeadError(f"to_channel_first: {exc}") from exc


def channel_last_indices(
    audio_shape: Sequence[int],
    *,
    layout: AudioLayoutSpec = KANDINSKY_LITE_AUDIO_SPEC,
) -> Tensor:
    """Map ``[B, L, C]`` positions to flat ``[B, C, L]`` latent indices."""
    _require_layout(layout)
    try:
        return layout.channel_last_indices(audio_shape)
    except ValueError as exc:
        raise AudioEmbeddingHeadError(f"channel_last_indices: {exc}") from exc


def channel_first_indices(
    audio_shape: Sequence[int],
    *,
    layout: AudioLayoutSpec = KANDINSKY_LITE_AUDIO_SPEC,
) -> Tensor:
    """Map ``[B, C, L]`` positions to flat ``[B, L, C]`` latent indices."""
    _require_layout(layout)
    try:
        return layout.channel_first_indices(audio_shape)
    except ValueError as exc:
        raise AudioEmbeddingHeadError(f"channel_first_indices: {exc}") from exc


def apply_scale_shift(normed: Tensor, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Apply the pinned AdaLN affine in FP32 and cast back to ``x.dtype``.

    ``normed`` is computed by the caller as ``norm(x.float())``. ``scale`` and
    ``shift`` are cast to FP32 after adding the unit offset to ``scale``.
    """
    if x.ndim > 2 and scale.ndim == 2:
        shape = (scale.shape[0],) + (1,) * (x.ndim - 2) + (scale.shape[-1],)
        scale = scale.reshape(shape)
        shift = shift.reshape(shape)
    return (normed * (scale.float() + 1.0) + shift.float()).to(dtype=x.dtype)


class AudioInputProjection(nn.Module):
    """Pinned ``audio_embeddings``: Linear then affine LayerNorm on channel-last audio."""

    def __init__(
        self,
        in_audio_dim: int = IN_AUDIO_DIM,
        model_dim_a: int = MODEL_DIM_A,
        *,
        layout: AudioLayoutSpec | None = None,
    ) -> None:
        super().__init__()
        _require_positive_int(in_audio_dim, "in_audio_dim")
        _require_positive_int(model_dim_a, "model_dim_a")
        if layout is None:
            layout = (
                KANDINSKY_LITE_AUDIO_SPEC
                if in_audio_dim == KANDINSKY_LITE_AUDIO_SPEC.channels
                else AudioLayoutSpec(channels=in_audio_dim)
            )
        else:
            layout = _require_layout(layout)
        _require(
            layout.channels == in_audio_dim,
            f"in_audio_dim {in_audio_dim} does not match audio_layout.channels "
            f"{layout.channels}",
        )
        self.in_audio_dim = in_audio_dim
        self.model_dim_a = model_dim_a
        self.layout = layout
        self.in_layer = nn.Linear(in_audio_dim, model_dim_a)
        self.norm = nn.LayerNorm(model_dim_a, elementwise_affine=True)

    def forward(self, audio_latents: Tensor) -> Tensor:
        _require_tensor(audio_latents, "audio_embeddings input")
        _require_floating(audio_latents, "audio_embeddings input")
        try:
            self.layout.validate_channel_last_shape(tuple(audio_latents.shape))
        except ValueError as exc:
            raise AudioEmbeddingHeadError(f"audio_embeddings: {exc}") from exc
        _require(
            audio_latents.dtype == self.in_layer.weight.dtype,
            f"audio_embeddings input dtype {audio_latents.dtype} does not match "
            f"in_layer weight dtype {self.in_layer.weight.dtype}",
        )
        _require(
            audio_latents.device == self.in_layer.weight.device,
            f"audio_embeddings input must be on {self.in_layer.weight.device}, "
            f"got {audio_latents.device}",
        )
        return self.norm(self.in_layer(audio_latents))


class AudioModulation(nn.Module):
    """Pinned ``Kandinsky6Modulation`` with SiLU applied after casting to weight dtype."""

    def __init__(
        self,
        time_dim_a: int = TIME_DIM_A,
        model_dim_a: int = MODEL_DIM_A,
        num_params: int = NUM_MODULATION_PARAMS,
    ) -> None:
        super().__init__()
        _require_positive_int(time_dim_a, "time_dim_a")
        _require_positive_int(model_dim_a, "model_dim_a")
        _require_positive_int(num_params, "num_params")
        self.time_dim_a = time_dim_a
        self.model_dim_a = model_dim_a
        self.num_params = num_params
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim_a, num_params * model_dim_a)

    def forward(self, time_embed: Tensor) -> Tensor:
        _require_tensor(time_embed, "time_embed")
        _require_floating(time_embed, "time_embed")
        dims = _validate_positive_shape(tuple(time_embed.shape), rank=2, name="time_embed shape")
        _require(
            dims[-1] == self.time_dim_a,
            f"time_embed last dim must be time_dim_a {self.time_dim_a}, got {dims[-1]}",
        )
        _require(
            time_embed.device == self.out_layer.weight.device,
            f"time_embed must be on {self.out_layer.weight.device}, " f"got {time_embed.device}",
        )
        return self.out_layer(self.activation(time_embed.to(self.out_layer.weight.dtype)))


class AudioVelocityHead(nn.Module):
    """Pinned ``Kandinsky6OutLayerAudio`` with the released double LayerNorm."""

    def __init__(
        self,
        model_dim_a: int = MODEL_DIM_A,
        time_dim_a: int = TIME_DIM_A,
        out_audio_dim: int = OUT_AUDIO_DIM,
    ) -> None:
        super().__init__()
        _require_positive_int(model_dim_a, "model_dim_a")
        _require_positive_int(time_dim_a, "time_dim_a")
        _require_positive_int(out_audio_dim, "out_audio_dim")
        self.model_dim_a = model_dim_a
        self.time_dim_a = time_dim_a
        self.out_audio_dim = out_audio_dim
        self.modulation = AudioModulation(time_dim_a, model_dim_a, NUM_MODULATION_PARAMS)
        self.norm = nn.LayerNorm(model_dim_a, elementwise_affine=False)
        self.out_layer = nn.Linear(model_dim_a, out_audio_dim)

    def forward(self, audio_embed: Tensor, time_embed: Tensor) -> Tensor:
        _require_tensor(audio_embed, "audio_embed")
        _require_floating(audio_embed, "audio_embed")
        dims = _validate_positive_shape(tuple(audio_embed.shape), rank=3, name="audio_embed shape")
        _require(
            dims[-1] == self.model_dim_a,
            f"audio_embed last dim must be model_dim_a {self.model_dim_a}, got {dims[-1]}",
        )
        _require(
            audio_embed.dtype == self.out_layer.weight.dtype,
            f"audio_embed dtype {audio_embed.dtype} does not match "
            f"audio_out_layer.out_layer weight dtype {self.out_layer.weight.dtype}",
        )
        _require(
            audio_embed.device == self.out_layer.weight.device,
            f"audio_embed must be on {self.out_layer.weight.device}, " f"got {audio_embed.device}",
        )
        _require_tensor(time_embed, "time_embed")
        _require_floating(time_embed, "time_embed")
        time_dims = _validate_positive_shape(
            tuple(time_embed.shape), rank=2, name="time_embed shape"
        )
        _require(
            time_dims[-1] == self.time_dim_a,
            f"time_embed last dim must be time_dim_a {self.time_dim_a}, got {time_dims[-1]}",
        )
        _require(
            time_dims[0] == dims[0],
            f"time_embed batch {time_dims[0]} does not match audio_embed batch {dims[0]}",
        )
        _require(
            time_embed.device == audio_embed.device,
            f"time_embed must be on {audio_embed.device}, got {time_embed.device}",
        )
        shift, scale = torch.chunk(self.modulation(time_embed), 2, dim=-1)
        x = apply_scale_shift(self.norm(audio_embed.float()), audio_embed, scale, shift)
        # The released audio head normalizes a second time after the AdaLN affine;
        # the video head has only one norm. Keep the double norm for checkpoint parity.
        x = self.norm(x)
        return self.out_layer(x)


class AudioEmbeddingHead(nn.Module):
    """Combined audio input projection and audio velocity head for Kandinsky Lite.

    ``forward`` follows the transformer contract: channel-last audio latents
    ``[B, L, in_audio_dim]`` in, channel-last audio velocity
    ``[B, L, out_audio_dim]`` out. ``forward_channel_first`` applies the row 03
    layout conversion on both ends, accepting and returning ``[B, C, L]``.

    State-dict keys match the pinned release::

        audio_embeddings.in_layer.{weight,bias}
        audio_embeddings.norm.{weight,bias}
        audio_out_layer.modulation.out_layer.{weight,bias}
        audio_out_layer.out_layer.{weight,bias}
    """

    def __init__(
        self,
        config: AudioEmbeddingHeadConfig | None = None,
        *,
        in_audio_dim: int | None = None,
        out_audio_dim: int | None = None,
        model_dim_a: int | None = None,
        time_dim_a: int | None = None,
        audio_layout: AudioLayoutSpec | None = None,
    ) -> None:
        super().__init__()
        overrides = {
            "in_audio_dim": in_audio_dim,
            "out_audio_dim": out_audio_dim,
            "model_dim_a": model_dim_a,
            "time_dim_a": time_dim_a,
            "audio_layout": audio_layout,
        }
        if config is None:
            resolved = AudioEmbeddingHeadConfig(
                in_audio_dim=IN_AUDIO_DIM if in_audio_dim is None else in_audio_dim,
                out_audio_dim=OUT_AUDIO_DIM if out_audio_dim is None else out_audio_dim,
                model_dim_a=MODEL_DIM_A if model_dim_a is None else model_dim_a,
                time_dim_a=TIME_DIM_A if time_dim_a is None else time_dim_a,
                audio_layout=audio_layout,
            )
        else:
            _require(
                isinstance(config, AudioEmbeddingHeadConfig),
                "config must be an AudioEmbeddingHeadConfig",
            )
            _require(
                all(value is None for value in overrides.values()),
                "cannot pass both config and dimension overrides",
            )
            resolved = config
        self.config = resolved
        self.audio_embeddings = AudioInputProjection(
            resolved.in_audio_dim,
            resolved.model_dim_a,
            layout=resolved.audio_layout,
        )
        self.audio_out_layer = AudioVelocityHead(
            resolved.model_dim_a,
            resolved.time_dim_a,
            resolved.out_audio_dim,
        )

    @property
    def audio_layout(self) -> AudioLayoutSpec:
        layout = self.config.audio_layout
        assert layout is not None
        return layout

    def to_channel_last(self, audio_latents: Tensor) -> Tensor:
        """Convert ``[B, C, L]`` pipeline audio latents to transformer ``[B, L, C]``."""
        return to_channel_last(audio_latents, layout=self.audio_layout)

    def to_channel_first(self, audio_latents: Tensor) -> Tensor:
        """Convert ``[B, L, C]`` transformer audio latents to pipeline ``[B, C, L]``."""
        return to_channel_first(audio_latents, layout=self.audio_layout)

    def forward(self, audio_latents: Tensor, time_embed: Tensor) -> Tensor:
        """Run ``audio_embeddings`` then ``audio_out_layer`` on channel-last audio."""
        audio_embed = self.audio_embeddings(audio_latents)
        return self.audio_out_layer(audio_embed, time_embed)

    def forward_channel_first(self, audio_latents: Tensor, time_embed: Tensor) -> Tensor:
        """Run the full head on channel-first ``[B, in_audio_dim, L]`` audio latents."""
        channel_last = self.to_channel_last(audio_latents)
        velocity = self(channel_last, time_embed)
        return self.to_channel_first(velocity)

    def cast_to_pinned_precision(self, execution_dtype: torch.dtype = torch.bfloat16) -> None:
        """Cast to the pinned runtime precision map.

        The released transformer keeps every AdaLN modulation projection (including
        ``audio_out_layer.modulation.out_layer``) in FP32 and casts the rest of the
        execution weights, including ``audio_embeddings`` and
        ``audio_out_layer.out_layer``, to the execution dtype.
        """
        if not isinstance(execution_dtype, torch.dtype) or not execution_dtype.is_floating_point:
            raise AudioEmbeddingHeadError(
                f"execution_dtype must be a floating torch dtype, got {execution_dtype!r}"
            )
        self.audio_embeddings.to(dtype=execution_dtype)
        self.audio_out_layer.out_layer.to(dtype=execution_dtype)
        self.audio_out_layer.modulation.to(dtype=torch.float32)


__all__ = [
    "IN_AUDIO_DIM",
    "OUT_AUDIO_DIM",
    "MODEL_DIM_A",
    "TIME_DIM_A",
    "NUM_MODULATION_PARAMS",
    "LAYER_NORM_EPS",
    "KANDINSKY_LITE_AUDIO_HEAD_CONFIG",
    "AudioEmbeddingHeadError",
    "AudioEmbeddingHeadConfig",
    "AudioInputProjection",
    "AudioModulation",
    "AudioVelocityHead",
    "AudioEmbeddingHead",
    "to_channel_last",
    "to_channel_first",
    "channel_last_indices",
    "channel_first_indices",
    "apply_scale_shift",
]
