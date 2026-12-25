# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Timestep embedder, caption MLP and final layer of LongCat-Video-Avatar 1.6.

Ported from LongCat-Video at 58eb336edc5c: ``TimestepEmbedder``, ``CaptionEmbedder`` and
``FinalLayer_FP32`` in ``modules/blocks.py``, with the casts and the padding step of
``LongCatVideoAvatarTransformer3DModel.forward``. The parameter names are those of the checkpoint.

The checkpoint is BF16. The timestep embedder and the final layer widen their weights in the call
and return FP32, and the caption MLP runs in BF16. Two BF16 roundings are part of the FP32 modules:
the timesteps, and the modulated state before the last linear. With weights, text and state in
FP32, everything but the timesteps stays in FP32, for reference runs. An outer autocast around the
forward changes nothing; the backward must run outside of it, as PyTorch asks.

Outputs have equal bits only between calls with the same batch size, frames, tokens per frame and
number of text tokens, padding included, and with the same memory layout of the inputs, as in the
pinned code.

Tested at the WS1 tiers, *reduction* unless noted: in FP32, the embedding, the final layer on an
FP32 state and its last linear, with the angles and waves *elementwise*; in BF16, the output and
gradients of the final layer on a BF16 state, the output of the caption MLP, and each of its
operations (GELU *elementwise*). The gradients of the whole caption MLP are tested in FP32 only.

Not checked here: NaN, timesteps outside 0 to 1000 (such as ``1000 * t``, negative or infinite
ones), ``sigma`` in place of ``1000 * sigma``, a timestep on the wrong frame or from another step, a
mask of other text or with no word at all, and tokens that are not in frame order. The caller has
to compare its inputs with those of the pinned pipeline.
"""

import math

import torch
from torch import nn

from .modulation import _DTYPES, AdaLNModulation, FP32Linear, modulate


def _timestep_angles(timesteps: torch.Tensor, count: int) -> torch.Tensor:
    """Multiply FP32 timesteps by ``count`` frequencies, which go from 1 towards 1 / 10000."""
    # The pinned code computes them on the CPU. `exp` has other bits on CUDA.
    steps = torch.arange(count, dtype=torch.float32, device="cpu")
    frequencies = torch.exp(-math.log(10000) * steps / count)
    return timesteps[..., None] * frequencies.to(timesteps.device)


class TimestepEmbedder(nn.Module):
    """Cosine, sine and an FP32 MLP with the checkpoint names ``mlp.0`` and ``mlp.2``."""

    def __init__(self, width: int = 512, frequencies: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            FP32Linear(frequencies, width), nn.SiLU(), FP32Linear(width, width)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Map ``[B, T]`` timesteps between 0 and 1000 to an FP32 ``[B, T, width]`` embedding."""
        # The pinned model would give one timestep per sample to the fixed first frame as well.
        if timesteps.ndim != 2 or not timesteps.is_floating_point():
            raise ValueError(
                "expected floating-point [B, T] timesteps, "
                f"got {timesteps.dtype} {tuple(timesteps.shape)}"
            )
        # The pinned model rounds the timesteps to the dtype of its weights before the FP32 MLP.
        rounded = timesteps.to(torch.bfloat16).float().flatten()
        angles = _timestep_angles(rounded, self.mlp[0].in_features // 2)
        waves = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.mlp(waves).unflatten(0, timesteps.shape)


class CaptionEmbedder(nn.Module):
    """MLP over the UMT5 states with the checkpoint names ``y_proj.0`` and ``y_proj.2``."""

    def __init__(self, channels: int = 4096, width: int = 4096) -> None:
        super().__init__()
        self.y_proj = nn.Sequential(
            nn.Linear(channels, width), nn.GELU(approximate="tanh"), nn.Linear(width, width)
        )

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map ``[B, 1, N, C]`` text states to ``[B, N, width]`` and zero the padding.

        ``mask`` is ``[B, N]`` with 1 for each word and then 0 for the padding. It may be all zeros,
        as in the pinned model. The blocks attend to the zeroed padding too, so the second result is
        their mask: all ones.
        """
        dtype = self.y_proj[0].weight.dtype
        if dtype not in _DTYPES or tokens.dtype != dtype:
            raise ValueError(
                "expected BF16 or FP32 text states like the weights, "
                f"got {tokens.dtype} with weights in {dtype}"
            )
        if mask.ndim != 2 or tokens.shape[:-1] != (mask.shape[0], 1, mask.shape[1]):
            raise ValueError(
                "expected [B, 1, N, C] text states and a [B, N] mask, "
                f"got {tuple(tokens.shape)} and {tuple(mask.shape)}"
            )
        if mask.dtype != torch.int64:
            raise ValueError(f"expected an int64 mask, got {mask.dtype}")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("expected a mask of zeros and ones, got other values")
        # The tokenizer pads on the right. An inverted mask would zero the words.
        if (mask.diff(dim=1) > 0).any():
            raise ValueError("the mask has padding before a word")
        with torch.autocast(tokens.device.type, enabled=False):
            # The padding does not become zero in the MLP, because the linears have a bias.
            return self.y_proj(tokens)[:, 0] * mask[..., None], torch.ones_like(mask)


class FinalLayer(nn.Module):
    """Norm with AdaLN and a linear, named ``adaLN_modulation.1`` and ``linear``."""

    def __init__(self, width: int = 4096, embed_width: int = 512, patch_values: int = 64) -> None:
        super().__init__()
        self.linear = FP32Linear(width, patch_values)
        self.adaLN_modulation = AdaLNModulation(embed_width, width, 2)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor, *, frames: int) -> torch.Tensor:
        """Map the ``[B, N, width]`` state to FP32 ``[B, N, patch_values]``.

        ``embedding`` is the FP32 ``[B, frames, embed_width]`` output of ``TimestepEmbedder``.
        """
        # An FP32 state would skip the rounding of `modulate`, and so change the released model.
        if x.dtype != self.linear.weight.dtype:
            raise ValueError(
                f"expected a state in {self.linear.weight.dtype} like the weights, got {x.dtype}"
            )
        shift, scale = self.adaLN_modulation(embedding)
        return self.linear(modulate(x, shift, scale, frames=frames))
