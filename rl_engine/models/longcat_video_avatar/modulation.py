# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Norms, per-frame AdaLN modulation and residual gates of LongCat-Video-Avatar 1.6.

Ported from LongCat-Video at 58eb336edc5c: ``modulate_fp32`` and ``LayerNorm_FP32`` in
``modules/blocks.py``, and the AdaLN values and gates of ``LongCatAvatarSingleStreamBlock``.

The checkpoint and the state are BF16. The AdaLN linear, the norm, its modulation and the gated sum
run in FP32. The AdaLN values stay FP32; ``modulate`` and ``gated_residual`` round their result once
to the dtype of the state. An outer autocast around the forward changes nothing; the backward must
run outside of it, as PyTorch asks.

With a state in FP32, both functions and ``FP32LayerNorm`` return the value before that rounding.
That value, the AdaLN values and their gradients are tested at the FP32 WS1 tier, with two random
samples of four frames at width 128 and a state RMS near 1: *reduction* for the AdaLN values, the
norm, the modulation and the gradient of the gate, *elementwise* for the rest of the gated sum.

The AdaLN values have equal bits only between calls with the same batch size and frames, as in the
pinned code. Their bits can also depend on the memory layout of the embedding, such as a transposed
view.

Not checked here: NaN and Inf, TF32, which must be off, and what has the right shape, namely values
of another sublayer or timestep, the weights of the other learned norm, shift and scale exchanged,
and tokens that are not in frame order. Take ``frames`` from the latent grid: taken from an
embedding of one frame, it hides the missing frames. The transformer block that calls these
functions has to be compared with the pinned one.
"""

import torch
import torch.nn.functional as F
from torch import nn

_DTYPES = (torch.bfloat16, torch.float32)


class FP32Linear(nn.Linear):
    """A linear that widens its BF16 or FP32 input and parameters in the call, with FP32 output."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_dtypes(input=x, weight=self.weight, bias=self.bias)
        with torch.autocast(x.device.type, enabled=False):
            bias = None if self.bias is None else self.bias.float()
            return F.linear(x.float(), self.weight.float(), bias)


class FP32LayerNorm(nn.LayerNorm):
    """The learned norm of the state in front of the text and the audio attention.

    It widens its BF16 or FP32 input and parameters and rounds once, to the dtype of the input.
    """

    def __init__(self, width: int) -> None:
        super().__init__(width, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_dtypes(input=x, weight=self.weight, bias=self.bias)
        weight, bias = self.weight.float(), self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


class AdaLNModulation(nn.Sequential):
    """SiLU and linear with the checkpoint names ``1.weight`` and ``1.bias``."""

    def __init__(self, embed_dim: int, width: int, count: int) -> None:
        super().__init__(nn.SiLU(), FP32Linear(embed_dim, count * width))
        self.count = count

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Map the FP32 ``[B, T, embed_dim]`` timestep embedding to ``count`` values.

        Each is FP32 ``[B, T, 1, width]``. A block has shift, scale and gate of the attention, then
        those of the MLP.
        """
        if t.dtype != torch.float32 or t.ndim != 3:
            raise ValueError(
                f"expected an FP32 [B, T, C] timestep embedding, got {t.dtype} {tuple(t.shape)}"
            )
        return super().forward(t).unsqueeze(2).chunk(self.count, dim=-1)


def modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, *, frames: int
) -> torch.Tensor:
    """Normalize ``[B, N, C]`` tokens and apply the FP32 ``[B, frames, 1, C]`` values."""
    _check(x, frames, shift=shift, scale=scale)
    # Widen before the norm: a norm that rounds its output to BF16 changes the result.
    normed = _layer_norm(x.float().unflatten(1, (frames, -1)))
    return (normed * (scale + 1) + shift).to(x.dtype).flatten(1, 2)


def gated_residual(
    x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor, *, frames: int
) -> torch.Tensor:
    """Return ``x + gate * update`` for ``[B, N, C]`` tokens and a ``[B, frames, 1, C]`` gate."""
    _check(x, frames, gate=gate)
    if (update.shape, update.dtype, update.device) != (x.shape, x.dtype, x.device):
        raise ValueError(
            f"the update must be {x.dtype} {tuple(x.shape)} on {x.device} like the state, "
            f"got {update.dtype} {tuple(update.shape)} on {update.device}"
        )
    # The FP32 gate promotes the product and the sum to FP32.
    return (x + (gate * update.unflatten(1, (frames, -1))).flatten(1, 2)).to(x.dtype)


def _layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:], eps=1e-6)


def _check_dtypes(**tensors: torch.Tensor | None) -> None:
    for name, z in tensors.items():
        if z is not None and z.dtype not in _DTYPES:
            raise ValueError(f"expected a BF16 or FP32 {name}, got {z.dtype}")


def _check(x: torch.Tensor, frames: int, **values: torch.Tensor) -> None:
    if x.dtype not in _DTYPES or x.ndim != 3:
        raise ValueError(f"expected a BF16 or FP32 [B, N, C] state, got {x.dtype} {tuple(x.shape)}")
    batch, tokens, width = x.shape
    if type(frames) is not int or frames < 1 or not tokens or tokens % frames:
        raise ValueError(f"{tokens} tokens are not whole frames for frames={frames!r}")
    shape = (batch, frames, 1, width)
    for name, value in values.items():
        # The pinned code would broadcast the values of one frame or one sample.
        if (value.dtype, value.shape, value.device) != (torch.float32, shape, x.device):
            raise ValueError(
                f"{name} must be FP32 {shape} on {x.device}, "
                f"got {value.dtype} {tuple(value.shape)} on {value.device}"
            )
