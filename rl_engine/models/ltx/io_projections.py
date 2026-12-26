# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 input projections, first-frame embedding and velocity heads (RFC #1208 row 43).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``LTXModel._process_output`` and ``apply_keyframes_absolute_embedding`` in
``ltx_core/model/transformer``, and ``VideoLatentTools`` for the mask. The operations keep the
reference's order, kernels and casts, because all three change bits.

The functions take tensors, not keys: ``patchify_proj``, ``keyframes_abs_pos_embedding``,
``scale_shift_table`` and ``proj_out`` of the checkpoint, and the ``audio_`` ones for audio.

A WS1 tier (``docs/contracts/ws1-numerical-precision-standard.md``) applies to one operation on the
inputs that it receives, for its value and its gradients. The two projections and the LayerNorm are
a *reduction*. Adding the embedding is *elementwise*, and the gradient of the embedding, a sum over
the marked tokens, a *reduction*. The head as a whole is not graded in BF16.

The latent is made contiguous before its projection. ``pack_video`` returns a transposed view, for
which PyTorch multiplies and adds the bias in two calls with two roundings. That changed 6.9 of 25.2
million values in our runs on an RTX PRO 6000. The reference's one-stage pipeline copies its latents
too, but its trainer does not. Its autocast also runs the LayerNorm and the modulation in FP32, so
the bits of the trainer can differ from these. Its latent is FP32: cast it to the dtype of the
weights first.

The bits of a token can depend on how many tokens the call has, because the projections are dense
BF16 calls, as in the reference. In the same runs, the output projection of 126 video tokens alone
changed 4,491 of 16,128 values against a call with all 6,144.

Not checked, because the shape does not show it: a video latent in ``project_latent``, which leaves
the embedding out; an audio latent in ``project_video``, which also has 128 channels; a
``[B, C, T]`` latent of 128 tokens; the values of the mask and of the embedding; and whether a
state, a table or a modulation belongs to this step and stream. Rows 08, 18 and 20 and the ledger
cover those.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from rl_engine.models.ltx.adaln import (
    StreamModulation,
    _check,
    _require,
    apply_shift_scale,
    output_values,
)
from rl_engine.models.ltx.layout import LayoutError, _check_video_shape, pack_video


def first_frame_mask(shape: Sequence[int], *, device: torch.device | str) -> torch.Tensor:
    """Mark the tokens of the first latent frame, for a video latent of shape ``(B, C, F, H, W)``.

    The FP32 ``[B, F*H*W, 1]`` mask is a recorded input of the ledger. It depends only on the shape,
    so build it once per run. It is not the denoise mask, which has the same shape and dtype. As in
    ``pack_video``, an exchange of F, H and W is not detected.
    """
    _check_video_shape(shape)
    if device is None:
        raise LayoutError("device must be given")
    batch, _, *grid = shape
    mask = torch.zeros(batch, 1, *grid, dtype=torch.float32, device=device)
    mask[:, :, 0] = 1
    return pack_video(mask)


def _check_linear(name: str, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> None:
    _check("weight", weight, (None, None))
    _require(weight.dtype in (torch.bfloat16, torch.float32), "weight must be BF16 or FP32")
    like = (weight.dtype, weight.device)
    _check(name, x, (None, None, weight.shape[1]), *like)
    _check("bias", bias, (len(weight),), *like)


def project_latent(latent: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Project packed ``[B, T, C]`` tokens to the ``[B, T, D]`` state, with ``patchify_proj``.

    This is the whole input path of the audio stream. A video needs ``project_video``.
    """
    _check_linear("latent", latent, weight, bias)
    return F.linear(latent.contiguous(), weight, bias)


def project_video(
    latent: torch.Tensor,
    keyframes_mask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    embedding: torch.Tensor,
) -> torch.Tensor:
    """Project a video latent and add the ``[1, D]`` ``embedding`` to the marked tokens.

    A token is marked if its value in the ``[B, T, 1]`` mask is above 0, and then fully, as in the
    reference. NaN does not mark. The mask is required, where the reference skips the embedding
    without one: both its pipeline and its trainer always pass a mask for video. A mask of zeros is
    valid, for a shard without marked tokens.
    """
    state = project_latent(latent, weight, bias)
    _check("keyframes_mask", keyframes_mask, (*state.shape[:2], 1), device=state.device)
    _check("embedding", embedding, (1, state.shape[2]), state.dtype, state.device)
    return state + (keyframes_mask > 0).to(state.dtype) * embedding


def output_layer_norm(x: torch.Tensor, *, eps: float) -> torch.Tensor:
    """Normalize a state over its last dimension, without a weight, before the output modulation.

    It subtracts the mean, unlike the RMSNorm of the blocks. ``eps`` is the header's ``norm_eps``,
    1e-6 and not PyTorch's default. Within a tier, a wrong one shows only in a state of low energy.
    A comparison of bits can find it at any energy.
    """
    _check("x", x, (None, None, None))
    _require(isinstance(eps, float) and 0 < eps < 1, f"eps must be a float in (0, 1), got {eps!r}")
    return F.layer_norm(x, (x.shape[-1],), None, None, eps)


def velocity_head(
    state: torch.Tensor,
    table: torch.Tensor,
    stream: StreamModulation,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Turn the ``[B, T, D]`` state of the last block into the raw ``[B, T, C]`` velocity.

    ``table`` is the model's ``scale_shift_table``, not one of a block. ``stream`` is this stream's
    result of ``prepare_stream`` at this step, whose timestep embedding gives shift and scale.
    """
    known = isinstance(stream, StreamModulation)
    _require(known, f"stream must be a StreamModulation, got {type(stream).__name__}")
    like = stream.embedding
    width = like.shape[1]
    _check("state", state, (*stream.index.shape, width), like.dtype, like.device)
    _check("weight", weight, (None, width), like.dtype, like.device)
    _check("bias", bias, (len(weight),), like.dtype, like.device)
    values = output_values(table, stream)
    x = apply_shift_scale(output_layer_norm(state, eps=eps), values.shift, values.scale)
    return F.linear(x, weight, bias)
