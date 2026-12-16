# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gemma 4 dense text FFN boundary between residual_attn and layer_scalar."""

from __future__ import annotations

from collections.abc import Callable

import torch

from rl_engine.models.gemma.gemma4_operator_trace import Gemma4Spec

_Transform = Callable[[torch.Tensor], torch.Tensor]


def post_ffn_residual(
    hidden: torch.Tensor,
    *,
    spec: Gemma4Spec,
    layer: int,
    pre_feedforward_layernorm: _Transform,
    mlp: _Transform,
    post_feedforward_layernorm: _Transform,
    record: Callable[[str, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Compose the bound layer operators, preserving the BF16 post-attention skip.

    Accept packed [tokens, H] or dense [batch, tokens, H] states. The caller
    supplies out-of-place operators with their own strict accumulator and cast
    contracts. The MLP owns gate/up/GELU and returns the down projection.
    The next trace node, layer_scalar, belongs to the decoder.
    """
    if not 0 <= layer < spec.num_hidden_layers:
        raise ValueError(f"invalid Gemma 4 layer {layer}")
    if hidden.ndim not in (2, 3) or hidden.shape[-1] != spec.hidden_size:
        raise ValueError(f"expected packed or dense hidden states of width {spec.hidden_size}")
    if hidden.dtype != torch.bfloat16:
        raise TypeError("residual_attn must be bfloat16")

    def boundary(name: str, value: torch.Tensor) -> torch.Tensor:
        if value.shape != hidden.shape or value.device != hidden.device:
            raise ValueError(f"{name} must preserve the hidden shape and device")
        if value.dtype != hidden.dtype:
            raise TypeError(f"{name} must return bfloat16")
        if record is not None:
            record(f"layers.{layer}.{name}", value)
        return value

    normalized = boundary("pre_feedforward_layernorm", pre_feedforward_layernorm(hidden))
    down = boundary("down_proj", mlp(normalized))
    branch = boundary("post_feedforward_layernorm", post_feedforward_layernorm(down))
    return boundary("residual_mlp", hidden + branch)
