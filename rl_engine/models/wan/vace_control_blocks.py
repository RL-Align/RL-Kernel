# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""VACE control and main chains on bound Wan block operators (RFC #1353, row 05)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor, nn


class WanBlockOps(Protocol):
    """The subset of the Wan row 14 interface used by the VACE chains."""

    def bind(self, block: nn.Module) -> Callable[..., Tensor]: ...

    def linear(self, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor: ...


def bind_control(block: nn.Module, ops: WanBlockOps):
    """Wrap the shared attention/FFN core with the two VACE projections."""
    proj_in, proj_out = block.proj_in, block.proj_out
    if type(proj_out) is not nn.Linear or (proj_in is not None and type(proj_in) is not nn.Linear):
        raise ValueError("Expected plain VACE projections and a hint output")
    core = ops.bind(block)

    def forward(hidden, text, control, time_proj, rope):
        # Reading raw weights would silently bypass a wrapper installed after binding.
        if block.proj_in is not proj_in or block.proj_out is not proj_out:
            raise ValueError("VACE projections changed after binding, rebind the control block")
        if proj_in is not None:
            control = ops.linear(control, proj_in.weight, proj_in.bias) + hidden
        state = core(control, text, time_proj, rope)
        hint = ops.linear(state, proj_out.weight, proj_out.bias)
        return hint, state

    return forward


def bind_main(block: nn.Module, ops: WanBlockOps):
    """A plain Wan core would silently drop a control block's projections."""
    if hasattr(block, "proj_in") or hasattr(block, "proj_out"):
        raise ValueError("VACE control blocks require bind_control")
    return ops.bind(block)


def add_hint(hidden: Tensor, hint: Tensor, scale: Tensor) -> Tensor:
    """Diffusers rounding in both trainer and engine. Never multiply by a Python float."""
    if (
        not isinstance(scale, Tensor)
        or scale.ndim
        or any(t.dtype != torch.bfloat16 for t in (hidden, hint, scale))
    ):
        raise TypeError("Expected BF16 states and a scalar BF16 scale")
    if hidden.shape != hint.shape or not (hidden.device == hint.device == scale.device):
        raise ValueError("Expected aligned VACE hint and hidden state on the same device")
    scaled = hint * scale
    return hidden + scaled


class VaceControlBlocks:
    """Bind once, after loading weights. Return main tokens and unscaled hints."""

    def __init__(self, model: nn.Module, ops: WanBlockOps):
        layers = tuple(model.config.vace_layers)
        controls = model.vace_blocks
        if (
            not layers
            or layers[0] != 0
            or layers[-1] >= len(model.blocks)
            or tuple(sorted(set(layers))) != layers
            or len(layers) != len(controls)
        ):
            raise ValueError("Expected one control per ordered VACE layer starting at zero")
        for i, block in enumerate(controls):
            if (
                (i == 0 and type(block.proj_in) is not nn.Linear)
                or (i != 0 and block.proj_in is not None)
                or type(block.proj_out) is not nn.Linear
            ):
                raise ValueError(f"Invalid control projections at index {i}")
        self.layers = layers
        self.controls = tuple(bind_control(b, ops) for b in controls)
        self.main = tuple(bind_main(b, ops) for b in model.blocks)

    def __call__(
        self,
        hidden: Tensor,
        control: Tensor,
        text: Tensor,
        time_proj: Tensor,
        rope: tuple[Tensor, Tensor],
        scales: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        if hidden.ndim != 3 or hidden.shape != control.shape:
            raise ValueError("Expected aligned [batch, tokens, width] main and control states")
        if not isinstance(scales, Tensor) or scales.shape != (len(self.controls),):
            raise ValueError("Expected one scale per control block")
        if any(
            x.dtype != torch.bfloat16 or x.device != hidden.device
            for x in (hidden, control, text, time_proj, scales)
        ):
            raise TypeError("Expected BF16 states and scales on the same device")

        hints = []
        for forward in self.controls:
            hint, control = forward(hidden, text, control, time_proj, rope)
            hints.append(hint)

        # Carry control states (never hints) through the first chain. Round the
        # product to BF16 before the separate BF16 addition in the second.
        j = 0
        for i, forward in enumerate(self.main):
            hidden = forward(hidden, text, time_proj, rope)
            if j < len(hints) and i == self.layers[j]:
                hidden = add_hint(hidden, hints[j], scales[j])
                j += 1
        return hidden, tuple(hints)
