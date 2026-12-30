# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared modulation of the Qwen-Image 2.1 transformer (RFC #1475 row 11).

One projection of the timestep embedding modulates all blocks; the final norm
has a projection of its own. The formula and its BF16 rounding points are those
of Diffusers without autocast (``transformer_qwenimage21.py`` at commit
423ab90580b2: ``QwenImage21TransformerBlock``,
``QwenImage21AdaLayerNormContinuous`` and ``_select_modulation_rows``)::

    modulation = linear(silu(temb))              # scale 1, gate 1, scale 2, gate 2
    normed     = layer_norm(x) * (1 + scale[token])
    x          = x + tanh(gate[token]) * update

Every operation above rounds to BF16, the SiLU included. The gradients differ
from autograd in four places: the projection has the backward of
``wan_token_linear``, the blocks add up in block order
(:func:`~rl_engine.ops.autograd.shared_fan_out.fan_out`), the gradient of a
modulation row is an FP32 sum over its tokens in a fixed order with one rounding
(:mod:`~rl_engine.backends.shared.triton.modulation.row_product`), and the
derivative of tanh is computed in FP32.

One FP32 sum for each row follows ``gate_residual`` on ``test-h3``
(``rl_engine/reference/minimax_h3/gate_residual.py`` by Wenbo Ji, RFC #420). The
order differs: that sum adds the batch first, this one each sample by itself.

Rows and mask, the same for every function here: with ``mask=None`` there is one
row for each sample. With a bool ``mask`` ``[S]``, shared by the batch, there are
``B + 1`` rows: tokens with True read the row of their sample, tokens with False
(text and condition images) read the last row, which comes from t = 0.

``torch.compile`` joins BF16 operations and drops the roundings between them, so the
functions here run eager and break its graph, which ``fullgraph=True`` refuses.

Shapes, dtypes and devices are checked. Values are not: NaN and Inf, an inverted
mask, a last row from another timestep, a ``temb`` after the SiLU, a transposed
square weight of the final norm, or exchanged attention and feed-forward values
pass. The block or transformer that builds them has to test for them.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
from rl_engine.backends.shared.triton.modulation import row_product
from rl_engine.ops.autograd.shared_fan_out import fan_out

_EPS = 1e-6


class BlockModulation(NamedTuple):
    """The four values of one block, BF16 ``[R, H]``: ``1 + scale`` and ``tanh(gate)``."""

    attn_factor: torch.Tensor
    attn_gate: torch.Tensor
    ffn_factor: torch.Tensor
    ffn_gate: torch.Tensor


def _eager(function):
    """Keep ``function`` out of ``torch.compile``, also in ``torch.compile(function)``.

    A direct compile takes ``torch.compiler.disable`` off, so it sits one call deeper.
    """
    inner = torch.compiler.disable(function)

    @functools.wraps(function)
    def call(*args, **kwargs):
        return inner(*args, **kwargs)

    return call


def _check_bf16(name: str, value: torch.Tensor, ndim: int) -> None:
    if value.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bf16, got {value.dtype}")
    if value.dim() != ndim or value.numel() == 0:
        raise ValueError(f"{name} must be non-empty with {ndim} dims, got {tuple(value.shape)}")


def _check_projection(temb: torch.Tensor, weight: torch.Tensor, width: int) -> None:
    _check_bf16("temb", temb, 2)
    _check_bf16("weight", weight, 2)
    if weight.shape != (width, temb.shape[1]):
        raise ValueError(f"weight must be {(width, temb.shape[1])}, got {tuple(weight.shape)}")
    if weight.device != temb.device:
        raise ValueError(f"temb is on {temb.device}, weight on {weight.device}")


def _check_rows(name: str, x: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor | None) -> None:
    _check_bf16("x", x, 3)
    _check_bf16(name, rows, 2)
    if rows.device != x.device:
        raise ValueError(f"x is on {x.device}, {name} on {rows.device}")
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError(f"mask must be bool, got {mask.dtype}")
        if mask.shape != x.shape[1:2] or mask.device != x.device:
            raise ValueError(
                f"mask must be ({x.shape[1]},) on {x.device}, "
                f"got {tuple(mask.shape)} on {mask.device}"
            )
    count = x.shape[0] + (mask is not None)
    if rows.shape[0] != count:
        raise ValueError(
            f"{name} must have {count} rows for {x.shape[0]} samples "
            f"{'without' if mask is None else 'with'} a mask, got {rows.shape[0]}"
        )


def _check_width(name: str, x: torch.Tensor, rows: torch.Tensor) -> None:
    if rows.shape[1] != x.shape[2]:
        raise ValueError(f"{name} must have width {x.shape[2]}, got {rows.shape[1]}")


def _select(rows: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return rows.unsqueeze(1)
    return torch.where(mask.view(1, -1, 1), rows[:-1].unsqueeze(1), rows[-1:].unsqueeze(0))


def _use_triton(value: torch.Tensor) -> bool:
    return row_product.HAS_TRITON and value.is_cuda


class _RowProduct(torch.autograd.Function):
    """``y * rows[token]``, plus ``x`` if given; keeps the rows and the mask, not a row per token.

    On CUDA Triton kernels do both directions. Without Triton, and on CPU, the same
    operations run in PyTorch, with the same bits, except for the payload of a NaN.
    A backward with ``create_graph=True`` also runs in PyTorch: autograd cannot
    differentiate a kernel, and would return wrong second derivatives without an error.
    """

    @staticmethod
    def forward(ctx, x, y, rows, mask):
        ctx.save_for_backward(y if ctx.needs_input_grad[2] else None, rows, mask)
        if _use_triton(y):
            return row_product.forward(x, y, rows, mask)
        product = y * _select(rows, mask)
        return product if x is None else x + product

    @staticmethod
    def backward(ctx, grad):
        y, rows, mask = ctx.saved_tensors
        need_x, need_y, need_rows, _ = ctx.needs_input_grad
        grad_y = grad_rows = None
        if _use_triton(grad) and not torch.is_grad_enabled():
            if need_y or need_rows:
                grad_y, grad_rows = row_product.backward(
                    grad, y, rows, mask, grad_y=need_y, sums=need_rows
                )
        else:
            if need_y:
                grad_y = grad * _select(rows, mask)
            if need_rows:
                grad_rows = row_product.row_sums_reference(grad, y, mask).to(rows.dtype)
        return grad if need_x else None, grad_y, grad_rows, None


class _GateTanh(torch.autograd.Function):
    """tanh whose derivative does not round to BF16 inside the product."""

    @staticmethod
    def forward(ctx, gate):
        out = torch.tanh(gate)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad):
        (out,) = ctx.saved_tensors
        return (grad.float() * (1.0 - out.float().square())).to(grad.dtype)


@_eager
def shared_modulation(
    temb: torch.Tensor, weight: torch.Tensor, blocks: int
) -> tuple[torch.Tensor, ...]:
    """Project ``temb`` once and return the modulation rows for each block.

    ``temb`` is BF16 ``[R, H]`` and ``weight`` BF16 ``[4H, H]``, both on one CUDA
    device. Each of the ``blocks`` results is BF16 ``[R, 4H]`` and holds scale 1,
    gate 1, scale 2 and gate 2. Block ``i`` must use result ``i``: their gradients
    are added in that order.

    ``R`` follows the rule for rows and mask above. With ``mask=None`` the row
    count of ``temb`` must equal the batch, so a caller with one t = 0 row for a
    batch expands it to ``B`` rows.
    """

    _check_bf16("temb", temb, 2)
    _check_projection(temb, weight, 4 * temb.shape[1])
    if blocks < 1:
        raise ValueError(f"blocks must be at least 1, got {blocks}")
    return fan_out(wan_token_linear(F.silu(temb), weight), blocks)


@_eager
def block_modulation(rows: torch.Tensor) -> BlockModulation:
    """Split BF16 ``[R, 4H]`` rows into the four values of one block.

    An engine can call this once for a step. In training call it in each block, on
    that block's result of :func:`shared_modulation`: the forward bits are the same,
    but the gradients round at other places.
    """

    _check_bf16("rows", rows, 2)
    if rows.shape[1] % 4:
        raise ValueError(f"rows must have a width divisible by 4, got {rows.shape[1]}")
    scale_1, gate_1, scale_2, gate_2 = rows.chunk(4, dim=-1)
    tanh = _GateTanh.apply if rows.requires_grad and torch.is_grad_enabled() else torch.tanh
    return BlockModulation(1 + scale_1, tanh(gate_1), 1 + scale_2, tanh(gate_2))


@_eager
def modulated_norm(
    x: torch.Tensor, factor: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Return ``layer_norm(x) * factor[token]``, BF16 ``[B, S, H]``.

    ``factor`` is ``1 + scale``, BF16 ``[B, H]`` or ``[B + 1, H]`` with a mask. The
    LayerNorm has no parameters and epsilon 1e-6; it returns BF16 under autocast
    too. A scale in place of a factor is not detected.
    """

    _check_rows("factor", x, factor, mask)
    _check_width("factor", x, factor)
    if torch.is_autocast_enabled(x.device.type):
        with torch.autocast(x.device.type, enabled=False):
            normed = F.layer_norm(x, (x.shape[2],), eps=_EPS)
    else:
        normed = F.layer_norm(x, (x.shape[2],), eps=_EPS)
    return _RowProduct.apply(None, normed, factor, mask)


@_eager
def gated_residual(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``x + gate[token] * update``, BF16 ``[B, S, H]``.

    ``gate`` is ``tanh`` of the modulation gate, BF16 ``[B, H]`` or ``[B + 1, H]``
    with a mask. A gate without tanh is not detected.
    """

    _check_rows("gate", x, gate, mask)
    _check_width("gate", x, gate)
    _check_bf16("update", update, 3)
    if update.shape != x.shape or update.device != x.device:
        raise ValueError(
            f"update must be {tuple(x.shape)} on {x.device}, "
            f"got {tuple(update.shape)} on {update.device}"
        )
    return _RowProduct.apply(x, update, gate, mask)


@_eager
def final_norm(
    x: torch.Tensor,
    temb: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the scaled LayerNorm after the last block, BF16 ``[B, S, H]``.

    ``weight`` is the projection of the final norm itself, BF16
    ``[H, temb width]``. ``temb`` has the rows that :func:`shared_modulation` takes.
    CUDA only.
    """

    _check_rows("temb", x, temb, mask)
    _check_projection(temb, weight, x.shape[2])
    return modulated_norm(x, 1 + wan_token_linear(F.silu(temb), weight), mask)


__all__ = [
    "BlockModulation",
    "block_modulation",
    "final_norm",
    "gated_residual",
    "modulated_norm",
    "shared_modulation",
]
