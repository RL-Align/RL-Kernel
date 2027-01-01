# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Modulation, gated update and final norm of FLUX.3 Image Klein on NVIDIA CUDA.

Rounding points as in ``modeling.py`` of radixark/miles_diffusion 300da2ae78bf. The functions run
eager, also under ``torch.compile``; ``fullgraph=True`` raises. Not checked: NaN and Inf.
"""

import functools

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.backends.cuda.norm.wan_adaln_gate import wan_adaln_modulate, wan_gated_residual
from rl_engine.ops.autograd.shared_fan_out import fan_out


def _named_errors(function):
    """Name the module in every error of ``function``."""

    @functools.wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            error.args = (f"FLUX.3 modulation: {error}",)
            raise

    return call


def _eager(function):
    """Keep ``function`` out of ``torch.compile``, which drops BF16 roundings."""
    inner = torch.compiler.disable(_named_errors(function))

    @functools.wraps(function)
    def call(*args, **kwargs):
        # A direct torch.compile takes the outer ``disable`` off, so it sits one call deeper.
        return inner(*args, **kwargs)

    return call


class _FirstOrder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        # The kernels would return a gradient without a graph and raise nothing.
        if torch.is_grad_enabled():
            raise RuntimeError("FLUX.3 modulation does not support create_graph=True")
        return gradient


def _check_bf16(name: str, value: torch.Tensor, ndim: int) -> None:
    if value.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16, got {value.dtype}")
    if value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {tuple(value.shape)}")


def _check_shape(name: str, value: torch.Tensor, shape: tuple[int, ...]) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")


def _banks(x: torch.Tensor, rows: torch.Tensor, index: torch.Tensor | None) -> torch.Tensor:
    _check_bf16("x", x, 3)
    _check_bf16("rows", rows, 2)
    batch, _, width = x.shape
    banks = 1 if index is None else 2
    _check_shape("rows", rows, (batch * banks, 3 * width))
    return rows.reshape(batch, banks, 3, width)


@_eager
def stream_modulation(
    vec: torch.Tensor, weight: torch.Tensor, blocks: int
) -> tuple[torch.Tensor, ...]:
    """The rows ``[shift | scale | gate]``, BF16 ``[R, 3H]``, of ``vec [R, H]``, once per block.

    In one backward pass the block gradients add up in block order. The tensors share memory: do
    not write into them.
    Not checked: which layer ``weight [3H, H]`` belongs to.
    """
    _check_bf16("vec", vec, 2)
    _check_bf16("weight", weight, 2)
    _check_shape("weight", weight, (3 * vec.shape[1], vec.shape[1]))
    if type(blocks) is not int or blocks < 1:
        raise ValueError(f"blocks must be an int of at least 1, got {blocks!r}")
    return fan_out(_FirstOrder.apply(token_linear(F.silu(vec), weight)), blocks)


@_eager
def modulated_norm(
    x: torch.Tensor,
    rows: torch.Tensor,
    index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``LayerNorm(x) * (1 + scale) + shift`` for ``x [B, S, H]``, rounded once from FP32.

    ``rows [B, 3H]`` hold one row per sample; with ``index [1 or B, S]`` of 0 and 1 they are
    ``[2B, 3H]``, the two rows of a sample together. For one row per token pass ``x`` as
    ``[S, 1, H]``. Not checked: that rows and index fit the stream and step of the tokens.
    """
    banks = _banks(x, rows, index)
    time_proj = banks[:, 0] if index is None else banks
    table = x.new_zeros(1, 3, x.shape[2])
    y, _ = wan_adaln_modulate(x, time_proj, table, index=index, out_dtype=out_dtype)
    return _FirstOrder.apply(y)


@_eager
def gated_update(
    x: torch.Tensor,
    attention: torch.Tensor,
    ffn: torch.Tensor,
    rows: torch.Tensor,
    index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``x + gate * (attention + ffn)``: the sum rounds to BF16, the result once from FP32.

    ``rows`` and ``index`` are those of :func:`modulated_norm`.
    """
    gate = _banks(x, rows, index)[:, :, 2].float()
    for name, branch in (("attention", attention), ("ffn", ffn)):
        _check_bf16(name, branch, 3)
        _check_shape(name, branch, x.shape)
    if attention.device != ffn.device:
        devices = f"{attention.device} and {ffn.device}"
        raise ValueError(f"attention and ffn must share a device, got {devices}")
    y = wan_gated_residual(x, attention + ffn, gate, index=index, out_dtype=out_dtype)
    return _FirstOrder.apply(y)


def _linear_by_row(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # One call per row: a row of a batched matmul can differ in its last bits from the row alone.
    return torch.cat([F.linear(row, weight) for row in x.split(1)])


@_eager
def final_norm(x: torch.Tensor, vec: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``LayerNorm(x) * (1 + scale) + shift`` with shift and scale from ``weight [2H, H]``.

    ``x`` is ``[B, S, H]`` and ``vec [B, H]``. The projection, LayerNorm, ``1 + scale``, the product
    and the sum each round to BF16.
    """
    _check_bf16("x", x, 3)
    batch, _, width = x.shape
    _check_bf16("vec", vec, 2)
    _check_shape("vec", vec, (batch, width))
    _check_bf16("weight", weight, 2)
    _check_shape("weight", weight, (2 * width, width))
    # FP64: an FP32 sum rounds a few columns the other way, and the norm amplifies that step.
    projected = _linear_by_row(F.silu(vec).double(), weight.double()).to(x.dtype)
    shift, scale = projected.chunk(2, dim=-1)
    zeros = x.new_zeros(batch, 3, width)
    normed, _ = wan_adaln_modulate(x, zeros, zeros[:1])
    # -0.0 leaves the sign of a zero product as it is.
    product = wan_gated_residual(torch.full_like(x, -0.0), normed, (1 + scale).float()[:, None])
    return _FirstOrder.apply(
        wan_gated_residual(product, torch.ones_like(x), shift.float()[:, None])
    )
