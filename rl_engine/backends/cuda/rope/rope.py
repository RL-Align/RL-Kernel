# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic GPU RoPE ops (GPT-NeoX rotate-half), matching NativeRoPEOp.

cos/sin are built in fp32 with the exact reference math and passed to a small
CUDA kernel (``_C.rope_apply_sm90``) that does the per-position rotation. Backward
reuses the same kernel with the sine negated (RoPE is an orthogonal rotation, so
``grad_x = grad_out * cos - rotate_half(grad_out) * sin``).
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.rope_tables import (
    POSITION_DTYPES,
    build_cos_sin,
    cached_inv_freq,
)
from rl_engine.utils.logger import logger

_FUSED_TABLE_BUILDER = (
    getattr(_C, "rope_build_cos_sin", None)
    if (_EXT_AVAILABLE and torch.version.hip is None)
    else None
)
_INLINE_TABLE = (
    getattr(_C, "rope_apply_sm90_inline", None)
    if (_EXT_AVAILABLE and torch.version.hip is None)
    else None
)


def _build_cos_sin(positions: Tensor, half: int, theta: float, device: torch.device):
    """fp32 cos/sin caches of shape [S, half], identical math to NativeRoPEOp."""
    return build_cos_sin(
        positions, half, theta, device, fused_builder=_FUSED_TABLE_BUILDER
    )


def _rope_layout(
    x: Tensor,
    positions: Tensor,
    rotary_dim: int | None,
    *,
    allow_permute: bool,
) -> tuple[Tensor, int, Tensor, int, int, bool]:
    """Validate and return (x_2d, rotary_dim, positions_flat, seq_len, heads, permuted).

    With ``allow_permute=False`` the ``[B, H, S, D]`` + ``[B, S]`` case keeps x
    in its ``[B, H, S, D]`` row order and returns ``(seq, heads)`` so the kernel
    maps each row to its ``b * seq + s`` table row instead of materializing two
    ``[H, B, S, D]`` / ``[B, H, S, D]`` transpose copies.
    """
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {D}")
    if rotary_dim is None:
        rotary_dim = D
    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > D:
        raise ValueError(f"rotary_dim must be a positive even int <= head_dim {D}, got {rotary_dim}")
    if positions.dim() == 1:
        table_len = int(positions.shape[0])
        x_2d = x.contiguous().reshape(-1, D)
        if x_2d.shape[0] % table_len != 0:
            raise ValueError(
                f"row count {x_2d.shape[0]} not divisible by seq length {table_len}; "
                "expected a [..., S, D] contiguous layout."
            )
        return x_2d, rotary_dim, positions, 0, 0, False
    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq = positions.shape
    if x.shape[0] != batch or x.shape[-2] != seq:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    table_len = batch * seq
    if x.dim() == 4:
        if allow_permute:
            x_2d = x.permute(1, 0, 2, 3).contiguous().reshape(-1, D)
            if x_2d.shape[0] % table_len != 0:
                raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
            return x_2d, rotary_dim, positions.reshape(-1), 0, 0, True
        x_2d = x.contiguous().reshape(-1, D)
        if x_2d.shape[0] % table_len != 0:
            raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
        return x_2d, rotary_dim, positions.reshape(-1), int(seq), int(x.shape[1]), False
    if x.dim() != 3:
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.dim()}D"
        )
    x_2d = x.contiguous().reshape(-1, D)
    if x_2d.shape[0] % table_len != 0:
        raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
    return x_2d, rotary_dim, positions.reshape(-1), 0, 0, False


def _rope_table_mapped(
    x: Tensor,
    positions: Tensor,
    theta: float,
    rotary_dim: int | None = None,
    *,
    allow_permute: bool = True,
) -> tuple[Tensor, Tensor, Tensor, int, int, bool]:
    """Build (x_2d, cos, sin, seq_len, heads, permuted); see ``_rope_table``."""
    x_2d, rd, pos_flat, seq_len, heads, permuted = _rope_layout(
        x, positions, rotary_dim, allow_permute=allow_permute
    )
    cos, sin = _build_cos_sin(pos_flat, rd // 2, float(theta), x.device)
    return x_2d, cos, sin, seq_len, heads, permuted


def _rope_table(
    x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Build (x_2d, cos, sin) for [S] or [B, S] positions. See Triton RoPE."""
    x_2d, cos, sin, _seq_len, _heads, _permuted = _rope_table_mapped(
        x, positions, theta, rotary_dim
    )
    return x_2d, cos, sin


def _prepare_inline_positions(positions: Tensor, device: torch.device) -> Tensor:
    pos = positions if positions.device == device else positions.to(device=device)
    if not pos.is_contiguous():
        pos = pos.contiguous()
    return pos


def _rope_inline(
    x_2d: Tensor,
    pos: Tensor,
    inv_freq: Tensor,
    sin_sign: float,
    seq_len: int,
    heads: int,
) -> Tensor:
    if seq_len:
        return _INLINE_TABLE(x_2d, pos, inv_freq, sin_sign, int(seq_len), int(heads))
    return _INLINE_TABLE(x_2d, pos, inv_freq, sin_sign)


def _restore_rope(out_2d: Tensor, x: Tensor, positions: Tensor) -> Tensor:
    if positions.dim() == 1 or x.dim() != 4:
        return out_2d.reshape(x.shape)
    heads, batch, seq, dim = x.shape[1], x.shape[0], x.shape[2], x.shape[3]
    return out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()


def _rope_apply(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    sin_sign: float,
    *,
    seq_len: int = 0,
    heads: int = 0,
) -> Tensor:
    if torch.version.hip is not None:
        return _C.deterministic_rope_apply_rocm(x, cos, sin, sin_sign)
    if seq_len:
        return _C.rope_apply_sm90(x, cos, sin, sin_sign, int(seq_len), int(heads))
    return _C.rope_apply_sm90(x, cos, sin, sin_sign)


def _rope_forward_no_grad(
    x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None
) -> Tensor:
    """Autograd-free forward (the ROCm path still uses its permuted table)."""

    if _INLINE_TABLE is not None and torch.version.hip is None:
        x_2d, rd, pos_flat, seq_len, heads, _permuted = _rope_layout(
            x, positions, rotary_dim, allow_permute=False
        )
        if positions.dtype in POSITION_DTYPES:
            pos = _prepare_inline_positions(pos_flat, x.device)
            inv_freq = cached_inv_freq(rd // 2, float(theta), x.device)
            out_2d = _rope_inline(x_2d, pos, inv_freq, 1.0, seq_len, heads)
            return out_2d.reshape(x.shape)
        cos, sin = _build_cos_sin(pos_flat, rd // 2, float(theta), x.device)
        out_2d = _rope_apply(x_2d, cos, sin, 1.0, seq_len=seq_len, heads=heads)
        return out_2d.reshape(x.shape)
    x_2d, cos, sin, seq_len, heads, permuted = _rope_table_mapped(
        x, positions, theta, rotary_dim, allow_permute=torch.version.hip is not None
    )
    out_2d = _rope_apply(x_2d, cos, sin, 1.0, seq_len=seq_len, heads=heads)
    if permuted:
        return _restore_rope(out_2d, x, positions)
    return out_2d.reshape(x.shape)


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None) -> Tensor:
        if (
            _INLINE_TABLE is not None
            and torch.version.hip is None
            and positions.dtype in POSITION_DTYPES
        ):
            x_2d, rd, pos_flat, seq_len, heads, _permuted = _rope_layout(
                x, positions, rotary_dim, allow_permute=False
            )
            pos = _prepare_inline_positions(pos_flat, x.device)
            inv_freq = cached_inv_freq(rd // 2, float(theta), x.device)
            ctx.save_for_backward(pos, inv_freq)
            ctx.inline = True
            ctx.x_shape = tuple(x.shape)
            ctx.seq_len = seq_len
            ctx.heads = heads
            out_2d = _rope_inline(x_2d, pos, inv_freq, 1.0, seq_len, heads)
            return out_2d.reshape(x.shape)
        x_2d, cos, sin, seq_len, heads, permuted = _rope_table_mapped(
            x, positions, theta, rotary_dim, allow_permute=torch.version.hip is not None
        )
        ctx.save_for_backward(cos, sin)
        ctx.inline = False
        ctx.x_shape = tuple(x.shape)
        ctx.pos_dim = positions.dim()
        ctx.seq_len = seq_len
        ctx.heads = heads
        ctx.permuted = permuted
        out_2d = _rope_apply(x_2d, cos, sin, 1.0, seq_len=seq_len, heads=heads)
        if permuted:
            return _restore_rope(out_2d, x, positions)
        return out_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        grad_x = None
        if ctx.needs_input_grad[0]:
            if ctx.inline:
                pos, inv_freq = ctx.saved_tensors
                g_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
                grad_x = _rope_inline(
                    g_2d, pos, inv_freq, -1.0, ctx.seq_len, ctx.heads
                ).reshape(grad_out.shape)
            else:
                cos, sin = ctx.saved_tensors
                if ctx.permuted and ctx.pos_dim == 2 and len(ctx.x_shape) == 4:
                    g_2d = grad_out.permute(1, 0, 2, 3).contiguous().reshape(-1, ctx.x_shape[-1])
                    out_2d = _rope_apply(g_2d, cos, sin, -1.0)
                    heads, batch, seq, dim = (
                        ctx.x_shape[1],
                        ctx.x_shape[0],
                        ctx.x_shape[2],
                        ctx.x_shape[3],
                    )
                    grad_x = (
                        out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()
                    )
                else:
                    g_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
                    grad_x = _rope_apply(
                        g_2d, cos, sin, -1.0, seq_len=ctx.seq_len, heads=ctx.heads
                    ).reshape(grad_out.shape)
        return grad_x, None, None, None


@functools.lru_cache(maxsize=16)
def _hopper_capability(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


def _is_hopper(device: torch.device) -> bool:
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
        return _hopper_capability(int(index))
    except Exception:
        return False


class RoPESM90Op:
    """Custom CUDA RoPE op for SM90 (GPT-NeoX rotate-half), differentiable w.r.t. ``x``.

    Qwen3 defaults: theta=1e6, head_dim=128, full-dimension rotation. cos/sin are
    computed in fp32 from ``positions`` and ``theta`` (matching the reference); the
    rotation runs in the precompiled ``_C.rope_apply_sm90`` CUDA kernel.
    """

    op_class = "elementwise"

    def __init__(self) -> None:
        if not _EXT_AVAILABLE or not hasattr(_C, "rope_apply_sm90"):
            raise RuntimeError(
                "CUDA RoPE kernel 'rope_apply_sm90' is not compiled into _C. "
                "Rebuild the extension with 'KERNEL_ALIGN_FORCE_SM90=1 pip install -e .'."
            )
        logger.info("Successfully linked to precompiled _C.rope_apply_sm90 kernel.")

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        return self.forward(x, positions, theta=theta, rotary_dim=rotary_dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        if x.device.type != "cuda":
            raise RuntimeError(f"RoPESM90Op requires a CUDA tensor, got device '{x.device}'.")
        if not _is_hopper(x.device):
            raise RuntimeError(
                "RoPESM90Op requires Hopper (SM90) CUDA; "
                f"got compute capability {torch.cuda.get_device_capability(x.device)}"
            )
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _rope_forward_no_grad(x, positions, theta, rotary_dim)
        return _RoPEFunction.apply(x, positions, theta, rotary_dim)


class RocmDeterministicRoPEOp:
    """Precompiled HIP RoPE path shared by ROCm training and rollout."""

    backend_id = "rlkernel.rocm.deterministic_rope"
    op_class = "elementwise"
    fallback = False

    def __init__(self) -> None:
        if torch.version.hip is None:
            raise RuntimeError("RocmDeterministicRoPEOp requires a ROCm PyTorch build")
        if not _EXT_AVAILABLE or not hasattr(_C, "deterministic_rope_apply_rocm"):
            raise RuntimeError(
                "ROCm deterministic RoPE is unavailable; rebuild rl_engine._C for ROCm"
            )

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        return self.forward(x, positions, theta=theta, rotary_dim=rotary_dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        if not x.is_cuda:
            raise RuntimeError("ROCm deterministic RoPE requires a GPU tensor")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("ROCm deterministic RoPE requires FP16 or BF16")
        if rotary_dim is not None and int(rotary_dim) != x.shape[-1]:
            raise ValueError(
                "ROCm deterministic RoPE supports full-dimension rotation only "
                f"(rotary_dim={rotary_dim}, head_dim={x.shape[-1]}); use the shared "
                "Triton RoPE port for partial RoPE on ROCm"
            )
        if not torch.is_grad_enabled():
            return _rope_forward_no_grad(x, positions, theta, None)
        return _RoPEFunction.apply(x, positions, theta, None)


__all__ = ["RoPESM90Op", "RocmDeterministicRoPEOp"]
