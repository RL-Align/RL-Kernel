# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic GPU RoPE ops (GPT-NeoX rotate-half), matching NativeRoPEOp.

cos/sin are built in fp32 with the exact reference math and passed to a small
CUDA kernel (``_C.rope_apply_sm90``) that does the per-position rotation. Backward
reuses the same kernel with the sine negated (RoPE is an orthogonal rotation, so
``grad_x = grad_out * cos - rotate_half(grad_out) * sin``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.utils.logger import logger


def _build_cos_sin(positions: Tensor, half: int, theta: float, device: torch.device):
    """fp32 cos/sin caches of shape [S, half], identical math to NativeRoPEOp."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = positions.to(device=device, dtype=torch.float32).reshape(-1, 1)
    freqs = pos * inv_freq  # [S, half]
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def _validate_rope_inputs(x: Tensor, positions: Tensor) -> None:
    """Validate the shape contract shared by empty and non-empty RoPE paths."""
    dim = x.shape[-1]
    if dim <= 0:
        raise ValueError(f"RoPE head_dim must be positive, got {dim}")
    if dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {dim}")
    rows = x.numel() // dim
    if positions.dim() == 1:
        table_len = int(positions.shape[0])
        if table_len != 1 and x.dim() > 2 and x.shape[-2] != table_len:
            raise ValueError(
                f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                f"expected sequence axis {table_len}, got {x.shape[-2]}"
            )
        if table_len == 0:
            if rows != 0:
                raise ValueError(f"row count {rows} is incompatible with empty seq length 0")
            return
        if rows % table_len != 0:
            raise ValueError(
                f"row count {rows} not divisible by seq length {table_len}; "
                "expected a [..., S, D] contiguous layout."
            )
        return
    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq = positions.shape
    if x.dim() not in (3, 4):
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.dim()}D"
        )
    if x.shape[0] != batch or x.shape[-2] != seq:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    table_len = batch * seq
    if table_len == 0:
        if rows != 0:
            raise ValueError(f"row count {rows} is incompatible with empty B*S=0")
        return
    if rows % table_len != 0:
        raise ValueError(f"row count {rows} not divisible by B*S={table_len}")


def _rope_table(x: Tensor, positions: Tensor, theta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Build (x_2d, cos, sin) for [S] or [B, S] positions. See Triton RoPE."""
    _validate_rope_inputs(x, positions)
    D = x.shape[-1]
    if positions.dim() == 1:
        x_2d = x.contiguous().reshape(-1, D)
        cos, sin = _build_cos_sin(positions, D // 2, float(theta), x.device)
        return x_2d, cos, sin
    if x.dim() == 4:
        x_2d = x.permute(1, 0, 2, 3).contiguous().reshape(-1, D)
    else:
        x_2d = x.contiguous().reshape(-1, D)
    cos, sin = _build_cos_sin(positions.reshape(-1), D // 2, float(theta), x.device)
    return x_2d, cos, sin


def _restore_rope(out_2d: Tensor, x: Tensor, positions: Tensor) -> Tensor:
    if positions.dim() == 1 or x.dim() != 4:
        return out_2d.reshape(x.shape)
    heads, batch, seq, dim = x.shape[1], x.shape[0], x.shape[2], x.shape[3]
    return out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, positions: Tensor, theta: float) -> Tensor:
        # Validate the head-dim / positions contract even for empty inputs (the
        # ``numel == 0`` fast path below would otherwise bypass ``_rope_table``'s
        # checks, e.g. silently accepting an odd head_dim on a zero-element tensor).
        if x.shape[-1] % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {x.shape[-1]}")
        if positions.dim() not in (1, 2):
            raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
        if x.numel() == 0:
            # Empty S=0 / B=0 / D=0 inputs would hit ``% table_len`` (division by
            # zero) or ``reshape(-1, 0)`` before the C++ zero-grid guard, so
            # return the input-shaped empty output directly.
            return torch.empty_like(x)
        x_2d, cos, sin = _rope_table(x, positions, theta)
        ctx.save_for_backward(cos, sin)
        ctx.x_shape = tuple(x.shape)
        ctx.pos_dim = positions.dim()
        out_2d = _rope_apply(x_2d, cos, sin, 1.0)
        return _restore_rope(out_2d, x, positions)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if grad_out.numel() == 0:
            return torch.empty_like(grad_out), None, None
        cos, sin = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            if ctx.pos_dim == 2 and len(ctx.x_shape) == 4:
                g_2d = grad_out.permute(1, 0, 2, 3).contiguous().reshape(-1, ctx.x_shape[-1])
                out_2d = _rope_apply(g_2d, cos, sin, -1.0)
                heads, batch, seq, dim = (
                    ctx.x_shape[1],
                    ctx.x_shape[0],
                    ctx.x_shape[2],
                    ctx.x_shape[3],
                )
                grad_x = out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()
            else:
                g_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
                grad_x = _rope_apply(g_2d, cos, sin, -1.0).reshape(grad_out.shape)
        return grad_x, None, None


def _rope_apply(x: Tensor, cos: Tensor, sin: Tensor, sin_sign: float) -> Tensor:
    if torch.version.hip is not None:
        return _C.deterministic_rope_apply_rocm(x, cos, sin, sin_sign)
    return _C.rope_apply_sm90(x, cos, sin, sin_sign)


def _supports_cuda_rope(device: torch.device) -> bool:
    """CUDA RoPE kernel is validated on SM90 and SM120."""
    try:
        return torch.cuda.get_device_capability(device)[0] in (9, 12)
    except Exception:
        return False


def _probe_rope_kernel_runnable() -> None:
    """One-time launch probe at construction.

    The extension can expose ``rope_apply_sm90`` yet contain only another arch's
    cubin (e.g. an ``sm_90`` build loaded on ``sm_120``). Raising here makes the
    registry's constructor fallback select Triton/native instead of failing on the
    first real forward (see #1083 WS0 for the shared generalization).
    """
    if not torch.cuda.is_available():
        return
    try:
        x = torch.zeros((1, 2), dtype=torch.bfloat16, device="cuda")
        cos = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
        sin = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
        _C.rope_apply_sm90(x, cos, sin, 1.0)
    except RuntimeError as exc:  # only a wrong-image error means "not runnable"
        message = str(exc)
        if "no kernel image" in message or "invalid device function" in message:
            raise RuntimeError(
                f"rope_apply_sm90 kernel is not runnable on this device: {exc}"
            ) from exc
        raise


class RoPESM90Op:
    """Custom CUDA RoPE op (GPT-NeoX rotate-half), differentiable w.r.t. ``x``.

    Originally gated to Hopper (SM90); the underlying kernel is a plain
    elementwise rotate-half, so it also runs on Blackwell (SM120 consumer /
    RTX 5090). Qwen3 defaults: theta=1e6, head_dim=128,
    full-dimension rotation. cos/sin are computed in fp32 from ``positions`` and
    ``theta`` (matching the reference); the rotation runs in the precompiled
    ``_C.rope_apply_sm90`` CUDA kernel.
    """

    op_class = "elementwise"

    def __init__(self) -> None:
        if not _EXT_AVAILABLE or not hasattr(_C, "rope_apply_sm90"):
            raise RuntimeError(
                "CUDA RoPE kernel 'rope_apply_sm90' is not compiled into _C. "
                "Rebuild the CUDA extension for the target arch "
                "(e.g. TORCH_CUDA_ARCH_LIST=12.0 on RTX 5090 / SM120)."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("RoPESM90Op requires CUDA")
        current = torch.device("cuda", torch.cuda.current_device())
        if not _supports_cuda_rope(current):
            raise RuntimeError(
                "RoPESM90Op requires SM90 or SM120 CUDA; "
                f"got compute capability {torch.cuda.get_device_capability(current)}"
            )
        _probe_rope_kernel_runnable()
        logger.info("Successfully linked to precompiled _C.rope_apply_sm90 kernel.")

    def __call__(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        return self.forward(x, positions, theta=theta)

    def forward(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        if x.device.type != "cuda":
            raise RuntimeError(f"RoPESM90Op requires a CUDA tensor, got device '{x.device}'.")
        if not _supports_cuda_rope(x.device):
            raise RuntimeError(
                "RoPESM90Op requires SM90/SM120 CUDA; "
                f"got compute capability {torch.cuda.get_device_capability(x.device)}"
            )
        _validate_rope_inputs(x, positions)
        if x.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            raise ValueError(
                f"RoPESM90Op requires float32, float64, float16 or bfloat16 input, got {x.dtype}"
            )
        if x.numel() == 0:
            # There are no rows to rotate. An empty sequence would also make
            # _rope_table divide by a zero table length.
            return x.clone()
        return _RoPEFunction.apply(x, positions, theta)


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

    def __call__(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        return self.forward(x, positions, theta=theta)

    def forward(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        if not x.is_cuda:
            raise RuntimeError("ROCm deterministic RoPE requires a GPU tensor")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("ROCm deterministic RoPE requires FP16 or BF16")
        _validate_rope_inputs(x, positions)
        if x.numel() == 0:
            return x.clone()
        return _RoPEFunction.apply(x, positions, theta)


# The same arch-agnostic rotate-half kernel serves Hopper and Blackwell; expose a
# clearer alias for SM120 / consumer-Blackwell call sites.
RoPESM120Op = RoPESM90Op

__all__ = ["RoPESM90Op", "RoPESM120Op", "RocmDeterministicRoPEOp"]
