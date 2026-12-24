# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contract and validation for Wan 2.1/2.2 AdaLN & gates (RFC #1352 row 11).

Matches Diffusers ``WanTransformerBlock`` (L471–503) and ``WanTransformer3DModel``
``norm_out`` (L709–723):
- Block AdaLN & gated residual require **FP32** modulation / gate tensors (strictly
  rejecting BF16 block modulation to catch ablation A02).
- Final output norm (``norm_out``) keeps ``shift`` and ``1 + scale`` in **BF16**
  while normalizing ``x`` in FP32, matching Diffusers verbatim.
- Reference evaluation explicitly disables TF32 and CUDA autocast (WS1 §3.1).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

ALLOWED_INDEX_DTYPES = (torch.int32, torch.int64)


@contextmanager
def _strict_fp32_context() -> Iterator[None]:
    """Disable TF32 and CUDA autocast for WS1 FP32 reference evaluation."""
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def validate_index(
    index: torch.Tensor | None,
    batch: int,
    seq: int,
    device: torch.device,
    *,
    check_range: bool = True,
) -> tuple[bool, bool]:
    """Validate optional 2-bank token index tensor.

    Returns ``(is_indexed, broadcast_batch)``. Pass ``check_range=False`` after
    an initial validation step to avoid per-block GPU->CPU ``.item()`` syncs.
    """
    if index is None:
        return False, False
    if not isinstance(index, torch.Tensor):
        raise TypeError(f"index must be a torch.Tensor or None, got {type(index).__name__}")
    if index.dtype not in ALLOWED_INDEX_DTYPES:
        raise TypeError(f"index must have dtype int32 or int64, got {index.dtype}")
    if index.device != device:
        raise ValueError(f"index must be on {device}, got {index.device}")
    if index.ndim != 2 or index.shape[1] != seq or index.shape[0] not in (1, batch):
        raise ValueError(
            f"index must have shape (1, {seq}) or ({batch}, {seq}), got {tuple(index.shape)}"
        )
    if check_range and index.numel() > 0:
        min_v = int(index.min().item())
        max_v = int(index.max().item())
        if min_v < 0 or max_v > 1:
            raise ValueError(f"index values must be strictly in {{0, 1}}, got [{min_v}, {max_v}]")
    return True, index.shape[0] == 1


def validate_wan_block_modulation(
    scale_shift_table: torch.Tensor,
    time_proj: torch.Tensor,
    *,
    indexed: bool = False,
) -> tuple[int, int, int]:
    """Validate block modulation operands (BF16 or FP32 widened to FP32 before addition).

    Returns ``(B, C, H)``.
    """
    allowed = (torch.bfloat16, torch.float32)
    if scale_shift_table.dtype not in allowed:
        raise TypeError(
            f"Wan block modulation requires float32 or bfloat16 scale_shift_table, "
            f"got {scale_shift_table.dtype}"
        )
    if time_proj.dtype not in allowed:
        raise TypeError(
            f"Wan block modulation requires float32 or bfloat16 time_proj, got {time_proj.dtype}"
        )
    if scale_shift_table.device != time_proj.device:
        raise ValueError("scale_shift_table and time_proj must share a device")
    if scale_shift_table.ndim != 3 or scale_shift_table.shape[0] != 1:
        raise ValueError(
            f"scale_shift_table must have shape (1, C, H), got {tuple(scale_shift_table.shape)}"
        )
    chunks = scale_shift_table.shape[1]
    hidden = scale_shift_table.shape[2]
    if chunks not in (3, 6):
        raise ValueError(f"scale_shift_table chunk dim must be 3 or 6, got {chunks}")
    if indexed:
        if time_proj.ndim != 4 or time_proj.shape[1:] != (2, chunks, hidden):
            raise ValueError(
                f"indexed time_proj must have shape (B, 2, {chunks}, {hidden}), "
                f"got {tuple(time_proj.shape)}"
            )
    else:
        if time_proj.ndim != 3 or time_proj.shape[1:] != (chunks, hidden):
            raise ValueError(
                f"time_proj must have shape (B, {chunks}, {hidden}), got {tuple(time_proj.shape)}"
            )
    return time_proj.shape[0], chunks, hidden


def validate_wan_adaln_modulate(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    slot: int = 0,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
    check_range: bool = True,
) -> tuple[bool, bool, int]:
    """Validate inputs for fused Wan block AdaLN modulation.

    Returns ``(is_indexed, broadcast_batch, chunk_offset)``.
    """
    if x.ndim != 3:
        raise ValueError(f"x must be 3D (B, S, H), got shape {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"Wan AdaLN requires bfloat16 hidden states x, got {x.dtype}")
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    b, s, h = x.shape
    is_indexed, broadcast = validate_index(index, b, s, x.device, check_range=check_range)
    tb, chunks, th = validate_wan_block_modulation(scale_shift_table, time_proj, indexed=is_indexed)
    if time_proj.device != x.device:
        raise ValueError("x, time_proj, and scale_shift_table must share a device")
    if tb != b or th != h:
        raise ValueError(
            f"batch/hidden mismatch: x={(b, s, h)} vs time_proj={tuple(time_proj.shape)}"
        )
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    if slot == 1 and chunks != 6:
        raise ValueError("slot=1 requires 6-chunk modulation tables (C=6)")
    return is_indexed, broadcast, slot * 3


def validate_wan_gated_residual(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
) -> tuple[bool, bool]:
    """Validate inputs for Wan FP32 gated residual."""
    if residual.ndim != 3 or branch_out.shape != residual.shape:
        raise ValueError(
            f"residual and branch_out must be matching 3D (B, S, H) tensors, "
            f"got {tuple(residual.shape)} and {tuple(branch_out.shape)}"
        )
    if residual.dtype != torch.bfloat16 or branch_out.dtype != torch.bfloat16:
        raise TypeError(
            f"residual and branch_out must be bfloat16, got {residual.dtype} and {branch_out.dtype}"
        )
    if gate.dtype != torch.float32:
        raise TypeError(
            "Wan gated residual requires float32 gate "
            f"(ablation A02 rejects BF16-rounded modulation), got {gate.dtype}"
        )
    if residual.device != branch_out.device or residual.device != gate.device:
        raise ValueError("residual, branch_out, and gate must share a device")
    b, s, h = residual.shape
    is_indexed, broadcast = validate_index(index, b, s, residual.device)
    expected_rows = 2 if is_indexed else 1
    if gate.shape != (b, expected_rows, h):
        raise ValueError(
            f"gate must have shape ({b}, {expected_rows}, {h}), got {tuple(gate.shape)}"
        )
    return is_indexed, broadcast


def validate_wan_final_adaln_norm(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[bool, bool]:
    """Validate inputs for Diffusers-matching Wan final output norm (BF16 shift/1+scale)."""
    if x.ndim != 3:
        raise ValueError(f"x must be 3D (B, S, H), got shape {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"Wan final norm requires bfloat16 x, got {x.dtype}")
    if temb.dtype != torch.bfloat16:
        raise TypeError(f"Wan final norm requires bfloat16 temb, got {temb.dtype}")
    if scale_shift_table.dtype != torch.bfloat16:
        raise TypeError(
            f"Wan final norm requires bfloat16 scale_shift_table, got {scale_shift_table.dtype}"
        )
    if x.device != temb.device or x.device != scale_shift_table.device:
        raise ValueError("x, temb, and scale_shift_table must share a device")
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    b, s, h = x.shape
    if scale_shift_table.shape != (1, 2, h):
        raise ValueError(
            f"scale_shift_table must have shape (1, 2, {h}), got {tuple(scale_shift_table.shape)}"
        )
    is_indexed, broadcast = validate_index(index, b, s, x.device)
    if is_indexed:
        if temb.shape != (b, 2, h):
            raise ValueError(f"indexed temb must have shape ({b}, 2, {h}), got {tuple(temb.shape)}")
    else:
        if temb.shape != (b, h):
            raise ValueError(f"temb must have shape ({b}, {h}), got {tuple(temb.shape)}")
    return is_indexed, broadcast


def wan_block_modulation_reference_fp32(
    scale_shift_table: torch.Tensor,
    time_proj: torch.Tensor,
    *,
    indexed: bool = False,
) -> torch.Tensor:
    """Compute ``scale_shift_table + time_proj`` strictly in FP32."""
    validate_wan_block_modulation(scale_shift_table, time_proj, indexed=indexed)
    with _strict_fp32_context():
        table = scale_shift_table.unsqueeze(0) if indexed else scale_shift_table
        return table.float() + time_proj.float()


def wan_adaln_modulate_reference_fp32(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    slot: int = 0,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 block AdaLN modulation returning ``(y_fp32, gate_fp32)``."""
    is_indexed, broadcast, offset = validate_wan_adaln_modulate(
        x, time_proj, scale_shift_table, slot=slot, index=index, eps=eps
    )
    b, s, h = x.shape
    with _strict_fp32_context():
        x_f = x.float()
        norm_f = F.layer_norm(x_f, (h,), weight=None, bias=None, eps=eps)
        if is_indexed:
            mod = scale_shift_table.unsqueeze(0).float() + time_proj.float()
            shift_tbl = mod[:, :, offset, :]  # (B, 2, H)
            scale_tbl = mod[:, :, offset + 1, :]
            gate_tbl = mod[:, :, offset + 2, :]
            idx = index.long()
            if broadcast:
                idx = idx.expand(b, s)
            idx_e = idx.unsqueeze(-1).expand(b, s, h)
            shift = torch.gather(shift_tbl, 1, idx_e)
            scale = torch.gather(scale_tbl, 1, idx_e)
            return norm_f * (1.0 + scale) + shift, gate_tbl
        mod = scale_shift_table.float() + time_proj.float()
        shift = mod[:, offset : offset + 1, :]  # (B, 1, H)
        scale = mod[:, offset + 1 : offset + 2, :]
        gate = mod[:, offset + 2 : offset + 3, :]
        return norm_f * (1.0 + scale) + shift, gate


def wan_gated_residual_reference_fp32(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 gated residual returning ``residual + branch_out * gate`` in FP32."""
    is_indexed, broadcast = validate_wan_gated_residual(residual, branch_out, gate, index=index)
    b, s, h = residual.shape
    with _strict_fp32_context():
        if is_indexed:
            idx = index.long()
            if broadcast:
                idx = idx.expand(b, s)
            gate_tok = torch.gather(gate.float(), 1, idx.unsqueeze(-1).expand(b, s, h))
        else:
            gate_tok = gate.float()
        return residual.float() + branch_out.float() * gate_tok


def wan_final_adaln_norm_reference_fp32(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
    bf16_modulation: bool = True,
) -> torch.Tensor:
    """Reference Wan final output norm.

    With ``bf16_modulation=True`` (default), mirrors Diffusers verbatim by rounding
    ``shift``, ``scale``, and ``1 + scale`` in BF16 before multiplying the FP32
    LayerNorm output. ``bf16_modulation=False`` is provided for negative controls.
    """
    is_indexed, broadcast = validate_wan_final_adaln_norm(
        x, temb, scale_shift_table, index=index, eps=eps
    )
    b, s, h = x.shape
    with _strict_fp32_context():
        norm_f = F.layer_norm(x.float(), (h,), weight=None, bias=None, eps=eps)
        if is_indexed:
            t_exp = temb.unsqueeze(2)  # (B, 2, 1, H)
            tbl = scale_shift_table.unsqueeze(0)  # (1, 1, 2, H)
            if bf16_modulation:
                mod = (tbl + t_exp).to(torch.bfloat16)
                shift_tbl = mod[:, :, 0, :].float()
                one_plus_scale_tbl = (
                    torch.ones((), dtype=torch.bfloat16, device=x.device) + mod[:, :, 1, :]
                ).float()
            else:
                mod = tbl.float() + t_exp.float()
                shift_tbl = mod[:, :, 0, :]
                one_plus_scale_tbl = 1.0 + mod[:, :, 1, :]
            idx = index.long()
            if broadcast:
                idx = idx.expand(b, s)
            idx_e = idx.unsqueeze(-1).expand(b, s, h)
            shift = torch.gather(shift_tbl, 1, idx_e)
            one_plus_scale = torch.gather(one_plus_scale_tbl, 1, idx_e)
            return norm_f * one_plus_scale + shift
        t_exp = temb.unsqueeze(1)  # (B, 1, H)
        if bf16_modulation:
            mod = (scale_shift_table + t_exp).to(torch.bfloat16)
            shift = mod[:, 0:1, :].float()
            one_plus_scale = (
                torch.ones((), dtype=torch.bfloat16, device=x.device) + mod[:, 1:2, :]
            ).float()
        else:
            mod = scale_shift_table.float() + t_exp.float()
            shift = mod[:, 0:1, :]
            one_plus_scale = 1.0 + mod[:, 1:2, :]
        return norm_f * one_plus_scale + shift


__all__ = [
    "ALLOWED_INDEX_DTYPES",
    "validate_index",
    "validate_wan_adaln_modulate",
    "validate_wan_block_modulation",
    "validate_wan_final_adaln_norm",
    "validate_wan_gated_residual",
    "wan_adaln_modulate_reference_fp32",
    "wan_block_modulation_reference_fp32",
    "wan_final_adaln_norm_reference_fp32",
    "wan_gated_residual_reference_fp32",
]
