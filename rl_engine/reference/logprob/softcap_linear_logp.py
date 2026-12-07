# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Soft-capped selected-token linear log-prob (RFC #501 Muse LM-head row).

The projection and softcap preserve the model's BF16 stores. The selected
log probability is normalized against the other vocabulary entries so a
dominant target retains its gradient. See
``docs/contracts/lm-head-softcap-logprob-local-proposal.md`` for the tile order.
"""

from __future__ import annotations

import importlib.util
import math
from contextlib import contextmanager, nullcontext
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

CANONICAL_VOCAB_TILE = 128
INTERNAL_VOCAB_TILE = 64
ROW_TILE = 256
VOCAB_TILE = 1 << 14
CONTRACT_VERSION = "lm-head-softcap-logprob-bf16-target-excluded-v3"
_SUPPORTED_FLOATING_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _disable_autocast(device_type: str):
    if device_type in ("cpu", "cuda"):
        return torch.autocast(device_type=device_type, enabled=False)
    if device_type != "meta":
        try:
            supported = torch.amp.is_autocast_available(device_type)
        except RuntimeError:
            # PyTorch may not recognize a device name until its extension is loaded.
            supported = False
        if supported:
            return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


@contextmanager
def _fixed_matmul(device: torch.device, dtype: torch.dtype):
    # A per-op lock cannot isolate a process-wide precision change from other threads.
    if device.type == "cuda" and dtype == torch.float32:
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError(
                "PyTorch LM-head reference requires highest CUDA FP32 matmul precision. "
                "Set torch.set_float32_matmul_precision('highest') before using the reference."
            )
    with _disable_autocast(device.type):
        yield


def _compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden.dtype == torch.float64 and weight.dtype == torch.float64:
        return torch.float64
    return torch.float32


def _fixed_row_block_linear(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Project in fixed 256-row blocks so the GEMM shape never depends on N."""
    n = hidden_2d.size(0)
    vocab = weight.size(0)
    if n == 0:
        return hidden_2d.new_empty((0, vocab))
    hidden_c = hidden_2d.contiguous()
    out = hidden_c.new_empty((n, vocab))
    for r0 in range(0, n, ROW_TILE):
        r1 = min(r0 + ROW_TILE, n)
        block = hidden_c[r0:r1]
        rows = block.size(0)
        if rows < ROW_TILE:
            block = torch.cat(
                [block, block.new_zeros(ROW_TILE - rows, block.size(1))],
                dim=0,
            )
        projected = torch.nn.functional.linear(block, weight, bias)
        out[r0:r1] = projected[:rows]
    return out


def _validate_shapes(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor],
    multiplier: float | torch.Tensor,
    cap: float | torch.Tensor,
    *,
    check_target_range: bool = True,
) -> tuple[float, float]:
    if hidden.ndim < 2:
        raise ValueError(f"hidden must have at least two dimensions, got {tuple(hidden.shape)}")
    if hidden.shape[:-1] != target_ids.shape:
        raise ValueError(
            f"hidden leading shape {tuple(hidden.shape[:-1])} must match "
            f"target_ids shape {tuple(target_ids.shape)}"
        )
    if hidden.size(-1) <= 0:
        raise ValueError("hidden dimension must be positive")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got {tuple(weight.shape)}")
    if weight.size(0) <= 0:
        raise ValueError("weight must contain at least one vocabulary row")
    if weight.size(-1) != hidden.size(-1):
        raise ValueError(f"hidden dim {hidden.size(-1)} must match weight dim {weight.size(-1)}")
    if (
        hidden.dtype not in _SUPPORTED_FLOATING_DTYPES
        or weight.dtype not in _SUPPORTED_FLOATING_DTYPES
    ):
        raise TypeError(f"unsupported hidden/weight dtype: {hidden.dtype}, {weight.dtype}")
    if hidden.dtype != weight.dtype:
        raise ValueError(
            f"hidden dtype {hidden.dtype} must match weight dtype {weight.dtype}; "
            "cast explicitly before calling"
        )
    if hidden.device != weight.device:
        raise ValueError(f"hidden device {hidden.device} must match weight device {weight.device}")
    if target_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("target_ids must use an integer dtype")
    if target_ids.device != hidden.device:
        raise ValueError("target_ids must share the hidden device")
    if bias is not None:
        if bias.ndim != 1 or bias.numel() != weight.size(0):
            raise ValueError(
                f"bias must be 1-D with V={weight.size(0)} elements, got {tuple(bias.shape)}"
            )
        if bias.device != hidden.device:
            raise ValueError(f"bias device {bias.device} must match hidden device {hidden.device}")
        if bias.dtype not in _SUPPORTED_FLOATING_DTYPES:
            raise TypeError(f"unsupported floating dtype for bias: {bias.dtype}")
    for name, value in (("multiplier", multiplier), ("softcap", cap)):
        if isinstance(value, (bool, str, bytes)):
            raise TypeError(f"{name} must be a real numeric scalar")
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool or value.is_complex():
                raise TypeError(f"{name} must be a real numeric scalar")
            if value.numel() != 1:
                raise ValueError(f"{name} must be a scalar")
            if value.requires_grad:
                raise ValueError(f"{name} is not differentiable; scalar gradients are unsupported")
    try:
        multiplier_f = float(multiplier)
        cap_f = float(cap)
    except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError("multiplier and cap must be real scalars") from exc
    limits = torch.finfo(torch.float32)
    if not math.isfinite(multiplier_f) or abs(multiplier_f) > limits.max:
        raise ValueError(f"multiplier must be finite, got {multiplier!r}")
    if cap_f != 20.0:
        raise ValueError(f"Muse LM-head requires softcap=20.0, got {cap_f}")
    if check_target_range and target_ids.numel():
        target_1d = target_ids.reshape(-1)
        t_min = int(target_1d.min())
        t_max = int(target_1d.max())
        if t_min < 0 or t_max >= weight.size(0):
            raise ValueError(
                f"target_ids out of range: expected [0, {weight.size(0) - 1}], "
                f"got [{t_min}, {t_max}]. Mask or filter padding / ignore-index "
                "values (e.g. -100) before this op."
            )
    return multiplier_f, cap_f


def softcap_transform(logits: torch.Tensor, cap: float, multiplier: float = 1.0) -> torch.Tensor:
    cap_f = float(cap)
    with _disable_autocast(logits.device.type):
        if logits.dtype == torch.bfloat16:
            # Preserve each BF16 store in the pinned Transformers model, including tanh.
            scaled = logits * float(multiplier)
            normalized = scaled / cap_f
            squashed = torch.tanh(normalized)
            return squashed * cap_f
        logits_f = logits.float() if logits.dtype != torch.float64 else logits
        u = logits_f * float(multiplier)
        # A device divisor avoids CUDA's Python-scalar reciprocal multiplication.
        divisor = torch.tensor(cap_f, dtype=u.dtype, device=u.device)
        return cap_f * torch.tanh(torch.div(u, divisor))


def softcap_linear_logp_tile_partials(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-tile maximum, shifted exponential sum excluding the target, and target score."""
    if hidden.ndim != 2:
        raise ValueError("tile partials expect hidden [N, D]")
    multiplier, cap = _validate_shapes(hidden, weight, target_ids, bias, multiplier, cap)
    compute_dtype = _compute_dtype(hidden, weight)
    n = hidden.size(0)
    vocab = weight.size(0)
    n_tiles = (vocab + CANONICAL_VOCAB_TILE - 1) // CANONICAL_VOCAB_TILE
    part_max = torch.empty((n_tiles, n), device=hidden.device, dtype=compute_dtype)
    part_sum = torch.empty((n_tiles, n), device=hidden.device, dtype=compute_dtype)
    part_zt = torch.zeros((n_tiles, n), device=hidden.device, dtype=compute_dtype)
    if n == 0:
        return part_max, part_sum, part_zt
    hidden_c = hidden.to(compute_dtype)
    weight_c = weight.to(compute_dtype)
    bias_c = None if bias is None else bias.to(compute_dtype)
    target_1d = target_ids.reshape(-1).to(device=hidden.device, dtype=torch.long)
    rows = torch.arange(n, device=hidden.device)
    for tile in range(n_tiles):
        col_base = tile * CANONICAL_VOCAB_TILE
        run_max = torch.full((n,), -torch.inf, device=hidden.device, dtype=compute_dtype)
        run_sum = torch.zeros((n,), device=hidden.device, dtype=compute_dtype)
        run_zt = torch.zeros((n,), device=hidden.device, dtype=compute_dtype)
        for sub in range(CANONICAL_VOCAB_TILE // INTERNAL_VOCAB_TILE):
            v0 = col_base + sub * INTERNAL_VOCAB_TILE
            if v0 >= vocab:
                break
            v1 = min(v0 + INTERNAL_VOCAB_TILE, vocab)
            with _fixed_matmul(hidden.device, compute_dtype):
                logits = _fixed_row_block_linear(
                    hidden_c, weight_c[v0:v1], None if bias_c is None else bias_c[v0:v1]
                )
            if hidden.dtype == torch.bfloat16:
                logits = logits.to(torch.bfloat16)
            z = softcap_transform(logits, cap, multiplier).to(compute_dtype)
            tile_max = z.max(dim=-1).values
            new_max = torch.maximum(run_max, tile_max)
            # Keep the target's unit contribution out of the sum when it dominates the row.
            columns = torch.arange(v0, v1, device=z.device)
            values = torch.exp(z - new_max.unsqueeze(1)).masked_fill(
                columns == target_1d[:, None], 0.0
            )
            values = torch.nn.functional.pad(values, (0, INTERNAL_VOCAB_TILE - values.size(1)))
            # Match the GPU half-split tree; torch.sum may choose a different tree.
            width = INTERNAL_VOCAB_TILE
            while width > 1:
                width //= 2
                values = values[:, :width] + values[:, width:]
            tile_sum = values[:, 0]
            run_sum = run_sum * torch.exp(run_max - new_max) + tile_sum
            run_max = new_max
            owns = (target_1d >= v0) & (target_1d < v1)
            safe = (target_1d - v0).clamp(0, max(v1 - v0 - 1, 0)).long()
            run_zt = torch.where(owns, z[rows, safe], run_zt)
        part_max[tile] = run_max
        part_sum[tile] = run_sum
        part_zt[tile] = run_zt
    return part_max, part_sum, part_zt


def merge_softcap_tile_partials(
    part_max: torch.Tensor,
    part_sum: torch.Tensor,
    part_zt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascending canonical-tile merge in the partial dtype."""
    if part_max.ndim != 2 or part_max.shape != part_sum.shape or part_max.shape != part_zt.shape:
        raise ValueError("partial tensors must share shape [tiles, rows]")
    n_tiles = part_max.size(0)
    if n_tiles == 0:
        raise ValueError("at least one canonical tile is required")
    if part_max.size(1) == 0:
        lse = part_max.sum(0) + part_sum.sum(0)
        return part_zt.sum(0) - lse, lse
    global_max = part_max[0].clone()
    for tile in range(1, n_tiles):
        global_max = torch.maximum(global_max, part_max[tile])
    sumexp = part_sum[0] * torch.exp(part_max[0] - global_max)
    for tile in range(1, n_tiles):
        sumexp = sumexp + part_sum[tile] * torch.exp(part_max[tile] - global_max)
    target_z = part_zt[0].clone()
    for tile in range(1, n_tiles):
        target_z = target_z + part_zt[tile]
    odds = sumexp * torch.exp(global_max - target_z)
    logp = torch.where(sumexp == 0, 0.0, -torch.log1p(odds))
    lse = global_max + torch.log(sumexp + torch.exp(target_z - global_max))
    return logp, lse


def softcap_linear_logp_reference(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
) -> torch.Tensor:
    """Full-logits reference with BF16 stores; FP32/FP64 inputs are diagnostic paths."""
    multiplier, cap = _validate_shapes(hidden, weight, target_ids, bias, multiplier, cap)
    compute_dtype = _compute_dtype(hidden, weight)
    lead_shape = hidden.shape[:-1]
    hidden_2d = hidden.reshape(-1, hidden.size(-1)).to(compute_dtype)
    if hidden_2d.size(0) == 0:
        # Keep the autograd edges without promoting a full vocabulary of unused weights.
        weight = weight[:0]
        if bias is not None:
            bias = bias[:0]
    weight_c = weight.to(compute_dtype)
    bias_c = None if bias is None else bias.to(compute_dtype)
    target_1d = target_ids.reshape(-1).to(device=hidden.device, dtype=torch.long)
    with _fixed_matmul(hidden.device, compute_dtype):
        logits = torch.nn.functional.linear(hidden_2d, weight_c, bias_c)
    if hidden.dtype == torch.bfloat16:
        logits = logits.to(torch.bfloat16)
    z = softcap_transform(logits, cap, multiplier).to(compute_dtype)
    target_col = target_1d.unsqueeze(1)
    target_score = z.gather(1, target_col)
    odds = (z - target_score).exp().scatter(1, target_col, 0.0).sum(dim=-1)
    selected = torch.where(odds == 0, 0.0, -torch.log1p(odds))
    if compute_dtype != torch.float64:
        selected = selected.float()
    return selected.reshape(lead_shape)


def _pad_rows(*tensors: torch.Tensor, row_tile: int, pad_value: float = 0.0):
    n = tensors[0].size(0)
    pad = (-n) % row_tile
    if not pad:
        return tensors, n
    padded = []
    for t in tensors:
        if t.ndim == 1:
            padded.append(torch.cat([t, t.new_full((pad,), pad_value)], dim=0))
        else:
            padded.append(torch.cat([t, t.new_zeros(pad, *t.shape[1:])], dim=0))
    return tuple(padded), n


def _empty_backward(
    hidden_2d,
    weight,
    bias,
    lead_shape,
    hidden_dtype,
    weight_dtype,
    bias_dtype,
    compute_grad_hidden,
    compute_grad_weight,
    compute_grad_bias,
):
    grad_h = (
        hidden_2d.new_empty(tuple(lead_shape) + (hidden_2d.size(-1),), dtype=hidden_dtype)
        if compute_grad_hidden
        else None
    )
    grad_w = torch.zeros_like(weight, dtype=weight_dtype) if compute_grad_weight else None
    grad_b = (
        torch.zeros_like(bias, dtype=bias_dtype) if bias is not None and compute_grad_bias else None
    )
    return grad_h, grad_w, grad_b


def chunked_softcap_linear_logp_backward(
    grad_logp: torch.Tensor,
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    target_1d: torch.Tensor,
    bias: Optional[torch.Tensor],
    lse: torch.Tensor,
    *,
    selected_logp: torch.Tensor,
    cap: float,
    multiplier: float,
    lead_shape,
    hidden_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    bias_dtype,
    compute_grad_hidden: bool = True,
    compute_grad_weight: bool = True,
    compute_grad_bias: bool = True,
):
    """Chunked matrix VJP with model-dtype softcap differentiation."""
    n, d = hidden_2d.shape
    if n == 0:
        return _empty_backward(
            hidden_2d,
            weight,
            bias,
            lead_shape,
            hidden_dtype,
            weight_dtype,
            bias_dtype,
            compute_grad_hidden,
            compute_grad_weight,
            compute_grad_bias,
        )
    if (
        hidden_2d.is_cuda
        and hidden_2d.dtype == weight.dtype == torch.bfloat16
        and importlib.util.find_spec("triton") is not None
    ):
        from rl_engine.backends.shared.triton.logprob.softcap_backward import (
            bf16_softcap_linear_logp_backward,
        )

        return bf16_softcap_linear_logp_backward(
            grad_logp,
            hidden_2d,
            weight,
            target_1d,
            bias,
            lse,
            selected_logp=selected_logp,
            cap=cap,
            multiplier=multiplier,
            lead_shape=lead_shape,
            hidden_dtype=hidden_dtype,
            weight_dtype=weight_dtype,
            bias_dtype=bias_dtype,
            compute_grad_hidden=compute_grad_hidden,
            compute_grad_weight=compute_grad_weight,
            compute_grad_bias=compute_grad_bias,
        )
    vocab = weight.size(0)
    compute_dtype = _compute_dtype(hidden_2d, weight)
    hidden_c = hidden_2d.to(compute_dtype)
    weight_c = weight.to(compute_dtype)
    bias_c = None if bias is None else bias.to(compute_dtype)
    target_1d = target_1d.reshape(-1).to(device=hidden_2d.device, dtype=torch.long)
    grad = grad_logp.reshape(-1).to(device=hidden_2d.device, dtype=compute_dtype)
    lse = lse.reshape(-1).to(device=hidden_2d.device, dtype=compute_dtype)

    # 1 - p_target, retaining small gradients when p_target rounds to one.
    target_grad = -torch.expm1(selected_logp.reshape(-1).to(compute_dtype))
    (hidden_p, target_p, grad_p, lse_p, target_grad_p), n_real = _pad_rows(
        hidden_c,
        target_1d,
        grad,
        lse,
        target_grad,
        row_tile=ROW_TILE,
    )
    grad_h = (
        torch.zeros(hidden_p.size(0), d, device=hidden_p.device, dtype=compute_dtype)
        if compute_grad_hidden
        else None
    )
    grad_w = (
        torch.zeros(vocab, d, device=hidden_p.device, dtype=compute_dtype)
        if compute_grad_weight
        else None
    )
    grad_b = (
        torch.zeros(vocab, device=hidden_p.device, dtype=compute_dtype)
        if (bias is not None and compute_grad_bias)
        else None
    )
    block_rows = torch.arange(ROW_TILE, device=hidden_p.device)

    for r0 in range(0, hidden_p.size(0), ROW_TILE):
        rows = hidden_p[r0 : r0 + ROW_TILE]
        rows_target = target_p[r0 : r0 + ROW_TILE]
        rows_grad = grad_p[r0 : r0 + ROW_TILE]
        rows_lse = lse_p[r0 : r0 + ROW_TILE]
        rows_target_grad = target_grad_p[r0 : r0 + ROW_TILE]
        grad_h_tile = grad_h[r0 : r0 + ROW_TILE] if grad_h is not None else None
        for v0 in range(0, vocab, VOCAB_TILE):
            v1 = min(v0 + VOCAB_TILE, vocab)
            with _fixed_matmul(hidden_2d.device, compute_dtype):
                logits = torch.nn.functional.linear(
                    rows,
                    weight_c[v0:v1],
                    None if bias_c is None else bias_c[v0:v1],
                )
            with torch.inference_mode(False), torch.enable_grad():
                projected = (
                    logits.detach()
                    .to(
                        torch.bfloat16 if hidden_dtype == torch.bfloat16 else compute_dtype,
                        copy=torch.is_inference(logits),
                    )
                    .requires_grad_(True)
                )
                transformed = softcap_transform(projected, cap, multiplier)
            z = transformed.detach().to(compute_dtype)
            dz = -torch.exp(z - rows_lse.unsqueeze(1))
            local_idx = rows_target - v0
            owns = (local_idx >= 0) & (local_idx < (v1 - v0))
            safe_local = local_idx.clamp(0, max(v1 - v0 - 1, 0)).long()
            dz[block_rows, safe_local] = torch.where(
                owns, rows_target_grad, dz[block_rows, safe_local]
            )
            dz *= rows_grad.unsqueeze(1)
            with torch.inference_mode(False):
                dx = torch.autograd.grad(transformed, projected, dz.to(transformed.dtype))[0]
            dx = dx.to(compute_dtype)
            with _fixed_matmul(hidden_2d.device, compute_dtype):
                if grad_h_tile is not None:
                    grad_h_tile += torch.matmul(dx, weight_c[v0:v1])
                if grad_w is not None:
                    grad_w[v0:v1] += torch.matmul(dx.t(), rows)
            if grad_b is not None:
                grad_b[v0:v1] += dx.sum(dim=0)

    grad_hidden = (
        grad_h[:n_real].to(hidden_dtype).reshape(tuple(lead_shape) + (d,))
        if grad_h is not None
        else None
    )
    grad_weight = grad_w.to(weight_dtype) if grad_w is not None else None
    grad_bias = grad_b.to(bias_dtype) if grad_b is not None else None
    return grad_hidden, grad_weight, grad_bias


class _SoftcapLinearLogpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, target_ids, cap, multiplier):
        # The partials entry checks the target range after flattening to int64.
        multiplier, cap = _validate_shapes(
            hidden, weight, target_ids, bias, multiplier, cap, check_target_range=False
        )
        hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()

        weight_c = weight.contiguous() if hidden_2d.size(0) else weight
        target_1d = (
            target_ids.reshape(-1).to(device=hidden_2d.device, dtype=torch.long).contiguous()
        )
        bias_t = bias.contiguous() if bias is not None else hidden_2d.new_empty(0)
        part_max, part_sum, part_zt = softcap_linear_logp_tile_partials(
            hidden_2d,
            weight_c,
            target_1d,
            bias if bias is not None else None,
            cap=cap,
            multiplier=multiplier,
        )
        logp, lse = merge_softcap_tile_partials(part_max, part_sum, part_zt)
        ctx.save_for_backward(hidden_2d, weight_c, bias_t, target_1d, lse, logp)
        ctx.has_bias = bias is not None
        ctx.cap = cap
        ctx.multiplier = multiplier
        ctx.lead_shape = hidden.shape[:-1]
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return logp.float().reshape(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logp):
        hidden_2d, weight, bias_t, target_1d, lse, logp = ctx.saved_tensors
        grad_hidden, grad_weight, grad_bias = chunked_softcap_linear_logp_backward(
            grad_logp,
            hidden_2d,
            weight,
            target_1d,
            bias_t if ctx.has_bias else None,
            lse,
            selected_logp=logp,
            cap=ctx.cap,
            multiplier=ctx.multiplier,
            lead_shape=ctx.lead_shape,
            hidden_dtype=ctx.hidden_dtype,
            weight_dtype=ctx.weight_dtype,
            bias_dtype=ctx.bias_dtype,
            compute_grad_hidden=ctx.needs_input_grad[0],
            compute_grad_weight=ctx.needs_input_grad[1],
            compute_grad_bias=ctx.needs_input_grad[2],
        )
        return grad_hidden, grad_weight, grad_bias, None, None, None


def softcap_linear_logp(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
) -> torch.Tensor:
    """Chunked fixed-order selected log-prob under soft-capped logits."""
    return _SoftcapLinearLogpFunction.apply(hidden, weight, bias, target_ids, cap, multiplier)


class SoftcapLinearLogpOp:
    """PyTorch reference/engineering-oracle entry for the Muse LM-head row."""

    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return softcap_linear_logp(hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier)

    apply = __call__

    @staticmethod
    def reference(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return softcap_linear_logp_reference(
            hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier
        )


__all__ = [
    "CANONICAL_VOCAB_TILE",
    "CONTRACT_VERSION",
    "INTERNAL_VOCAB_TILE",
    "ROW_TILE",
    "SoftcapLinearLogpOp",
    "VOCAB_TILE",
    "chunked_softcap_linear_logp_backward",
    "merge_softcap_tile_partials",
    "softcap_linear_logp",
    "softcap_linear_logp_reference",
    "softcap_linear_logp_tile_partials",
    "softcap_transform",
]
