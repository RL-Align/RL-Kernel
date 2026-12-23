# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden MAGI-2 Preview mHC transforms and Sinkhorn reduction (RFC #1114 row 11).

Semantics follow the pinned SandAI implementation
``inference/model/magi2_preview.py`` at ``073c84f``:

- Raw affine inputs ``h_pre_``, ``h_post_``, ``h_res_`` are FP32. Each transform has an
  FP32 scalar ``alpha`` and FP32 ``bias``. ``matmul_scale = 1 / sqrt(4 * hidden_size)``.
- ``h_pre = sigmoid(alpha * matmul_scale * raw_pre + bias_pre)``
- ``h_post = 2 * sigmoid(alpha * matmul_scale * raw_post + bias_post)``
- ``h_res = sinkhorn(exp(alpha * matmul_scale * raw_res + bias_res), 20, eps=1e-12)``:
  subtract the maximum of each 4x4 matrix, then for each of the 20 iterations normalize
  columns (sum over rows, dim -2) and then rows (sum over columns, dim -1).
- The released model casts ``h_pre``, ``h_post`` and ``h_res`` to the stream dtype (BF16)
  before the mixes. The mixes accumulate in FP32 and cast once to the stream dtype:
  - ``mhc_apply_pre``: ``out[t, c] = sum_i h_pre[t, i] * streams[t, i, c]``
  - ``mhc_apply_post``:
    ``new[t, i, c] = h_post[t, i] * out[t, c] + sum_j h_res[t, i, j] * streams[t, j, c]``
  Note the ``h_res[i, j]`` orientation: ``i`` is the destination stream and ``j`` the
  source stream, which is transposed relative to DSv4's ``comb[i, j]``.
- ``alpha`` and ``bias`` are frozen (LoRA-only training), so backward returns gradients
  for the per-token inputs only; it never reduces across packed rows. This keeps the
  operator batch-invariant. ``h_pre_affine_backward`` / ``h_post_affine_backward`` /
  ``h_res_sinkhorn_backward`` propagate to the raw affine inputs; their backward
  recomputes the Sinkhorn steps from the raw input rather than storing them. The
  Sinkhorn backward differentiates through the per-matrix max subtraction as well,
  matching PyTorch ``amax`` (ties split the max gradient evenly).

The arithmetic is fixed so that the CUDA kernel can match it byte for byte. Stream mixes
use the same four-term tree ``(a0 + a1) + (a2 + a3)`` as DSv4. H-long dot products in the
backward use :func:`dsv4_mhc.slice_dot` (fixed 128-slice FMA partition).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .dsv4_mhc import slice_dot

HC = 4
SK_ITERS = 20
SK_EPS = 1e-12
POST_MULT = 2.0


def matmul_scale(hidden_size: int, num_streams: int = HC) -> float:
    """``1 / sqrt(num_streams * hidden_size)`` from ``MHCHandler``."""
    if num_streams != HC:
        raise ValueError(f"MAGI-2 mHC requires {HC} streams, got {num_streams}")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    return 1.0 / math.sqrt(float(num_streams * hidden_size))


def _c(value: float, like: Tensor) -> Tensor:
    return torch.tensor(value, dtype=torch.float32, device=like.device)


def _tree4(a0: Tensor, a1: Tensor, a2: Tensor, a3: Tensor) -> Tensor:
    return (a0 + a1) + (a2 + a3)


def _rows(m: Tensor) -> Tensor:  # [T, 4, 4] -> sum over columns, indexed by row
    return _tree4(m[:, :, 0], m[:, :, 1], m[:, :, 2], m[:, :, 3])


def _cols(m: Tensor) -> Tensor:  # [T, 4, 4] -> sum over rows, indexed by column
    return _tree4(m[:, 0, :], m[:, 1, :], m[:, 2, :], m[:, 3, :])


def _sigmoid(x: Tensor) -> Tensor:
    one = _c(1.0, x)
    return one / (one + torch.exp(-x))


def _check_out_dtype(out_dtype: torch.dtype) -> None:
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")


def _check_affine_inputs(
    raw: Tensor, alpha: Tensor, bias: Tensor, rank: int, name: str
) -> None:
    expected_tail = (HC,) if rank == 2 else (HC, HC)
    if raw.ndim != rank or tuple(raw.shape[1:]) != expected_tail:
        raise ValueError(
            f"{name} must have shape [T, {', '.join(str(x) for x in expected_tail)}], "
            f"got {tuple(raw.shape)}"
        )
    if raw.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {raw.dtype}")
    if alpha.numel() != 1 or alpha.ndim > 1:
        raise ValueError(f"alpha must be a scalar or shape [1], got {tuple(alpha.shape)}")
    if alpha.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("alpha and bias must be float32")
    if tuple(bias.shape) != expected_tail:
        raise ValueError(
            f"bias must have shape {expected_tail}, got {tuple(bias.shape)}"
        )
    if alpha.device != raw.device or bias.device != raw.device:
        raise ValueError("raw, alpha and bias must be on the same device")


def _check_streams(x: Tensor, name: str) -> None:
    if x.ndim != 3 or x.shape[1] != HC:
        raise ValueError(f"{name} must have shape [T, {HC}, H], got {tuple(x.shape)}")
    if x.shape[2] <= 0 or x.shape[2] % 8 != 0:
        raise ValueError(
            f"{name} hidden size must be a positive multiple of 8, got {x.shape[2]}"
        )
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be bfloat16 or float32, got {x.dtype}")


def _check_transform_output(x: Tensor, rank: int, dtype: torch.dtype, t: int, name: str) -> None:
    tail = (HC,) if rank == 2 else (HC, HC)
    if x.ndim != rank or x.shape[0] != t or tuple(x.shape[1:]) != tail:
        raise ValueError(f"{name} must have shape [{t}, {', '.join(map(str, tail))}]")
    if x.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {x.dtype}")


def _check_grad(x: Tensor, shape: tuple[int, ...], name: str) -> None:
    if tuple(x.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be bfloat16 or float32, got {x.dtype}")


def _affine_logits(
    raw: Tensor, alpha: Tensor, bias: Tensor, matmul_scale_value: float
) -> Tensor:
    a = alpha.reshape(1).float()
    scale = _c(float(matmul_scale_value), raw)
    return (a * scale) * raw + bias.unsqueeze(0)


def _affine_scale(alpha: Tensor, matmul_scale_value: float, like: Tensor) -> Tensor:
    return alpha.reshape(1).float() * _c(float(matmul_scale_value), like)


def _check_sinkhorn_args(iters: int, eps: float) -> None:
    if not isinstance(iters, int) or iters < 1:
        raise ValueError(f"iters must be a positive integer, got {iters}")
    if not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError(f"eps must be a positive finite number, got {eps}")


def _sinkhorn_forward(
    raw: Tensor,
    alpha: Tensor,
    bias: Tensor,
    matmul_scale_value: float,
    iters: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, list[tuple[str, Tensor, Tensor]]]:
    h = _affine_logits(raw, alpha, bias, matmul_scale_value)
    mx = h.amax(dim=(-2, -1), keepdim=True)
    m0 = torch.exp(h - mx)
    max_mask = h == mx
    max_weight = max_mask.to(torch.float32) / max_mask.sum(
        dim=(-2, -1), keepdim=True
    ).to(torch.float32)
    m = m0
    e = _c(float(eps), h)
    steps: list[tuple[str, Tensor, Tensor]] = []
    for _ in range(iters):
        col_den = _cols(m) + e
        steps.append(("col", m, col_den))
        m = m / col_den[:, None, :]
        row_den = _rows(m) + e
        steps.append(("row", m, row_den))
        m = m / row_den[:, :, None]
    return m, m0, max_weight, steps


# --------------------------------------------------------------------------- forward
def mhc_pre_affine(
    raw: Tensor,
    alpha: Tensor,
    bias: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``[T, 4]`` FP32 raw pre logits -> ``h_pre`` in ``out_dtype``."""
    _check_affine_inputs(raw, alpha, bias, 2, "raw_pre")
    _check_out_dtype(out_dtype)
    z = _affine_logits(raw, alpha, bias, matmul_scale_value)
    return _sigmoid(z).to(out_dtype)


def mhc_post_affine(
    raw: Tensor,
    alpha: Tensor,
    bias: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``[T, 4]`` FP32 raw post logits -> ``2 * sigmoid(...)`` in ``out_dtype``."""
    _check_affine_inputs(raw, alpha, bias, 2, "raw_post")
    _check_out_dtype(out_dtype)
    z = _affine_logits(raw, alpha, bias, matmul_scale_value)
    return (_c(POST_MULT, z) * _sigmoid(z)).to(out_dtype)


def mhc_res_sinkhorn(
    raw: Tensor,
    alpha: Tensor,
    bias: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``[T, 4, 4]`` FP32 raw residual logits -> Sinkhorn ``h_res`` in ``out_dtype``."""
    _check_affine_inputs(raw, alpha, bias, 3, "raw_res")
    _check_out_dtype(out_dtype)
    _check_sinkhorn_args(iters, eps)
    m, _, _, _ = _sinkhorn_forward(raw, alpha, bias, matmul_scale_value, iters, eps)
    return m.to(out_dtype)


def mhc_apply_pre(h_pre: Tensor, streams: Tensor) -> Tensor:
    """``out[t, c] = sum_i h_pre[t, i] * streams[t, i, c]`` -> stream dtype [T, H]."""
    _check_streams(streams, "streams")
    _check_transform_output(h_pre, 2, streams.dtype, streams.shape[0], "h_pre")
    p = h_pre.float()
    x = streams.float()
    parts = [p[:, i, None] * x[:, i, :] for i in range(HC)]
    return _tree4(*parts).to(streams.dtype)


def mhc_apply_post(
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
) -> Tensor:
    """``new[t, i] = h_post[t, i] * sublayer_out[t] + sum_j h_res[t, i, j] * streams[t, j]``."""
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    hr = h_res.float()
    hp = h_post.float()
    res = streams.float()
    out = sublayer_out.float()
    new_streams = []
    for i in range(HC):
        mix = _tree4(*[hr[:, i, j, None] * res[:, j, :] for j in range(HC)])
        new_streams.append(mix + hp[:, i, None] * out)
    return torch.stack(new_streams, dim=1).to(streams.dtype)


# --------------------------------------------------------------------------- backward
def mhc_apply_pre_backward(
    dy: Tensor, h_pre: Tensor, streams: Tensor
) -> tuple[Tensor, Tensor]:
    """Returns ``(d_streams [T, 4, H], d_h_pre [T, 4])`` in FP32."""
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_transform_output(h_pre, 2, streams.dtype, t, "h_pre")
    _check_grad(dy, (t, h), "dy")
    if t == 0:
        return (
            streams.new_zeros((0, HC, h), dtype=torch.float32),
            streams.new_zeros((0, HC), dtype=torch.float32),
        )
    dyf = dy.float()
    p = h_pre.float()
    x = streams.float()
    d_streams = p[:, :, None] * dyf[:, None, :]
    d_hpre = slice_dot(x, dyf[:, None, :])
    return d_streams, d_hpre


def mhc_apply_post_backward(
    d_new: Tensor,
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Returns ``(d_sublayer_out [T, H], d_streams [T, 4, H], d_h_post [T, 4],
    d_h_res [T, 4, 4])`` in FP32."""
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(d_new, (t, HC, h), "d_new")
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    if t == 0:
        return (
            streams.new_zeros((0, h), dtype=torch.float32),
            streams.new_zeros((0, HC, h), dtype=torch.float32),
            streams.new_zeros((0, HC), dtype=torch.float32),
            streams.new_zeros((0, HC, HC), dtype=torch.float32),
        )
    d = d_new.float()
    hp = h_post.float()
    hr = h_res.float()
    res = streams.float()
    out = sublayer_out.float()

    d_out = _tree4(*[hp[:, i, None] * d[:, i, :] for i in range(HC)])
    d_streams = torch.stack(
        [
            _tree4(*[hr[:, i, j, None] * d[:, i, :] for i in range(HC)])
            for j in range(HC)
        ],
        dim=1,
    )
    d_hpost = slice_dot(d, out[:, None, :])
    d_hres = slice_dot(d[:, :, None, :], res[:, None, :, :])
    return d_out, d_streams, d_hpost, d_hres


def mhc_pre_affine_backward(
    d_hpre: Tensor,
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    """Gradient wrt ``raw_pre`` (FP32) of ``h_pre = sigmoid(...)``; alpha/bias frozen."""
    _check_affine_inputs(raw_pre, alpha_pre, bias_pre, 2, "raw_pre")
    _check_grad(d_hpre, (raw_pre.shape[0], HC), "d_hpre")
    z = _affine_logits(raw_pre, alpha_pre, bias_pre, matmul_scale_value)
    sig = _sigmoid(z)
    one = _c(1.0, sig)
    dz = d_hpre.float() * (sig * (one - sig))
    return dz * _affine_scale(alpha_pre, matmul_scale_value, z)


def mhc_post_affine_backward(
    d_hpost: Tensor,
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    """Gradient wrt ``raw_post`` (FP32) of ``h_post = 2 * sigmoid(...)``; alpha/bias frozen."""
    _check_affine_inputs(raw_post, alpha_post, bias_post, 2, "raw_post")
    _check_grad(d_hpost, (raw_post.shape[0], HC), "d_hpost")
    z = _affine_logits(raw_post, alpha_post, bias_post, matmul_scale_value)
    sig = _sigmoid(z)
    one = _c(1.0, sig)
    dz = d_hpost.float() * (_c(POST_MULT, sig) * (sig * (one - sig)))
    return dz * _affine_scale(alpha_post, matmul_scale_value, z)


def mhc_res_sinkhorn_backward(
    d_hres: Tensor,
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
) -> Tensor:
    """Gradient wrt ``raw_res`` (FP32) of the 20-step Sinkhorn; alpha/bias frozen."""
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_grad(d_hres, (raw_res.shape[0], HC, HC), "d_hres")
    _check_sinkhorn_args(iters, eps)
    _, m0, max_weight, steps = _sinkhorn_forward(
        raw_res, alpha_res, bias_res, matmul_scale_value, iters, eps
    )
    g = d_hres.float()
    for kind, m_in, den in reversed(steps):
        prod = g * m_in
        if kind == "col":
            s = _cols(prod)
            denb = den[:, None, :]
            g = g / denb - s[:, None, :] / (denb * denb)
        else:
            s = _rows(prod)
            denb = den[:, :, None]
            g = g / denb - s[:, :, None] / (denb * denb)
    g_h = g * m0
    row_sums = _rows(g_h)
    total = _tree4(row_sums[:, 0], row_sums[:, 1], row_sums[:, 2], row_sums[:, 3])
    g_h = g_h - max_weight * total[:, None, None]
    return g_h * _affine_scale(alpha_res, matmul_scale_value, m0)
