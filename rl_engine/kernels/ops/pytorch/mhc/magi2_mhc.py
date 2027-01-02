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

# MAGI-2 (482B, RFC #1654 row 11) constants.
V2_NORM_EPS = 1e-6
V2_NUM_LOGITS = HC * (HC + 2)  # 24: pre(4), post(4), res(16)
V2_SUPPORTED_MODALITIES = (1, 3)
MHC_FORMULAS = ("preview", "482b")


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


def _check_affine_inputs(raw: Tensor, alpha: Tensor, bias: Tensor, rank: int, name: str) -> None:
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
        raise ValueError(f"bias must have shape {expected_tail}, got {tuple(bias.shape)}")
    if alpha.device != raw.device or bias.device != raw.device:
        raise ValueError("raw, alpha and bias must be on the same device")


def _check_streams(x: Tensor, name: str) -> None:
    if x.ndim != 3 or x.shape[1] != HC:
        raise ValueError(f"{name} must have shape [T, {HC}, H], got {tuple(x.shape)}")
    if x.shape[2] <= 0 or x.shape[2] % 8 != 0:
        raise ValueError(f"{name} hidden size must be a positive multiple of 8, got {x.shape[2]}")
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


def _affine_logits(raw: Tensor, alpha: Tensor, bias: Tensor, matmul_scale_value: float) -> Tensor:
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


def _check_formula(formula: str) -> str:
    if formula not in MHC_FORMULAS:
        raise ValueError(f"formula must be one of {MHC_FORMULAS}, got {formula!r}")
    return formula


def _resolve_out_dtype(out_dtype: torch.dtype | None, default: torch.dtype) -> torch.dtype:
    resolved = default if out_dtype is None else out_dtype
    _check_out_dtype(resolved)
    return resolved


def _check_v2_proj_args(
    streams: Tensor,
    proj_weight: Tensor,
    bias: Tensor,
    modality_ids: Tensor | None,
    norm_eps: float,
) -> tuple[int, int, int, Tensor]:
    """Validate MAGI-2 482B RMSNorm+proj inputs and return ``(T, H, M, W_3d)``."""
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    k = HC * h
    if proj_weight.dtype != torch.float32:
        raise ValueError(f"proj_weight must be float32, got {proj_weight.dtype}")
    if proj_weight.ndim == 2:
        if proj_weight.shape[1] != k or proj_weight.shape[0] % V2_NUM_LOGITS != 0:
            raise ValueError(
                f"proj_weight must have shape [M * {V2_NUM_LOGITS}, {k}], "
                f"got {tuple(proj_weight.shape)}"
            )
        m = proj_weight.shape[0] // V2_NUM_LOGITS
        w_3d = proj_weight.view(m, V2_NUM_LOGITS, k)
    elif proj_weight.ndim == 3:
        if proj_weight.shape[1:] != (V2_NUM_LOGITS, k):
            raise ValueError(
                f"proj_weight must have shape [M, {V2_NUM_LOGITS}, {k}], "
                f"got {tuple(proj_weight.shape)}"
            )
        m = proj_weight.shape[0]
        w_3d = proj_weight
    else:
        raise ValueError(
            f"proj_weight must be 2D [M * {V2_NUM_LOGITS}, {k}] or "
            f"3D [M, {V2_NUM_LOGITS}, {k}], got {tuple(proj_weight.shape)}"
        )
    if m not in V2_SUPPORTED_MODALITIES:
        raise ValueError(
            f"482B mHC supports num_modalities in {V2_SUPPORTED_MODALITIES}, got {m}"
        )
    if bias.dtype != torch.float32 or tuple(bias.shape) != (V2_NUM_LOGITS,):
        raise ValueError(
            f"bias must be float32 with shared shape ({V2_NUM_LOGITS},), "
            f"got {bias.dtype} {tuple(bias.shape)}"
        )
    if proj_weight.device != streams.device or bias.device != streams.device:
        raise ValueError("streams, proj_weight and bias must be on the same device")
    if modality_ids is not None:
        if modality_ids.device != streams.device:
            raise ValueError("modality_ids must be on the same device as streams")
        if modality_ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.uint8):
            raise ValueError(f"modality_ids must have integer dtype, got {modality_ids.dtype}")
        if modality_ids.ndim != 1 or modality_ids.shape[0] != t:
            raise ValueError(f"modality_ids must have shape ({t},), got {tuple(modality_ids.shape)}")
        if t > 0:
            mn = int(modality_ids.min().item())
            mx = int(modality_ids.max().item())
            if mn < 0 or mx >= m:
                raise ValueError(f"modality_ids values must be in [0, {m}), got [{mn}, {mx}]")
    elif m > 1:
        raise ValueError(f"modality_ids is required when num_modalities={m}")
    if (
        not isinstance(norm_eps, (int, float))
        or not math.isfinite(float(norm_eps))
        or norm_eps <= 0
    ):
        raise ValueError(f"norm_eps must be a positive finite number, got {norm_eps}")
    return t, h, m, w_3d


def _check_v2_logits(logits: Tensor) -> int:
    if logits.ndim != 2 or logits.shape[1] != V2_NUM_LOGITS:
        raise ValueError(f"logits must have shape [T, {V2_NUM_LOGITS}], got {tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        raise ValueError(f"logits must be float32, got {logits.dtype}")
    return logits.shape[0]


def _check_v2_raw_res(raw: Tensor, alpha: Tensor | None, bias: Tensor | None, scale: float | None):
    if raw.ndim != 3 or tuple(raw.shape[1:]) != (HC, HC):
        raise ValueError(f"raw_res must have shape [T, {HC}, {HC}], got {tuple(raw.shape)}")
    if raw.dtype != torch.float32:
        raise ValueError(f"raw_res must be float32, got {raw.dtype}")
    if alpha is not None or bias is not None or scale is not None:
        raise ValueError(
            "formula='482b' does not accept alpha, bias or matmul_scale_value "
            "(scales and shared bias are folded into the plain FP32 projection)"
        )


def _sinkhorn_482b_forward(
    raw: Tensor,
    iters: int,
    eps: float,
) -> tuple[Tensor, Tensor, list[tuple[str, Tensor, Tensor]]]:
    """482B Sinkhorn: row softmax + eps, then ``iters`` (col, row) normalizations."""
    row_max = raw.amax(dim=-1, keepdim=True)
    ex = torch.exp(raw - row_max)
    s_den = _rows(ex)[:, :, None]
    s = ex / s_den
    e = _c(float(eps), raw)
    m = s + e
    steps: list[tuple[str, Tensor, Tensor]] = []
    for _ in range(iters):
        col_den = _cols(m) + e
        steps.append(("col", m, col_den))
        m = m / col_den[:, None, :]
        row_den = _rows(m) + e
        steps.append(("row", m, row_den))
        m = m / row_den[:, :, None]
    return m, s, steps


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
    max_weight = max_mask.to(torch.float32) / max_mask.sum(dim=(-2, -1), keepdim=True).to(
        torch.float32
    )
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
    alpha: Tensor | None = None,
    bias: Tensor | None = None,
    matmul_scale_value: float | None = None,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
    formula: str = "preview",
) -> Tensor:
    """``[T, 4, 4]`` FP32 residual logits -> Sinkhorn ``h_res`` in ``out_dtype``.

    - ``formula="preview"`` (default): MAGI-2 Preview (RFC #1114 row 11) global-max
      ``exp(alpha * scale * raw + bias - amax)`` followed by ``iters`` (col, row) steps.
    - ``formula="482b"``: MAGI-2 482B (RFC #1654 row 11) row softmax + ``eps`` followed
      by ``iters`` (col, row) steps; rejects ``alpha``/``bias``/``matmul_scale_value``.
    """
    _check_formula(formula)
    _check_out_dtype(out_dtype)
    _check_sinkhorn_args(iters, eps)
    if formula == "482b":
        _check_v2_raw_res(raw, alpha, bias, matmul_scale_value)
        if raw.shape[0] == 0:
            return raw.new_empty(raw.shape, dtype=out_dtype)
        m, _, _ = _sinkhorn_482b_forward(raw, iters, eps)
        return m.to(out_dtype)
    if alpha is None or bias is None or matmul_scale_value is None:
        raise ValueError(
            "formula='preview' requires alpha, bias and matmul_scale_value"
        )
    _check_affine_inputs(raw, alpha, bias, 3, "raw_res")
    m, _, _, _ = _sinkhorn_forward(raw, alpha, bias, matmul_scale_value, iters, eps)
    return m.to(out_dtype)


def mhc_apply_pre(
    h_pre: Tensor,
    streams: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """``out[t, c] = sum_i h_pre[t, i] * streams[t, i, c]`` -> ``out_dtype`` (default stream)."""
    _check_streams(streams, "streams")
    _check_transform_output(h_pre, 2, streams.dtype, streams.shape[0], "h_pre")
    resolved_out = _resolve_out_dtype(out_dtype, streams.dtype)
    p = h_pre.float()
    x = streams.float()
    parts = [p[:, i, None] * x[:, i, :] for i in range(HC)]
    return _tree4(*parts).to(resolved_out)


def mhc_apply_post(
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """``new[t, i] = h_post[t, i] * sublayer_out[t] + sum_j h_res[t, i, j] * streams[t, j]``."""
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    resolved_out = _resolve_out_dtype(out_dtype, streams.dtype)
    hr = h_res.float()
    hp = h_post.float()
    res = streams.float()
    out = sublayer_out.float()
    new_streams = []
    for i in range(HC):
        mix = _tree4(*[hr[:, i, j, None] * res[:, j, :] for j in range(HC)])
        new_streams.append(mix + hp[:, i, None] * out)
    return torch.stack(new_streams, dim=1).to(resolved_out)


# --------------------------------------------------------------------------- backward
def mhc_apply_pre_backward(dy: Tensor, h_pre: Tensor, streams: Tensor) -> tuple[Tensor, Tensor]:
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
        [_tree4(*[hr[:, i, j, None] * d[:, i, :] for i in range(HC)]) for j in range(HC)],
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
    alpha_res: Tensor | None = None,
    bias_res: Tensor | None = None,
    matmul_scale_value: float | None = None,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    formula: str = "preview",
) -> Tensor:
    """Gradient wrt ``raw_res`` (FP32) of the 20-step Sinkhorn.

    Supports ``formula="preview"`` (default) and ``formula="482b"``.
    """
    _check_formula(formula)
    _check_sinkhorn_args(iters, eps)
    if formula == "482b":
        _check_v2_raw_res(raw_res, alpha_res, bias_res, matmul_scale_value)
        _check_grad(d_hres, (raw_res.shape[0], HC, HC), "d_hres")
        if raw_res.shape[0] == 0:
            return raw_res.new_empty(raw_res.shape, dtype=torch.float32)
        _, s, steps = _sinkhorn_482b_forward(raw_res, iters, eps)
        g = d_hres.float()
        for kind, m_in, den in reversed(steps):
            prod = g * m_in
            if kind == "col":
                sm = _cols(prod)
                denb = den[:, None, :]
                g = g / denb - sm[:, None, :] / (denb * denb)
            else:
                sm = _rows(prod)
                denb = den[:, :, None]
                g = g / denb - sm[:, :, None] / (denb * denb)
        dot = _rows(g * s)[:, :, None]
        return s * (g - dot)
    if alpha_res is None or bias_res is None or matmul_scale_value is None:
        raise ValueError(
            "formula='preview' requires alpha_res, bias_res and matmul_scale_value"
        )
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_grad(d_hres, (raw_res.shape[0], HC, HC), "d_hres")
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


# --------------------------------------------------------------------------- MAGI-2 482B (RFC #1654 row 11)
def mhc_v2_rmsnorm_proj_with_stats(
    streams: Tensor,
    proj_weight: Tensor,
    bias: Tensor,
    modality_ids: Tensor | None = None,
    *,
    norm_eps: float = V2_NORM_EPS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Weightless FP32 RMSNorm of 4 flattened streams + plain FP32 projection + shared bias.

    Strictly token-invariant: each token's projection uses ``slice_dot`` in fixed order
    with no cross-token reduction. Returns ``(logits [T, 24], rstd [T], y_nobias [T, 24])``.
    """
    t, h, m, w_3d = _check_v2_proj_args(streams, proj_weight, bias, modality_ids, norm_eps)
    if t == 0:
        empty_l = streams.new_empty((0, V2_NUM_LOGITS), dtype=torch.float32)
        return empty_l, streams.new_empty((0,), dtype=torch.float32), empty_l
    k = HC * h
    x = streams.reshape(t, k).float()
    ss = slice_dot(x, x)
    rstd = _c(1.0, ss) / torch.sqrt(ss / _c(float(k), ss) + _c(float(norm_eps), ss))
    normed = x * rstd[:, None]
    y_nobias = torch.empty((t, V2_NUM_LOGITS), dtype=torch.float32, device=streams.device)
    if m == 1:
        y_nobias = slice_dot(normed[:, None, :], w_3d[0][None, :, :])
    else:
        ids = modality_ids.to(torch.long)
        for mod in range(m):
            mask = ids == mod
            if bool(mask.any()):
                y_nobias[mask] = slice_dot(normed[mask, None, :], w_3d[mod][None, :, :])
    logits = y_nobias + bias[None, :]
    return logits, rstd, y_nobias


def mhc_v2_rmsnorm_proj(
    streams: Tensor,
    proj_weight: Tensor,
    bias: Tensor,
    modality_ids: Tensor | None = None,
    *,
    norm_eps: float = V2_NORM_EPS,
) -> Tensor:
    """482B weightless FP32 RMSNorm + plain FP32 projection + shared bias -> ``[T, 24]`` FP32."""
    logits, _, _ = mhc_v2_rmsnorm_proj_with_stats(
        streams, proj_weight, bias, modality_ids, norm_eps=norm_eps
    )
    return logits


def mhc_v2_rmsnorm_proj_backward(
    d_logits: Tensor,
    streams: Tensor,
    proj_weight: Tensor,
    modality_ids: Tensor | None = None,
    *,
    norm_eps: float = V2_NORM_EPS,
    bias: Tensor | None = None,
    rstd: Tensor | None = None,
    y_nobias: Tensor | None = None,
) -> Tensor:
    """Input gradient ``d_streams [T, 4, H]`` (FP32) through 482B RMSNorm + plain FP32 proj."""
    if bias is None:
        bias = proj_weight.new_zeros((V2_NUM_LOGITS,), dtype=torch.float32)
    t, h, m, w_3d = _check_v2_proj_args(streams, proj_weight, bias, modality_ids, norm_eps)
    _check_grad(d_logits, (t, V2_NUM_LOGITS), "d_logits")
    if t == 0:
        return streams.new_empty((0, HC, h), dtype=torch.float32)
    k = HC * h
    x = streams.reshape(t, k).float()
    if rstd is None or y_nobias is None:
        ss = slice_dot(x, x)
        rstd = _c(1.0, ss) / torch.sqrt(ss / _c(float(k), ss) + _c(float(norm_eps), ss))
    g = d_logits.float()
    d_normed = torch.empty((t, k), dtype=torch.float32, device=streams.device)
    if m == 1:
        w = w_3d[0]  # [24, K]
        d_normed = torch.matmul(g, w)
    else:
        ids = modality_ids.to(torch.long)
        for mod in range(m):
            mask = ids == mod
            if bool(mask.any()):
                d_normed[mask] = torch.matmul(g[mask], w_3d[mod])
    if y_nobias is not None:
        # sum_k d_normed[t, k] * x[t, k] == sum_o d_logits[t, o] * y_nobias[t, o] / rstd[t]
        dot_y = (g * y_nobias).sum(dim=-1)
        scale_c = dot_y * (rstd / _c(float(k), rstd))
        d_x = rstd[:, None] * (d_normed - x * scale_c[:, None])
    else:
        mean_dx = (d_normed * x).sum(dim=-1) / _c(float(k), rstd)
        d_x = rstd[:, None] * (d_normed - x * (rstd * rstd * mean_dx)[:, None])
    return d_x.view(t, HC, h)


def mhc_v2_split_weights(
    logits: Tensor,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split ``logits [T, 24]`` FP32 into ``(h_pre, h_post, h_res)`` rounded to ``out_dtype``."""
    t = _check_v2_logits(logits)
    _check_out_dtype(out_dtype)
    _check_sinkhorn_args(iters, eps)
    if t == 0:
        return (
            logits.new_empty((0, HC), dtype=out_dtype),
            logits.new_empty((0, HC), dtype=out_dtype),
            logits.new_empty((0, HC, HC), dtype=out_dtype),
        )
    raw_pre = logits[:, 0:HC]
    raw_post = logits[:, HC : 2 * HC]
    raw_res = logits[:, 2 * HC : V2_NUM_LOGITS].view(t, HC, HC)
    h_pre = _sigmoid(raw_pre).to(out_dtype)
    h_post = (_c(POST_MULT, raw_post) * _sigmoid(raw_post)).to(out_dtype)
    h_res = mhc_res_sinkhorn(raw_res, iters=iters, eps=eps, out_dtype=out_dtype, formula="482b")
    return h_pre, h_post, h_res


def mhc_v2_split_weights_backward(
    d_hpre: Tensor,
    d_hpost: Tensor,
    d_hres: Tensor,
    logits: Tensor,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
) -> Tensor:
    """Gradient wrt ``logits [T, 24]`` FP32 of :func:`mhc_v2_split_weights`."""
    t = _check_v2_logits(logits)
    _check_grad(d_hpre, (t, HC), "d_hpre")
    _check_grad(d_hpost, (t, HC), "d_hpost")
    _check_grad(d_hres, (t, HC, HC), "d_hres")
    _check_sinkhorn_args(iters, eps)
    if t == 0:
        return logits.new_empty((0, V2_NUM_LOGITS), dtype=torch.float32)
    raw_pre = logits[:, 0:HC]
    raw_post = logits[:, HC : 2 * HC]
    raw_res = logits[:, 2 * HC : V2_NUM_LOGITS].view(t, HC, HC)
    sig_pre = _sigmoid(raw_pre)
    sig_post = _sigmoid(raw_post)
    one = _c(1.0, sig_pre)
    d_raw_pre = d_hpre.float() * (sig_pre * (one - sig_pre))
    d_raw_post = d_hpost.float() * (_c(POST_MULT, sig_post) * (sig_post * (one - sig_post)))
    d_raw_res = mhc_res_sinkhorn_backward(
        d_hres, raw_res, iters=iters, eps=eps, formula="482b"
    ).view(t, HC * HC)
    return torch.cat((d_raw_pre, d_raw_post, d_raw_res), dim=-1)


def mhc_v2_pre(
    streams: Tensor,
    proj_weight: Tensor,
    bias: Tensor,
    modality_ids: Tensor | None = None,
    *,
    norm_eps: float = V2_NORM_EPS,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """482B mHC pre stage: RMSNorm + proj + softmax/Sinkhorn + pre-mix.

    Returns ``(branch_in [T, H], h_post [T, 4], h_res [T, 4, 4])`` where ``h_post`` and
    ``h_res`` are rounded to ``streams.dtype`` (BF16 in production) and ``branch_in`` is
    rounded once to ``out_dtype`` (defaults to ``streams.dtype``).
    """
    logits = mhc_v2_rmsnorm_proj(streams, proj_weight, bias, modality_ids, norm_eps=norm_eps)
    h_pre, h_post, h_res = mhc_v2_split_weights(
        logits, iters=iters, eps=eps, out_dtype=streams.dtype
    )
    branch_in = mhc_apply_pre(h_pre, streams, out_dtype=out_dtype)
    return branch_in, h_post, h_res


def mhc_v2_post(
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """482B mHC write-back stage: FP32 mix rounded once to ``out_dtype`` (default stream)."""
    return mhc_apply_post(streams, sublayer_out, h_post, h_res, out_dtype=out_dtype)
