# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bounded-scratch SM90 backward of the Muse soft-capped LM-head selected log-prob.

Same bytes as the reference backward (``chunked_softcap_linear_logp_backward``: one 16384-column
vocabulary tile at a time, the shared Triton GEMM per 256-row block, FP32 ``gh += dx @ W_t`` in
tile order, FP32 ``dw += dx^T @ x`` in 256-row block order, one BF16 cast each), with scratch
that does not grow with the token count:

* dHidden pass, rows outermost: for each row chunk (``DH_ROWS``) and each vocabulary tile, the
  projection is recomputed on the forward's TMA + WGMMA engine
  (``_C.softcap_projection_wgmma_sm90``: the forward's FP32 chain and BF16 projection store),
  then ``_C.softcap_z_bf16``, the fused target-excluded dz / VJP ``_C.softcap_dz_vjp_bf16`` and
  ``_C.softcap_dh_wgmma_sm90`` (one K-ascending chain per tile, FP32 ``+0 + p_0 + p_1 ...``
  carry for the chunk's rows only, BF16 store on the last tile). Rows are independent in
  every step, so the row chunking does not change any element's arithmetic.
* dW pass, vocabulary outermost: for each vocabulary slice (``DW_COLS`` columns) the 256-row
  block fold of ``_C.softcap_dw_wgmma_sm90`` runs over row chunks of ``DW_ROWS`` (a multiple of
  256) and continues through an FP32 carry [slice, D] (``carry_in`` / ``final_store``): the
  single call's adds in the same order. Vocabulary columns are independent in every step.
* With at most ``DH_ROWS`` rows both gradients come from one pass (no carry, no second
  projection recompute).

Peak scratch (D = 6656): dHidden pass DH_ROWS x (4 D + 6 x 16384) bytes = 183 MiB (FP32 gh
rows + BF16 projection, softcap and dx blocks), dW pass DW_COLS x 4 D + 6 x DW_ROWS x DW_COLS
bytes = 200 MiB (FP32 carry + the three BF16 blocks), whatever the token count (plus the [N]
row vectors, 20 bytes per row). A ``KERNEL_ALIGN_SM100=1`` build runs the SM100 engine kernels
(``_C.softcap_{projection,dh,dw}_sm100``) in the same passes. The outputs (grad_hidden [N, D], grad_weight [V, D], BF16) are not
scratch. Nothing is cached by the forward. No host synchronisation.
"""

from __future__ import annotations

from typing import Optional

import torch

from rl_engine.backends.extension import sm100_build

ROW_TILE = 256  # the reference's dW row block
VOCAB_TILE = 1 << 14  # the reference's vocabulary tile (dHidden chain length)

DH_ROWS = 1536  # rows per dHidden chunk (any count: rows are independent)
DW_COLS = 4096  # vocabulary columns per dW carry slice (any count: columns are independent)
DW_ROWS = 4096  # rows per dW chunk (a multiple of ROW_TILE: the fold splits at block edges)
assert DW_ROWS % ROW_TILE == 0

# The engine kernels of this _C build; z and the dz / VJP are architecture-independent.
_PROJECTION, _DH, _DW = (
    ("softcap_projection_sm100", "softcap_dh_sm100", "softcap_dw_sm100")
    if sm100_build()
    else ("softcap_projection_wgmma_sm90", "softcap_dh_wgmma_sm90", "softcap_dw_wgmma_sm90")
)
_SYMBOLS = (_PROJECTION, "softcap_z_bf16", "softcap_dz_vjp_bf16", _DH, _DW)
# Every [rows, columns] block of this backward stays far below int32 element offsets.
_INT32 = 1 << 31


def _ext():
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return None
    if not _EXT_AVAILABLE or not all(hasattr(_C, name) for name in _SYMBOLS):
        return None
    return _C


def bounded_backward_applies(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    hidden_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> bool:
    """True when this backward covers the call: the CUDA architecture of the _C build, BF16, bias-free, D % 32 == 0,
    contiguous 16-byte-aligned operands and an extension that has the five kernels."""
    if bias is not None or torch.version.hip:
        return False
    if not (hidden_2d.is_cuda and weight.is_cuda and hidden_2d.device == weight.device):
        return False
    if hidden_2d.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if hidden_dtype != torch.bfloat16 or weight_dtype != torch.bfloat16:
        return False
    if hidden_2d.dim() != 2 or weight.dim() != 2 or hidden_2d.size(1) != weight.size(1):
        return False
    d = hidden_2d.size(1)
    if d == 0 or d % 32 or weight.size(0) == 0:
        return False
    if not (hidden_2d.is_contiguous() and weight.is_contiguous()):
        return False
    if hidden_2d.data_ptr() % 16 or weight.data_ptr() % 16:
        return False
    if torch.cuda.get_device_capability(hidden_2d.device)[0] != (10 if sm100_build() else 9):
        return False
    return _ext() is not None


def _pitch(cols: int) -> int:
    return -(-cols // 8) * 8


def _tile_dx(C, x_rows, w_tile, proj, dx, rows, v0, lse, grad, target, target_grad, mult, cap):
    """dx [rows, w] (BF16) of one [row chunk, vocabulary slice] block, written into ``dx``."""
    getattr(C, _PROJECTION)(x_rows, w_tile, proj)
    z = C.softcap_z_bf16(proj, mult, cap)
    C.softcap_dz_vjp_bf16(proj, z, lse, grad, target, target_grad, v0, mult, cap, dx)
    del z


def bounded_softcap_backward_sm90(
    grad_logp: torch.Tensor,
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    target_1d: torch.Tensor,
    lse: torch.Tensor,
    *,
    selected_logp: torch.Tensor,
    cap: float,
    multiplier: float,
    lead_shape,
    compute_grad_hidden: bool = True,
    compute_grad_weight: bool = True,
):
    """``(grad_hidden, grad_weight)`` (BF16 or None) with the reference backward's bytes."""
    C = _ext()
    n, d = hidden_2d.shape
    vocab = weight.size(0)
    if n == 0:
        gh = hidden_2d.new_zeros(tuple(lead_shape) + (d,)) if compute_grad_hidden else None
        gw = torch.zeros_like(weight) if compute_grad_weight else None
        return gh, gw
    if lse.numel() != n or grad_logp.numel() != n or selected_logp.numel() != n:
        raise ValueError("grad_logp, lse and selected_logp must have one value per row")
    mult, cap = float(multiplier), float(cap)
    dev = hidden_2d.device
    grad = grad_logp.reshape(-1).to(device=dev, dtype=torch.float32).contiguous()
    lp = lse.reshape(-1).to(device=dev, dtype=torch.float32).contiguous()
    tp = target_1d.reshape(-1).to(device=dev, dtype=torch.long).contiguous()
    tg = (-torch.expm1(selected_logp.reshape(-1).to(device=dev, dtype=torch.float32))).contiguous()
    x = hidden_2d
    tiles = [(v0, min(v0 + VOCAB_TILE, vocab)) for v0 in range(0, vocab, VOCAB_TILE)]
    tile_w = tiles[0][1] - tiles[0][0]

    gh_out = torch.empty((n, d), device=dev, dtype=torch.bfloat16) if compute_grad_hidden else None
    gw = torch.empty_like(weight) if compute_grad_weight else None
    unused = x.new_empty(0, dtype=torch.float32)

    with torch.cuda.device(dev):
        fused = n <= DH_ROWS
        if compute_grad_hidden or fused:
            rows_max = min(n, DH_ROWS)
            assert rows_max * max(tile_w, d) < _INT32
            proj_flat = torch.empty(rows_max * tile_w, device=dev, dtype=torch.bfloat16)
            dx_buf = torch.empty((rows_max, _pitch(tile_w)), device=dev, dtype=torch.bfloat16)
            gh = (
                torch.empty((rows_max, d), device=dev, dtype=torch.float32)
                if compute_grad_hidden and len(tiles) > 1
                else None
            )
            for r0 in range(0, n, rows_max):
                r1 = min(r0 + rows_max, n)
                rows = r1 - r0
                for i, (v0, v1) in enumerate(tiles):
                    w = v1 - v0
                    wt = weight[v0:v1]
                    proj = proj_flat[: rows * w].view(rows, w)
                    dx = dx_buf[:rows, :w]
                    _tile_dx(
                        C, x[r0:r1], wt, proj, dx, rows, v0,
                        lp[r0:r1], grad[r0:r1], tp[r0:r1], tg[r0:r1], mult, cap,
                    )
                    if compute_grad_hidden:
                        last = i == len(tiles) - 1
                        getattr(C, _DH)(
                            dx,
                            wt,
                            gh[:rows] if gh is not None else unused,
                            gh_out[r0:r1] if last else unused,
                            i == 0,
                            last,
                        )
                    if fused and compute_grad_weight:
                        # All n rows are in this chunk: the single-call 256-row block fold.
                        getattr(C, _DW)(dx, x, gw[v0:v1], n)
            # Release the pass's blocks (the loop's views too) before the dW pass allocates.
            del proj, dx, proj_flat, dx_buf, gh
        if compute_grad_weight and not fused:
            cols_max = min(vocab, DW_COLS)
            rows_max = min(n, DW_ROWS)
            assert rows_max * max(cols_max, d) < _INT32
            proj_flat = torch.empty(rows_max * cols_max, device=dev, dtype=torch.bfloat16)
            dx_buf = torch.empty((rows_max, _pitch(cols_max)), device=dev, dtype=torch.bfloat16)
            carry = torch.empty((cols_max, d), device=dev, dtype=torch.float32)
            for v0 in range(0, vocab, cols_max):
                v1 = min(v0 + cols_max, vocab)
                w = v1 - v0
                wt = weight[v0:v1]
                for r0 in range(0, n, rows_max):
                    r1 = min(r0 + rows_max, n)
                    rows = r1 - r0
                    proj = proj_flat[: rows * w].view(rows, w)
                    dx = dx_buf[:rows, :w]
                    _tile_dx(
                        C, x[r0:r1], wt, proj, dx, rows, v0,
                        lp[r0:r1], grad[r0:r1], tp[r0:r1], tg[r0:r1], mult, cap,
                    )
                    getattr(C, _DW)(dx, x[r0:r1], gw[v0:v1], rows, carry[:w], r0 > 0, r1 == n)
            del proj, dx, proj_flat, dx_buf, carry
    if gh_out is not None:
        gh_out = gh_out.reshape(tuple(lead_shape) + (d,))
    return gh_out, gw


__all__ = [
    "DH_ROWS",
    "DW_COLS",
    "DW_ROWS",
    "bounded_backward_applies",
    "bounded_softcap_backward_sm90",
]
