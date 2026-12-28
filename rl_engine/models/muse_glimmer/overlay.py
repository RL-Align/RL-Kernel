# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""res_f1 op of the Muse kernel overlay (``rl_engine.ops.muse_overlay``; opt-in, same bytes).

With ``RL_KERNEL_MUSE_OVERLAY=1`` selecting ``res_f1`` (path ``no_grad``), the residual + F1 norm
after o_proj / down runs the res_f1 consumer kernel on the reference BF16 projection output; its
bytes are ``fused_add_norm_fwd_kernel``'s (CudaFusedAddNormOp, the reference [F1]). Where its
scope ends (autograd, other dtypes / widths, other backends) the call runs the reference kernel.
The switch, readback and fail-closed checks are ``rl_engine.ops.muse_overlay``'s.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import sm100_build
from rl_engine.ops import muse_overlay
from rl_engine.ops.norm.fused_add_norm import fused_add_norm as _reference_fused_add_norm

# ---------------------------------------------------------------------------------------------
# res_f1: residual + F1 norm on the BF16 o_proj / down output


def _res_f1_eligible(hidden: Tensor, residual: Tensor, post_w: Tensor, pre_w: Tensor) -> bool:
    """Inside the res_f1 consumer's scope, where its bytes are the reference kernel's."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (hidden, residual, post_w, pre_w)
    ):
        return False  # the consumer has no backward: autograd forwards keep CudaFusedAddNormOp
    if hidden.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return False
    if post_w.dtype != pre_w.dtype or post_w.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return False
    if hidden.shape != residual.shape or hidden.dim() < 1:
        return False
    width = hidden.shape[-1]
    if not (6144 < width <= 6656 and width % 8 == 0):
        return False
    tensors = (hidden, residual, post_w, pre_w)
    if not all(t.is_cuda and t.device == hidden.device for t in tensors):
        return False
    if any(w.dim() != 1 or w.shape[0] != width for w in (post_w, pre_w)):
        return False
    return torch.cuda.get_device_capability(hidden.device)[0] == (10 if sm100_build() else 9)


def _require_res_f1_kernel() -> None:
    from rl_engine.backends.extension import _C

    muse_overlay.require("res_f1", _C)


def _aligned16(t: Tensor) -> bool:
    return t.data_ptr() % 16 == 0


def fused_add_norm(
    hidden: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    pre_weight: Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    backend: str,
) -> tuple[Tensor, Tensor]:
    """``rl_engine.ops.norm.fused_add_norm`` with the res_f1 overlay (same bytes)."""
    if (
        backend == "cuda"
        and muse_overlay.active("res_f1", "no_grad")
        and _res_f1_eligible(hidden, residual, post_weight, pre_weight)
    ):
        _require_res_f1_kernel()
        width = hidden.shape[-1]
        h2 = hidden.reshape(-1, width).contiguous()
        r2 = residual.reshape(-1, width).contiguous()
        if _aligned16(h2) and _aligned16(r2):
            res_out, pre_out = _res_f1_call(h2, r2, post_weight, pre_weight, post_eps, pre_eps)
            muse_overlay.note_ran("res_f1", "no_grad")
            return res_out.view(residual.shape), pre_out.view(residual.shape)
    return _reference_fused_add_norm(
        hidden,
        residual,
        post_weight,
        pre_weight,
        post_eps=post_eps,
        pre_eps=pre_eps,
        backend=backend,
    )


def _res_f1_call(
    h2: Tensor, r2: Tensor, post_w: Tensor, pre_w: Tensor, post_eps: float, pre_eps: float
) -> tuple[Tensor, Tensor]:
    from rl_engine.backends.cuda.gemm.seg8_res_f1 import res_f1_kernel

    res_out, pre_out = res_f1_kernel()(
        [h2], r2, post_w.contiguous(), pre_w.contiguous(), float(post_eps), float(pre_eps)
    )
    return res_out, pre_out


__all__ = ["fused_add_norm"]
