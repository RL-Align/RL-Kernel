# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in fused q|k|v|gate projection + F2 (qk-norm, q scale, RoPE) on ``seg8_fp32_sm90.v1``.

``seg8_qkvg_f2(h, w, positions, cos, sin, is_local=..., q_heads=..., kv_heads=...)`` returns the
attention inputs of one Muse Glimmer layer from one launch (plus a small combine kernel on some
schedules): ``w`` is the row concatenation q | k | v | gate. No new arithmetic: the bytes equal
``seg8_linear`` of each projection followed by ``qknorm_scaled_rope_forward`` (F2) on q and k, on
every schedule (``docs/contracts/seg8-qkvg-f2.md``). SM90 only; forward only (fails closed under
autograd). Local positions are bounds-checked on the device, so the call is CUDA-graph capturable.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from rl_engine.ops.gemm.seg8_linear import _no_autograd


class Seg8QKVGF2(NamedTuple):
    query: torch.Tensor  # [M, Hq, 128], normalized, * 3.87, RoPE (local)
    key: torch.Tensor  # [M, Hk, 128], normalized, RoPE (local)
    value: torch.Tensor  # [M, Hk, 128]
    gate: torch.Tensor  # [M, Hq * 128] attention output gate projection


def seg8_qkvg_f2(
    h: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    *,
    is_local: bool,
    q_heads: int,
    kv_heads: int,
) -> Seg8QKVGF2:
    """Fused projection + F2 for BF16 ``h [M, K]`` and ``weight [2 (Hq + Hk) 128, K]``.

    Local layers need ``positions`` int64 [M] and a verified shared RoPE table pair
    (``build_shared_rope_table`` / ``load_shared_rope_table``); global layers ignore them.
    """

    if not isinstance(is_local, bool):
        raise ValueError("is_local must be bool")
    _no_autograd(h, weight)
    if is_local:
        if positions is None or positions.dtype != torch.int64 or positions.shape != (h.shape[0],):
            raise ValueError("local positions must be int64 [M]")
        if positions.device != h.device or not positions.is_contiguous():
            raise ValueError("positions must be contiguous on the input device")
        if cos is None or sin is None:
            raise ValueError("local layers require cosine and sine tables")
        from rl_engine.ops.rope.rope_table import table_identity

        table_identity(cos, sin)
        if cos.device != h.device or sin.device != h.device:
            raise ValueError("tables must be on the input device")
    else:
        positions = cos = sin = None

    from rl_engine.backends.cuda.gemm.seg8_qkvg_f2 import seg8_qkvg_f2_forward

    return Seg8QKVGF2(
        *seg8_qkvg_f2_forward(
            h, weight, positions, cos, sin, is_local=is_local, q_heads=q_heads, kv_heads=kv_heads
        )
    )


__all__ = ["Seg8QKVGF2", "seg8_qkvg_f2"]
