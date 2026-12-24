# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kernel-loop overlay of the Muse Glimmer L1 model (opt-in, byte-identical to the reference).

Switch (read once per process, at the first dispatch):

* ``RL_KERNEL_MUSE_OVERLAY=1`` turns the overlay on. Unset / anything else = the exact reference
  (bundle0) behaviour: no overlay code runs and no overlay kernel id is reported.
* ``RL_KERNEL_MUSE_OVERLAY_OPS=<comma list>`` selects the ops (default: every integrated op, see
  :data:`INTEGRATED`); an op left out runs the reference kernel. Unknown names raise.

An overlay op only replaces a reference kernel whose bytes it reproduces bit for bit; where its
scope ends (autograd, other dtypes / widths, other backends) the call runs the reference kernel.
An overlay that is switched on but whose kernel is not compiled into ``rl_engine._C`` raises
(no silent fallback).

Readback: :func:`kernel_ids` (appended to ``MuseModel.kernel_ids``, i.e. to every
``rlk.muse.forward_evidence.v1`` record) names each selected op with its pinned kernel-loop
commit and kernel symbol; it depends only on the switch, so the trainer and rollout sides of one
run report the same set. :func:`readback` lists the ops that actually ran in this process (with
call counts); the first run of each op also logs its kernel id once per process.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

import torch
from torch import Tensor

from rl_engine.ops.norm.fused_add_norm import fused_add_norm as _reference_fused_add_norm

ENV = "RL_KERNEL_MUSE_OVERLAY"
ENV_OPS = "RL_KERNEL_MUSE_OVERLAY_OPS"

# op -> (kernel-loop commit the op's code was taken from, kernel symbol, scope)
INTEGRATED: dict[str, tuple[str, str, str]] = {
    # o_proj / down + residual + F1 norm: the res_f1 consumer kernel (kernel loop res_f1,
    # verified 6e10bd8e, S2 verifier gate ready/res_f1/s1.5) on the reference BF16 projection
    # output (fixed_leaf_linear + LoRA delta, unchanged). P = 0 input = BF16 hidden: bytes ==
    # fused_add_norm_fwd_kernel (CudaFusedAddNormOp), the reference [F1].
    "res_f1": (
        "6e10bd8efa7374ea62a0ef99cefe14a4c1ccb94f",
        "rl_engine._C.seg8_res_f1_persist_sm90:seg8_res_f1_persist_kernel<P=0>",
        "no_grad,cuda,bf16",
    ),
}

_log = logging.getLogger(__name__)
_selected: frozenset[str] | None = None
_ran: dict[str, int] = {}


def _parse() -> frozenset[str]:
    if os.environ.get(ENV, "") != "1":
        return frozenset()
    raw = os.environ.get(ENV_OPS)
    if raw is None or not raw.strip():
        return frozenset(INTEGRATED)
    ops = {s.strip() for s in raw.split(",") if s.strip()}
    unknown = sorted(ops - set(INTEGRATED))
    if unknown:
        raise ValueError(f"{ENV_OPS}: unknown overlay ops {unknown}; integrated: {sorted(INTEGRATED)}")
    return frozenset(ops)


def selected() -> frozenset[str]:
    """The overlay ops switched on in this process (empty = reference behaviour)."""
    global _selected
    if _selected is None:
        _selected = _parse()
    return _selected


def _reset_for_tests() -> None:
    global _selected
    _selected = None
    _ran.clear()


def kernel_id(op: str) -> str:
    commit, symbol, scope = INTEGRATED[op]
    return f"muse_glimmer.overlay.{op}@{commit[:12]}:{symbol}[{scope}]"


def kernel_ids() -> tuple[str, ...]:
    """Overlay kernel ids for the forward-evidence readback (sorted; empty when off)."""
    return tuple(kernel_id(op) for op in sorted(selected()))


def readback() -> dict[str, Any]:
    """Process-level overlay readback: switch state and the ops that actually ran."""
    return dict(
        enabled=bool(selected()),
        selected=sorted(selected()),
        kernel_ids=list(kernel_ids()),
        ran={kernel_id(op): n for op, n in sorted(_ran.items())},
    )


def _mark(op: str) -> None:
    n = _ran.get(op, 0)
    _ran[op] = n + 1
    if n == 0:
        msg = f"[rlk-overlay] pid={os.getpid()} active {kernel_id(op)}"
        _log.warning(msg)
        print(msg, file=sys.stderr, flush=True)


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
    if torch.cuda.get_device_capability(hidden.device)[0] != 9:
        return False
    return True


def _require_res_f1_kernel() -> None:
    from rl_engine.backends.cuda.gemm.seg8_res_f1 import seg8_res_f1_sm90_available

    if not seg8_res_f1_sm90_available():
        raise RuntimeError(
            f"{ENV}=1 selects overlay op res_f1, but rl_engine._C has no "
            "seg8_res_f1_persist_sm90 (build with KERNEL_ALIGN_DET_GEMM_SM90=1), or drop "
            f"res_f1 from {ENV_OPS}"
        )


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
        "res_f1" in selected()
        and backend == "cuda"
        and _res_f1_eligible(hidden, residual, post_weight, pre_weight)
    ):
        _require_res_f1_kernel()
        width = hidden.shape[-1]
        h2 = hidden.reshape(-1, width).contiguous()
        r2 = residual.reshape(-1, width).contiguous()
        if _aligned16(h2) and _aligned16(r2):
            res_out, pre_out = _res_f1_call(h2, r2, post_weight, pre_weight, post_eps, pre_eps)
            _mark("res_f1")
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
    from rl_engine.backends.extension import _C

    res_out, pre_out = _C.seg8_res_f1_persist_sm90(
        [h2], r2, post_w.contiguous(), pre_w.contiguous(), float(post_eps), float(pre_eps)
    )
    return res_out, pre_out


__all__ = [
    "ENV",
    "ENV_OPS",
    "INTEGRATED",
    "fused_add_norm",
    "kernel_id",
    "kernel_ids",
    "readback",
    "selected",
]
