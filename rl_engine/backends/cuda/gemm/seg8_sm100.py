# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SM100 (Blackwell) backend of the seg8 family: contracts ``seg8_fp32_sm100.v1`` and
``seg8_lora_fp32_sm100.v1`` (``docs/contracts/seg8-fp32-sm100.md``).

``rl_engine._C`` is built for one architecture. In a ``KERNEL_ALIGN_SM100=1`` build
(``rl_engine.backends.extension.sm100_build``) every seg8 entry point (``seg8_gemm``, ``seg8gu_gemm``, ``seg8_lora``,
``seg8_qkvg_f2``, ``seg8_gateup_swiglu``, ``seg8_res_f1``) dispatches here; any other build keeps
the SM90 path, which refuses non-SM90 devices. There is no fallback in either direction.

Kernels: ``csrc/cuda/gemm/seg8_*_sm100.cu`` on one TMA + ``tcgen05`` template (``seg8_sm100.cuh``).
The kernels choose the schedule (segments per CTA, cluster size) from the static shape; no schedule
changes a byte. The launches check device, dtype, layout and shapes; no call synchronises with the
host.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators import seg8_gemm as structure
from rl_engine.contracts.operators import seg8_lora as lora_structure
from rl_engine.contracts.operators import seg8_sm100 as contract


@contextmanager
def constant_weights() -> Iterator[None]:
    """The caller promises that no weight or adapter operand is written while the kernels launched
    inside run, and that an ordinary (not programmatically dependent) kernel starts the scope: a
    decode GEMM then reads its first weight tiles before the previous kernel is done. Same bytes."""

    saved = _C.seg8_sm100_constant_weights(True)
    try:
        yield
    finally:
        _C.seg8_sm100_constant_weights(saved)


def _schedule(schedule: int | str, segments: int) -> int:
    """``per_cta`` of the kernel: 0 lets it choose."""

    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        return 0
    per_cta = int(schedule)
    if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
        raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    return per_cta


def gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    a_mn: bool = False,
    b_mn: bool = False,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
    scale: float = 1.0,
    k_total: int = 0,
) -> torch.Tensor:
    """``op(a) @ op(w).T`` ``[M, N]``: ``a`` is ``[M, K]`` (``a_mn``: stored ``[K, M]``), ``w`` is
    ``[N, K]`` (``b_mn``: stored ``[K, N]``). ``scale`` multiplies the FP32 root before the
    rounding; ``k_total`` > K cuts the segments over zero-filled rows ``[K, k_total)``."""

    return _C.seg8_gemm_sm100(
        a,
        w,
        segments,
        bool(out_fp32),
        bool(a_mn),
        bool(b_mn),
        float(scale),
        False,
        int(k_total),
        _schedule(schedule, segments),
    )


def gemm_lanes(a, w, *, lanes, seg_per_lane, combine, a_mn=False):
    """The lane roots of ``seg8gu_gemm.seg8_gemm_mn_lanes`` (``w`` stored ``[K, N]``): one launch
    per K block; ``combine`` returns ``bf16(root_0 + root_1)``."""

    k = w.size(0)
    step = k // lanes
    roots = []
    for i in range(lanes):
        block = slice(i * step, (i + 1) * step)
        roots.append(
            gemm(
                a[block] if a_mn else a[:, block],
                w[block],
                a_mn=a_mn,
                b_mn=True,
                segments=seg_per_lane,
                out_fp32=True,
            )
        )
    if combine:
        return roots[0].add_(roots[1]).to(torch.bfloat16)
    return torch.stack(roots)


def qkvg_f2_forward(h, w, positions, cos, sin, *, is_local, q_heads, kv_heads):
    return tuple(
        _C.seg8_qkvg_f2_sm100(
            h, w, positions, cos, sin, bool(is_local), int(q_heads), int(kv_heads)
        )
    )


def gateup_swiglu_forward(x2d, w_gu, *, train, schedule: int | str = "auto"):
    """``[s]`` or ``[s, gu]``: the gate/up GEMM with the F5 SwiGLU epilogue."""

    return _C.seg8_gateup_swiglu_sm100(
        x2d, w_gu, bool(train), _schedule(schedule, contract.SEGMENTS)
    )


class LoraPrep:
    """Weight-derived operands of one adapted projection. The kernels read the base weight in place
    in both directions, so only the block-diagonal ``Bbd^T`` of a sliced dX is a new tensor."""

    def __init__(self, w, a, b, slices, backward, forward):
        name = contract.LORA_CONTRACT_VERSION
        n, k = w.shape
        u = a.size(0)
        if slices < 1 or u % slices or n % slices:
            raise ValueError(f"{name}: slices must divide N and A rows")
        r, ns = u // slices, n // slices
        if b.shape != (n, r) or a.size(1) != k:
            raise ValueError(f"{name}: A [slices*r, K], B [N, r] expected")
        if u > lora_structure.MAX_SMALL_OPERAND or r not in (32, 64):
            raise ValueError(f"{name}: rank 32 or 64, slices * rank <= 64")
        if slices > 1 and ns % contract.TILE_N:
            raise ValueError(f"{name}: slice width {ns} must be a multiple of {contract.TILE_N}")
        if not (forward or backward):
            raise ValueError(f"{name}: a prep needs forward or backward operands")
        self.n, self.k, self.u, self.r, self.ns, self.slices = n, k, u, r, ns, slices
        self.forward, self.backward = bool(forward), bool(backward)
        self.w, self.a, self.b = w.contiguous(), a.contiguous(), b.contiguous()
        self.bbd = None  # [N, U] block-diagonal B (dX of a sliced call)
        if backward and slices > 1:
            self.bbd = b.new_zeros(n, u)
            for i in range(slices):
                self.bbd[i * ns : (i + 1) * ns, i * r : (i + 1) * r] = b[i * ns : (i + 1) * ns]


def lora_forward(x, s, p: LoraPrep, *, segments, write_u=False):
    """``(y, u)``: ``u = bf16(R(x, A))``, then one launch ``y = bf16(root + fl32(s * l))``."""

    if not p.forward:
        raise ValueError(
            f"{contract.LORA_CONTRACT_VERSION}: this prep holds backward operands only"
        )
    structure.check_reduced_dim(p.k, segments)
    u = gemm(x, p.a, segments=segments)
    y = _C.seg8_lora_sm100(x, p.w, segments, False, u, p.b, False, p.slices, float(s))
    return y, (u if write_u else None)


def lora_dx(g, s, p: LoraPrep, *, segments):
    """``(dX, v)``: ``v = bf16(fl32(s * R(g, Bbd^T)))``, ``dX = bf16(root + R(v, A^T, 1))``."""

    if not p.backward:
        raise ValueError(f"{contract.LORA_CONTRACT_VERSION}: this prep holds forward operands only")
    structure.check_reduced_dim(p.n, segments)
    v = gemm(g, p.b if p.bbd is None else p.bbd, b_mn=True, segments=segments, scale=s)
    dx = _C.seg8_lora_sm100(g, p.w, segments, True, v, p.a, True, 1, 1.0)
    return dx, v


def lora_grads(x, g, u, v, s, p: LoraPrep, *, pad_to: int | None = None):
    """``(dA, dB)``: token reductions over 8 segments of the zero-padded token count."""

    m = x.size(0)
    total = m if pad_to is None else int(pad_to)
    if total < m or total % lora_structure.TOKEN_MULTIPLE:
        raise ValueError(f"{contract.LORA_CONTRACT_VERSION}: pad_to {total} for {m} tokens")

    def tokens(p_, q_, scale=1.0):
        return gemm(p_, q_, a_mn=True, b_mn=True, scale=scale, k_total=total)

    db = tokens(g, u, s)  # [N, U]; the slices keep their diagonal blocks
    if p.slices > 1:
        db = torch.cat(
            [db[i * p.ns : (i + 1) * p.ns, i * p.r : (i + 1) * p.r] for i in range(p.slices)],
            0,
        )
    return tokens(v, x), db


__all__ = [
    "LoraPrep",
    "gateup_swiglu_forward",
    "gemm",
    "gemm_lanes",
    "lora_dx",
    "lora_forward",
    "lora_grads",
    "qkvg_f2_forward",
]
