# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Every strict Vidu S3 kernel in one :class:`Kernels` set (RFC #1015).

The streaming driver runs the eager golden block with the operators in ``Kernels``
replaced. :func:`strict_kernels` fills all of them:

======================  ====================================================
QKV, projections        ``dense_mlp.strict_linear`` (row 17/20 GEMM)
patch / audio embed,    ``embed_head`` (row 24)
velocity head
sandwich / affine norm  ``sandwich_norm.rms_norm`` (row 16)
Q/K norm + RoPE         ``qk_norm_rope`` (row 09), byte-equal to the golden
phase tables            ``avatar_phase_tables`` (row 10), byte-equal to the golden
attention               ``JointAttention`` on the strict FA4 core (rows 11/12)
dense MLPs              ``dense_mlp`` (row 17)
MoE                     ``moe_strict`` (rows 18-20)
======================  ====================================================

GEMMs and attention are not byte-equal to cuBLAS or the eager golden, so a strict
rollout is compared with a strict replay, never with a golden one.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.joint_attention import BatchPlacement, JointAttention
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import Kernels
from rl_engine.reference.vidu_s3.rope import RotaryPhases


def _norm(cfg: ViduS3Config, x: Tensor, weight: Tensor | None) -> Tensor:
    from rl_engine.backends.cuda.vidu_s3 import sandwich_norm as sn

    fp32_weight = cfg.numerics.rmsnorm_weight_in_fp32
    if weight is None:
        return sn.rms_norm(x, order=sn.order_for(fp32_weight))
    if fp32_weight:
        return ops.rms_norm(x, weight, eps=cfg.rms_norm_eps, weight_in_fp32=True)
    return sn.rms_norm(x, order="pro") * weight


def _embed(cfg: ViduS3Config, x: Tensor, weight: Tensor, bias: Tensor, norm_weight: Tensor):
    from rl_engine.backends.cuda.vidu_s3 import embed_head
    from rl_engine.backends.cuda.vidu_s3.sandwich_norm import order_for

    order = order_for(cfg.numerics.rmsnorm_weight_in_fp32)
    return embed_head.embed(x, weight, bias, norm_weight, order=order)


def _velocity_head(
    cfg: ViduS3Config, x: Tensor, table: Tensor, step: int, weight: Tensor, bias: Tensor
) -> Tensor:
    from rl_engine.backends.cuda.vidu_s3 import embed_head

    return embed_head.velocity_head(x, table, step, weight, bias)


def with_embed_head(k: Kernels) -> Kernels:
    """``k`` with the strict embeds and velocity head; they take all four backbones."""
    return replace(k, embed=_embed, velocity_head=_velocity_head)


def _qk_norm_rope(
    cfg: ViduS3Config, x: Tensor, norm: Tensor | None, phases: RotaryPhases, identity: Tensor | None
) -> Tensor:
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    row = identity if identity is not None and identity.ndim == 1 else None
    y = qk_norm_rope(
        x,
        norm,
        phases,
        weight_in_fp32=cfg.numerics.rmsnorm_weight_in_fp32,
        normalize=norm is not None,
        r_embed=row,
        fused=cfg.numerics.rope_fused,
    )
    return y if identity is None or row is not None else y + identity


def _moe(
    x: Tensor, proj: Tensor, gate: Tensor, expert_bias: Tensor, fc1: Tensor, fc2: Tensor, top_k: int
) -> tuple[Tensor, ops.Routing]:
    from rl_engine.models.vidu_s3.moe import MoEWeights, moe_strict

    y, prov = moe_strict(x, MoEWeights(proj, gate, expert_bias, fc1, fc2, top_k))
    assert prov.logits is not None
    return y, ops.Routing(prov.weights, prov.ids, prov.logits, prov.margin)


def strict_kernels(
    cfg: ViduS3Config, *, replay: bool = False, placement: BatchPlacement | None = None
) -> Kernels:
    """The full strict set of a backbone; ``replay`` detaches the frozen segments.

    Editing takes its phase tables from the reference (elementwise functions of the position),
    because the ``positions`` hook only has the Avatar signature.
    """
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm
    from rl_engine.backends.cuda.vidu_s3.rope_tables import apply_rotary, avatar_phase_tables

    kernels = Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend="fa4", self_replay=replay, placement=placement
        ),
        rotary=apply_rotary,
        linear=dm.strict_linear,
        norm=_norm,
        qk_norm_rope=_qk_norm_rope,
        gelu_mlp=partial(dm.gelu_mlp, gemm="tma"),
        swiglu_mlp=partial(dm.swiglu_mlp, gemm="tma"),
        moe=_moe,
        positions=avatar_phase_tables if cfg.is_avatar else None,
    )
    return with_embed_head(kernels)


def packed_kernels(k: Kernels, before: int, after: int) -> Kernels:
    """``k`` with every call's rows placed between random decoy rows, for invariance gates.

    The outputs and input gradients must not change. Attention mixes its rows' KV, so it
    is varied by :class:`~.joint_attention.BatchPlacement` instead. A weight gradient sums
    over the rows, and its chunking follows their number, so it may change in the last bits.
    """
    hooks = (k.linear, k.norm, k.qk_norm_rope, k.gelu_mlp, k.swiglu_mlp, k.moe)
    if None in (*hooks, k.embed, k.velocity_head):
        raise ValueError("packed_kernels needs a set with every row-wise hook filled")

    linear: Any = k.linear
    norm: Any = k.norm
    qk_norm_rope: Any = k.qk_norm_rope
    gelu_mlp: Any = k.gelu_mlp
    swiglu_mlp: Any = k.swiglu_mlp
    inner_moe: Any = k.moe
    embed: Any = k.embed
    velocity_head: Any = k.velocity_head

    def pad(x: Tensor) -> Tensor:
        g = torch.Generator(device=x.device).manual_seed(0)
        rows = [
            torch.randn((n, *x.shape[1:]), generator=g, device=x.device).to(x.dtype)
            for n in (before, after)
        ]
        return torch.cat([rows[0], x, rows[1]])

    def cut(y: Tensor) -> Tensor:
        return y[before : len(y) - after]

    def qk(cfg, x, weight, phases, identity):
        cos, sin = (pad(t) if len(t) == len(x) else t for t in (phases.cos, phases.sin))
        if identity is not None and identity.ndim == 3:
            identity = pad(identity)
        return cut(
            qk_norm_rope(cfg, pad(x), weight, RotaryPhases(cos, sin, phases.widths), identity)
        )

    def moe(x, *rest):
        y, r = inner_moe(pad(x), *rest)
        return cut(y), ops.Routing(*(None if t is None else cut(t) for t in r))

    return replace(
        k,
        linear=lambda x, w, b=None: cut(linear(pad(x), w, b)),
        norm=lambda cfg, x, w: cut(norm(cfg, pad(x), w)),
        qk_norm_rope=qk,
        gelu_mlp=lambda x, a, b: cut(gelu_mlp(pad(x), a, b)),
        swiglu_mlp=lambda x, a, b: cut(swiglu_mlp(pad(x), a, b)),
        moe=moe,
        embed=lambda cfg, x, *rest: cut(embed(cfg, pad(x), *rest)),
        velocity_head=lambda cfg, x, *rest: cut(velocity_head(cfg, pad(x), *rest)),
    )
