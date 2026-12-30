# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden Vidu S3 Avatar blocks (RFC #1015, Phase A/B fixtures).

Single-device forward of one released Avatar block, written against the
checkpoint key names so that random fixtures and real layer slices load the
same way. The released code is the semantic source (``shengshu-ai/Vidu-S3``
at :data:`~rl_engine.models.vidu_s3.config.UPSTREAM_CODE_REVISION`); this file
is an independent re-implementation, not a copy.

Weights are a flat ``dict`` keyed relative to ``vidu_blocks.<i>.``, e.g.
``self_attention.x_qkv.weight``. QKV projections are laid out
``[heads, 3, head_dim]`` along the output axis (Q/K/V interleaved per head).

The strict operators under development plug in through :class:`Kernels`;
with the defaults every op is the eager golden from :mod:`.ops`/:mod:`.rope`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)

Weights = Mapping[str, Tensor]


@dataclass(frozen=True)
class Kernels:
    """Injection points for strict kernels; defaults are the eager golden."""

    attention: Callable[[Tensor, Tensor, Tensor], Tensor] = ops.attention
    rotary: Callable[..., Tensor] = apply_rotary
    # Segment-aware attention ``(q, [(name, k, v), ...])`` in the variant's KV order
    # (rows 11/12). When set it replaces ``attention`` at every call site.
    joint_attention: Callable[[Tensor, Sequence[tuple[str, Tensor, Tensor]]], Tensor] | None = None
    # ``None`` keeps the eager golden op. Signatures of the replacements:
    linear: Callable[..., Tensor] | None = None  # (x, weight, bias=None)
    norm: Callable[..., Tensor] | None = None  # (cfg, x, weight or None)
    # (cfg, x, norm weight or None, phases, identity row [D] or rows [T, 1, D] or None)
    qk_norm_rope: Callable[..., Tensor] | None = None
    gelu_mlp: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None
    swiglu_mlp: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None
    moe: Callable[..., tuple[Tensor, ops.Routing]] | None = None  # signature of ``ops.moe``
    positions: Callable[..., Any] | None = None  # signature of ``avatar_positions``
    # Operator-provenance recorder (row 04); the session announces (chunk, step, layer) to it.
    trace: Any = None
    # Whole token embed (cfg, x, weight, bias, norm weight) and velocity head (cfg, x, scale
    # table [S, H], step, weight, bias). ``None`` composes them from ``linear`` and ``norm``.
    embed: Callable[..., Tensor] | None = None
    velocity_head: Callable[..., Tensor] | None = None


GOLDEN = Kernels()


# ----------------------------------------------------------------------------- positions


class AvatarPositions(NamedTuple):
    video: RotaryPhases
    audio: RotaryPhases
    history_video: RotaryPhases
    history_audio: RotaryPhases
    references: RotaryPhases | None
    reference_ids: Tensor
    reference_sizes: tuple[int, ...]


def avatar_positions(
    cfg: ViduS3Config,
    *,
    frames: int,
    grid: tuple[int, int],
    past_frames: int,
    past_audio: int,
    audio_tokens: int,
    reference_grids: Sequence[tuple[int, int, int]] = (),
    device: torch.device | str = "cpu",
) -> AvatarPositions:
    """Compacted positions: history at ``0..past-1``, the current chunk right after it."""
    if len(reference_grids) >= max(cfg.reference_embeddings, 1):
        raise ValueError(
            f"{len(reference_grids)} reference grids need ids 1..{len(reference_grids)}, but "
            f"r_embed has {cfg.reference_embeddings} rows (row 0 is the identity)"
        )
    mode, d = cfg.numerics.rope_mode, cfg.head_dim
    h, w = grid
    interp = cfg.rope_interpolate_factor
    refs = (
        video_rotary(reference_grids, 0, d, device, mode=mode, pinned=True)
        if reference_grids
        else None
    )
    ids = torch.tensor(
        [i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
        dtype=torch.long,
        device=device,
    )
    return AvatarPositions(
        video_rotary(((frames, h, w),), past_frames, d, device, mode=mode),
        temporal_rotary(
            past_audio, audio_tokens, cfg.audio_rope_width, device, mode=mode, interpolation=interp
        ),
        video_rotary(((past_frames, h, w),), 0, d, device, mode=mode),
        temporal_rotary(
            0, past_audio, cfg.audio_rope_width, device, mode=mode, interpolation=interp
        ),
        refs,
        ids,
        tuple(math.prod(s) for s in reference_grids),
    )


# ----------------------------------------------------------------------------- helpers


def _norm(kernels: Kernels, cfg: ViduS3Config, x: Tensor, weight: Tensor | None = None) -> Tensor:
    if kernels.norm is not None:
        return kernels.norm(cfg, x, weight)
    return ops.rms_norm(
        x, weight, eps=cfg.rms_norm_eps, weight_in_fp32=cfg.numerics.rmsnorm_weight_in_fp32
    )


def _linear(kernels: Kernels, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    return (kernels.linear or F.linear)(x, weight, bias)


def _qkv(
    kernels: Kernels, cfg: ViduS3Config, x: Tensor, weight: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    y = _linear(kernels, x, weight)
    q, k, v = y.unflatten(-1, (cfg.num_attention_heads, 3, cfg.head_dim)).unbind(-2)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _rope(
    kernels: Kernels,
    cfg: ViduS3Config,
    x: Tensor,
    phases: RotaryPhases,
    *,
    norm: Tensor | None = None,
    identity: Tensor | None = None,
) -> Tensor:
    """``rope(rms_norm(x, norm)) + identity``; ``norm=None`` rotates ``x`` as stored.

    ``identity`` is one ``[D]`` row for every token or ``[T, 1, D]`` rows. Callers share one
    tensor between the uses, which fixes the order in which its gradient accumulates.
    """
    if kernels.qk_norm_rope is not None:
        return kernels.qk_norm_rope(cfg, x, norm, phases, identity)
    if norm is not None:
        x = _norm(kernels, cfg, x, norm)
    x = kernels.rotary(x, phases)
    return x if identity is None else x + identity


def _gelu_mlp(kernels: Kernels, x: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    return (kernels.gelu_mlp or ops.gelu_mlp)(x, fc1, fc2)


def _swiglu_mlp(kernels: Kernels, x: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    return (kernels.swiglu_mlp or ops.swiglu_mlp)(x, fc1, fc2)


def _cat(parts: Sequence[Tensor]) -> Tensor:
    return torch.cat(list(parts)) if len(parts) > 1 else parts[0]


def _attend(
    kernels: Kernels,
    q: Tensor,
    names: Sequence[str],
    keys: Sequence[Tensor],
    values: Sequence[Tensor],
) -> Tensor:
    """Attention over named KV segments; the golden path concatenates and calls ``attention``."""
    if kernels.joint_attention is not None:
        return kernels.joint_attention(q, list(zip(names, keys, values)))
    return kernels.attention(q, _cat(keys), _cat(values))


def modulation_tables(
    cfg: ViduS3Config, w: Weights, embeddings: tuple[Tensor, ...], *, last: bool
) -> dict[str, Tensor]:
    """``x_modulation`` ``[steps, 4, H]`` plus t=0 rows for caption/audio (``[4, H]``).

    Like the released ``precompute_adaln``, the tables are built on the CPU, from the CPU
    embeddings of ``timestep_embeddings`` and CPU copies of the modulation weights; the
    caller moves them to the activation device.
    """
    f = cfg.numerics.fp32_silu
    w = {k: v.cpu() for k, v in w.items() if "_adamod." in k}
    tables = {
        "x": ops.adaln_table(
            embeddings,
            w["x_adamod.modulate_proj.weight"],
            w["x_adamod.modulate_proj.bias"],
            fp32_silu=f,
        ),
        "c": ops.adaln_table(
            embeddings[:1],
            w["c_adamod.modulate_proj.weight"],
            w["c_adamod.modulate_proj.bias"],
            fp32_silu=f,
        )[0],
    }
    if cfg.is_avatar:
        tables["a"] = ops.adaln_table(
            embeddings[:1],
            w["a_adamod.modulate_proj.weight"],
            w["a_adamod.modulate_proj.bias"],
            fp32_silu=f,
        )[0]
    del last
    return tables


# ----------------------------------------------------------------------------- history


class ReadyHistory(NamedTuple):
    """One layer's history as attention reads it: concatenated, K normed, roped, identity added.

    It depends only on the committed chunks and their positions, so it is the same for every
    evaluation of a chunk and may be computed once per chunk.
    """

    video_k: Tensor
    video_v: Tensor
    audio_k: Tensor | None = None  # Pro only: Mini reads its audio history once per chunk
    audio_v: Tensor | None = None


def ready_pro_history(
    cfg: ViduS3Config,
    w: Weights,
    history: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]],
    pos: AvatarPositions,
    *,
    kernels: Kernels = GOLDEN,
    identity: Tensor | None = None,
) -> ReadyHistory:
    """Pro stores raw K: norm, rope and add the identity here."""
    p = "self_attention."
    hk, hv, hak, hav = (torch.cat(parts) for parts in zip(*history))
    kn, akn = w[p + "k_layernorm.weight"], w[p + "a_k_layernorm.weight"]
    if identity is None:
        identity = w[p + "r_embed.weight"][0].to(hk.dtype)
    return ReadyHistory(
        _rope(kernels, cfg, hk, pos.history_video, norm=kn, identity=identity),
        hv,
        _rope(kernels, cfg, hak, pos.history_audio, norm=akn),
        hav,
    )


def ready_mini_history(
    cfg: ViduS3Config,
    w: Weights,
    history: Sequence[tuple[Tensor, Tensor]],
    pos: AvatarPositions,
    *,
    kernels: Kernels = GOLDEN,
    identity: Tensor | None = None,
) -> ReadyHistory:
    """Mini stores normed K: rope and add the identity here."""
    hk, hv = (torch.cat(parts) for parts in zip(*history))
    if identity is None and "self_attention.r_embed.weight" in w:
        identity = w["self_attention.r_embed.weight"][0]
    return ReadyHistory(_rope(kernels, cfg, hk, pos.history_video, identity=identity), hv)


# ----------------------------------------------------------------------------- Pro (MoE) Avatar


class ProAvatarOutput(NamedTuple):
    video: Tensor
    audio: Tensor
    refs: Tensor
    caption: Tensor | None
    current: tuple[Tensor, Tensor, Tensor, Tensor]  # raw_k, v, raw_ak, av
    caption_kv: tuple[Tensor, Tensor] | None  # (ck normed, cv) when computed this call
    reference_kv: tuple[Tensor, Tensor] | None
    routing: dict[str, ops.Routing]


def _pro_ffn(
    kernels: Kernels,
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    x: Tensor,
    tag: str,
    routing: dict,
) -> Tensor:
    if cfg.is_moe_layer(layer):
        out, r = (kernels.moe or ops.moe)(
            x,
            w["x_mlp.router.proj.weight"],
            w["x_mlp.router.gate.weight"],
            w["x_mlp.router.expert_bias"],
            w["x_mlp.experts.linear_fc1.weight"],
            w["x_mlp.experts.linear_fc2.weight"],
            cfg.top_k,
        )
        routing[tag] = r
        return out
    return _gelu_mlp(kernels, x, w["x_mlp.linear_fc1.weight"], w["x_mlp.linear_fc2.weight"])


def pro_avatar_block(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    video: Tensor,
    audio: Tensor,
    refs: Tensor,
    caption: Tensor | None,
    step: int,
    pos: AvatarPositions,
    history: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]] | ReadyHistory,
    *,
    caption_kv: tuple[Tensor, Tensor] | None = None,
    reference_kv: tuple[Tensor, Tensor] | None = None,
    kernels: Kernels = GOLDEN,
) -> ProAvatarOutput:
    """One Pro Avatar block, ``moe.py::MoEBlock.avatar`` semantics without TP."""
    if not (cfg.is_pro and cfg.is_avatar):
        raise ValueError("pro_avatar_block needs an Avatar-Pro config")
    last = layer == cfg.num_layers - 1
    xs, xg, xms, xmg = tables["x"][step].unbind(0)
    aas, ag, ams, amg = tables["a"].unbind(0)
    cs, cg, cms, cmg = tables["c"].unbind(0)
    routing: dict[str, ops.Routing] = {}
    has_refs = pos.references is not None and reference_kv is None

    # ---- attention inputs
    v_in = _norm(kernels, cfg, video) * xs
    a_in = _norm(kernels, cfg, audio) * aas
    if caption_kv is None and caption is None:
        raise ValueError("caption tokens are required when caption_kv is not cached")
    rs, rg, rms, rmg = tables["x"][0].unbind(0)
    r_in = _norm(kernels, cfg, refs) * rs if has_refs else None

    q, raw_k, v = _qkv(kernels, cfg, v_in, w["self_attention.x_qkv.weight"])
    aq, raw_ak, av = _qkv(kernels, cfg, a_in, w["self_attention.a_qkv.weight"])
    new_caption_kv = None
    if caption_kv is None:
        assert caption is not None
        cq, ck, cv = _qkv(
            kernels, cfg, _norm(kernels, cfg, caption) * cs, w["self_attention.c_qkv.weight"]
        )
        cq = _norm(kernels, cfg, cq, w["self_attention.c_q_layernorm.weight"])
        ck = _norm(kernels, cfg, ck, w["self_attention.c_k_layernorm.weight"])
        new_caption_kv = (ck, cv)
    else:
        ck, cv = caption_kv
    identity = w["self_attention.r_embed.weight"][0].to(q.dtype)
    qn, kn = w["self_attention.q_layernorm.weight"], w["self_attention.k_layernorm.weight"]
    aqn, akn = w["self_attention.a_q_layernorm.weight"], w["self_attention.a_k_layernorm.weight"]
    q = _rope(kernels, cfg, q, pos.video, norm=qn, identity=identity)
    k = _rope(kernels, cfg, raw_k, pos.video, norm=kn, identity=identity)
    aq = _rope(kernels, cfg, aq, pos.audio, norm=aqn)
    ak = _rope(kernels, cfg, raw_ak, pos.audio, norm=akn)

    video_names: list[str] = []
    video_keys: list[Tensor] = []
    video_values: list[Tensor] = []
    audio_names: list[str] = []
    audio_keys: list[Tensor] = []
    audio_values: list[Tensor] = []
    if history:
        if not isinstance(history, ReadyHistory):
            history = ready_pro_history(cfg, w, history, pos, kernels=kernels, identity=identity)
        hk, hv, hak, hav = history
        assert hak is not None and hav is not None
        video_names.append("hist_video")
        video_keys.append(hk)
        video_values.append(hv)
        video_names.append("hist_audio")
        video_keys.append(hak)
        video_values.append(hav)
        audio_names.append("hist_audio")
        audio_keys.append(hak)
        audio_values.append(hav)

    ref_out = None
    new_reference_kv = None
    if reference_kv is not None:
        video_names.append("refs")
        video_keys.append(reference_kv[0])
        video_values.append(reference_kv[1])
    elif has_refs:
        assert r_in is not None and pos.references is not None
        rq, rk, rv = _qkv(kernels, cfg, r_in, w["self_attention.x_qkv.weight"])
        rid = w["self_attention.r_embed.weight"][pos.reference_ids].to(rk.dtype).unsqueeze(1)
        rk = _rope(kernels, cfg, rk, pos.references, norm=kn, identity=rid)
        new_reference_kv = (rk, rv)
        video_names.append("refs")
        video_keys.append(rk)
        video_values.append(rv)
        if not last:
            rq = _rope(kernels, cfg, rq, pos.references, norm=qn, identity=rid)
            outs = [
                _attend(kernels, qq, ("refs",), (rk,), (rv,))
                for qq in rq.split(pos.reference_sizes)
            ]
            ref_out = _linear(
                kernels, torch.cat(outs).flatten(1), w["self_attention.x_proj.weight"]
            )

    video_names += ["video", "audio", "caption"]
    video_keys += [k, ak, ck]
    video_values += [v, av, cv]
    audio_names += ["audio", "caption"]
    audio_keys += [ak, ck]
    audio_values += [av, cv]
    vx = _linear(
        kernels,
        _attend(kernels, q, video_names, video_keys, video_values).flatten(1),
        w["self_attention.x_proj.weight"],
    )
    ax = _linear(
        kernels,
        _attend(kernels, aq, audio_names, audio_keys, audio_values).flatten(1),
        w["self_attention.a_proj.weight"],
    )
    cx = None
    if not last and caption_kv is None:
        cx = _linear(
            kernels,
            _attend(kernels, cq, ("caption",), (ck,), (cv,)).flatten(1),
            w["self_attention.c_proj.weight"],
        )

    # ---- residuals and FFNs
    if ref_out is not None:
        refs = refs + _norm(kernels, cfg, ref_out) * rg
        refs = (
            refs
            + _norm(
                kernels,
                cfg,
                _pro_ffn(kernels, cfg, w, layer, _norm(kernels, cfg, refs) * rms, "refs", routing),
            )
            * rmg
        )
    video = video + _norm(kernels, cfg, vx) * xg
    video = (
        video
        + _norm(
            kernels,
            cfg,
            _pro_ffn(kernels, cfg, w, layer, _norm(kernels, cfg, video) * xms, "video", routing),
        )
        * xmg
    )
    audio = audio + _norm(kernels, cfg, ax) * ag
    audio = (
        audio
        + _norm(
            kernels,
            cfg,
            _gelu_mlp(
                kernels,
                _norm(kernels, cfg, audio) * ams,
                w["a_mlp.linear_fc1.weight"],
                w["a_mlp.linear_fc2.weight"],
            ),
        )
        * amg
    )
    if not last and caption_kv is None:
        assert caption is not None and cx is not None
        caption = caption + _norm(kernels, cfg, cx) * cg
        caption = (
            caption
            + _norm(
                kernels,
                cfg,
                _gelu_mlp(
                    kernels,
                    _norm(kernels, cfg, caption) * cms,
                    w["c_mlp.linear_fc1.weight"],
                    w["c_mlp.linear_fc2.weight"],
                ),
            )
            * cmg
        )
    return ProAvatarOutput(
        video,
        audio,
        refs,
        caption,
        (raw_k, v, raw_ak, av),
        new_caption_kv,
        new_reference_kv,
        routing,
    )


# ----------------------------------------------------------------------------- Mini (dense) Avatar


class MiniConditions(NamedTuple):
    reference: tuple[Tensor, Tensor] | None  # roped + identity K, V
    audio: tuple[Tensor, Tensor]  # roped K, V
    caption: tuple[Tensor, Tensor]  # normed K, V


class MiniConditionOutput(NamedTuple):
    caption: Tensor
    audio: Tensor
    refs: Tensor | None
    conditions: MiniConditions
    raw_audio: tuple[Tensor, Tensor]  # normed, un-roped audio K + V (history entry)


def mini_avatar_conditions(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    caption: Tensor,
    audio: Tensor,
    refs: Tensor | None,
    audio_history: Sequence[tuple[Tensor, Tensor]],
    pos: AvatarPositions,
    *,
    kernels: Kernels = GOLDEN,
) -> MiniConditionOutput:
    """``DenseBlock.prepare_conditions``: caption/audio/reference streams at t=0, once per chunk."""
    last = layer == cfg.num_layers - 1
    cs, cg, cms, cmg = tables["c"].unbind(0)
    aas, ag, ams, amg = tables["a"].unbind(0)
    rs, rg, rms, rmg = tables["x"][0].unbind(0)
    p = "self_attention."

    cq, ck, cv = _qkv(kernels, cfg, _norm(kernels, cfg, caption) * cs, w[p + "c_qkv.weight"])
    cq, ck = _norm(kernels, cfg, cq, w[p + "c_q_layernorm.weight"]), _norm(
        kernels, cfg, ck, w[p + "c_k_layernorm.weight"]
    )
    cx = (
        _linear(
            kernels,
            _attend(kernels, cq, ("caption",), (ck,), (cv,)).flatten(1),
            w[p + "c_proj.weight"],
        )
        if not last
        else None
    )

    aq, ak, av = _qkv(kernels, cfg, _norm(kernels, cfg, audio) * aas, w[p + "a_qkv.weight"])
    aq, ak = _norm(kernels, cfg, aq, w[p + "a_q_layernorm.weight"]), _norm(
        kernels, cfg, ak, w[p + "a_k_layernorm.weight"]
    )
    raw_audio = (ak, av)
    aq, ak = _rope(kernels, cfg, aq, pos.audio), _rope(kernels, cfg, ak, pos.audio)
    names, keys, values = ["audio", "caption"], [ak, ck], [av, cv]
    if audio_history:
        hk, hv = (torch.cat(parts) for parts in zip(*audio_history))
        names.insert(0, "hist_audio")
        keys.insert(0, _rope(kernels, cfg, hk, pos.history_audio))
        values.insert(0, hv)
    ax = _linear(
        kernels, _attend(kernels, aq, names, keys, values).flatten(1), w[p + "a_proj.weight"]
    )

    rx, ref_kv = None, None
    if refs is not None:
        assert pos.references is not None
        rq, rk, rv = _qkv(kernels, cfg, _norm(kernels, cfg, refs) * rs, w[p + "x_qkv.weight"])
        rid = None
        if p + "r_embed.weight" in w:
            rid = w[p + "r_embed.weight"][pos.reference_ids].unsqueeze(1)
        rq = _rope(kernels, cfg, rq, pos.references, norm=w[p + "q_layernorm.weight"], identity=rid)
        rk = _rope(kernels, cfg, rk, pos.references, norm=w[p + "k_layernorm.weight"], identity=rid)
        ref_kv = (rk, rv)
        rx = _linear(
            kernels,
            _attend(kernels, rq, ("refs",), (rk,), (rv,)).flatten(1),
            w[p + "x_proj.weight"],
        )

    if not last:
        assert cx is not None
        caption = caption + _norm(kernels, cfg, cx) * cg
        caption = (
            caption
            + _norm(
                kernels,
                cfg,
                _swiglu_mlp(
                    kernels,
                    _norm(kernels, cfg, caption) * cms,
                    w["c_mlp.linear_fc1.weight"],
                    w["c_mlp.linear_fc2.weight"],
                ),
            )
            * cmg
        )
    audio = audio + _norm(kernels, cfg, ax) * ag
    audio = (
        audio
        + _norm(
            kernels,
            cfg,
            _swiglu_mlp(
                kernels,
                _norm(kernels, cfg, audio) * ams,
                w["a_mlp.linear_fc1.weight"],
                w["a_mlp.linear_fc2.weight"],
            ),
        )
        * amg
    )
    if refs is not None:
        assert rx is not None
        refs = refs + _norm(kernels, cfg, rx) * rg
        refs = (
            refs
            + _norm(
                kernels,
                cfg,
                _swiglu_mlp(
                    kernels,
                    _norm(kernels, cfg, refs) * rms,
                    w["x_mlp.linear_fc1.weight"],
                    w["x_mlp.linear_fc2.weight"],
                ),
            )
            * rmg
        )
    return MiniConditionOutput(
        caption, audio, refs, MiniConditions(ref_kv, (ak, av), (ck, cv)), raw_audio
    )


def mini_avatar_block(
    cfg: ViduS3Config,
    w: Weights,
    tables: Mapping[str, Tensor],
    video: Tensor,
    step: int,
    conditions: MiniConditions,
    history: Sequence[tuple[Tensor, Tensor]] | ReadyHistory,
    pos: AvatarPositions,
    *,
    kernels: Kernels = GOLDEN,
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """``DenseBlock.forward`` for the video stream; returns the normed, un-roped (K, V)."""
    p = "self_attention."
    s, g, ms, mg = tables["x"][step].unbind(0)
    q, k, v = _qkv(kernels, cfg, _norm(kernels, cfg, video) * s, w[p + "x_qkv.weight"])
    identity = w[p + "r_embed.weight"][0] if p + "r_embed.weight" in w else None
    q = _rope(kernels, cfg, q, pos.video, norm=w[p + "q_layernorm.weight"], identity=identity)
    k = _norm(kernels, cfg, k, w[p + "k_layernorm.weight"])
    current = (k, v)
    k = _rope(kernels, cfg, k, pos.video, identity=identity)
    names: list[str] = []
    keys: list[Tensor] = []
    values: list[Tensor] = []
    if conditions.reference is not None:
        names.append("refs")
        keys.append(conditions.reference[0])
        values.append(conditions.reference[1])
    if history:
        if not isinstance(history, ReadyHistory):
            history = ready_mini_history(cfg, w, history, pos, kernels=kernels, identity=identity)
        hk, hv = history.video_k, history.video_v
        names.append("hist_video")
        keys.append(hk)
        values.append(hv)
    names += ["video", "audio", "caption"]
    keys += [k, conditions.audio[0], conditions.caption[0]]
    values += [v, conditions.audio[1], conditions.caption[1]]
    attended = _linear(
        kernels, _attend(kernels, q, names, keys, values).flatten(1), w[p + "x_proj.weight"]
    )
    video = video + _norm(kernels, cfg, attended) * g
    video = (
        video
        + _norm(
            kernels,
            cfg,
            _swiglu_mlp(
                kernels,
                _norm(kernels, cfg, video) * ms,
                w["x_mlp.linear_fc1.weight"],
                w["x_mlp.linear_fc2.weight"],
            ),
        )
        * mg
    )
    return video, current


# ----------------------------------------------------------------------- Editing (shared), Mini

# Segment ids of the full-head one-row rotation (``temporal_rotary(start=id, length=1)``):
# the source stream's in-context frame is segment 1, the reference images segment 2.
SOURCE_SEGMENT = 1
REFERENCE_SEGMENT = 2


class EditingPositions(NamedTuple):
    """Phase tables of one Editing chunk (``DenseBlock.forward_editing`` inputs)."""

    video: RotaryPhases  # target AND source frame: frame ``cached`` of the compacted timeline
    window: RotaryPhases | None  # re-rope table of the rolling-window history (sink..cached-1)
    source_segment: RotaryPhases
    sink_chunks: int  # history entries whose K is stored roped and read as stored


class EditingReferencePositions(NamedTuple):
    refs: RotaryPhases  # every reference at T=0 (own H/W grid)
    segment: RotaryPhases


class EditingConditions(NamedTuple):
    reference: tuple[Tensor, Tensor]  # roped (grid, then segment) K, V
    caption: tuple[Tensor, Tensor]  # normed K, V


class MiniEditingOutput(NamedTuple):
    target: Tensor
    source: Tensor
    current: tuple[Tensor, Tensor]  # K, V committed for the target frame


def _require_editing(cfg: ViduS3Config, variant: str | None = None) -> None:
    if cfg.is_avatar or (variant is not None and cfg.variant != variant):
        raise ValueError(f"this function covers {variant or 'the Editing variants'}")


def editing_positions(
    cfg: ViduS3Config,
    *,
    grid: tuple[int, int],
    cached: int,
    device: torch.device | str = "cpu",
) -> EditingPositions:
    """Compacted Editing positions with ``cached`` history entries (one frame each).

    The current frame sits at position ``cached``; the first ``sink`` entries keep
    their own positions and the rest are re-roped at ``sink..cached-1``.
    """
    _require_editing(cfg)
    mode, d = cfg.numerics.rope_mode, cfg.head_dim
    h, w = grid
    sink = min(cfg.numerics.sink_frames, cached)
    window = (
        video_rotary(((cached - sink, h, w),), sink, d, device, mode=mode)
        if cached > sink
        else None
    )
    return EditingPositions(
        video_rotary(((1, h, w),), cached, d, device, mode=mode),
        window,
        temporal_rotary(SOURCE_SEGMENT, 1, d, device, mode=mode, dtype=torch.bfloat16),
        sink,
    )


def editing_reference_positions(
    cfg: ViduS3Config,
    grids: Sequence[tuple[int, int, int]],
    device: torch.device | str = "cpu",
) -> EditingReferencePositions:
    _require_editing(cfg)
    mode, d = cfg.numerics.rope_mode, cfg.head_dim
    if not 1 <= len(grids) <= 2:
        raise ValueError("Editing takes one or two reference images")
    return EditingReferencePositions(
        video_rotary(grids, 0, d, device, mode=mode, pinned=len(grids) > 1),
        temporal_rotary(REFERENCE_SEGMENT, 1, d, device, mode=mode, dtype=torch.bfloat16),
    )


def editing_history_segments(
    history: tuple[Sequence[Tensor], Sequence[Tensor]], sink: int
) -> tuple[list[str], list[Tensor], list[Tensor]]:
    """Name the cached frames as the ``sink`` and ``window`` KV segments (either may be absent)."""
    names: list[str] = []
    keys: list[Tensor] = []
    values: list[Tensor] = []
    hist_keys, hist_values = history
    if sink:
        names.append("sink")
        keys.append(_cat(hist_keys[:sink]))
        values.append(_cat(hist_values[:sink]))
    if len(hist_keys) > sink:
        names.append("window")
        keys.append(_cat(hist_keys[sink:]))
        values.append(_cat(hist_values[sink:]))
    return names, keys, values


def mini_editing_prefill(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    refs: Tensor,
    caption: Tensor,
    pos: EditingReferencePositions,
    *,
    kernels: Kernels = GOLDEN,
) -> tuple[Tensor, Tensor, EditingConditions]:
    """``prefill_editing``: reference and caption streams at t=0, once per session."""
    _require_editing(cfg, "editing-mini")
    last = layer == cfg.num_layers - 1
    rot = kernels.rotary
    p = "self_attention."
    rs, rg, rms, rmg = tables["x"][0].unbind(0)
    cs, cg, cms, cmg = tables["c"].unbind(0)
    rq, rk, rv = _qkv(kernels, cfg, _norm(kernels, cfg, refs) * rs, w[p + "x_qkv.weight"])
    rq = rot(
        rot(_norm(kernels, cfg, rq, w[p + "q_layernorm.weight"]), pos.refs),
        pos.segment,
        low_precision=True,
    )
    rk = rot(
        rot(_norm(kernels, cfg, rk, w[p + "k_layernorm.weight"]), pos.refs),
        pos.segment,
        low_precision=True,
    )
    cq, ck, cv = _qkv(kernels, cfg, _norm(kernels, cfg, caption) * cs, w[p + "c_qkv.weight"])
    cq, ck = _norm(kernels, cfg, cq, w[p + "c_q_layernorm.weight"]), _norm(
        kernels, cfg, ck, w[p + "c_k_layernorm.weight"]
    )
    rx = _linear(
        kernels,
        _attend(kernels, rq, ("ref", "caption"), (rk, ck), (rv, cv)).flatten(1),
        w[p + "x_proj.weight"],
    )
    cx = None
    if not last:
        cx = _linear(
            kernels,
            _attend(kernels, cq, ("caption",), (ck,), (cv,)).flatten(1),
            w[p + "c_proj.weight"],
        )
    refs = refs + _norm(kernels, cfg, rx) * rg
    refs = (
        refs
        + _norm(
            kernels,
            cfg,
            _swiglu_mlp(
                kernels,
                _norm(kernels, cfg, refs) * rms,
                w["x_mlp.linear_fc1.weight"],
                w["x_mlp.linear_fc2.weight"],
            ),
        )
        * rmg
    )
    if not last:
        assert cx is not None
        caption = caption + _norm(kernels, cfg, cx) * cg
        caption = (
            caption
            + _norm(
                kernels,
                cfg,
                _swiglu_mlp(
                    kernels,
                    _norm(kernels, cfg, caption) * cms,
                    w["c_mlp.linear_fc1.weight"],
                    w["c_mlp.linear_fc2.weight"],
                ),
            )
            * cmg
        )
    return refs, caption, EditingConditions((rk, rv), (ck, cv))


def mini_editing_block(
    cfg: ViduS3Config,
    w: Weights,
    tables: Mapping[str, Tensor],
    target: Tensor,
    source: Tensor,
    step: int,
    conditions: EditingConditions,
    history: tuple[Sequence[Tensor], Sequence[Tensor]],
    pos: EditingPositions,
    *,
    cache_sink: bool,
    kernels: Kernels = GOLDEN,
) -> MiniEditingOutput:
    """``DenseBlock.forward_editing``: frame-aligned in-context editing attention.

    The target frame attends ``[sink, window, ref, caption, target, source]``; the
    source frame (same compacted position as the target, then one segment
    rotation) attends only itself. History holds target frames only: the source
    frame of chunk ``t`` is in exactly chunk ``t``'s KV and nowhere else. ``history``
    is ``(keys, values)`` as :meth:`BlockCausalKVCache.editing_history` returns
    them (sink K as stored, window K re-roped). ``current`` is the K the cache
    stores: roped for a sink chunk (``cache_sink``), normed and un-roped otherwise.
    """
    _require_editing(cfg, "editing-mini")
    rot = kernels.rotary
    p = "self_attention."
    xs, xg, xms, xmg = tables["x"][step].unbind(0)
    ns, ng, nms, nmg = tables["x"][0].unbind(0)
    qn, kn = w[p + "q_layernorm.weight"], w[p + "k_layernorm.weight"]

    q, k, v = _qkv(kernels, cfg, _norm(kernels, cfg, target) * xs, w[p + "x_qkv.weight"])
    q, k = _norm(kernels, cfg, q, qn), _norm(kernels, cfg, k, kn)
    normed_k = k
    q, k = rot(q, pos.video), rot(k, pos.video)

    sq, sk, sv = _qkv(kernels, cfg, _norm(kernels, cfg, source) * ns, w[p + "x_qkv.weight"])
    sq, sk = rot(_norm(kernels, cfg, sq, qn), pos.video), rot(
        _norm(kernels, cfg, sk, kn), pos.video
    )
    sq = rot(sq, pos.source_segment, low_precision=True)
    sk = rot(sk, pos.source_segment, low_precision=True)

    names, keys, values = editing_history_segments(history, pos.sink_chunks)
    names += ["ref", "caption", "target", "source"]
    keys += [conditions.reference[0], conditions.caption[0], k, sk]
    values += [conditions.reference[1], conditions.caption[1], v, sv]
    proj = w[p + "x_proj.weight"]
    vx = _linear(kernels, _attend(kernels, q, names, keys, values).flatten(1), proj)
    nx = _linear(kernels, _attend(kernels, sq, ("source",), (sk,), (sv,)).flatten(1), proj)

    target = target + _norm(kernels, cfg, vx) * xg
    source = source + _norm(kernels, cfg, nx) * ng
    t_in, s_in = _norm(kernels, cfg, target) * xms, _norm(kernels, cfg, source) * nms
    t_out, s_out = _swiglu_mlp(
        kernels, torch.cat((t_in, s_in)), w["x_mlp.linear_fc1.weight"], w["x_mlp.linear_fc2.weight"]
    ).split((len(target), len(source)))
    target = target + _norm(kernels, cfg, t_out) * xmg
    source = source + _norm(kernels, cfg, s_out) * nmg
    return MiniEditingOutput(target, source, (k, v) if cache_sink else (normed_k, v))


# ----------------------------------------------------------------------------- Pro (MoE) Editing


class ProEditingPrefill(NamedTuple):
    refs: Tensor
    caption: Tensor
    conditions: EditingConditions
    routing: dict[str, ops.Routing]


class ProEditingSource(NamedTuple):
    source: Tensor
    kv: tuple[Tensor, Tensor]  # K roped (grid, then segment), V
    routing: dict[str, ops.Routing]


class ProEditingOutput(NamedTuple):
    target: Tensor
    current: tuple[Tensor, Tensor]  # K, V committed for the target frame
    routing: dict[str, ops.Routing]


def fused_rotary(kernels: Kernels) -> Callable[[Tensor, RotaryPhases], Tensor]:
    """The grid rotation of Editing Pro: one fma per element (``fused=True``)."""

    def rotate(x: Tensor, phases: RotaryPhases) -> Tensor:
        return kernels.rotary(x, phases, fused=True)

    return rotate


def pro_editing_prefill(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    refs: Tensor,
    caption: Tensor,
    pos: EditingReferencePositions,
    *,
    kernels: Kernels = GOLDEN,
) -> ProEditingPrefill:
    """``MoEBlock.prefill_editing`` without TP: reference and caption streams at t=0.

    Unlike Mini, the last block updates neither stream (it only fills the KV).
    """
    _require_editing(cfg, "editing-pro")
    last = layer == cfg.num_layers - 1
    rot, grid_rot = kernels.rotary, fused_rotary(kernels)
    p = "self_attention."
    routing: dict[str, ops.Routing] = {}
    rs, rg, rms, rmg = tables["x"][0].unbind(0)
    cs, cg, cms, cmg = tables["c"].unbind(0)
    rq, rk, rv = _qkv(kernels, cfg, _norm(kernels, cfg, refs) * rs, w[p + "x_qkv.weight"])
    rq = grid_rot(_norm(kernels, cfg, rq, w[p + "q_layernorm.weight"]), pos.refs)
    rk = grid_rot(_norm(kernels, cfg, rk, w[p + "k_layernorm.weight"]), pos.refs)
    rq = rot(rq, pos.segment, low_precision=True)
    rk = rot(rk, pos.segment, low_precision=True)
    cq, ck, cv = _qkv(kernels, cfg, _norm(kernels, cfg, caption) * cs, w[p + "c_qkv.weight"])
    cq = _norm(kernels, cfg, cq, w[p + "c_q_layernorm.weight"])
    ck = _norm(kernels, cfg, ck, w[p + "c_k_layernorm.weight"])
    conditions = EditingConditions((rk, rv), (ck, cv))
    if last:
        return ProEditingPrefill(refs, caption, conditions, routing)
    rx = _attend(kernels, rq, ("ref", "caption"), (rk, ck), (rv, cv)).flatten(1)
    cx = _attend(kernels, cq, ("caption",), (ck,), (cv,)).flatten(1)
    refs = refs + _norm(kernels, cfg, _linear(kernels, rx, w[p + "x_proj.weight"])) * rg
    refs = (
        refs
        + _norm(
            kernels,
            cfg,
            _pro_ffn(kernels, cfg, w, layer, _norm(kernels, cfg, refs) * rms, "refs", routing),
        )
        * rmg
    )
    caption = caption + _norm(kernels, cfg, _linear(kernels, cx, w[p + "c_proj.weight"])) * cg
    c_out = _gelu_mlp(
        kernels,
        _norm(kernels, cfg, caption) * cms,
        w["c_mlp.linear_fc1.weight"],
        w["c_mlp.linear_fc2.weight"],
    )
    caption = caption + _norm(kernels, cfg, c_out) * cmg
    return ProEditingPrefill(refs, caption, conditions, routing)


def pro_editing_source(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    source: Tensor,
    pos: EditingPositions,
    *,
    kernels: Kernels = GOLDEN,
) -> ProEditingSource:
    """The in-context source frame: attends only itself, modulated at t=0.

    Its K/V depend on neither the target nor the timestep. The released runtime computes
    them in the first evaluation of a frame and reuses them in the later ones, so this
    stream is its own function, called once per frame. The last block only fills the KV.
    """
    _require_editing(cfg, "editing-pro")
    rot, grid_rot = kernels.rotary, fused_rotary(kernels)
    p = "self_attention."
    routing: dict[str, ops.Routing] = {}
    ns, ng, nms, nmg = tables["x"][0].unbind(0)
    q, k, v = _qkv(kernels, cfg, _norm(kernels, cfg, source) * ns, w[p + "x_qkv.weight"])
    q = grid_rot(_norm(kernels, cfg, q, w[p + "q_layernorm.weight"]), pos.video)
    k = grid_rot(_norm(kernels, cfg, k, w[p + "k_layernorm.weight"]), pos.video)
    q = rot(q, pos.source_segment, low_precision=True)
    k = rot(k, pos.source_segment, low_precision=True)
    if layer < cfg.num_layers - 1:
        out = _attend(kernels, q, ("source",), (k,), (v,)).flatten(1)
        source = source + _norm(kernels, cfg, _linear(kernels, out, w[p + "x_proj.weight"])) * ng
        ffn = _pro_ffn(kernels, cfg, w, layer, _norm(kernels, cfg, source) * nms, "source", routing)
        source = source + _norm(kernels, cfg, ffn) * nmg
    return ProEditingSource(source, (k, v), routing)


def pro_editing_block(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    target: Tensor,
    step: int,
    source_kv: tuple[Tensor, Tensor],
    conditions: EditingConditions,
    history: tuple[Sequence[Tensor], Sequence[Tensor]],
    pos: EditingPositions,
    *,
    cache_sink: bool,
    kernels: Kernels = GOLDEN,
) -> ProEditingOutput:
    """``MoEBlock.editing`` for the target frame, without TP.

    The target attends ``[sink, window, target, source, ref, caption]`` (Mini puts the
    conditions before the target). ``history`` is ``(keys, values)`` from
    :meth:`BlockCausalKVCache.editing_history` called with :func:`fused_rotary`.
    ``current`` is the K the cache stores: roped for a sink frame, normed otherwise.
    """
    _require_editing(cfg, "editing-pro")
    p = "self_attention."
    routing: dict[str, ops.Routing] = {}
    xs, xg, xms, xmg = tables["x"][step].unbind(0)
    q, k, v = _qkv(kernels, cfg, _norm(kernels, cfg, target) * xs, w[p + "x_qkv.weight"])
    normed_k = _norm(kernels, cfg, k, w[p + "k_layernorm.weight"])
    grid_rot = fused_rotary(kernels)
    q = grid_rot(_norm(kernels, cfg, q, w[p + "q_layernorm.weight"]), pos.video)
    k = grid_rot(normed_k, pos.video)
    names, keys, values = editing_history_segments(history, pos.sink_chunks)
    names += ["target", "source", "ref", "caption"]
    keys += [k, source_kv[0], conditions.reference[0], conditions.caption[0]]
    values += [v, source_kv[1], conditions.reference[1], conditions.caption[1]]
    out = _attend(kernels, q, names, keys, values).flatten(1)
    target = target + _norm(kernels, cfg, _linear(kernels, out, w[p + "x_proj.weight"])) * xg
    ffn = _pro_ffn(kernels, cfg, w, layer, _norm(kernels, cfg, target) * xms, "target", routing)
    target = target + _norm(kernels, cfg, ffn) * xmg
    return ProEditingOutput(target, (k, v) if cache_sink else (normed_k, v), routing)


# ----------------------------------------------------------------------------- embeds / final


def patch_embed(
    cfg: ViduS3Config,
    w: Weights,
    tokens: Tensor,
    prefix: str = "patch_embed",
    *,
    kernels: Kernels = GOLDEN,
) -> Tensor:
    """``Linear(+bias)`` then affine RMSNorm (variant cast order).

    ``prefix="patch_embed"`` embeds the 48-channel video, reference and source tokens,
    ``prefix="a_embed"`` the :func:`audio_tokens`.
    """
    weight, bias = w[f"{prefix}.0.weight"], w[f"{prefix}.0.bias"]
    norm_weight = w[f"{prefix}.1.weight"]
    if kernels.embed is not None:
        return kernels.embed(cfg, tokens, weight, bias, norm_weight)
    return _norm(kernels, cfg, _linear(kernels, tokens, weight, bias), norm_weight)


def patchify(latent: Tensor) -> Tensor:
    """``[1, C, F, h, w]`` latent -> ``[F * h * w, C]`` tokens, frame-major, then rows.

    The released backbones patchify nothing themselves (the VAE's 2x2 patches are already in
    the 48 channels): one latent cell is one token and only the axes move.
    """
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"latent must be [1, C, F, h, w], got {tuple(latent.shape)}")
    return latent[0].permute(1, 2, 3, 0).flatten(0, 2)


def unpatchify(tokens: Tensor, grid: tuple[int, int, int]) -> Tensor:
    """Inverse of :func:`patchify`: ``[F * h * w, C]`` tokens -> ``[1, C, F, h, w]``."""
    if tokens.ndim != 2 or tokens.shape[0] != math.prod(grid):
        raise ValueError(f"tokens {tuple(tokens.shape)} do not fill the grid {tuple(grid)}")
    return tokens.reshape(*grid, tokens.shape[1]).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def audio_tokens(dac: Tensor, speech: Tensor) -> Tensor:
    """``[1, 64, A]`` DAC and ``[1, 768, A]`` speech features -> ``[A, 832]`` tokens, DAC first."""
    if dac.ndim != 3 or speech.ndim != 3 or dac.shape[0] != 1 or speech.shape[0] != 1:
        raise ValueError("audio features must be [1, C, A]")
    if dac.shape[2] != speech.shape[2]:
        raise ValueError(f"DAC and speech lengths differ: {dac.shape[2]} vs {speech.shape[2]}")
    return torch.cat((dac[0].T, speech[0].T), dim=-1)


def final_layer(
    cfg: ViduS3Config,
    w: Weights,
    scale_table: Tensor,
    x: Tensor,
    step: int,
    *,
    kernels: Kernels = GOLDEN,
) -> Tensor:
    """``linear(norm(x) * (1 + adaLN)[step])`` -> 48-channel velocity (bf16)."""
    if kernels.velocity_head is not None:
        weight, bias = w["final_layer.linear.weight"], w["final_layer.linear.bias"]
        return kernels.velocity_head(cfg, x, scale_table, step, weight, bias)
    return _linear(
        kernels,
        _norm(kernels, cfg, x) * scale_table[step],
        w["final_layer.linear.weight"],
        w["final_layer.linear.bias"],
    )


def timestep_embeddings(
    cfg: ViduS3Config, w: Weights, timesteps: Sequence[float]
) -> tuple[Tensor, ...]:
    """Per-step embeddings, computed on CPU in bf16 like ``precompute_adaln``."""
    out = []
    for t in timesteps:
        time = torch.tensor([t], dtype=torch.bfloat16, device="cpu")
        out.append(
            ops.timestep_embedding(
                time,
                w["timestep_embed.linear1.weight"].cpu(),
                w["timestep_embed.linear1.bias"].cpu(),
                w["timestep_embed.linear2.weight"].cpu(),
                w["timestep_embed.linear2.bias"].cpu(),
                fp32_silu=cfg.numerics.fp32_silu,
            )
        )
    return tuple(out)


# ----------------------------------------------------------------------------- fixtures


def block_weight_shapes(
    cfg: ViduS3Config, layer: int
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Checkpoint key -> (shape, dtype) for one block of any BF16 backbone."""
    hd, d, bf = cfg.hidden_size, cfg.head_dim, torch.bfloat16
    last = layer == cfg.num_layers - 1
    p = "self_attention."
    s: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    avatar = cfg.is_avatar
    for stream in ("x", "a", "c") if avatar else ("x", "c"):
        s[f"{p}{stream}_qkv.weight"] = ((3 * hd, hd), bf)
        s[f"{stream}_adamod.modulate_proj.weight"] = ((4 * hd, hd), bf)
        s[f"{stream}_adamod.modulate_proj.bias"] = ((4 * hd,), bf)
    s[f"{p}x_proj.weight"] = ((hd, hd), bf)
    if avatar:
        s[f"{p}a_proj.weight"] = ((hd, hd), bf)
    if not last:
        s[f"{p}c_proj.weight"] = ((hd, hd), bf)
    for n in ("q", "k", "a_q", "a_k", "c_q", "c_k") if avatar else ("q", "k", "c_q", "c_k"):
        s[f"{p}{n}_layernorm.weight"] = ((d,), bf)
    if cfg.reference_embeddings:
        s[f"{p}r_embed.weight"] = ((cfg.reference_embeddings, d), bf)
    if cfg.is_pro:
        cf = cfg.condition_ffn_hidden_size
        if cfg.is_moe_layer(layer):
            e, eh = cfg.num_experts, cfg.expert_hidden_size
            s["x_mlp.router.proj.weight"] = ((hd, hd), bf)
            s["x_mlp.router.gate.weight"] = ((e, hd), bf)
            s["x_mlp.router.expert_bias"] = ((e,), torch.float32)
            s["x_mlp.experts.linear_fc1.weight"] = ((e, hd, eh), bf)
            s["x_mlp.experts.linear_fc2.weight"] = ((e, eh, hd), bf)
        else:
            s["x_mlp.linear_fc1.weight"] = ((cfg.ffn_hidden_size, hd), bf)
            s["x_mlp.linear_fc2.weight"] = ((hd, cfg.ffn_hidden_size), bf)
        cond_streams = (("a",) if avatar else ()) + (() if last else ("c",))
        for stream in cond_streams:
            s[f"{stream}_mlp.linear_fc1.weight"] = ((cf, hd), bf)
            s[f"{stream}_mlp.linear_fc2.weight"] = ((hd, cf), bf)
    else:
        f = cfg.ffn_hidden_size
        mlp_streams: tuple[str, ...] = ("x", "a", "c") if avatar else ("x", "c")
        if last:
            mlp_streams = mlp_streams[:-1]
        for stream in mlp_streams:
            s[f"{stream}_mlp.linear_fc1.weight"] = ((2 * f, hd), bf)
            s[f"{stream}_mlp.linear_fc2.weight"] = ((hd, f), bf)
    return s


def random_block_weights(
    cfg: ViduS3Config, layer: int, *, seed: int, device: torch.device | str = "cpu"
) -> dict[str, Tensor]:
    """Deterministic synthetic weights with the released key names and shapes.

    Linear weights ~ N(0, 1/fan_in), norms ~ 1 + N(0, 0.02), AdaLN projections
    scaled down so the step tables stay near ``(1, 0, 1, 0)``. The values carry
    no information from the released checkpoint.
    """
    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + layer)
    out: dict[str, Tensor] = {}
    for name, (shape, dtype) in block_weight_shapes(cfg, layer).items():
        if name.endswith("layernorm.weight"):
            t = 1 + 0.02 * torch.randn(shape, generator=g)
        elif name.endswith("expert_bias"):
            t = 0.01 * torch.randn(shape, generator=g)
        elif "adamod" in name:
            t = 0.02 * torch.randn(shape, generator=g)
        elif name.endswith("r_embed.weight"):
            t = 0.1 * torch.randn(shape, generator=g)
        elif "experts" in name:
            t = torch.randn(shape, generator=g) / math.sqrt(shape[1])
        else:
            t = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
        out[name] = t.to(dtype).to(device)
    return out
