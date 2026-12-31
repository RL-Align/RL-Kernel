# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Quantized-collective audit arm for the Vidu S3 TP block (RFC #1015 row 37).

**Audit only, never strict.** The strict TP block (:mod:`.tp_block`, rows 34/35) moves
BF16 activations and FP32 partials with byte-exact collectives and sums them in a fixed
tree. The released engine (``engine/transformer``, commit ``8bbc0e7f``) has two cheaper
transfers; this module reproduces their arithmetic so the cost in bytes and the drift
in outputs can be measured, and nothing else. Neither arm is bitwise anything: the
strict profile never selects them (:func:`select_collectives` fails closed), and
:mod:`.tp_block` / :mod:`.parallel` do not import this module.

Arm ``qkv_int8`` (released ``MoEAttention.gather_video_qkv_input`` ->
``triton_ops.qkv_gather.gather_quantized_rows`` -> ``triton_ops.w4a8.quantize_rows``):

* each rank quantizes its own video token rows before the gather. Per row:
  ``v = x.float() * inv_smooth``; ``scale = max(max|v|, 1e-8) * (1/127)`` (FP32);
  ``q = clamp(rint(v / scale), -127, 127)`` as INT8 (round half to even), columns padded
  to a multiple of 128 with zeros;
* wire format per row: ``K_padded`` INT8 bytes + the 4 raw bytes of the FP32 scale, in one
  packet per rank, moved by one ``all_gather`` (same collective count as the BF16 gather);
* the released consumer feeds INT8 rows + row scale to the W4A8 INT8 tensor-core GEMM.
  The W4 weights and the smoothing vector are checkpoint-derived and not reproducible here,
  so this arm dequantizes (``bf16(q * scale)``, ``inv_smooth`` = 1) and runs the strict BF16
  GEMM. It measures the activation wire format's error, not W4 weight error or the INT8 GEMM.

Arm ``moe_fused`` (released ``MoE.forward``): each rank multiplies its expert-hidden
partials by the routing weights *before* the reduction. Per route the partial of this
rank's hidden slice is cast to BF16 (the released ``GroupedMLP`` output dtype), ``combine``
accumulates the ``top_k`` slots in FP32 and casts once, and one BF16 ``reduce_scatter``
(NCCL sum, order chosen by NCCL; ``all_reduce`` + slice on gloo) delivers the local tokens.
The strict path reduce-scatters FP32 ``[T, top_k, H]`` partials by the rank tree and combines
afterwards. The fused arm moves ``2 * top_k`` times fewer bytes in that collective and rounds
each rank's partial to BF16 before the cross-rank sum, so its result depends on the TP size.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.parallel import TPGroup
from rl_engine.reference.vidu_s3 import ops

QKV_INT8 = "qkv_int8"
MOE_FUSED = "moe_fused"
AUDIT_ARMS = (QKV_INT8, MOE_FUSED)
STRICT = "strict"
AUDIT = "audit"

ROUTES_RS = "reduce_scatter_sequence_routes"
QUANT_COLUMN_ALIGN = 128  # released W4A8 pads the reduction axis to K128
QUANT_LEVELS = 127.0
SCALE_FLOOR = 1.0e-8

#: Counts calls into arithmetic that only the audit arm may reach; the strict gate checks it.
_AUDIT_CALLS = {"quantize_rows": 0, "reduce_scatter_bf16": 0}


def audit_call_counts() -> dict[str, int]:
    return dict(_AUDIT_CALLS)


# ----------------------------------------------------------------------------- selection


def select_collectives(profile: str, arms: Sequence[str] = ()) -> frozenset[str]:
    """Collective arms a run may use. ``strict`` never takes any; anything unknown raises."""
    if profile == STRICT:
        if arms:
            raise ValueError(
                f"profile 'strict' keeps BF16 collectives, refusing arms {tuple(arms)}"
            )
        return frozenset()
    if profile != AUDIT:
        raise ValueError(f"unknown profile {profile!r}; expected 'strict' or 'audit'")
    unknown = sorted(set(arms) - set(AUDIT_ARMS))
    if unknown:
        raise ValueError(f"unknown audit arms {unknown}; expected a subset of {AUDIT_ARMS}")
    return frozenset(arms)


# ----------------------------------------------------------------------------- INT8 wire format


def padded_columns(k: int) -> int:
    return -(-k // QUANT_COLUMN_ALIGN) * QUANT_COLUMN_ALIGN


def quantize_rows(x: Tensor, inv_smooth: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Per-row INT8 quantization of ``[M, K]``: ``(q [M, K_padded] int8, scale [M] fp32)``."""
    _AUDIT_CALLS["quantize_rows"] += 1
    m, k = x.shape
    values = x.float()
    if inv_smooth is not None:
        values = values * inv_smooth[:k].float()
    amax = values.abs().amax(dim=-1) if m else values.new_empty((0,))
    scale = amax.clamp_min(SCALE_FLOOR) * (1.0 / QUANT_LEVELS)
    q = torch.round(values / scale[:, None]).clamp_(-QUANT_LEVELS, QUANT_LEVELS).to(torch.int8)
    pad = padded_columns(k) - k
    if pad:
        q = torch.cat([q, q.new_zeros((m, pad))], dim=1)
    return q.contiguous(), scale.contiguous()


def dequantize_rows(q: Tensor, scale: Tensor, k: int, dtype: torch.dtype) -> Tensor:
    return (q[:, :k].float() * scale[:, None]).to(dtype)


def pack_rows(q: Tensor, scale: Tensor) -> Tensor:
    """``[M, K_padded + 4]`` uint8: the INT8 row, then the raw FP32 scale bytes."""
    sbytes = scale.contiguous().view(torch.uint8).view(scale.shape[0], 4)
    return torch.cat([q.view(torch.uint8), sbytes], dim=1).contiguous()


def unpack_rows(packet: Tensor, padded_k: int) -> tuple[Tensor, Tensor]:
    q = packet[:, :padded_k].contiguous().view(torch.int8)
    scale = packet[:, padded_k:].contiguous().view(torch.float32).view(-1)
    return q, scale


def gather_quantized_rows(
    x_local: Tensor, total: int, tp: TPGroup, inv_smooth: Tensor | None = None
) -> tuple[Tensor, Tensor, int]:
    """Quantize local rows, gather the packets in rank order: ``(q, scale, recv_bytes)``.

    ``recv_bytes`` is the payload received from the other ranks (padding excluded).
    """
    counts = par.sequence_counts(total, tp.size)
    if x_local.shape[0] != counts[tp.rank]:
        raise ValueError(f"rank {tp.rank} holds {x_local.shape[0]} rows, layout says {counts}")
    q, scale = quantize_rows(x_local, inv_smooth)
    if tp.size == 1:
        return q, scale, 0
    pieces = par._all_gather_padded(pack_rows(q, scale), counts, tp)
    recv = sum(p.numel() * p.element_size() for i, p in enumerate(pieces) if i != tp.rank)
    q_all, s_all = unpack_rows(torch.cat(pieces), q.shape[1])
    return q_all, s_all, recv


# ----------------------------------------------------------------------------- fused MoE comm


def reduce_scatter_bf16(x: Tensor, tp: TPGroup) -> tuple[Tensor, int]:
    """Sum ``[T, ...]`` BF16 contributions over ranks in the tensor's own dtype, keep my tokens.

    NCCL: ``reduce_scatter_tensor`` on a ``[P, width, ...]`` padded buffer (released layout).
    gloo has no reduce-scatter: ``all_reduce`` then slice (same sum, its own order).
    Returns ``(local [T_local, ...], recv_bytes)``, bytes counted as for an all-to-all.
    """
    _AUDIT_CALLS["reduce_scatter_bf16"] += 1
    if tp.size == 1:
        return x, 0
    counts = par.sequence_counts(x.shape[0], tp.size)
    width = max(counts)
    row = math.prod(x.shape[1:]) * x.element_size()
    padded = x.new_zeros((tp.size, width, *x.shape[1:]))
    for r, (off, c) in enumerate(zip(par.sequence_offsets(counts), counts)):
        padded[r, :c] = x[off : off + c]
    if dist.get_backend(tp.group) == "nccl":
        out = x.new_empty((width, *x.shape[1:]))
        dist.reduce_scatter_tensor(  # type: ignore[attr-defined,unused-ignore]
            out, padded.flatten(0, 1), group=tp.group
        )
    else:
        flat = padded.flatten(0, 1)
        dist.all_reduce(flat, group=tp.group)
        out = flat.view(tp.size, width, *x.shape[1:])[tp.rank]
    return out[: counts[tp.rank]].contiguous(), (tp.size - 1) * counts[tp.rank] * row


def moe_tp_fused(
    cfg: ViduS3Config,
    w: Mapping[str, Tensor],
    x_local: Tensor,
    total: int,
    tp: TPGroup,
    log: CollectiveLog | None = None,
) -> tuple[Tensor, ops.Routing]:
    """Released ``MoE.forward`` order: combine local BF16 partials, one BF16 reduce-scatter."""
    full = par.gather_sequence(x_local, total, tp)
    routing = tp_block.route(cfg, w, full, tp)
    k = cfg.top_k
    rows = full.repeat_interleave(k, dim=0)
    partial = tp_block.expert_partials(
        rows,
        routing.indices.reshape(-1),
        w["x_mlp.experts.linear_fc1.weight"],
        w["x_mlp.experts.linear_fc2.weight"],
        tp,
        cfg.expert_hidden_size,
    ).view(total, k, -1)
    combined = ops.combine(partial.to(x_local.dtype), routing.weights)
    out, recv = reduce_scatter_bf16(combined, tp)
    if log is not None:
        log.add("reduce_scatter_bf16_fused", recv, combined.dtype)
    return out, routing


# ----------------------------------------------------------------------------- accounting


def _row_bytes(x: Tensor) -> int:
    return math.prod(x.shape[1:]) * x.element_size()


@dataclass
class CollectiveLog:
    """Ordered collective events of one block call: ``(op, recv payload bytes, dtype)``."""

    events: list[tuple[str, int, str]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def add(self, op: str, recv_bytes: int, dtype: torch.dtype | str) -> None:
        self.events.append((op, int(recv_bytes), str(dtype).replace("torch.", "")))

    def summary(self) -> dict[str, Any]:
        calls: dict[str, int] = {}
        recv: dict[str, int] = {}
        for op, nbytes, _ in self.events:
            calls[op] = calls.get(op, 0) + 1
            recv[op] = recv.get(op, 0) + nbytes
        return {
            "calls": calls,
            "recv_bytes": recv,
            "total_calls": len(self.events),
            "total_recv_bytes": sum(recv.values()),
            "dtypes": sorted({d for _, _, d in self.events}),
            "events": [list(e) for e in self.events],
        }


def _wrap_recording(log: CollectiveLog) -> dict[str, Any]:
    """Recording wrappers (same results) for the strict byte-moving primitives of ``parallel``."""
    orig = {
        n: getattr(par, n)
        for n in (
            "gather_sequence",
            "reduce_scatter_sequence",
            "heads_to_sequence",
            "sequence_to_heads",
            "all_reduce_tree",
        )
    }

    def gather(x: Tensor, total: int, tp: TPGroup) -> Tensor:
        recv = 0 if tp.size == 1 else (total - x.shape[0]) * _row_bytes(x)
        log.add("gather_sequence", recv, x.dtype)
        return orig["gather_sequence"](x, total, tp)  # type: ignore[no-any-return]

    def rscatter(partial: Tensor, tp: TPGroup) -> Tensor:
        counts = par.sequence_counts(partial.shape[0], tp.size)
        recv = 0 if tp.size == 1 else (tp.size - 1) * counts[tp.rank] * _row_bytes(partial)
        # 3-D partials are the MoE's per-route [T, top_k, H] sums
        log.add(ROUTES_RS if partial.ndim == 3 else "reduce_scatter_sequence", recv, partial.dtype)
        return orig["reduce_scatter_sequence"](partial, tp)  # type: ignore[no-any-return]

    def h2s(x: Tensor, tp: TPGroup) -> Tensor:
        counts = par.sequence_counts(x.shape[0], tp.size)
        recv = 0 if tp.size == 1 else (tp.size - 1) * counts[tp.rank] * _row_bytes(x)
        log.add("heads_to_sequence", recv, x.dtype)
        return orig["heads_to_sequence"](x, tp)  # type: ignore[no-any-return]

    def s2h(x: Tensor, total: int, tp: TPGroup) -> Tensor:
        recv = 0 if tp.size == 1 else (total - x.shape[0]) * (_row_bytes(x) // tp.size)
        log.add("sequence_to_heads", recv, x.dtype)
        return orig["sequence_to_heads"](x, total, tp)  # type: ignore[no-any-return]

    def allred(partial: Tensor, tp: TPGroup) -> Tensor:
        recv = 0 if tp.size == 1 else (tp.size - 1) * partial.numel() * partial.element_size()
        log.add("all_reduce_tree", recv, partial.dtype)
        return orig["all_reduce_tree"](partial, tp)  # type: ignore[no-any-return]

    return {
        "orig": orig,
        "new": {
            "gather_sequence": gather,
            "reduce_scatter_sequence": rscatter,
            "heads_to_sequence": h2s,
            "sequence_to_heads": s2h,
            "all_reduce_tree": allred,
        },
    }


@contextlib.contextmanager
def instrument(
    log: CollectiveLog, arms: frozenset[str] = frozenset(), cfg: ViduS3Config | None = None
) -> Iterator[None]:
    """Record every strict collective of ``tp_block`` calls inside; install ``arms`` if any.

    ``arms`` must come from :func:`select_collectives`. The first ``gather_sequence`` of a
    block call is the video QKV input (``tp_block`` order); the arm replaces it and checks
    that its ``total`` is ``sizes.video``. Nothing is patched for the strict profile except
    the recorders, which return the original results untouched.
    """
    if arms - set(AUDIT_ARMS):
        raise ValueError(f"unknown audit arms {sorted(arms - set(AUDIT_ARMS))}")
    if MOE_FUSED in arms and cfg is None:
        raise ValueError("moe_fused needs the config")
    rec = _wrap_recording(log)
    state = {"call": 0, "video": -1}
    block_orig = tp_block.pro_avatar_block_tp
    moe_orig = tp_block.moe_tp
    gather_rec = rec["new"]["gather_sequence"]

    def gather(x: Tensor, total: int, tp: TPGroup) -> Tensor:
        first = state["call"] == 0
        state["call"] += 1
        if not (QKV_INT8 in arms and first):
            return gather_rec(x, total, tp)  # type: ignore[no-any-return]
        if total != state["video"]:
            raise RuntimeError("first gather of a block call is not the video QKV input")
        k = x.shape[1]
        q, scale, recv = gather_quantized_rows(x, total, tp)
        log.add("gather_quantized_rows", recv, "int8+float32")
        log.extra["wire_roundtrip"] = tensor_stats(
            dequantize_rows(*quantize_rows(x), k, x.dtype), x
        )
        return dequantize_rows(q, scale, k, x.dtype)

    def block(*args: Any, **kwargs: Any) -> Any:
        sizes = [a for a in (*args, *kwargs.values()) if isinstance(a, tp_block.StreamSizes)]
        if len(sizes) != 1:
            raise RuntimeError("expected exactly one StreamSizes argument")
        state["call"], state["video"] = 0, sizes[0].video
        return block_orig(*args, **kwargs)

    def moe(
        cfg: ViduS3Config, w: Mapping[str, Tensor], x_local: Tensor, total: int, tp: TPGroup
    ) -> tuple[Tensor, ops.Routing]:
        return moe_tp_fused(cfg, w, x_local, total, tp, log)

    patched = {**rec["new"], "gather_sequence": gather}
    for name, fn in patched.items():
        setattr(par, name, fn)
    tp_block.pro_avatar_block_tp = block
    if MOE_FUSED in arms:
        tp_block.moe_tp = moe
    try:
        yield
    finally:
        for name, fn in rec["orig"].items():
            setattr(par, name, fn)
        tp_block.pro_avatar_block_tp = block_orig
        tp_block.moe_tp = moe_orig


# ----------------------------------------------------------------------------- drift


def tensor_stats(got: Tensor, ref: Tensor) -> list[float]:
    """``[sum sq err, sum sq ref, max |err|, elements, elements that differ]`` in float64."""
    d = got.double() - ref.double()
    return [
        float(d.square().sum()),
        float(ref.double().square().sum()),
        float(d.abs().max()) if d.numel() else 0.0,
        float(d.numel()),
        float((got.float() != ref.float()).sum()),
    ]


def combine_stats(parts: Sequence[Sequence[float]]) -> dict[str, float]:
    """Merge per-rank :func:`tensor_stats` in rank order (plain float64 adds)."""
    err = ref = n = diff = 0.0
    peak = 0.0
    for e, r, m, count, changed in parts:
        err, ref, n, diff, peak = err + e, ref + r, n + count, diff + changed, max(peak, m)
    return {
        "rel_l2": math.sqrt(err / ref) if ref > 0 else (0.0 if err == 0 else math.inf),
        "max_abs": peak,
        "frac_changed": diff / n if n else 0.0,
        "elements": n,
    }
