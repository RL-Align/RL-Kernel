# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RL-Kernel attention arm for the released Vidu S3 engine (RFC #1015 row 55).

The released engine calls attention in two ways: ``sage_attention(q, k, v)`` (SageAttention on
Hopper and consumer Blackwell, FlashAttention on data-center Blackwell) and direct
``flash_attn_func(q, k, v)``. Both take ``[1, L, H, D]`` BF16 and return the same layout. The
engine's four-way context parallelism is Ulysses-style: after the all-to-all every rank holds all
tokens and a band of heads, so a per-head attention kernel is a drop-in replacement.

This module swaps those call sites, at run time and without editing the upstream source, for the
RL-Kernel golden attention (:func:`rl_engine.reference.vidu_s3.ops.attention`: non-causal, scale
``1/sqrt(D)``, fp32 score and softmax math, query rows tiled so the score matrix stays bounded;
every row is independent, so the tiling does not change a row). Anything the wrapper does not
recognise (a mask, ``causal=True``, grouped heads, another layout) raises: there is no silent
fallback to the native kernel.

``shadow=True`` additionally runs the native kernel on the same inputs and records how far the
RL-Kernel output is from it; the shadow run's latency is not comparable (it does both).

Pure Python plus torch: the engine is imported by the caller, not here.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

Attention = Callable[[Tensor, Tensor, Tensor], Tensor]  # [T, H, D] -> [T, H, D]
TILE = 1024


class ArmError(RuntimeError):
    """The engine called attention in a way the RL-Kernel arm does not cover."""


def relative_l2(diff: float, ref: float) -> float:
    """``diff / ref`` of two norms. Infinite, never zero, when it is undefined: a nonzero output
    against a zero reference, or a NaN on either side."""
    if diff == 0 and ref == 0:
        return 0.0
    rel = diff / ref if ref > 0 else math.inf
    return math.inf if math.isnan(rel) else rel


@dataclass
class Bucket:
    calls: int = 0
    max_abs: float = 0.0
    max_rel_l2: float = 0.0
    sum_rel_l2: float = 0.0
    equal_fraction_sum: float = 0.0
    compared: int = 0

    def add(self, out: Tensor, ref: Tensor) -> None:
        a, b = out.float(), ref.float()
        diff = a - b
        rel = relative_l2(float(diff.norm()), float(b.norm()))
        worst = float(diff.abs().max())
        self.compared += 1
        self.max_abs = max(self.max_abs, math.inf if math.isnan(worst) else worst)
        self.max_rel_l2 = max(self.max_rel_l2, rel)
        self.sum_rel_l2 += rel
        self.equal_fraction_sum += float((out == ref).float().mean())


@dataclass
class ArmStats:
    """Attention calls of one rank, bucketed by the engine call that issued them."""

    current: tuple[str, int] = ("setup", 0)
    buckets: dict[tuple[str, int], Bucket] = field(default_factory=dict)

    def bucket(self) -> Bucket:
        return self.buckets.setdefault(self.current, Bucket())

    def report(self) -> dict[str, Any]:
        rows = []
        for (role, index), b in sorted(self.buckets.items()):
            row: dict[str, Any] = {"role": role, "index": index, "calls": b.calls}
            if b.compared:
                row.update(
                    max_abs=b.max_abs,
                    max_rel_l2=b.max_rel_l2,
                    mean_rel_l2=b.sum_rel_l2 / b.compared,
                    mean_equal_fraction=b.equal_fraction_sum / b.compared,
                )
            rows.append(row)
        return {
            "calls": sum(b.calls for b in self.buckets.values()),
            "shadow": any(b.compared for b in self.buckets.values()),
            "per_engine_call": rows,
        }


def strict_attention_nhd(attention: Attention, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """``[B, L, H, D]`` queries against ``[B, S, H, D]`` keys and values, query rows tiled."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ArmError(f"expected [B, L, H, D] tensors, got {tuple(q.shape)}")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ArmError(
            f"q {tuple(q.shape)} / k {tuple(k.shape)} / v {tuple(v.shape)}: "
            "grouped or mismatched heads are not covered"
        )
    out = torch.empty_like(q)
    if not getattr(attention, "tiled", True):  # the backend needs the whole sequence (Sage scales)
        for b in range(q.shape[0]):
            out[b] = attention(q[b], k[b], v[b])
        return out
    for b in range(q.shape[0]):
        for start in range(0, q.shape[1], TILE):
            stop = min(start + TILE, q.shape[1])
            out[b, start:stop] = attention(q[b, start:stop], k[b], v[b])
    return out


def _wrap(
    kind: str, native: Callable[..., Tensor], attention: Attention, stats: ArmStats, shadow: bool
):
    def fn(q: Tensor, k: Tensor, v: Tensor, *args: Any, **kw: Any) -> Tensor:
        layout = "NHD"
        if kind == "sage":
            layout = kw.pop("tensor_layout", "NHD")
        elif kw.pop("causal", False):
            raise ArmError("causal attention is not covered by the RL-Kernel arm")
        if args or kw:
            raise ArmError(
                f"{kind} attention called with unsupported arguments {args} {sorted(kw)}"
            )
        if layout not in ("NHD", "HND"):
            raise ArmError(f"unknown tensor layout {layout!r}")
        if layout == "HND":
            qq, kk, vv = (t.transpose(1, 2) for t in (q, k, v))
        else:
            qq, kk, vv = q, k, v
        out = strict_attention_nhd(attention, qq, kk, vv)
        if layout == "HND":
            out = out.transpose(1, 2)
        bucket = stats.bucket()
        bucket.calls += 1
        if shadow:
            ref = native(q, k, v, **({"tensor_layout": layout} if kind == "sage" else {}))
            bucket.add(out, ref)
        return out

    return fn


def install(
    modules: list[Any],
    attention: Attention,
    stats: ArmStats,
    *,
    shadow: bool = False,
) -> list[str]:
    """Replace ``sage_attention`` / ``flash_attn_func`` in each module; returns what was patched."""
    patched = []
    for mod in modules:
        for name, kind in (("sage_attention", "sage"), ("flash_attn_func", "flash")):
            native = getattr(mod, name, None)
            if native is None:
                continue
            setattr(mod, name, _wrap(kind, native, attention, stats, shadow))
            patched.append(f"{mod.__name__.rsplit('.', 1)[-1]}.{name}")
    if not patched:
        raise ArmError("no attention call site found in the given modules")
    return patched


# ----------------------------------------------------------------------------- backends (row 46)
SAGE_TILE = 256  # query rows per fp64 attention tile; quantisation sees the whole sequence


def _sage_reference() -> Any:
    name = "_vs3_sage_reference"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / "sage_reference.py"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def sage_ref_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """What SageAttention's quantisers do to one attention call (row 23 reference), ``[T, H, D]``.

    Smooth K, per-thread INT8 Q and K, per-channel FP8 V (the engine's call), then fp64 attention
    on the dequantised values, rounded to the input dtype. The real kernel's accumulation order is
    not modelled (row 23 measures it); this isolates the quantisation error and runs on any GPU.
    """
    ref = _sage_reference()
    qb, kb, vb = q[None], k[None], v[None]
    qc, qs = ref.quant_q_per_thread(qb)
    kc, ks = ref.quant_k_per_thread(ref.smooth_k(kb))
    vc, vs = ref.quant_v_per_channel(vb)
    qd, kd = ref.dequant_q(qc, qs).double(), ref.dequant_k(kc, ks).double()
    vd = (vc.float() * vs[:, None]).double()
    scale = q.shape[-1] ** -0.5
    out = torch.empty(qd.shape, dtype=torch.float64, device=q.device)
    for start in range(0, qd.shape[1], SAGE_TILE):
        stop = min(start + SAGE_TILE, qd.shape[1])
        scores = torch.einsum("blhd,bshd->bhls", qd[:, start:stop], kd) * scale
        out[:, start:stop] = torch.einsum("bhls,bshd->blhd", scores.softmax(-1), vd)
    return out[0].to(q.dtype)


sage_ref_attention.tiled = False  # type: ignore[attr-defined]
BACKENDS = ("golden", "sage_ref")
