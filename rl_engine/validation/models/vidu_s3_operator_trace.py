# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Operator provenance trace for Vidu S3 rollouts (RFC #1015 row 04).

The trajectory ledger (row 07) says *what bytes* a run produced. This trace says
*which operator produced them*: one record per kernel call, keyed by
``(chunk, step, layer, ordinal)``, with the implementation id, the operator slot,
the dtypes, the quantisation backend, the attention backend, the KV segments an
attention call saw and, for MoE calls, the selected experts.

It plugs into the existing injection point: :func:`trace_kernels` wraps a
:class:`~rl_engine.reference.vidu_s3.block.Kernels` and returns a ``Kernels`` that
records and forwards, so the traced run computes exactly what the untraced run
computes (bitwise; the gate checks it). The streaming session announces
``(chunk, step, layer)`` to ``kernels.trace`` before each block.

Provenance is one of ``strict`` (a registered strict kernel was called), ``golden``
(the eager reference operator of the slot was called) or ``fallback`` (the slot has
a strict kernel in the profile but the call went to the golden: an error under the
strict profile). :func:`check_profile` turns that into a verdict.

Selected experts come from replaying the golden router on the layer input, not from the
kernel under trace; the golden router agrees with the strict one except on exact score
ties (row 18). The record says so
(``experts_source = golden_router_replay``) and stores a digest plus per-expert
counts, never token data.

A kernel hook the trace does not record is refused, so a trace never leaves a call out.

Records carry shapes, dtypes, names and digests of integer routing tensors only:
no activations, no weights.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import Kernels
from rl_engine.reference.vidu_s3.rope import apply_rotary

SCHEMA_VERSION = "vidu_s3.operator_trace/1"
OPS = ("attention", "joint_attention", "rotary", "moe")
PROFILES = ("strict", "performance")
PROVENANCE = ("strict", "golden", "fallback")
QUANT_BACKENDS = ("bf16", "int8", "w4a8")
ATTENTION_BACKENDS = ("eager", "fa4", "flash_attn", "sage", "other")

_GOLDEN_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "attention": ops.attention,
    "rotary": apply_rotary,
}
# Hooks of ``Kernels`` without a record; the phase tables of ``positions`` are inputs, not calls.
_UNRECORDED = ("linear", "norm", "qk_norm_rope", "gelu_mlp", "swiglu_mlp", "embed", "velocity_head")


class TraceError(ValueError):
    """A trace violates the schema or the profile it was checked against."""


@dataclass
class OpRecord:
    chunk: int
    step: int
    layer: int
    ordinal: int  # call index within the (chunk, step, layer) scope
    op: str
    impl: str
    provenance: str
    dtype: str  # dtype of the first tensor input
    shapes: list[list[int]]
    quant: str = "bf16"
    attention_backend: str | None = None
    segments: list[dict[str, Any]] | None = None  # joint attention: name and KV length
    experts: dict[str, Any] | None = None  # MoE: routing summary


def implementation_id(fn: Any) -> str:
    """Stable id of an operator: class + backend for objects, ``module.qualname`` for functions."""
    backend = getattr(fn, "backend", None)
    if backend is not None:
        extra = "+self_replay" if getattr(fn, "self_replay", False) else ""
        return f"{type(fn).__module__}.{type(fn).__qualname__}[{backend}{extra}]"
    name = getattr(fn, "__qualname__", type(fn).__qualname__)
    return f"{getattr(fn, '__module__', type(fn).__module__)}.{name}"


@dataclass
class OperatorTrace:
    """Collects :class:`OpRecord` s; scope is set by the session via :meth:`at`."""

    variant: str
    profile: str = "strict"  # one of PROFILES
    quant: str = "bf16"
    keep_experts: bool = False
    records: list[OpRecord] = field(default_factory=list)
    _scope: tuple[int, int, int] = field(default=(-1, -1, -1), repr=False)
    _ordinal: int = field(default=0, repr=False)
    meta: dict[str, Any] = field(default_factory=dict)

    def at(self, chunk: int, step: int, layer: int) -> None:
        """Announce the block about to run (called by the streaming session)."""
        self._scope = (chunk, step, layer)
        self._ordinal = 0

    def add(self, **kw: Any) -> None:
        chunk, step, layer = self._scope
        self.records.append(
            OpRecord(chunk=chunk, step=step, layer=layer, ordinal=self._ordinal, **kw)
        )
        self._ordinal += 1

    # ................................................................ reports
    def summary(self) -> dict[str, Any]:
        rows: Counter[tuple[str, str, str, str, str | None]] = Counter()
        for r in self.records:
            rows[(r.op, r.impl, r.provenance, r.quant, r.attention_backend)] += 1
        return {
            "calls": len(self.records),
            "by_operator": [
                {
                    "op": op,
                    "impl": impl,
                    "provenance": prov,
                    "quant": quant,
                    "attention_backend": ab,
                    "calls": n,
                }
                for (op, impl, prov, quant, ab), n in sorted(rows.items(), key=str)
            ],
        }

    def to_json(self, kv_window: Mapping[str, Any] | None = None) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "variant": self.variant,
            "profile": self.profile,
            "records": [dataclasses.asdict(r) for r in self.records],
            "summary": self.summary(),
            "meta": dict(self.meta),
        }
        if kv_window is not None:
            doc["kv_window"] = dict(kv_window)
        return doc


def _experts_summary(
    x: Tensor, proj: Tensor, gate: Tensor, expert_bias: Tensor, top_k: int, keep: bool
) -> dict[str, Any]:
    with torch.no_grad():
        r = ops.router(x, proj, gate, expert_bias, top_k)
    idx = r.indices.cpu()
    counts = torch.bincount(idx.flatten(), minlength=int(gate.shape[0]))
    out: dict[str, Any] = {
        "experts_source": "golden_router_replay",
        "top_k": top_k,
        "tokens": int(idx.shape[0]),
        "indices_sha256": hashlib.sha256(idx.numpy().tobytes()).hexdigest(),
        "distinct_experts": int((counts > 0).sum()),
        "max_tokens_per_expert": int(counts.max()),
        "min_margin": float(r.margin.min()) if r.margin is not None else None,
    }
    if keep:
        out["counts"] = counts.tolist()
    return out


def trace_kernels(
    kernels: Kernels,
    trace: OperatorTrace,
    *,
    attention_backend: str | None = None,
    labels: Mapping[str, str] | None = None,
) -> Kernels:
    """Wrap ``kernels`` so every call is recorded and forwarded unchanged.

    ``attention_backend`` names the backend of an attention slot whose callable does not
    say it (one of :data:`ATTENTION_BACKENDS`); a value that contradicts a callable which
    does (:class:`JointAttention`, the golden attention) is refused. ``labels`` overrides
    an operator's implementation id by slot name.
    """
    unknown = [h for h in _UNRECORDED if getattr(kernels, h) is not None]
    if unknown:
        raise TraceError(f"the trace does not record the kernel hooks {unknown}")
    labels = labels or {}
    strict_attention = kernels.joint_attention is not None

    def provenance(slot: str, fn: Any) -> str:
        golden = _GOLDEN_FUNCTIONS.get(slot)
        if golden is not None and fn is golden:
            # a golden attention call in a profile that carries a joint-attention kernel
            # means the strict slot was bypassed
            if slot == "attention" and strict_attention:
                return "fallback"
            return "golden"
        return "strict"

    def backend_of(fn: Any) -> str:
        b = "golden" if fn is ops.attention else getattr(fn, "backend", None)
        known = "eager" if b == "golden" else str(b) if b in ATTENTION_BACKENDS else None
        if known is None:
            return attention_backend or "other"
        if attention_backend not in (None, known):
            raise TraceError(
                f"attention_backend={attention_backend!r}, but {implementation_id(fn)} runs {known}"
            )
        return known

    def wrap_attention(fn: Callable[..., Tensor]) -> Callable[..., Tensor]:
        def call(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            trace.add(
                op="attention",
                impl=labels.get("attention", implementation_id(fn)),
                provenance=provenance("attention", fn),
                dtype=str(q.dtype),
                shapes=[list(q.shape), list(k.shape), list(v.shape)],
                quant=trace.quant,
                attention_backend=backend_of(fn),
            )
            return fn(q, k, v)

        return call

    def wrap_joint(fn: Callable[..., Tensor]) -> Callable[..., Tensor]:
        def call(q: Tensor, segments: Sequence[tuple[str, Tensor, Tensor]]) -> Tensor:
            trace.add(
                op="joint_attention",
                impl=labels.get("joint_attention", implementation_id(fn)),
                provenance="strict",
                dtype=str(q.dtype),
                shapes=[list(q.shape)],
                quant=trace.quant,
                attention_backend=backend_of(fn),
                segments=[{"name": n, "kv_tokens": int(k.shape[0])} for n, k, _ in segments],
            )
            return fn(q, segments)

        return call

    def wrap_rotary(fn: Callable[..., Tensor]) -> Callable[..., Tensor]:
        def call(x: Tensor, *a: Any, **kw: Any) -> Tensor:
            trace.add(
                op="rotary",
                impl=labels.get("rotary", implementation_id(fn)),
                provenance=provenance("rotary", fn),
                dtype=str(x.dtype),
                shapes=[list(x.shape)],
                quant=trace.quant,
            )
            return fn(x, *a, **kw)

        return call

    def wrap_moe(fn: Callable[..., Any]) -> Callable[..., Any]:
        def call(
            x: Tensor, proj: Tensor, gate: Tensor, bias: Tensor, fc1: Tensor, fc2: Tensor, k: int
        ) -> Any:
            trace.add(
                op="moe",
                impl=labels.get("moe", implementation_id(fn)),
                provenance="strict",
                dtype=str(x.dtype),
                shapes=[list(x.shape)],
                quant=trace.quant,
                experts=_experts_summary(x, proj, gate, bias, k, trace.keep_experts),
            )
            return fn(x, proj, gate, bias, fc1, fc2, k)

        return call

    return dataclasses.replace(
        kernels,
        attention=wrap_attention(kernels.attention),
        rotary=wrap_rotary(kernels.rotary),
        joint_attention=(
            None if kernels.joint_attention is None else wrap_joint(kernels.joint_attention)
        ),
        moe=None if kernels.moe is None else wrap_moe(kernels.moe),
        trace=trace,
    )


# ----------------------------------------------------------------------------- validation


def _need(cond: bool, errs: list[str], msg: str) -> None:
    if not cond:
        errs.append(msg)


def validate_trace(doc: Mapping[str, Any]) -> None:
    """Fail closed on a trace document that does not follow the frozen schema."""
    errs: list[str] = []
    _need(doc.get("schema") == SCHEMA_VERSION, errs, f"schema != {SCHEMA_VERSION}")
    allowed = {"schema", "variant", "profile", "records", "summary", "meta", "kv_window"}
    extra = set(doc) - allowed
    _need(not extra, errs, f"unknown top-level fields {sorted(extra)}")
    missing = allowed - {"kv_window"} - set(doc)
    _need(not missing, errs, f"missing top-level fields {sorted(missing)}")
    _need(doc.get("profile") in PROFILES, errs, "profile")
    last: tuple[int, int, int, int] | None = None
    scopes: set[tuple[int, int, int]] = set()
    fields = {f.name for f in dataclasses.fields(OpRecord)}
    for i, r in enumerate(doc.get("records", [])):
        _need(set(r) == fields, errs, f"record {i}: fields {sorted(set(r) ^ fields)}")
        if set(r) != fields:
            continue
        _need(r["op"] in OPS, errs, f"record {i}: op {r['op']!r}")
        _need(r["provenance"] in PROVENANCE, errs, f"record {i}: provenance")
        _need(r["quant"] in QUANT_BACKENDS, errs, f"record {i}: quant {r['quant']!r}")
        ab = r["attention_backend"]
        _need(
            (ab is None) == (r["op"] not in ("attention", "joint_attention")),
            errs,
            f"record {i}: attention_backend only on attention ops",
        )
        _need(ab is None or ab in ATTENTION_BACKENDS, errs, f"record {i}: backend {ab!r}")
        _need(
            (r["segments"] is not None) == (r["op"] == "joint_attention"),
            errs,
            f"record {i}: segments only on joint_attention",
        )
        _need(
            r["experts"] is None or r["op"] == "moe",
            errs,
            f"record {i}: experts only on moe",
        )
        key = (r["chunk"], r["step"], r["layer"], r["ordinal"])
        if last is not None and key[:3] == last[:3]:
            _need(key[3] == last[3] + 1, errs, f"record {i}: ordinal gap in one scope")
        else:
            _need(key[3] == 0, errs, f"record {i}: scope {key[:3]} starts at ordinal {key[3]}")
            _need(key[:3] not in scopes, errs, f"record {i}: scope {key[:3]} appears twice")
            scopes.add(key[:3])
        last = key
    if errs:
        raise TraceError("; ".join(errs[:8]) + (f" (+{len(errs) - 8})" if len(errs) > 8 else ""))


def check_profile(
    records: Iterable[OpRecord | Mapping[str, Any]],
    *,
    profile: str = "strict",
    allow_quant: Sequence[str] = ("bf16",),
    allow_attention: Sequence[str] = ("fa4", "eager"),
) -> list[str]:
    """Violations of ``profile``; an empty list means the trace is clean.

    ``strict`` forbids fallbacks, quantised backends outside ``allow_quant`` and attention
    backends outside ``allow_attention`` (Sage never belongs to the strict profile).
    ``performance`` only forbids unlabelled fallbacks.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    out: list[str] = []
    for r in records:
        d = dataclasses.asdict(r) if isinstance(r, OpRecord) else dict(r)
        where = f"chunk={d['chunk']} step={d['step']} layer={d['layer']} {d['op']}#{d['ordinal']}"
        if d["provenance"] == "fallback":
            out.append(f"{where}: fell back to golden")
        if profile == "strict":
            if d["quant"] not in allow_quant:
                out.append(f"{where}: quant {d['quant']} not allowed")
            ab = d.get("attention_backend")
            if ab is not None and ab not in allow_attention:
                out.append(f"{where}: attention backend {ab} not allowed")
    return out


def trace_digest(trace: OperatorTrace) -> str:
    """Digest of the record list (stable across runs of the same operators)."""
    blob = json.dumps(
        [dataclasses.asdict(r) for r in trace.records], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode()).hexdigest()
