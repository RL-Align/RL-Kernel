# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exact trainer/rollout log-probability gate and the strict forward-evidence schema.

:func:`compare_logprobs` is the in-loop form of ``response_bitwise.compare_fp32_bytes``: a token
matches only when both FP32 log-probabilities have the same bit pattern, so ``+0`` and ``-0``
differ. A nonfinite value on either side is a mismatch, and is also counted on its own. The KL
check is Schulman's k3 estimate of KL(rollout || train), ``exp(r) - 1 - r`` with
``r = train - rollout``, per token in FP64 (a series below ``|r| = 1e-4``, where
``expm1(r) - r`` would cancel) and summed with ``math.fsum``. Every term is positive unless the
two values are equal, so the sum is ``0.0`` exactly when every compared pair agrees in value
(an FP32 k3 cancels to noise at one ulp). ``+0`` against ``-0`` has k3 ``0``, so the bit count
stays the primary gate.
Everything is evaluated on the CPU, so a record does not depend on the producing device.

``rlk.muse.forward_evidence.v1`` (:func:`forward_evidence`) is what each strict forward reports,
trainer and rollout alike; :func:`check_forward_evidence` is the readback verdict over a step's
records: both sides present, every forward fallback free over the expected number of layers,
and one kernel-id set, one variant, one base digest and one ``(weight_version, adapter_sha256)``
pair across all records (``None``, not reported or no adapters, is a value of its own), so a
skipped or stale adapter sync fails.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

__all__ = [
    "FORWARD_EVIDENCE_SCHEMA",
    "MARKER_SCHEMA",
    "check_markers",
    "log_strict_marker",
    "strict_marker",
    "FORWARD_MODES",
    "FORWARD_SIDES",
    "LogprobGate",
    "check_forward_evidence",
    "compare_logprobs",
    "contract_id",
    "forward_evidence",
    "validate_forward_evidence",
]

FORWARD_EVIDENCE_SCHEMA = "rlk.muse.forward_evidence.v1"
FORWARD_SIDES = ("trainer", "rollout")
FORWARD_MODES = ("train", "score", "prefill", "chunked_prefill", "decode", "mixed")
_EVIDENCE_FIELDS = (
    "schema",
    "side",
    "engine",
    "mode",
    "variant",
    "rows",
    "layers",
    "fallback_free",
    "kernel_ids",
    "adapter_sha256",
    "weight_version",
    "base_sha256",
    "tp_rank",
    "tp_world",
)
_TP_SIZES = (1, 2, 4, 8)
_HEX = frozenset("0123456789abcdef")
# Below this |r|, k3 = r^2 (1/2 + r/6 + r^2/24) to FP64 precision; expm1(r) - r would cancel.
_SERIES = 1e-4


@dataclass(frozen=True)
class LogprobGate:
    """The gate over the compared (masked) tokens of one batch."""

    tokens: int
    mismatches: int
    nonfinite: int
    k3_sum: float
    first_difference: Mapping[str, Any] | None

    @property
    def passed(self) -> bool:
        return (
            self.tokens > 0 and self.mismatches == 0 and self.nonfinite == 0 and self.k3_sum == 0.0
        )

    def as_dict(self) -> dict[str, Any]:
        return dict(
            status="PASS" if self.passed else "FAIL",
            tokens=self.tokens,
            mismatches=self.mismatches,
            nonfinite=self.nonfinite,
            k3_sum=self.k3_sum,
            first_difference=None if self.first_difference is None else dict(self.first_difference),
        )


def _flat(
    name: str, value: Tensor | Sequence[Tensor], dtypes: tuple[torch.dtype, ...]
) -> tuple[Tensor, list[int] | None]:
    """The flattened values and, for a sequence, each sample's length."""
    parts = [value] if isinstance(value, Tensor) else value
    if not isinstance(parts, (list, tuple)):
        raise TypeError(f"{name} must be a tensor or a sequence of tensors")
    flat = []
    for part in parts:
        if not isinstance(part, Tensor) or part.dtype not in dtypes:
            raise ValueError(f"{name} must hold {', '.join(map(str, dtypes))} tensors")
        flat.append(part.detach().reshape(-1).cpu())
    lens = None if isinstance(value, Tensor) else [p.numel() for p in flat]
    return (torch.cat(flat) if flat else torch.empty(0, dtype=dtypes[0])), lens


def _check_lens(name: str, lens: list[int] | None, want: list[int] | None) -> None:
    if lens is not None and want is not None and lens != want:
        raise ValueError(f"{name} per-sample lengths {lens} differ from {want}")


def _bits(value: Tensor) -> str:
    return f"0x{int(value.view(torch.int32)) & 0xFFFFFFFF:08x}"


def compare_logprobs(
    train: Tensor | Sequence[Tensor],
    rollout: Tensor | Sequence[Tensor],
    mask: Tensor | Sequence[Tensor] | None = None,
) -> LogprobGate:
    """Gate FP32 trainer against rollout log-probabilities, token by token.

    Each argument is a tensor or a sequence of per-sample tensors (flattened and concatenated
    in order; two sequences must agree sample by sample); ``mask`` selects the compared tokens
    (``0`` or ``1``, e.g. a loss mask; default all). ``first_difference.token_index`` counts in
    the flattened, unmasked order.
    """
    t, t_lens = _flat("train", train, (torch.float32,))
    r, r_lens = _flat("rollout", rollout, (torch.float32,))
    if t.shape != r.shape:
        raise ValueError(f"train has {t.numel()} tokens, rollout {r.numel()}")
    _check_lens("rollout", r_lens, t_lens)
    if mask is None:
        keep = torch.ones(t.numel(), dtype=torch.bool)
    else:
        m, m_lens = _flat(
            "mask", mask, (torch.bool, torch.uint8, torch.int32, torch.int64, torch.float32)
        )
        if m.shape != t.shape:
            raise ValueError(f"mask has {m.numel()} entries for {t.numel()} tokens")
        _check_lens("mask", m_lens, t_lens or r_lens)
        if not ((m == 0) | (m == 1)).all():
            raise ValueError("mask entries must be 0 or 1")
        keep = m != 0
    index = keep.nonzero().flatten()
    t, r = t[keep], r[keep]
    finite = torch.isfinite(t) & torch.isfinite(r)
    differ = (t.view(torch.int32) != r.view(torch.int32)) | ~finite
    first = None
    if bool(differ.any()):
        i = int(differ.nonzero()[0])
        first = dict(
            token_index=int(index[i]),
            train=float(t[i]),
            rollout=float(r[i]),
            train_bits=_bits(t[i]),
            rollout_bits=_bits(r[i]),
        )
    d = t[finite].double() - r[finite].double()
    k3 = torch.where(d.abs() < _SERIES, d * d * (0.5 + d * (1 / 6 + d / 24)), torch.expm1(d) - d)
    return LogprobGate(
        tokens=int(t.numel()),
        mismatches=int(differ.sum()),
        nonfinite=int((~finite).sum()),
        k3_sum=math.fsum(k3.tolist()),
        first_difference=first,
    )


def _digest_or_none(name: str, value: Any) -> None:
    if value is not None and not (
        isinstance(value, str) and len(value) == 64 and set(value) <= _HEX
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest or None")


def _count(name: str, value: Any, low: int) -> None:
    if type(value) is not int or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")


def validate_forward_evidence(record: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-ready copy of one ``rlk.muse.forward_evidence.v1`` record; anything missing,
    extra or ill-typed raises ``ValueError``."""
    if not isinstance(record, Mapping):
        raise ValueError("forward evidence must be a mapping")
    if set(record) != set(_EVIDENCE_FIELDS):
        missing = sorted(set(_EVIDENCE_FIELDS) - set(record))
        extra = sorted(set(record) - set(_EVIDENCE_FIELDS))
        raise ValueError(f"forward evidence fields differ: {missing=} {extra=}")
    out = {key: record[key] for key in _EVIDENCE_FIELDS}
    if out["schema"] != FORWARD_EVIDENCE_SCHEMA:
        raise ValueError(f"schema must be {FORWARD_EVIDENCE_SCHEMA!r}, got {out['schema']!r}")
    if out["side"] not in FORWARD_SIDES:
        raise ValueError(f"side must be one of {FORWARD_SIDES}, got {out['side']!r}")
    if out["mode"] not in FORWARD_MODES:
        raise ValueError(f"mode must be one of {FORWARD_MODES}, got {out['mode']!r}")
    for key in ("engine", "variant"):
        if not isinstance(out[key], str) or not out[key]:
            raise ValueError(f"{key} must be a non-empty string")
    _count("rows", out["rows"], 1)
    _count("layers", out["layers"], 1)
    if type(out["fallback_free"]) is not bool:
        raise ValueError("fallback_free must be a bool")
    ids = out["kernel_ids"]
    if (
        not isinstance(ids, (list, tuple))
        or not ids
        or not all(isinstance(k, str) and k for k in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("kernel_ids must be distinct non-empty strings")
    out["kernel_ids"] = sorted(ids)
    _digest_or_none("adapter_sha256", out["adapter_sha256"])
    _digest_or_none("base_sha256", out["base_sha256"])
    if out["weight_version"] is not None:
        _count("weight_version", out["weight_version"], 0)
    if out["tp_world"] not in _TP_SIZES or type(out["tp_world"]) is not int:
        raise ValueError(f"tp_world must be one of {_TP_SIZES}")
    _count("tp_rank", out["tp_rank"], 0)
    if out["tp_rank"] >= out["tp_world"]:
        raise ValueError("tp_rank must be below tp_world")
    return out


def forward_evidence(
    *,
    side: str,
    engine: str,
    mode: str,
    variant: str,
    rows: int,
    layers: int,
    kernel_ids: Sequence[str],
    fallback_free: bool,
    adapter_sha256: str | None = None,
    weight_version: int | None = None,
    base_sha256: str | None = None,
    tp_rank: int = 0,
    tp_world: int = 1,
) -> dict[str, Any]:
    """One validated ``rlk.muse.forward_evidence.v1`` record."""
    return validate_forward_evidence(
        dict(
            schema=FORWARD_EVIDENCE_SCHEMA,
            side=side,
            engine=engine,
            mode=mode,
            variant=variant,
            rows=rows,
            layers=layers,
            fallback_free=fallback_free,
            kernel_ids=list(kernel_ids),
            adapter_sha256=adapter_sha256,
            weight_version=weight_version,
            base_sha256=base_sha256,
            tp_rank=tp_rank,
            tp_world=tp_world,
        )
    )


def check_forward_evidence(
    records: Iterable[Mapping[str, Any]], *, expected_layers: int
) -> dict[str, Any]:
    """Readback verdict over one step's forward-evidence records (both sides).

    Every record of the step must carry the same ``(weight_version, adapter_sha256)``: a
    trainer at a newer version than the rollout (a skipped sync), or adapters on one side only
    (``None`` against a digest), fails. ``adapter`` is that pair when it is unique.
    """
    _count("expected_layers", expected_layers, 1)
    problems: list[str] = []
    valid = []
    for i, record in enumerate(records):
        try:
            valid.append(validate_forward_evidence(record))
        except ValueError as exc:
            problems.append(f"record {i}: {exc}")
    for side in FORWARD_SIDES:
        if not any(r["side"] == side for r in valid):
            problems.append(f"no {side} forward evidence")
    for r in valid:
        where = f"{r['side']} {r['engine']} {r['mode']} forward"
        if not r["fallback_free"]:
            problems.append(f"{where} fell back")
        if r["layers"] != expected_layers:
            problems.append(f"{where} visited {r['layers']} of {expected_layers} layers")
    kernels = sorted({tuple(r["kernel_ids"]) for r in valid})
    if len(kernels) > 1:
        problems.append(f"kernel ids differ across forwards: {[list(k) for k in kernels]}")
    variants = sorted({r["variant"] for r in valid})
    if len(variants) > 1:
        problems.append(f"variants differ across forwards: {variants}")
    bases = sorted({r["base_sha256"] for r in valid}, key=str)
    if len(bases) > 1:
        problems.append(f"base weight digests differ across forwards: {bases}")
    per_side = {
        side: {(r["weight_version"], r["adapter_sha256"]) for r in valid if r["side"] == side}
        for side in FORWARD_SIDES
    }
    pairs = set().union(*per_side.values())
    if len(pairs) > 1:
        shown = {side: sorted(seen, key=str) for side, seen in per_side.items()}
        problems.append(
            f"adapters differ across forwards (weight_version, adapter_sha256): {shown}"
        )
    pair = next(iter(pairs)) if len(pairs) == 1 else None
    return dict(
        status="FAIL" if problems else "PASS",
        records=len(valid),
        problems=problems,
        kernel_ids=list(kernels[0]) if len(kernels) == 1 else None,
        adapter=None if pair is None else dict(weight_version=pair[0], adapter_sha256=pair[1]),
    )


# --------------------------------------------------------------------------- strict-class marker
# Plan item 14: every rank of both sides logs one marker line at model construction and writes the
# same fields as JSON; the gate asserts one contract across all markers, both sides present and no
# native SGLang class. ``contract`` is read from the live L1 model (its forward-evidence kernel ids,
# LoRA profile included), never a literal. Added for the Miles track (CONTRACTS.md, Track M).
MARKER_SCHEMA = "rlk.muse.strict_marker.v1"
_MARKER_FIELDS = (
    "schema",
    "side",
    "engine",
    "module",
    "cls",
    "strict",
    "contract",
    "tree",
    "variant",
    "tp_rank",
    "tp_world",
    "gen2",
)
_NATIVE_MODULE_PREFIXES = ("sglang.srt.models.", "torchtitan.models.", "miles.backends.")


def contract_id(kernel_ids: Sequence[str]) -> str:
    """The marker's contract id from an L1 model's forward-evidence kernel ids."""
    ids = list(kernel_ids)
    if not ids or not all(isinstance(k, str) and k for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("kernel_ids must be distinct non-empty strings")
    return "+".join(sorted(ids))


def strict_marker(
    *,
    side: str,
    engine: str,
    model: Any,
    contract: str,
    variant: str,
    tp_rank: int,
    tp_world: int,
    tree: str | None = None,
    gen2: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One validated ``rlk.muse.strict_marker.v1`` record for ``model`` (the engine's model object)."""
    import os

    if side not in FORWARD_SIDES:
        raise ValueError(f"side must be one of {FORWARD_SIDES}")
    if not isinstance(contract, str) or not contract:
        raise ValueError("contract must be a non-empty string")
    _count("tp_rank", tp_rank, 0)
    if tp_world not in _TP_SIZES or tp_rank >= tp_world:
        raise ValueError(f"bad TP rank {tp_rank} of {tp_world}")
    if gen2 is None:
        gen2 = dict(
            overlay=os.environ.get("RL_KERNEL_MUSE_OVERLAY", "0") == "1",
            gen2=os.environ.get("RL_KERNEL_MUSE_GEN2", "0") == "1",
            ops=[o for o in os.environ.get("RL_KERNEL_MUSE_GEN2_OPS", "").split(",") if o],
        )
    cls = type(model)
    return dict(
        schema=MARKER_SCHEMA,
        side=side,
        engine=engine,
        module=cls.__module__,
        cls=cls.__name__,
        strict=bool(getattr(model, "rlk_strict", False)),
        contract=contract,
        tree=tree,
        variant=variant,
        tp_rank=tp_rank,
        tp_world=tp_world,
        gen2=dict(gen2),
    )


def log_strict_marker(record: Mapping[str, Any], readback_dir: str | None = None) -> str:
    """Log the item-14 marker line and write ``marker-<side>-<host>-<pid>.json``; returns the line."""
    import json
    import logging
    import os
    import socket

    line = (
        f"RLK strict MuseGlimmer contract={record['contract']} tree={record['tree']} "
        f"variant={record['variant']} tp={record['tp_rank']}/{record['tp_world']} "
        f"side={record['side']} module={record['module']}"
    )
    logging.getLogger("rl_engine.muse.marker").warning(line)
    print(line, flush=True)
    out = readback_dir if readback_dir is not None else os.environ.get("RL_KERNEL_MUSE_READBACK_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        name = f"marker-{record['side']}-{socket.gethostname()}-{os.getpid()}.json"
        with open(os.path.join(out, name), "w") as fh:
            json.dump(dict(record), fh, sort_keys=True)
    return line


def check_markers(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_sides: Sequence[str] = FORWARD_SIDES,
    expect_strict: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Verdict over a run's markers: every expected side present, one contract, one gen-2 switch,
    strict classes only (``expect_strict`` may mark a side native, e.g. NC-B's rollout)."""
    expect = {side: True for side in expected_sides}
    expect.update(expect_strict or {})
    problems: list[str] = []
    seen = []
    for i, rec in enumerate(records):
        # required fields present (extra descriptive keys, e.g. T's ``lora``/``layers``, are allowed)
        if not isinstance(rec, Mapping) or not set(_MARKER_FIELDS) <= set(rec) or rec.get("schema") != MARKER_SCHEMA:
            problems.append(f"marker {i}: not a {MARKER_SCHEMA} record")
            continue
        seen.append(rec)
    for side in expected_sides:
        if not any(r["side"] == side for r in seen):
            problems.append(f"no {side} marker")
    for r in seen:
        want = expect.get(r["side"], True)
        native = r["module"].startswith(_NATIVE_MODULE_PREFIXES)
        is_strict = bool(r["strict"]) and not native
        if is_strict != want:
            problems.append(
                f"{r['side']} {r['engine']} rank {r['tp_rank']}: class {r['module']}.{r['cls']} "
                f"is {'strict' if is_strict else 'native'}, expected {'strict' if want else 'native'}"
            )
        if r["tp_world"] != 1:
            problems.append(f"{r['side']} marker at TP {r['tp_world']}: TP>1 not yet qualified (milestone TP-F)")
    strict = [r for r in seen if bool(r["strict"])]
    contracts = sorted({r["contract"] for r in strict})
    if len(contracts) > 1:
        problems.append(f"contract ids differ across ranks/sides: {contracts}")
    # the switches that are ON (T and S write {env name: value or null}; unset == null == "0")
    for r in seen:
        if not isinstance(r["gen2"], Mapping):
            problems.append(f"{r['side']} {r['engine']} rank {r['tp_rank']}: marker has no gen-2 switch record")
    gens = sorted({
        json.dumps({k: v for k, v in r["gen2"].items() if v not in (None, "", "0", False, [])}, sort_keys=True)
        for r in seen if isinstance(r["gen2"], Mapping)
    })
    if len(gens) > 1:
        problems.append(f"gen-2 switches differ across ranks/sides: {gens}")
    return dict(
        status="FAIL" if problems else "PASS",
        markers=len(seen),
        problems=problems,
        contract=contracts[0] if len(contracts) == 1 else None,
        modules=sorted({f"{r['side']}:{r['module']}.{r['cls']}" for r in seen}),
    )
