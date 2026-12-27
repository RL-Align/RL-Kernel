# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Frozen Vidu S3 trajectory-evidence schema and validator (RFC #1015 row 07).

The streaming-vs-replay gate (row 14) and the sealed-noise gate (row 26) both
produce a :class:`~rl_engine.validation.models.vidu_s3_trajectory.Ledger` and a
:func:`~rl_engine.validation.models.vidu_s3_trajectory.gate_report` verdict. This
module freezes their JSON form under :data:`SCHEMA_VERSION` so reports from
different machines, TP layouts or PRs can be compared and rejected when they do
not follow it.

A document (``vidu_s3.trajectory_evidence/1``) has these top-level fields; any
other field is rejected:

``schema``      the version string above;
``label``       free text naming the execution path (``stream``, ``replay`` ...);
``variant``     one of the four backbones;
``entries``     per-``(chunk, step, layer, stream, name)`` records
                ``{"key": {...}, "dtype", "shape", "digest"}`` in call order:
                velocity / latent per chunk, step and stream, layer hidden states
                and committed KV;
``noise``       the noise-draw ledger, one record per generator draw;
``kv_window``   (optional) identity of the KV window: layout, sink and window
                sizes, kept and evicted chunks, committed step per chunk;
``report``      (optional) the ``gate_report`` verdict including the first-drift
                locator (``first_drift`` / ``noise_drift``);
``meta``        (optional) flat dict of strings / numbers / booleans.

Digests are sha256 of tensor bytes; documents carry no tensors and no weights.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from rl_engine.validation.models.vidu_s3_trajectory import Entry, EntryKey, Ledger, gate_report

SCHEMA_VERSION = "vidu_s3.trajectory_evidence/1"
SUPPORTED_VERSIONS = (SCHEMA_VERSION,)
VARIANTS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")

# (stream, name) -> (layer rule, step rule); "layer" and "step" are -1 when absent.
#   "any" = >= 0 ; "none" = -1 ; "step" = >= 0 ; "euler" = >= 1 (Euler steps only)
VOCAB: dict[tuple[str, str], tuple[str, str]] = {
    ("video", "hidden"): ("any", "any_or_none"),
    ("audio", "hidden"): ("any", "any_or_none"),
    ("refs", "hidden"): ("any", "any_or_none"),
    ("caption", "hidden"): ("any", "any_or_none"),
    ("video", "velocity"): ("none", "euler"),
    ("video", "latent"): ("none", "euler"),
    ("kv", "k"): ("any", "step"),
    ("kv", "v"): ("any", "step"),
    ("kv", "audio_k"): ("any", "step"),
    ("kv", "audio_v"): ("any", "step"),
}
NOISE_NAMES = ("chunk_noise", "renoise_avatar_head")
_TOP_REQUIRED = ("schema", "label", "variant", "entries", "noise")
_TOP_OPTIONAL = ("kv_window", "report", "meta")
_KEY_FIELDS = ("chunk", "step", "layer", "stream", "name")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_DTYPE = re.compile(r"^torch\.[a-z0-9_]+$")
_KV_LAYOUTS = ("avatar-pro", "avatar-mini", "editing")


class EvidenceSchemaError(ValueError):
    """The document does not follow the frozen schema (lists every violation)."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        more = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        super().__init__(f"{len(violations)} schema violation(s): {violations[:5]}{more}")


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _check_key(key: Any, where: str, bad: list[str]) -> bool:
    if not isinstance(key, Mapping) or set(key) != set(_KEY_FIELDS):
        bad.append(f"{where}: key must have exactly {list(_KEY_FIELDS)}")
        return False
    ok = True
    for f in ("chunk", "step", "layer"):
        if not _is_int(key[f]) or key[f] < -1:
            bad.append(f"{where}: key.{f} must be an int >= -1")
            ok = False
    for f in ("stream", "name"):
        if not isinstance(key[f], str):
            bad.append(f"{where}: key.{f} must be a string")
            ok = False
    if ok and key["chunk"] < 0:
        bad.append(f"{where}: key.chunk must be >= 0")
        ok = False
    return ok


def _check_record(rec: Any, where: str, bad: list[str]) -> Mapping[str, Any] | None:
    if not isinstance(rec, Mapping) or set(rec) != {"key", "dtype", "shape", "digest"}:
        bad.append(f"{where}: record must have exactly key, dtype, shape, digest")
        return None
    good = _check_key(rec["key"], where, bad)
    if not (isinstance(rec["dtype"], str) and _DTYPE.match(rec["dtype"])):
        bad.append(f"{where}: dtype {rec['dtype']!r} is not a torch dtype string")
    sh = rec["shape"]
    if not (isinstance(sh, (list, tuple)) and all(_is_int(d) and d >= 0 for d in sh)):
        bad.append(f"{where}: shape must be a list of non-negative ints")
    if not (isinstance(rec["digest"], str) and _HEX64.match(rec["digest"])):
        bad.append(f"{where}: digest must be 64 lowercase hex characters")
    return rec["key"] if good else None


def _rule(value: int, rule: str) -> bool:
    return {
        "any": value >= 0,
        "none": value == -1,
        "step": value >= 0,
        "euler": value >= 1,
        "any_or_none": value >= -1,
    }[rule]


def _check_entries(entries: Any, bad: list[str]) -> set[tuple[Any, ...]]:
    seen: set[tuple[Any, ...]] = set()
    if not isinstance(entries, list):
        bad.append("entries: must be a list")
        return seen
    for i, rec in enumerate(entries):
        where = f"entries[{i}]"
        key = _check_record(rec, where, bad)
        if key is None:
            continue
        ident = tuple(key[f] for f in _KEY_FIELDS)
        rules = VOCAB.get((key["stream"], key["name"]))
        if rules is None:
            bad.append(f"{where}: unknown stream/name {key['stream']}.{key['name']}")
        else:
            if not _rule(key["layer"], rules[0]):
                bad.append(
                    f"{where}: layer {key['layer']} invalid for {key['stream']}.{key['name']}"
                )
            if not _rule(key["step"], rules[1]):
                bad.append(f"{where}: step {key['step']} invalid for {key['stream']}.{key['name']}")
        if ident in seen:
            bad.append(f"{where}: duplicate key {ident}")
        seen.add(ident)
    chunks = [
        r["key"]["chunk"]
        for r in entries
        if isinstance(r, Mapping)
        and isinstance(r.get("key"), Mapping)
        and _is_int(r["key"].get("chunk"))
    ]
    if any(b < a for a, b in zip(chunks, chunks[1:])):
        bad.append("entries: chunks must be non-decreasing (call order)")
    return seen


def _check_noise(noise: Any, bad: list[str]) -> None:
    if not isinstance(noise, list):
        bad.append("noise: must be a list")
        return
    last = -1
    renoise = 0
    for i, rec in enumerate(noise):
        where = f"noise[{i}]"
        key = _check_record(rec, where, bad)
        if key is None:
            continue
        if key["stream"] != "noise" or key["name"] not in NOISE_NAMES:
            bad.append(f"{where}: must be stream 'noise' with name in {list(NOISE_NAMES)}")
            continue
        if key["step"] != -1 or key["layer"] != -1:
            bad.append(f"{where}: noise draws carry step=-1 and layer=-1")
        if key["name"] == "renoise_avatar_head":
            renoise += 1
            if key["chunk"] != 0 or renoise > 1:
                bad.append(f"{where}: renoise_avatar_head is drawn once, for chunk 0")
        else:
            if key["chunk"] <= last:
                bad.append(f"{where}: chunk_noise chunks must strictly increase")
            last = key["chunk"]


def _check_kv_window(kv: Any, bad: list[str]) -> None:
    if not isinstance(kv, Mapping):
        bad.append("kv_window: must be an object")
        return
    need = {
        "layout",
        "sink_chunks",
        "window_chunks",
        "kept_chunks",
        "evicted_chunks",
        "commit_steps",
        "past_frames",
        "past_audio",
    }
    if set(kv) != need:
        bad.append(f"kv_window: fields must be exactly {sorted(need)}")
        return
    if kv["layout"] not in _KV_LAYOUTS:
        bad.append(f"kv_window: layout {kv['layout']!r} not in {list(_KV_LAYOUTS)}")
    for f in ("sink_chunks", "window_chunks", "past_frames", "past_audio"):
        if not _is_int(kv[f]) or kv[f] < 0:
            bad.append(f"kv_window.{f}: must be an int >= 0")
    lists = {}
    for f in ("kept_chunks", "evicted_chunks"):
        v = kv[f]
        if not (isinstance(v, list) and all(_is_int(c) and c >= 0 for c in v)):
            bad.append(f"kv_window.{f}: must be a list of chunk ids")
            return
        if v != sorted(set(v)):
            bad.append(f"kv_window.{f}: must be sorted and unique")
        lists[f] = set(v)
    if lists["kept_chunks"] & lists["evicted_chunks"]:
        bad.append("kv_window: a chunk cannot be both kept and evicted")
    cs = kv["commit_steps"]
    if not isinstance(cs, Mapping):
        bad.append("kv_window.commit_steps: must map chunk -> step")
        return
    known = {str(c) for c in lists["kept_chunks"] | lists["evicted_chunks"]}
    for c, s in cs.items():
        if str(c) not in known:
            bad.append(f"kv_window.commit_steps: chunk {c} is neither kept nor evicted")
        if not _is_int(s) or s < 0:
            bad.append(f"kv_window.commit_steps[{c}]: must be an int >= 0")


def _check_drift(d: Any, where: str, bad: list[str]) -> bool:
    if d is None:
        return False
    need = set(_KEY_FIELDS) | {"reason", "max_abs_diff"}
    if not isinstance(d, Mapping) or not (set(_KEY_FIELDS) | {"reason"} <= set(d) <= need):
        bad.append(f"report.{where}: must hold the key fields and a reason")
        return True
    if not isinstance(d["reason"], str) or not d["reason"]:
        bad.append(f"report.{where}: reason must be a non-empty string")
    m = d.get("max_abs_diff")
    if m is not None and not isinstance(m, (int, float)):
        bad.append(f"report.{where}: max_abs_diff must be a number or null")
    return True


def _check_report(
    rep: Any, entry_keys: set[tuple[Any, ...]], n_entries: int, bad: list[str]
) -> None:
    need = {
        "reference",
        "candidate",
        "compared_entries",
        "noise_draws",
        "first_drift",
        "noise_drift",
        "pass",
    }
    if not isinstance(rep, Mapping) or not need <= set(rep):
        bad.append(f"report: must contain {sorted(need)}")
        return
    extra = set(rep) - need - {"window"}
    if extra:
        bad.append(f"report: unexpected fields {sorted(extra)}")
    for f in ("compared_entries", "noise_draws"):
        if not _is_int(rep[f]) or rep[f] < 0:
            bad.append(f"report.{f}: must be an int >= 0")
    if _is_int(rep["compared_entries"]) and rep["compared_entries"] > n_entries:
        bad.append("report.compared_entries exceeds the number of entries")
    if not isinstance(rep["pass"], bool):
        bad.append("report.pass: must be a bool")
        return
    fd = _check_drift(rep["first_drift"], "first_drift", bad)
    nd = _check_drift(rep["noise_drift"], "noise_drift", bad)
    if rep["pass"] == (fd or nd):
        bad.append("report.pass must be true exactly when there is no first_drift or noise_drift")
    if fd and isinstance(rep["first_drift"], Mapping):
        d = rep["first_drift"]
        ident = tuple(d.get(f) for f in _KEY_FIELDS)
        if (
            not str(d.get("reason", "")).startswith("missing in reference")
            and ident not in entry_keys
        ):
            bad.append("report.first_drift: locator does not name an entry of this document")


def validate_evidence(doc: Any) -> None:
    """Raise :class:`EvidenceSchemaError` unless ``doc`` follows the frozen schema."""
    bad: list[str] = []
    if not isinstance(doc, Mapping):
        raise EvidenceSchemaError(["document must be an object"])
    if doc.get("schema") not in SUPPORTED_VERSIONS:
        raise EvidenceSchemaError(
            [f"unsupported schema {doc.get('schema')!r}; want {SCHEMA_VERSION!r}"]
        )
    missing = [f for f in _TOP_REQUIRED if f not in doc]
    unknown = sorted(set(doc) - set(_TOP_REQUIRED) - set(_TOP_OPTIONAL))
    if missing:
        bad.append(f"missing fields {missing}")
    if unknown:
        bad.append(f"unknown fields {unknown}")
    if missing:
        raise EvidenceSchemaError(bad)
    if not isinstance(doc["label"], str) or not doc["label"]:
        bad.append("label: must be a non-empty string")
    if doc["variant"] not in VARIANTS:
        bad.append(f"variant {doc['variant']!r} not in {list(VARIANTS)}")
    keys = _check_entries(doc["entries"], bad)
    _check_noise(doc["noise"], bad)
    if "kv_window" in doc:
        _check_kv_window(doc["kv_window"], bad)
    if "report" in doc:
        _check_report(
            doc["report"], keys, len(doc["entries"]) if isinstance(doc["entries"], list) else 0, bad
        )
    if "meta" in doc:
        m = doc["meta"]
        if not (
            isinstance(m, Mapping)
            and all(
                isinstance(k, str) and isinstance(v, (str, int, float, bool)) for k, v in m.items()
            )
        ):
            bad.append("meta: must be a flat object of strings, numbers and booleans")
    if bad:
        raise EvidenceSchemaError(bad)


# ----------------------------------------------------------------------------- build / read
def _record(e: Entry) -> dict[str, Any]:
    k = e.key
    return {
        "key": {f: getattr(k, f) for f in _KEY_FIELDS},
        "dtype": e.dtype,
        "shape": list(e.shape),
        "digest": e.digest,
    }


def kv_window_identity(cache: Any) -> dict[str, Any]:
    """Identity of a :class:`~rl_engine.models.vidu_s3.kv_cache.BlockCausalKVCache` window."""
    return {
        "layout": cache.layout,
        "sink_chunks": (
            cache.sink_chunks if cache.layout != "editing" else cache.numerics.sink_frames
        ),
        "window_chunks": (
            cache.window_chunks
            if cache.layout != "editing"
            else cache.numerics.cache_frames - cache.numerics.sink_frames
        ),
        "kept_chunks": list(cache.kept_chunks),
        "evicted_chunks": sorted(cache.evicted),
        "commit_steps": {str(e.chunk): e.commit_step for e in cache.entries},
        "past_frames": cache.past_frames,
        "past_audio": cache.past_audio,
    }


def evidence_document(
    ledger: Ledger,
    *,
    variant: str,
    kv_window: Mapping[str, Any] | None = None,
    report: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """JSON-ready, validated evidence document of one ledger."""
    doc: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "label": ledger.label,
        "variant": variant,
        "entries": [_record(e) for e in ledger.entries],
        "noise": [_record(e) for e in ledger.noise],
    }
    if kv_window is not None:
        doc["kv_window"] = dict(kv_window)
    if report is not None:
        doc["report"] = json.loads(json.dumps(report))
    if meta is not None:
        doc["meta"] = dict(meta)
    validate_evidence(doc)
    return doc


def ledger_from_document(doc: Mapping[str, Any]) -> Ledger:
    """Rebuild a digest-only :class:`Ledger` from a validated document."""
    validate_evidence(doc)

    def entry(r: Mapping[str, Any]) -> Entry:
        return Entry(EntryKey(**r["key"]), r["dtype"], tuple(r["shape"]), r["digest"])

    led = Ledger(doc["label"])
    led.entries = [entry(r) for r in doc["entries"]]
    led.noise = [entry(r) for r in doc["noise"]]
    return led


def compare_documents(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    keys: Iterable[EntryKey] | None = None,
) -> dict[str, Any]:
    """``gate_report`` between two evidence documents (first-drift locator included)."""
    if reference["variant"] != candidate["variant"]:
        raise ValueError("documents come from different variants")
    return gate_report(ledger_from_document(reference), ledger_from_document(candidate), keys=keys)


def first_drift_locator(doc: Mapping[str, Any]) -> str | None:
    """Human-readable locator of the first drift recorded in ``doc['report']``, if any."""
    validate_evidence(doc)
    rep = doc.get("report")
    if rep is None or rep["first_drift"] is None:
        return None
    d = rep["first_drift"]
    return f"{EntryKey(*(d[f] for f in _KEY_FIELDS)).label()}: {d['reason']}"


def load_evidence(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    validate_evidence(doc)
    return doc
