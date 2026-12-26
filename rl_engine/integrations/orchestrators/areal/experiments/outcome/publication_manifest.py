# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Publication manifest of a cost-to-quality report (RFC #872, task 21).

The roadmap asks that "configs, seeds, revisions and logs" be published with the report.
This module lists them per run, with sha256 and size, flags revision fields that differ
within a comparison group (matched control "software revisions"), and scans the listed text
files for content that must not be published: absolute paths, e-mail addresses, IPv4
addresses and any extra pattern the caller gives. Hits are counted per file and pattern; the
matched text is never written, and no run file is changed.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

SCHEMA = "rlkernel.areal.outcome.publication_manifest.v1"
# Files of a run directory that make up "configs, seeds, revisions and logs".
RUN_FILES = (
    "run_spec.json",
    "revisions.json",
    "run_record.json",
    "launch/config.yaml",
    "launch/run.json",
    "launch/stats.jsonl",
    "launch/trainer.tail.log",
    "STOP.txt",
    # task 18-20 run files: queue manifest, arm, consistency gate, matched controls, B2 preset
    "manifest.json",
    "arm.json",
    "consistency.json",
    "matching-preflight.json",
    "matching.json",
    "preset_selection.json",
    "preset_evidence.json",
)
EVAL_GLOB = "eval/*/step_*.json"
DEFAULT_PATTERNS = {
    # A path under a placeholder (``<ROOT>/data/x``, ``${HOME}/x``, ``/tmp/rlk-<USER>``) is
    # already redacted and does not count.
    "absolute_path": (
        r"(?<![\w.>}])/(?:home|data|mnt|scratch|tmp|Users|root|lustre|gpfs)/"
        r"(?![\w.-]*[<{$])[\w.-]+"
    ),
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "ipv4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}
# Addresses that are public by design and may stay.
ALLOWED_EMAILS = ("noreply@", "users.noreply.github.com")
TEXT_SUFFIXES = (".json", ".jsonl", ".yaml", ".yml", ".txt", ".log", ".md", ".csv")
MAX_SCAN_BYTES = 64 * 1024 * 1024
# Revision fields compared across the runs of one group.
REVISION_FIELDS = (
    ("rl_kernel", "git", "commit"),
    ("rl_kernel", "c_ext", "sha256_16"),
    ("areal", "commit"),
    ("packages", "areal"),
    ("packages", "vllm"),
    ("packages", "torch"),
    ("packages", "megatron-core"),
    ("packages", "transformer-engine"),
    ("packages", "math-verify"),
    ("model", "config_sha256_16"),
    ("model", "tokenizer_config_sha256_16"),
    ("gpus", "models"),
)


class _AttemptLike(Protocol):
    record: dict[str, Any]
    run_dir: Path | None
    attempt: int
    role: str

    @property
    def run_id(self) -> str: ...


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_text(text: str, patterns: Mapping[str, str]) -> dict[str, int]:
    """Count matches per pattern name (allowed public addresses excluded)."""

    hits: dict[str, int] = {}
    for name, pattern in patterns.items():
        count = 0
        for match in re.finditer(pattern, text):
            value = match.group(0)
            if name == "email" and any(ok in value for ok in ALLOWED_EMAILS):
                continue
            if name == "ipv4" and not all(int(part) <= 255 for part in value.split(".")):
                continue
            count += 1
        if count:
            hits[name] = count
    return hits


def _patterns(extra: Sequence[str]) -> dict[str, str]:
    patterns = dict(DEFAULT_PATTERNS)
    for index, pattern in enumerate(extra):
        re.compile(pattern)
        patterns[f"extra_{index}"] = pattern
    return patterns


def _dig(data: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


def run_entry(attempt: _AttemptLike, patterns: Mapping[str, str]) -> dict[str, Any]:
    record = attempt.record
    revisions = record.get("revisions") or {}
    entry: dict[str, Any] = {
        "run_id": attempt.run_id,
        "arm": record.get("arm"),
        "phase": record.get("phase"),
        "mode": record.get("mode"),
        "seed": record.get("seed"),
        "attempt": attempt.attempt,
        "role": attempt.role,
        "status": record.get("status"),
        "steps": [record.get("steps_completed"), record.get("steps_planned")],
        "protocol": record.get("protocol"),
        "layout": record.get("layout"),
        "revisions": {".".join(path): _dig(revisions, path) for path in REVISION_FIELDS},
        "graders": sorted(
            {
                str(point.get("grader_sha256"))
                for points in (record.get("evals") or {}).values()
                for point in points
                if point.get("grader_sha256")
            }
        ),
        "files": [],
        "redaction_hits": {},
    }
    run_dir = attempt.run_dir
    if run_dir is None:
        entry["files_note"] = "record given without a run directory"
        return entry
    paths = [run_dir / name for name in RUN_FILES if (run_dir / name).is_file()]
    paths += sorted(run_dir.glob(EVAL_GLOB))
    for path in paths:
        relative = path.relative_to(run_dir).as_posix()
        item = {"path": relative, "sha256": sha256_file(path), "bytes": path.stat().st_size}
        entry["files"].append(item)
        if path.suffix in TEXT_SUFFIXES and path.stat().st_size <= MAX_SCAN_BYTES:
            hits = scan_text(path.read_text(encoding="utf-8", errors="replace"), patterns)
            if hits:
                entry["redaction_hits"][relative] = hits
    return entry


def revision_mismatches(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Revision fields with more than one value among the analysis runs of a group."""

    groups: dict[tuple[Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    for entry in entries:
        if entry["role"] == "analysis":
            groups[(entry["phase"], entry["mode"])].append(entry)
    out = []
    for (phase, mode), members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        for field in (".".join(path) for path in REVISION_FIELDS):
            values = {json.dumps(m["revisions"].get(field), sort_keys=True) for m in members}
            if len(values) > 1:
                out.append(
                    {
                        "phase": phase,
                        "mode": mode,
                        "field": field,
                        "values": {m["run_id"]: m["revisions"].get(field) for m in members},
                    }
                )
    return out


def code_revision_default() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def build_manifest(
    attempts: Sequence[_AttemptLike],
    view: ProtocolView,
    *,
    redact_patterns: Sequence[str] = (),
    code_revision: str | None = None,
) -> dict[str, Any]:
    from rl_engine.integrations.orchestrators.areal.experiments import protocol as protocol_module

    patterns = _patterns(redact_patterns)
    entries = [run_entry(a, patterns) for a in sorted(attempts, key=lambda a: a.run_id)]
    source = view.source or protocol_module.DEFAULT_PROTOCOL_PATH.name
    protocol_path = protocol_module.DEFAULT_PROTOCOL_PATH.with_name(source)
    return {
        "schema": SCHEMA,
        "protocol": {
            "label": view.label,
            "file": source,
            "sha256": sha256_file(protocol_path) if protocol_path.is_file() else None,
        },
        "report_code_revision": code_revision or code_revision_default(),
        "seeds": sorted({e["seed"] for e in entries if e["seed"] is not None}, key=str),
        "runs": entries,
        "revision_mismatches": revision_mismatches(entries),
        "redaction": {
            "patterns": sorted(patterns),
            "files_with_hits": sum(len(e["redaction_hits"]) for e in entries),
            "clean": not any(e["redaction_hits"] for e in entries),
        },
    }


def render_manifest(manifest: Mapping[str, Any]) -> str:
    lines = [
        "# Publication manifest",
        "",
        f"Protocol {manifest['protocol']['label']} (`{manifest['protocol']['file']}`, sha256 "
        f"`{manifest['protocol']['sha256']}`); report code `{manifest['report_code_revision']}`;"
        f" seeds {manifest['seeds']}.",
        "",
        "| run | arm | phase | mode | seed | attempt | used | status | steps | RL-Kernel | "
        "`_C` | vLLM | files |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for e in manifest["runs"]:
        rev = e["revisions"]
        commit = rev.get("rl_kernel.git.commit")
        lines.append(
            f"| {e['run_id']} | {e['arm']} | {e['phase']} | {e['mode']} | {e['seed']} | "
            f"{e['attempt']} | {'yes' if e['role'] == 'analysis' else e['role']} | "
            f"{e['status']} | {e['steps'][0]}/{e['steps'][1]} | "
            f"{(commit or 'n/a')[:12]} | {rev.get('rl_kernel.c_ext.sha256_16') or 'n/a'} | "
            f"{rev.get('packages.vllm') or 'n/a'} | {len(e['files'])} |"
        )
    lines.append("")
    if manifest["revision_mismatches"]:
        lines += ["## Revision fields that differ within a group", ""]
        for item in manifest["revision_mismatches"]:
            lines.append(
                f"- {item['phase']} ({item['mode']}) `{item['field']}`: "
                + ", ".join(f"{k} = {v}" for k, v in item["values"].items())
            )
        lines.append("")
    redaction = manifest["redaction"]
    lines += [
        "## Redaction scan",
        "",
        f"Patterns: {', '.join(redaction['patterns'])}. "
        + (
            "No hits."
            if redaction["clean"]
            else f"{redaction['files_with_hits']} file(s) with hits; redact before publishing:"
        ),
        "",
    ]
    for e in manifest["runs"]:
        for path, hits in sorted(e["redaction_hits"].items()):
            counts = ", ".join(f"{k} {v}" for k, v in sorted(hits.items()))
            lines.append(f"- {e['run_id']}/{path}: {counts}")
    return "\n".join(lines) + "\n"


def write_manifest(manifest: Mapping[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out / "MANIFEST.md").write_text(render_manifest(manifest), encoding="utf-8")
