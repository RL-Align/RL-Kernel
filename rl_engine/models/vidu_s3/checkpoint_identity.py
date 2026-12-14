# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checkpoint identity of the released Vidu S3 stack (RFC #1015 row 01).

Every number the Vidu S3 rows report is only meaningful against one exact set of
released files. This module pins that set and checks a local copy against it:

* the code commit of ``shengshu-ai/Vidu-S3`` and the revisions of ``GensPI/Vidu-S3``
  and the three external encoders (T5Gemma, Wan2.2 VAE, wav2vec2);
* a manifest of every file of the weights repository at that revision, with its
  size and its SHA-256 (the Hugging Face LFS object id; small non-LFS files carry
  the git blob id instead) plus the file lists of the encoders the offline CLI loads;
* the licence territory gate: the released licence excludes the European Union,
  the United Kingdom, the United States and the Republic of Korea unless separate
  written authorisation exists, so a run states its territory and authorisation
  explicitly and a mismatch raises.

The manifest (``data/checkpoint_identity.json``) holds public repository metadata
only: names, sizes and hashes of files anyone can list. It holds no weights and no
weight-derived value. All checks are fail closed: a missing, extra, resized or
rehashed file is an error, never a warning.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "vidu_s3.checkpoint_identity/1"
MANIFEST_PATH = pathlib.Path(__file__).resolve().parent / "data" / "checkpoint_identity.json"

CODE_REPO = "shengshu-ai/Vidu-S3"
CODE_COMMIT = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
WEIGHTS_REPO = "GensPI/Vidu-S3"
WEIGHTS_REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
EXTERNAL_SOURCES: dict[str, str] = {
    "google/t5gemma-9b-9b-prefixlm-it": "b72b180286acafe42287e8287684dd49e0a7b846",
    "Wan-AI/Wan2.2-TI2V-5B": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
    "facebook/wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
}
GATED_SOURCES = frozenset({"google/t5gemma-9b-9b-prefixlm-it"})

# ``LICENSE`` of the weights repository, Section I.6 ("Excluded Territories").
EXCLUDED_TERRITORIES = {
    "EU": "European Union",
    "GB": "United Kingdom",
    "US": "United States",
    "KR": "Republic of Korea",
}
EU_MEMBER_STATES = frozenset(
    "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
)

_CHUNK = 1 << 22


class IdentityError(ValueError):
    """The pinned identity does not hold; nothing may be reported against this copy."""


class LicenseError(IdentityError):
    """The licence territory gate refused the run."""


@dataclass(frozen=True)
class Territory:
    """Where a run happens and whether separate written authorisation covers it."""

    code: str
    authorised: bool = False

    @property
    def excluded(self) -> bool:
        code = self.code.upper()
        return code in EXCLUDED_TERRITORIES or code in EU_MEMBER_STATES


def license_gate(territory: Territory) -> dict[str, Any]:
    """Return the gate record, or raise :class:`LicenseError`.

    A territory outside the excluded list passes. An excluded territory passes only
    with explicit separate written authorisation (licence Section II.3), and the
    record says so: the gate never infers authorisation.
    """
    code = territory.code.strip().upper()
    if len(code) != 2 or not code.isalpha():
        raise LicenseError(f"territory must be an ISO 3166-1 alpha-2 code, got {territory.code!r}")
    excluded = Territory(code, territory.authorised).excluded
    if excluded and not territory.authorised:
        raise LicenseError(
            f"territory {code} is an Excluded Territory of the Vidu S3 licence; "
            "a run there needs separate written authorisation from the licensor "
            "(pass authorised=True only if it exists)"
        )
    return {
        "territory": code,
        "excluded_territory": excluded,
        "separate_written_authorisation": bool(territory.authorised) if excluded else None,
        "license_source": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}:LICENSE",
        "excluded_list": sorted(EXCLUDED_TERRITORIES.values()),
    }


def git_blob_sha1(path: pathlib.Path) -> str:
    """Git object id of a file (how Hugging Face identifies small non-LFS files)."""
    size = path.stat().st_size
    h = hashlib.sha1(usedforsecurity=False)
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: pathlib.Path | None = None) -> dict[str, Any]:
    """Load and structurally validate the pinned manifest."""
    manifest = json.loads((path or MANIFEST_PATH).read_text())
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Fail closed on a manifest that disagrees with the constants of this module."""
    if manifest.get("schema") != SCHEMA:
        raise IdentityError(f"manifest schema {manifest.get('schema')!r} != {SCHEMA!r}")
    if manifest.get("code") != {"repo": CODE_REPO, "commit": CODE_COMMIT}:
        raise IdentityError("manifest code pin does not match CODE_COMMIT")
    sources = {s["repo"]: s["revision"] for s in manifest.get("sources", [])}
    expected = {WEIGHTS_REPO: WEIGHTS_REVISION, **EXTERNAL_SOURCES}
    if sources != expected:
        raise IdentityError(f"manifest source revisions {sources} != pinned {expected}")
    seen: set[tuple[str, str]] = set()
    for f in manifest.get("files", []):
        key = (f["repo"], f["path"])
        if key in seen:
            raise IdentityError(f"duplicate manifest entry {key}")
        seen.add(key)
        if f["repo"] not in expected:
            raise IdentityError(f"file from unpinned repository: {key}")
        if not isinstance(f["size"], int) or f["size"] < 0:
            raise IdentityError(f"bad size for {key}")
        if bool(f.get("sha256")) == bool(f.get("git_oid")):
            raise IdentityError(f"{key} must carry exactly one of sha256 / git_oid")


def select(
    manifest: dict[str, Any],
    repo: str | None = None,
    prefixes: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Manifest entries of one repository, optionally under path prefixes."""
    return [
        f
        for f in manifest["files"]
        if (repo is None or f["repo"] == repo)
        and (not prefixes or any(f["path"].startswith(p) for p in prefixes))
    ]


def components(manifest: dict[str, Any]) -> dict[str, dict[str, int]]:
    """File count and bytes of the weights repository, grouped by top-level component."""
    out: dict[str, dict[str, int]] = {}
    for f in select(manifest, WEIGHTS_REPO):
        parts = f["path"].split("/")
        name = "/".join(parts[:3]) if parts[0] in _MODEL_DIRS and len(parts) > 2 else parts[0]
        row = out.setdefault(name, {"files": 0, "bytes": 0})
        row["files"] += 1
        row["bytes"] += f["size"]
    return dict(sorted(out.items()))


_MODEL_DIRS = frozenset({"avatar-pro", "avatar-mini", "editing-pro", "editing-mini", "refiner"})


def verify_tree(
    root: pathlib.Path,
    entries: Iterable[dict[str, Any]],
    *,
    hashes: bool,
    dest: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Check ``entries`` under ``root``; return a report (``ok`` is the verdict).

    ``hashes=False`` checks sizes only (fast, for a node that must not read 100+ GB);
    ``hashes=True`` also recomputes SHA-256 / git blob ids. ``dest`` maps
    ``(repo, path)`` to a path relative to ``root`` when the local layout differs
    from the repository layout. Extra files are not an error here: callers verify
    a subset of a tree.
    """
    problems: list[str] = []
    checked = 0
    total = 0
    for f in entries:
        rel = (dest or {}).get((f["repo"], f["path"]), f["path"])
        p = root / rel
        if not p.is_file():
            problems.append(f"missing {f['repo']}:{f['path']}")
            continue
        size = p.stat().st_size
        if size != f["size"]:
            problems.append(f"size {f['repo']}:{f['path']} {size} != {f['size']}")
            continue
        if hashes:
            if f.get("sha256"):
                got, want = file_sha256(p), f["sha256"]
            else:
                got, want = git_blob_sha1(p), f["git_oid"]
            if got != want:
                problems.append(f"hash {f['repo']}:{f['path']} {got[:12]} != {want[:12]}")
                continue
        checked += 1
        total += size
    return {
        "ok": not problems,
        "checked": checked,
        "bytes": total,
        "hashes": hashes,
        "problems": problems,
    }


def require_revisions(
    code_commit: str | None = None,
    weights_revision: str | None = None,
) -> None:
    """Raise unless the given code / weights revisions equal the pinned ones."""
    if code_commit is not None and code_commit != CODE_COMMIT:
        raise IdentityError(f"code commit {code_commit} != pinned {CODE_COMMIT}")
    if weights_revision is not None and weights_revision != WEIGHTS_REVISION:
        raise IdentityError(f"weights revision {weights_revision} != pinned {WEIGHTS_REVISION}")
