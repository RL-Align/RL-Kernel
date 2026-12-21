# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record and pin the software revisions of a run.

``snapshot`` records the AReaL and RL-Kernel git revisions, the installed versions of the
engines (vLLM, Megatron-Core, Transformer Engine, ...), the built ``rl_engine._C`` and the
visible GPUs. ``check`` compares a snapshot with a pins file, so every arm of a comparison
can be shown to have run the same software. Paths are not recorded, only revisions,
versions and hashes, so the file can be published as it is.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.revisions \\
        snapshot --areal-root <AReaL checkout> --out revisions.json
    python -m ...revisions check --pins pins.json --snapshot revisions.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA = "rlkernel.areal.outcome.revisions.v1"
PACKAGES = (
    "areal",
    "vllm",
    "torch",
    "megatron-core",
    "transformer-engine",
    "transformer_engine_torch",
    "mbridge",
    "flash-attn",
    "flash-attn-4",
    "flashinfer-python",
    "ray",
    "transformers",
    "math-verify",
    "nvidia-nccl-cu12",
)
# Keys whose value differs by construction between arms or runs.
UNPINNED = ("schema", "created", "gpus")


def _git(path: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(path),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_revision(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    root = Path(path)
    if not root.exists():
        return None
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"commit": None}
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "tree": _git(root, "rev-parse", "HEAD^{tree}"),
        "dirty": bool(status),
        "describe": _git(root, "describe", "--always", "--dirty"),
    }


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _sha256_prefix(path: Path, length: int = 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def rl_kernel_revision() -> dict[str, Any]:
    """Revision of the ``rl_engine`` this interpreter imports, plus its ``_C``."""

    import rl_engine

    package = Path(rl_engine.__file__).resolve().parent
    record: dict[str, Any] = {"git": git_revision(package.parent)}
    ext = sorted(package.glob("_C*.so"))
    record["c_ext"] = {"name": ext[0].name, "sha256_16": _sha256_prefix(ext[0])} if ext else None
    tree_id = package.parent / "RLK_TREE_ID"
    record["tree_id"] = tree_id.read_text().strip() if tree_id.is_file() else None
    return record


def gpu_inventory() -> dict[str, Any]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"visible": None}
    if out.returncode != 0:
        return {"visible": None}
    rows = [line.split(", ") for line in out.stdout.strip().splitlines() if line.strip()]
    return {
        "visible": len(rows),
        "models": sorted({row[0] for row in rows}),
        "compute_capability": sorted({row[1] for row in rows if len(row) > 1}),
        "driver": sorted({row[2] for row in rows if len(row) > 2}),
    }


def model_identity(model: str | Path | None) -> dict[str, Any] | None:
    """Hashes of the checkpoint's config files (not its path): tells Base from post-trained."""

    if model is None:
        return None
    root = Path(model)
    out: dict[str, Any] = {}
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        path = root / name
        out[name.replace(".json", "_sha256_16")] = _sha256_prefix(path) if path.is_file() else None
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        out["architectures"] = config.get("architectures")
        out["num_hidden_layers"] = config.get("num_hidden_layers")
    except (OSError, ValueError):
        pass
    return out


def snapshot(
    areal_root: str | Path | None = None, model: str | Path | None = None
) -> dict[str, Any]:
    import time

    try:
        torch_cuda = __import__("torch").version.cuda
    except Exception:  # pragma: no cover - torch missing or broken
        torch_cuda = None
    return {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "areal": git_revision(areal_root),
        "rl_kernel": rl_kernel_revision(),
        "model": model_identity(model),
        "packages": package_versions(),
        "torch_cuda": torch_cuda,
        "gpus": gpu_inventory(),
    }


def _flatten(payload: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def check(pins: Mapping[str, Any], snap: Mapping[str, Any]) -> list[str]:
    """Return one line per pinned value the snapshot does not match."""

    problems: list[str] = []
    have = _flatten(snap)
    for key, expected in sorted(_flatten(pins).items()):
        if key.split(".", 1)[0] in UNPINNED:
            continue
        actual = have.get(key)
        if actual != expected:
            problems.append(f"{key}: pinned {expected!r}, run has {actual!r}")
    for key in ("areal.dirty", "rl_kernel.git.dirty"):
        if have.get(key):
            problems.append(f"{key}: working tree has uncommitted changes")
    return problems


def pins_from_snapshot(snap: Mapping[str, Any]) -> dict[str, Any]:
    """The pinnable part of a snapshot (drops time and GPU inventory)."""

    return {key: value for key, value in snap.items() if key not in UNPINNED}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--areal-root")
    snap.add_argument("--model", help="HF checkpoint whose config hashes are pinned")
    snap.add_argument("--out", required=True)
    snap.add_argument("--pins-out", help="also write the pinnable part here")
    chk = sub.add_parser("check")
    chk.add_argument("--pins", required=True)
    chk.add_argument("--snapshot", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "snapshot":
        payload = snapshot(args.areal_root, args.model)
        Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        if args.pins_out:
            Path(args.pins_out).write_text(
                json.dumps(pins_from_snapshot(payload), indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    problems = check(
        json.loads(Path(args.pins).read_text()), json.loads(Path(args.snapshot).read_text())
    )
    for line in problems:
        print(f"PIN MISMATCH {line}")
    print("PINS OK" if not problems else f"PINS FAILED ({len(problems)})")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
