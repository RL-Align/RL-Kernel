"""Create or verify an explicit Kimi K3.1 CUDA evidence bundle."""

import argparse
import hashlib
import json
import re
from pathlib import Path

REQUIRED = (
    "comparison.json", "strict/consistency.json", "performance.json",
    "native/run.json", "strict/run.json", "native/command.txt", "strict/command.txt",
    "native/runtime.log", "strict/runtime.log",
)


def evidence_path(root, relative):
    p = Path(relative)
    if p.is_absolute() or not p.parts or ".." in p.parts or p.as_posix() != relative:
        raise ValueError(f"Invalid artifact path: {relative}")
    candidate = root
    for part in p.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError(f"Symlink not allowed: {relative}")
    if not candidate.is_file():
        raise ValueError(f"Missing artifact: {relative}")
    return candidate


def hash_file(path):
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            size += len(block)
    return {"sha256": h.hexdigest(), "bytes": size}


def hash_artifacts(root, paths, revision):
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Require full RL-Kernel source commit SHA")
    if not paths or any(not isinstance(path, str) for path in paths):
        raise ValueError("Require explicit artifact paths")
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate artifacts")
    entries = {}
    for name in sorted(paths):
        record = hash_file(evidence_path(root, name))
        if record["bytes"] == 0:
            raise ValueError(f"Empty evidence file: {name}")
        entries[name] = record
    return entries


def make_probe_manifest(root, paths, revision):
    return {
        "schema": "kimi-k31.cuda-probe-bundle.v1",
        "rlk_revision": revision,
        "artifacts": hash_artifacts(root, paths, revision),
        "scope": "single-device probe artifact integrity",
    }


def make_manifest(root, paths, revision):
    entries = hash_artifacts(root, paths, revision)
    if not set(REQUIRED).issubset(entries):
        raise ValueError("Missing required CUDA evidence files")

    def read(name):
        return json.loads(evidence_path(root, name).read_text(encoding="utf-8"))

    conditions = read("comparison.json")
    parity = read("strict/consistency.json")
    perf = read("performance.json")
    if (not isinstance(conditions, dict)
            or conditions.get("schema") != "kimi-k31.comparison-check.v1"
            or conditions.get("conditions_match") is not True):
        raise ValueError("Matched conditions report required")
    updates = parity.get("updates") if isinstance(parity, dict) else None
    tokens = parity.get("tokens") if isinstance(parity, dict) else None
    mismatches = parity.get("mismatched_tokens") if isinstance(parity, dict) else None
    if (not isinstance(parity, dict)
            or parity.get("schema") != "kimi-k31.multiupdate-report.v1"
            or parity.get("pass") is not True
            or type(updates) is not int or updates < 3
            or type(tokens) is not int or tokens <= 0
            or type(mismatches) is not int or mismatches != 0):
        raise ValueError("Passing nonempty strict update evidence required")
    if not isinstance(perf, dict) or perf.get("schema") != "kimi-k31.perf-report.v1":
        raise ValueError("Measured performance report required")
    for arm in ("native", "strict"):
        if not isinstance(conditions.get(f"{arm}_run_id"), str) or not conditions[f"{arm}_run_id"]:
            raise ValueError(f"Missing {arm} run ID")
        if (not isinstance(perf.get(arm), dict)
                or not isinstance(perf[arm].get("run_id"), str)):
            raise ValueError(f"Missing {arm} performance run ID")
    runs = {}
    for arm in ("native", "strict"):
        run = read(f"{arm}/run.json")
        if (not isinstance(run, dict) or run.get("schema") != "kimi-k31.comparison-run.v1"
                or run.get("rlk_revision") != revision):
            raise ValueError(f"Wrong {arm} source revision")
        if run.get("state") != "observed" or run.get("arm") != arm:
            raise ValueError(f"Invalid {arm} run identity")
        run_id = run.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"Missing {arm} run ID")
        if not (run_id == conditions[f"{arm}_run_id"] == perf[arm].get("run_id")):
            raise ValueError(f"Mismatched {arm} run IDs")
        runs[arm] = run_id
        if not isinstance(run.get("match"), dict) or run["match"] != conditions.get("match"):
            raise ValueError(f"Mismatched {arm} conditions")
    if runs["native"] == runs["strict"]:
        raise ValueError("Two independent run IDs required")
    if parity.get("run_id") != runs["strict"]:
        raise ValueError("Consistency report belongs to another run")
    return {
        "schema": "kimi-k31.cuda-bundle.v1", "rlk_revision": revision,
        "native_run_id": runs["native"], "strict_run_id": runs["strict"],
        "artifacts": entries,
        "scope": "CUDA evidence integrity; requires review of raw captures and runtime",
    }


def verify(root, manifest):
    if (not isinstance(manifest, dict)
            or not isinstance(manifest.get("schema"), str)
            or not isinstance(manifest.get("artifacts"), dict)
            or not manifest["artifacts"]
            or not isinstance(manifest.get("rlk_revision"), str)):
        raise ValueError("Invalid manifest structure")
    if any(not isinstance(name, str) or not isinstance(value, dict)
           for name, value in manifest["artifacts"].items()):
        raise ValueError("Invalid manifest artifact entries")
    builders = {
        "kimi-k31.cuda-bundle.v1": make_manifest,
        "kimi-k31.cuda-probe-bundle.v1": make_probe_manifest,
    }
    builder = builders.get(manifest["schema"])
    if builder is None:
        raise ValueError("Unknown manifest schema")
    rebuilt = builder(root, list(manifest["artifacts"]), manifest["rlk_revision"])
    if rebuilt != manifest:
        raise ValueError("Evidence bundle contents or metadata changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("create", "create-probe"):
        build = sub.add_parser(action)
        build.add_argument("--revision", required=True)
        build.add_argument("--artifact", action="append", required=True)
    sub.add_parser("verify")
    args = p.parse_args()
    root = args.root.resolve()
    if args.action in ("create", "create-probe"):
        for path in args.artifact:
            if (root / path).resolve() == args.manifest.resolve():
                raise ValueError("Manifest cannot hash itself")
        builder = make_manifest if args.action == "create" else make_probe_manifest
        result = builder(root, args.artifact, args.revision)
        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    else:
        verify(root, json.loads(args.manifest.read_text(encoding="utf-8")))
        print("Evidence bundle verified")


if __name__ == "__main__":
    main()
