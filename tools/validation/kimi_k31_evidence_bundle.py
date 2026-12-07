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


def make_manifest(root, paths, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Require full RL-Kernel source commit SHA")
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate artifacts")
    if not set(REQUIRED).issubset(paths):
        raise ValueError("Missing required CUDA evidence files")
    entries = {}
    for name in sorted(paths):
        record = hash_file(evidence_path(root, name))
        if record["bytes"] == 0:
            raise ValueError(f"Empty evidence file: {name}")
        entries[name] = record

    def read(name):
        return json.loads(evidence_path(root, name).read_text())

    conditions = read("comparison.json")
    parity = read("strict/consistency.json")
    perf = read("performance.json")
    if (conditions.get("schema") != "kimi-k31.comparison-check.v1"
            or conditions.get("conditions_match") is not True):
        raise ValueError("Matched conditions report required")
    if (parity.get("schema") != "kimi-k31.multiupdate-report.v1"
            or parity.get("pass") is not True or parity.get("updates", 0) < 3
            or parity.get("mismatched_tokens") != 0 or parity.get("tokens", 0) <= 0):
        raise ValueError("Passing nonempty strict update evidence required")
    if perf.get("schema") != "kimi-k31.perf-report.v1":
        raise ValueError("Measured performance report required")
    runs = {}
    for arm in ("native", "strict"):
        run = read(f"{arm}/run.json")
        if run.get("schema") != "kimi-k31.comparison-run.v1" or run.get("rlk_revision") != revision:
            raise ValueError(f"Wrong {arm} source revision")
        if run.get("state") != "observed" or run.get("arm") != arm:
            raise ValueError(f"Invalid {arm} run identity")
        if not (run["run_id"] == conditions[f"{arm}_run_id"] == perf[arm]["run_id"]):
            raise ValueError(f"Mismatched {arm} run IDs")
        runs[arm] = run["run_id"]
    if parity["run_id"] != runs["strict"]:
        raise ValueError("Consistency report belongs to another run")
    return {
        "schema": "kimi-k31.cuda-bundle.v1", "rlk_revision": revision,
        "native_run_id": runs["native"], "strict_run_id": runs["strict"],
        "artifacts": entries,
        "scope": "CUDA evidence integrity; requires review of raw captures and runtime",
    }


def verify(root, manifest):
    if manifest.get("schema") != "kimi-k31.cuda-bundle.v1":
        raise ValueError("Unknown manifest schema")
    rebuilt = make_manifest(root, list(manifest["artifacts"]), manifest["rlk_revision"])
    if rebuilt != manifest:
        raise ValueError("Evidence bundle contents or metadata changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("create")
    build.add_argument("--revision", required=True)
    build.add_argument("--artifact", action="append", required=True)
    sub.add_parser("verify")
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "create":
        for path in args.artifact:
            if (root / path).resolve() == args.manifest.resolve():
                raise ValueError("Manifest cannot hash itself")
        result = make_manifest(root, args.artifact, args.revision)
        with args.manifest.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    else:
        verify(root, json.loads(args.manifest.read_text()))
        print("Evidence bundle verified")


if __name__ == "__main__":
    main()
