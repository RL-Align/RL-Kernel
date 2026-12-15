# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 01 gate: pinned checkpoint identity of the Vidu S3 release (RFC #1015).

Subcommands
-----------
``pin``     rebuild the manifest from the public Hugging Face tree listing of the pinned
            revisions (network, no token, no weights downloaded) and write it.
``check``   the committed manifest agrees with the pinned constants and a fresh ``pin``
            listing (network; ``--offline`` skips the listing comparison), and the
            licence territory gate answers for ``--territory``.
``verify``  a local copy: sizes (default) or SHA-256 (``--hashes``) of the files of one
            repository, optionally under path prefixes. Exit 0 = identical to the pin,
            1 = mismatch, 2 = usage.

The manifest holds public repository metadata (names, sizes, content hashes). Nothing
here reads or writes weights, and a ``--report`` never contains the checked-out path.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.request
from typing import Any

from rl_engine.models.vidu_s3 import checkpoint_identity as ci

API = "https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"

# The external files the released offline CLI loads (the rest of those repositories is
# not part of the stack: framework copies, READMEs, other checkpoints).
EXTERNAL_FILES: dict[str, tuple[str, ...]] = {
    "google/t5gemma-9b-9b-prefixlm-it": (
        "config.json",
        "generation_config.json",
        *(f"model-{i:05d}-of-00009.safetensors" for i in range(1, 10)),
        "model.safetensors.index.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    ),
    "Wan-AI/Wan2.2-TI2V-5B": ("Wan2.2_VAE.pth",),
    "facebook/wav2vec2-base-960h": (
        "config.json",
        "feature_extractor_config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    ),
}


def _tree(repo: str, rev: str, token: str | None = None) -> list[dict[str, Any]]:
    headers = {"User-Agent": "rl-kernel"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(API.format(repo=repo, rev=rev), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return [e for e in json.load(r) if e["type"] == "file"]


def _masked(entries: list[dict[str, Any]]) -> bool:
    """Gated repositories list LFS hashes as ``****`` to callers without access."""
    return any(set(e.get("lfs", {}).get("oid", "")) == {"*"} for e in entries)


def build_manifest() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    repos = {ci.WEIGHTS_REPO: ci.WEIGHTS_REVISION, **ci.EXTERNAL_SOURCES}
    for repo, rev in repos.items():
        keep = EXTERNAL_FILES.get(repo)
        listing = _tree(repo, rev)
        if _masked(listing):
            token = os.environ.get("HF_TOKEN")  # read from the environment, never stored
            if not token:
                raise ci.IdentityError(
                    f"{repo} hides its hashes; export HF_TOKEN (licence accepted)"
                )
            listing = _tree(repo, rev, token)
            if _masked(listing):
                raise ci.IdentityError(f"{repo} still hides its hashes: licence not accepted?")
        found = {e["path"]: e for e in listing}
        if keep is not None:
            missing = [p for p in keep if p not in found]
            if missing:
                raise ci.IdentityError(f"{repo}@{rev[:12]} lacks pinned files: {missing}")
            found = {p: found[p] for p in keep}
        for path in sorted(found):
            e = found[path]
            row: dict[str, Any] = {"repo": repo, "path": path, "size": e["size"]}
            if "lfs" in e:
                row["sha256"] = e["lfs"]["oid"]
                if e["lfs"]["size"] != e["size"]:
                    raise ci.IdentityError(f"{repo}:{path} lfs size != size")
            else:
                row["git_oid"] = e["oid"]
            files.append(row)
    return {
        "schema": ci.SCHEMA,
        "note": "public repository metadata only: file names, sizes, content hashes",
        "code": {"repo": ci.CODE_REPO, "commit": ci.CODE_COMMIT},
        "sources": [
            {"repo": r, "revision": v, "gated": r in ci.GATED_SOURCES} for r, v in repos.items()
        ],
        "license": {
            "file": f"{ci.WEIGHTS_REPO}:LICENSE",
            "excluded_territories": sorted(ci.EXCLUDED_TERRITORIES.values()),
            "separate_written_authorisation_clause": "Section II.3",
        },
        "files": files,
    }


def cmd_pin(args: argparse.Namespace) -> int:
    manifest = build_manifest()
    ci.validate_manifest(manifest)
    out = pathlib.Path(args.out or ci.MANIFEST_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n")
    total = sum(f["size"] for f in manifest["files"])
    print(f"pinned {len(manifest['files'])} files, {total / 1e9:.1f} GB -> {out.name}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    manifest = ci.load_manifest()
    verdicts: dict[str, Any] = {"manifest_valid": True}
    try:
        verdicts["license_gate"] = ci.license_gate(
            ci.Territory(args.territory, authorised=args.authorised)
        )
        verdicts["license_ok"] = True
    except ci.LicenseError as exc:
        verdicts["license_ok"] = False
        verdicts["license_error"] = str(exc)
    if not args.offline:
        fresh = build_manifest()
        same = fresh["files"] == manifest["files"]
        verdicts["listing_matches_committed"] = same
    ok = verdicts["license_ok"] and verdicts.get("listing_matches_committed", True)
    verdicts["components"] = ci.components(manifest)
    print(json.dumps(verdicts, indent=1))
    return 0 if ok else 1


def cmd_verify(args: argparse.Namespace) -> int:
    manifest = ci.load_manifest()
    entries = ci.select(manifest, args.repo, tuple(args.prefix))
    if not entries:
        print("no manifest entries match", file=sys.stderr)
        return 2
    report = ci.verify_tree(pathlib.Path(args.root), entries, hashes=args.hashes)
    report["repo"] = args.repo
    report["prefixes"] = list(args.prefix)
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(
        f"{'OK' if report['ok'] else 'MISMATCH'}: {report['checked']}/{len(entries)} files, "
        f"{report['bytes'] / 1e9:.2f} GB, {'sha256' if args.hashes else 'sizes only'}"
    )
    for p in report["problems"][:20]:
        print("  " + p)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_pin)
    c = sub.add_parser("check")
    c.add_argument("--territory", required=True, help="ISO 3166-1 alpha-2 code of the run")
    c.add_argument(
        "--authorised", action="store_true", help="separate written authorisation exists"
    )
    c.add_argument("--offline", action="store_true")
    c.set_defaults(fn=cmd_check)
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    v.add_argument("--repo", default=ci.WEIGHTS_REPO)
    v.add_argument("--prefix", action="append", default=[])
    v.add_argument("--hashes", action="store_true")
    v.add_argument("--report")
    v.set_defaults(fn=cmd_verify)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
