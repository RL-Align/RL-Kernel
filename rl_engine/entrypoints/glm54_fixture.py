# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CLI implementation for the GLM-5.4 15-layer fixture validation tool.

RFC #1388 work item 04. CPU-only; weights are generated or sliced into an
explicit ``--out`` directory and are never committed to the repository. The
thin checkout launcher lives at ``tools/weights/build_glm54_fixture.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from rl_engine.validation.fixtures.glm_loop import capacity, fixture


def _config_for(format: str, tiny: bool) -> dict[str, Any]:
    return fixture.fixture_config(
        format=format,
        tiny=tiny,
        experts=fixture.TINY_EXPERTS if tiny else fixture.DEFAULT_EXPERTS,
    )


def _format_roots(root: Path) -> list[Path]:
    manifest = root / "fixture_manifest.json"
    subdirs = [root / fmt for fmt in ("bf16", "mxfp8") if (root / fmt).is_dir()]
    if manifest.is_file() and subdirs:
        raise fixture.FixtureError(
            f"mixed fixture layout in {root}: root fixture_manifest.json coexists with "
            f"format subdirectories {[p.name for p in subdirs]}; use a fresh output directory"
        )
    if manifest.is_file():
        return [root]
    if not subdirs:
        raise fixture.FixtureError(
            f"{root} is neither a fixture root nor a --formats both output directory"
        )
    missing = [fmt for fmt in ("bf16", "mxfp8") if not (root / fmt).is_dir()]
    if missing:
        raise fixture.FixtureError(
            f"incomplete --formats both fixture layout in {root}: missing "
            f"{', '.join(f'{fmt}/' for fmt in missing)}; both bf16/ and mxfp8/ are required"
        )
    return subdirs


def _check_fresh_layout(out: Path, formats: str) -> None:
    if out.exists() and not out.is_dir():
        raise fixture.FixtureError(f"fixture output path is not a directory: {out}")
    if formats == "both":
        if (out / "fixture_manifest.json").is_file():
            raise fixture.FixtureError(
                f"mixed fixture layout in {out}: root fixture_manifest.json already exists; "
                "refusing to write bf16/ and mxfp8/ subdirectories into a single-format root"
            )
        targets = [out / fmt for fmt in ("bf16", "mxfp8")]
    else:
        targets = [out]
    for target in targets:
        if target.exists():
            if not target.is_dir():
                raise fixture.FixtureError(f"fixture output path is not a directory: {target}")
            if any(target.iterdir()):
                raise fixture.FixtureError(
                    f"refusing to overwrite non-empty fixture directory: {target}"
                )


def _build_one(
    out: Path,
    format: str,
    *,
    tiny: bool,
    seed: int,
    slice_source: Path | None,
    source_release: str | None,
    source_repo: str | None,
    shard_target_bytes: int | None,
) -> dict[str, Any]:
    config = _config_for(format, tiny)
    kwargs: dict[str, Any] = {
        "seed": seed,
        "source": slice_source,
        "source_release": source_release,
        "source_repo": source_repo,
    }
    if shard_target_bytes is not None:
        kwargs["shard_target_bytes"] = shard_target_bytes
    manifest = fixture.write_fixture(out, config, format, **kwargs)
    report_path = out / "fixture_build_report.json"
    report = json.loads(report_path.read_text())
    return {
        "root": str(out),
        "fixture_id": manifest.fixture_id,
        "format": manifest.format,
        "provenance": manifest.provenance,
        "seed": manifest.seed,
        "payload_bytes": manifest.payload_bytes,
        "payload_sha256": report["payload_sha256"],
        "shards": report["shards"],
        "entries": len(report.get("tensors", {})),
    }


def cmd_build(args: argparse.Namespace) -> int:
    if args.formats == "both" and args.slice_source:
        raise fixture.FixtureError(
            "--formats both cannot be combined with --slice-source: sliced mode copies "
            "source codes without requantization and requires a single matching target format"
        )
    out = Path(args.out)
    formats = ("bf16", "mxfp8") if args.formats == "both" else (args.formats,)
    _check_fresh_layout(out, args.formats)
    results = []
    for fmt in formats:
        target = out / fmt if args.formats == "both" else out
        results.append(
            _build_one(
                target,
                fmt,
                tiny=args.tiny,
                seed=args.seed,
                slice_source=Path(args.slice_source) if args.slice_source else None,
                source_release=args.source_release,
                source_repo=args.source_repo,
                shard_target_bytes=args.shard_target_bytes,
            )
        )
    print(json.dumps({"built": results}, indent=2, sort_keys=True))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if args.roundtrip_out is not None and not args.roundtrip:
        raise fixture.FixtureError("--roundtrip-out requires --roundtrip")
    root = Path(args.root)
    roots = _format_roots(root)
    validated = []
    for fixture_root in roots:
        report = fixture.validate_fixture(
            fixture_root,
            check_weights=not args.no_check_weights,
            require_hashes=not args.allow_missing_hashes,
        )
        entry = {"validate": report.as_dict()}
        if args.roundtrip:
            if args.roundtrip_out:
                out = Path(args.roundtrip_out)
                if len(roots) > 1:
                    out = out / fixture_root.name
            else:
                out = None
            if out is None:
                with tempfile.TemporaryDirectory(prefix="glm54-roundtrip-") as tmp:
                    rt = fixture.roundtrip_fixture(fixture_root, Path(tmp) / "out")
            else:
                rt = fixture.roundtrip_fixture(fixture_root, out)
            entry["roundtrip"] = rt.as_dict()
        validated.append(entry)
    payload = validated[0] if len(validated) == 1 else {"fixtures": validated}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_roundtrip(args: argparse.Namespace) -> int:
    report = fixture.roundtrip_fixture(Path(args.root), Path(args.out))
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    argv = ["--format", args.format, "--device-gb", str(args.device_gb)]
    argv.extend(["--safety-fraction", str(args.safety_fraction)])
    argv.extend(["--scenario", args.scenario])
    if args.measured_json:
        argv.extend(["--measured-json", args.measured_json])
    if args.json:
        argv.append("--json")
    return capacity.run_budget_cli(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="generate a synthetic or sliced fixture")
    p_build.add_argument("--out", required=True, type=Path)
    p_build.add_argument("--formats", choices=("bf16", "mxfp8", "both"), default="bf16")
    p_build.add_argument("--tiny", action="store_true")
    p_build.add_argument("--seed", type=int, default=fixture.BASE_SEED)
    p_build.add_argument("--slice-source", default=None)
    p_build.add_argument("--source-release", default=None)
    p_build.add_argument("--source-repo", default=None)
    p_build.add_argument("--shard-target-bytes", type=int, default=None)
    p_build.set_defaults(func=cmd_build)

    p_validate = sub.add_parser("validate", help="validate a fixture directory")
    p_validate.add_argument("root", type=Path)
    p_validate.add_argument("--roundtrip", action="store_true")
    p_validate.add_argument("--roundtrip-out", type=Path, default=None)
    p_validate.add_argument("--no-check-weights", action="store_true")
    p_validate.add_argument("--allow-missing-hashes", action="store_true")
    p_validate.set_defaults(func=cmd_validate)

    p_rt = sub.add_parser("roundtrip", help="save -> load -> save bitwise round-trip")
    p_rt.add_argument("root", type=Path)
    p_rt.add_argument("--out", required=True, type=Path)
    p_rt.set_defaults(func=cmd_roundtrip)

    p_budget = sub.add_parser("budget", help="print the analytic capacity report")
    p_budget.add_argument("--format", choices=("bf16", "mxfp8"), default="bf16")
    p_budget.add_argument("--device-gb", type=float, default=96.0)
    p_budget.add_argument("--safety-fraction", type=float, default=0.90)
    p_budget.add_argument("--scenario", default="S3", choices=(*sorted(capacity.SCENARIOS), "all"))
    p_budget.add_argument("--measured-json", default=None)
    p_budget.add_argument("--json", action="store_true", dest="json")
    p_budget.set_defaults(func=cmd_budget)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except fixture.FixtureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
