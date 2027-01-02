#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Collect row 02 evidence without downloading weights or launching a trainer."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from rl_engine.validation.models import glm54_framework_snapshot as snapshot  # noqa: E402


def collect(checks):
    results = {}
    for name, probe in checks.items():
        try:
            results[name] = {"status": "ok", "result": probe()}
        except Exception as exc:
            # Keep independent evidence even if a framework fails to import.
            results[name] = {"status": "error", "type": type(exc).__name__, "message": str(exc)}
            if exc.__cause__:
                results[name]["cause"] = str(exc.__cause__)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, help="Pinned OCI descriptors and checkout layers")
    parser.add_argument("--verl-root", type=Path, help="Inspect a local verl source tree")
    parser.add_argument(
        "--config", type=Path, help="Probe installed frameworks with BF16 config.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = {}
    if args.image_dir:
        checks["image"] = partial(snapshot.image_snapshot, args.image_dir)
    if args.verl_root:
        checks["verl_source"] = partial(snapshot.verl_snapshot, args.verl_root)
    if args.config:
        checks.update(
            launcher=snapshot.launcher_snapshot,
            sglang=partial(snapshot.sglang_snapshot, args.config),
            megatron_guards=partial(snapshot.megatron_guards, args.config),
            megatron_spec=partial(snapshot.megatron_spec, args.config),
            mooncake=snapshot.mooncake_snapshot,
            environment=snapshot.installed_sources,
        )
    if not checks:
        parser.error("supply --image-dir, --verl-root or --config")
    results = collect(checks)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    for name, check in results.items():
        print(name, check["status"])
    return int(any(check["status"] == "error" for check in results.values()))


if __name__ == "__main__":
    sys.exit(main())
