# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Preflight for MI300X runs of the DSv4.1 ROCm port: config bytes, reduced spec, runtime pins.

    PYTHONPATH=. python scripts/check_dsv41_contract_rocm.py [--checkpoint DIR]
        [--reduced SPEC.json] [--require-all-pins] [--skip-runtime]

Prints one PASS / FAIL / WARN line per check and ``CONTRACT_OK`` or ``CONTRACT_FAILED``
(exit 0 / 1). Fail closed: any problem is a failure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rl_engine.models.deepseek_v41.config import DeepSeekV41Config
from rl_engine.models.deepseek_v41.contract_rocm import (
    RUNTIME_PINS,
    check_config_bytes,
    check_runtime,
    collect_runtime,
    load_reduced_spec,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CONFIG = ROOT / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--reduced", type=Path, default=None)
    ap.add_argument("--require-all-pins", action="store_true")
    ap.add_argument("--skip-runtime", action="store_true")
    args = ap.parse_args(argv)

    ok = True

    def report(status: str, text: str) -> None:
        nonlocal ok
        ok = ok and status != "FAIL"
        print(f"{status} {text}")

    config_path, config_bytes = FIXTURE_CONFIG, None
    if args.checkpoint is not None:
        config_path = args.checkpoint / "config.json"
        try:
            config_bytes = config_path.read_bytes()
            check_config_bytes(config_bytes)
            report("PASS", f"checkpoint config {config_path} is the official 1017 config")
        except (OSError, ValueError) as exc:
            report("FAIL", f"checkpoint config: {exc}")
            config_bytes = None
    elif args.reduced is not None:
        # The fixture is the official config; normalize CRLF so Windows checkouts hash the same.
        config_bytes = FIXTURE_CONFIG.read_bytes().replace(b"\r\n", b"\n")

    if args.reduced is not None:
        try:
            config = DeepSeekV41Config.from_json(config_path)
            spec = load_reduced_spec(args.reduced, config, config_bytes=config_bytes)
            report("PASS", f"reduced spec {args.reduced} ({spec['tier']}: {spec['layer_ids']})")
        except (OSError, ValueError) as exc:
            report("FAIL", f"reduced spec {args.reduced}: {exc}")

    if args.skip_runtime:
        report("WARN", "runtime pins skipped (--skip-runtime)")
    else:
        actual = collect_runtime()
        problems = check_runtime(actual, require_all=args.require_all_pins)
        for problem in problems:
            report("FAIL", f"runtime {problem}")
        if not problems:
            report("PASS", "runtime matches the pins")
        if not args.require_all_pins:
            open_pins = [n for n, p in RUNTIME_PINS.items() if p["kind"] == "unpinned"]
            if open_pins:
                report("WARN", f"unpinned (record at the first MI300X run): {', '.join(open_pins)}")

    print("CONTRACT_OK" if ok else "CONTRACT_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
