#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Validate and dry-run the paired Qwen3-8B Ascend 910B VERL profiles."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("RL_KERNEL_LOG_STREAM", "stderr")

from rl_engine.integrations.orchestrators.verl.ascend_qwen3_8b import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    PairedConfigError,
    build_dry_run_record,
    execute_paired_launches,
    load_effective_paired_profiles,
    load_profile,
    resolve_config_paths,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["dry-run", "validate", "execute"],
        default="dry-run",
        help="validate only, emit the dry-run record (default), or require real Ascend hardware",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="directory containing the paired native and RL-Kernel JSON profiles",
    )
    parser.add_argument("--native-config", type=Path, default=None)
    parser.add_argument("--rl-kernel-config", type=Path, default=None)
    parser.add_argument(
        "--paths-file",
        type=Path,
        default=None,
        help="JSON overrides for profile paths (used by the hardware-gated execute mode)",
    )
    parser.add_argument("--require-paths", action="store_true")
    parser.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="override batching.save_freq for both paired profiles after validation",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser


def _paths_override(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.paths_file is None:
        return None
    payload = json.loads(args.paths_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PairedConfigError("--paths-file must contain a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    native_path, rl_kernel_path = resolve_config_paths(
        config_dir=args.config_dir,
        native_config=args.native_config,
        rl_kernel_config=args.rl_kernel_config,
    )
    try:
        paths = _paths_override(args)
        if args.mode == "validate":
            native, rl_kernel = load_effective_paired_profiles(
                native_path,
                rl_kernel_path,
                paths=paths,
                save_freq=args.save_freq,
                require_paths=args.require_paths,
            )
            record: dict[str, Any] = {
                "schema_version": "rlkernel.verl.ascend.paired_validation_record.v1",
                "status": "valid",
                "mode": "validate",
                "hardware_executed": False,
                "native_config": str(native_path),
                "rl_kernel_config": str(rl_kernel_path),
                "pair_id": native["pair"]["pair_id"],
                "save_freq": native["batching"]["save_freq"],
            }
        elif args.mode == "dry-run":
            record = build_dry_run_record(
                native_path,
                rl_kernel_path,
                paths=paths,
                save_freq=args.save_freq,
                require_paths=args.require_paths,
            )
        else:
            if paths is None:
                native_profile = load_profile(native_path)
                paths = dict(native_profile["paths"])
            record = execute_paired_launches(
                native_path,
                rl_kernel_path,
                paths=paths,
                save_freq=args.save_freq,
            )
    except (PairedConfigError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
