#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run the V0 -> parameter update -> V1 validation harness for Qwen3-8B Ascend."""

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

from rl_engine.integrations.common.weight_update import WeightBridgeError  # noqa: E402
from rl_engine.integrations.orchestrators.verl.ascend_qwen3_8b import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    PairedConfigError,
)
from rl_engine.integrations.orchestrators.verl.ascend_v0_v1 import (  # noqa: E402
    FAULT_INJECTIONS,
    V0V1ValidationError,
    run_fault_injection_validation,
    run_v0_v1_validation,
    write_validation_record,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=["cpu", "npu"],
        default="cpu",
        help="cpu runs the mock harness; npu is device-gated and fails closed without NPU",
    )
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--num-rollout-workers", type=int, default=2)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="paired profile directory whose metadata is embedded in the record",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--fault-injection",
        choices=list(FAULT_INJECTIONS),
        default=None,
        help="intentionally retain stale weights/KV state and require fail-closed detection",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.fault_injection is not None:
            record: dict[str, Any] = run_fault_injection_validation(
                args.fault_injection,
                device=args.device,
                seed=args.seed,
                num_rollout_workers=args.num_rollout_workers,
                config_dir=args.config_dir,
            )
        else:
            record = run_v0_v1_validation(
                device=args.device,
                seed=args.seed,
                num_rollout_workers=args.num_rollout_workers,
                config_dir=args.config_dir,
            )
    except (V0V1ValidationError, PairedConfigError, WeightBridgeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_validation_record(record, args.output)
    sys.stdout.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
