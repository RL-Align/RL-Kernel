# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only raw-run to compact JSON export; preserve the raw file and its exact hash."""

import argparse
import hashlib
import json
from pathlib import Path


def compact_report(raw_json: bytes) -> dict:
    """Strip samples only from a decoded copy; do not recompute any statistic."""
    report = json.loads(raw_json)
    for case in report["cases"]:
        if "status" not in case and "samples_ms" not in case:
            raise ValueError("expected raw samples_ms in every measured case")
        case.pop("samples_ms", None)
    report["raw_json_sha256"] = hashlib.sha256(raw_json).hexdigest()
    return report


def export_summary(raw_path: Path, summary_path: Path) -> None:
    summary = compact_report(raw_path.read_bytes())
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse overwriting existing files, including a raw source or any of its aliases.
    with summary_path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Existing raw benchmark JSON")
    parser.add_argument("--summary", type=Path, required=True, help="New compact output file")
    args = parser.parse_args()
    export_summary(args.raw, args.summary)


if __name__ == "__main__":
    main()
