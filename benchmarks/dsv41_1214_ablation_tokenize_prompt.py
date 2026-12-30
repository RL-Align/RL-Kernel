# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Offline prompt boundary comparison for #1125 row 17.

    python -m benchmarks.dsv41_1214_ablation_tokenize_prompt \
        --meta /path/to/1214 --output /tmp/row17.json

Requires the pinned config.json, model.safetensors.index.json, tokenizer.json
and encoding/encoding.py. No model weights or image files are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rl_engine.validation.ablation.dsv41_1214_ablation_tokenize_prompt import run_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True, help="Local 1214 release directory")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Compare the official renderer with plain encoding without testing RL-Kernel row 03",
    )
    args = parser.parse_args()
    report = run_ablation(args.meta, reference_only=args.reference_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(f"RL-Kernel parity: {report['rl_kernel_parity']}")
    print(f"Plain encoding diverged in {report['plain_divergences']}/{report['cases']} cases")
    print("case\tstrict_len\tplain_len\tfirst_index\tstrict_id\tplain_id")
    for row in report["rows"]:
        print(
            row["case"],
            row["strict_len"],
            row["plain_len"],
            row["first_index"],
            row["strict_id"],
            row["plain_id"],
            sep="\t",
        )


if __name__ == "__main__":
    main()
