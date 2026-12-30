# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: does a row of the native / strict GEMM depend on how many rows go in?

The row 55 gate reports a distance of exactly zero for some GEMM call sites. This probe shows
why, on released BF16 weights: for each row count ``m`` it compares ``F.linear`` (what the
engine calls) and ``dense_mlp.strict_linear`` on the first ``m`` rows with each other, and each
with its own result for all rows. It needs one SM90 or newer GPU.

Usage: ``python benchmarks/vidu_s3/row55_gemm_rows_probe.py --backbone <bf16 export> --out o.json``
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

WEIGHTS = ("self_attention.x_qkv", "x_mlp.linear_fc1", "x_mlp.linear_fc2")
ROWS = (1, 2, 4, 7, 8, 16, 31, 32, 33, 64, 100, 128, 200, 256, 258, 512, 774, 1024, 2048, 4096)


def sweep(native: Any, strict: Any, x: torch.Tensor, rows: tuple[int, ...]) -> dict[str, Any]:
    """Row counts at which native equals strict, and at which each keeps its own bytes."""
    whole = {"native": native(x), "strict": strict(x)}
    out: dict[str, Any] = {"native_equals_strict": [], "native_changed": [], "strict_changed": []}
    for m in rows:
        n, s = native(x[:m]), strict(x[:m])
        if torch.equal(n, s):
            out["native_equals_strict"].append(m)
        for name, y in (("native", n), ("strict", s)):
            if not torch.equal(y, whole[name][:m]):
                out[f"{name}_changed"].append(m)
    return out


def main() -> int:
    from safetensors import safe_open

    from rl_engine.backends.cuda.vidu_s3.dense_mlp import strict_linear

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = pathlib.Path(a.backbone)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    g = torch.Generator("cuda").manual_seed(0)
    report: dict[str, Any] = {"rows": ROWS, "gpu": torch.cuda.get_device_name()}
    for name in WEIGHTS:
        key = f"vidu_blocks.{a.layer}.{name}.weight"
        with safe_open(root / index[key], "pt") as f:
            w = f.get_tensor(key).cuda()
        x = torch.randn(max(ROWS), w.shape[1], device="cuda", generator=g).to(torch.bfloat16)
        report[name] = sweep(
            lambda t, w=w: F.linear(t, w), lambda t, w=w: strict_linear(t, w), x, ROWS
        )
        print(name, report[name])
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0 if not any(report[n]["strict_changed"] for n in WEIGHTS) else 1


if __name__ == "__main__":
    sys.exit(main())
