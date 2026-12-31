# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The row 09/10 charts draw from a complete set of result files (RFC #1015)."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

PLOT = pathlib.Path(__file__).parents[3] / "benchmarks" / "vidu_s3" / "plot_rope_qknorm.py"
SHAPE = "chunk_3x60x104"


def test_both_charts_are_drawn_with_every_implementation(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    chain = [
        {
            "impl": impl,
            "variant": variant,
            "bitwise_vs_golden": None if impl == "eager_golden" else impl == "ours",
            "mismatched": 0,
            "rel_err_vs_fp64": 1e-3,
            "bi_token_prefix": True,
            "bi_head_subset": True,
            "fwd_us": 100.0,
        }
        for variant in ("mini", "pro")
        for impl in ("eager_golden", "ours", "vllm", "flashinfer")
    ]
    check = {"kind": "relative", "check": "bwd[x]_vs_fp64", "rel_err": 1e-3, "golden_rel_err": 2e-3}
    table = {"op": "video_table", "shape": SHAPE, "mode": "exp2", "strict_us": 3.0}
    fused = {
        "op": "qk_norm_rope_identity",
        "shape": SHAPE,
        "strict_fwd_us": 1.0,
        "golden_fwd_us": 2.0,
        "strict_fwd_bwd_us": 3.0,
        "golden_fwd_bwd_us": 4.0,
    }
    rows = [{**table, "golden_us": 9.0}, *({**fused, "variant": v} for v in ("mini", "pro"))]
    files = {
        "gate_row09.json": {"checks": [check], "device": "gpu", "torch": "2"},
        "prior_art.json": {"chain": chain, "shape": [8, 2, 128]},
        "bench.json": {"rows": rows, "device": "gpu"},
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data))
    spec = importlib.util.spec_from_file_location("plot_rope_qknorm", PLOT)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    monkeypatch.setattr("sys.argv", ["plot", str(tmp_path), str(tmp_path / "charts")])
    assert plot.main() == 0
    assert sorted(p.name for p in (tmp_path / "charts").iterdir()) == [
        "accuracy.png",
        "performance.png",
    ]
