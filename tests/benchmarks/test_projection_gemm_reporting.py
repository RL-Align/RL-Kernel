# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU regressions for timing definitions and raw/compact JSON contracts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.operators.gemm.benchmark_projection_gemm import P95_METHOD, p95_nearest_rank
from benchmarks.operators.gemm.projection_report import compact_report, export_summary


@pytest.mark.parametrize("n,expected", ((1, 1), (2, 2), (19, 19), (20, 19), (30, 29), (40, 38)))
def test_p95_uses_nearest_rank(n, expected):
    samples = list(reversed(range(1, n + 1)))
    original = samples.copy()
    assert p95_nearest_rank(samples) == expected
    assert samples == original


def test_p95_requires_a_nonempty_sample():
    with pytest.raises(ValueError, match="at least one sample"):
        p95_nearest_rank([])


def _raw_run():
    return {
        "commit": "recorded-source-commit",
        "committed_tree_sha": "recorded-tree",
        "staged_source_diff_sha256": "staged-diff-hash",
        "unstaged_source_diff_sha256": "unstaged-diff-hash",
        "extension_sha256": "recorded-binary-hash",
        "p95_method": P95_METHOD,
        "repeats": 2,
        "cases": [
            {"api": "linear_bf16", "shape": [1, 32, 64], "samples_ms": [1.0, 2.0], "p95_ms": 2.0},
            {"api": "forward_fp32", "shape": [1, 32, 64], "status": "binding_unavailable"},
        ],
    }


def test_compact_export_preserves_raw_samples_and_source_metadata(tmp_path):
    raw = json.dumps(_raw_run(), indent=2).encode() + b"\n"
    source = tmp_path / "raw.json"
    source.write_bytes(raw)
    destination = tmp_path / "summary.json"
    export_summary(source, destination)
    summary = json.loads(destination.read_bytes())
    assert summary == compact_report(raw)
    assert summary["raw_json_sha256"] == hashlib.sha256(raw).hexdigest()
    assert all("samples_ms" not in case for case in summary["cases"])
    for key in _raw_run().keys() - {"cases"}:
        assert summary[key] == _raw_run()[key]
    assert summary["cases"][0]["p95_ms"] == 2.0  # Maximum is valid for n=2.
    assert summary["cases"][1] == _raw_run()["cases"][1]
    assert source.read_bytes() == raw
    assert json.loads(source.read_bytes())["cases"][0]["samples_ms"] == [1.0, 2.0]


def test_compact_input_is_not_misidentified_as_raw():
    summary = compact_report(json.dumps(_raw_run()).encode())
    with pytest.raises(ValueError, match="expected raw samples_ms"):
        compact_report(json.dumps(summary).encode())


def test_export_cannot_overwrite_its_raw_source_or_existing_output(tmp_path):
    source = tmp_path / "raw.json"
    raw = json.dumps(_raw_run()).encode()
    source.write_bytes(raw)
    with pytest.raises(FileExistsError):
        export_summary(source, source)
    destination = tmp_path / "existing.json"
    destination.write_bytes(b"previous result\n")
    with pytest.raises(FileExistsError):
        export_summary(source, destination)
    assert source.read_bytes() == raw
    assert destination.read_bytes() == b"previous result\n"


def test_export_cli_requires_only_standard_library(tmp_path):
    source = tmp_path / "raw.json"
    source.write_text(json.dumps(_raw_run()))
    destination = tmp_path / "summary.json"
    script = Path(__file__).resolve().parents[2] / "benchmarks/operators/gemm/projection_report.py"
    subprocess.run(
        [sys.executable, "-S", str(script), "--raw", str(source), "--summary", str(destination)],
        check=True,
        capture_output=True,
    )
    assert json.loads(destination.read_bytes()) == compact_report(source.read_bytes())
