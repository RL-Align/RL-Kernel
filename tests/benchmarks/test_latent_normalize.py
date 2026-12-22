# SPDX-License-Identifier: Apache-2.0
"""Metadata failures must not prevent benchmark evidence from being serialized."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

path = (
    Path(__file__).resolve().parents[2] / "benchmarks/operators/norm/benchmark_latent_normalize.py"
)
spec = importlib.util.spec_from_file_location("latent_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_missing_metadata_tool_is_explicit(monkeypatch):
    monkeypatch.setattr(benchmark.shutil, "which", lambda name: None)
    errors = {}
    assert benchmark.command("nvcc", "--version", errors=errors) is None
    assert "not found on PATH" in errors["nvcc --version"]
    assert json.loads(json.dumps({"metadata_errors": errors}))["metadata_errors"] == errors


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("tool disappeared"),
        subprocess.CalledProcessError(1, ["nvcc", "--version"]),
        subprocess.TimeoutExpired(["nvcc", "--version"], 10),
    ],
)
def test_failed_metadata_tool_is_explicit(monkeypatch, error):
    monkeypatch.setattr(benchmark.shutil, "which", lambda name: "/custom/bin/nvcc")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(benchmark.subprocess, "check_output", fail)
    errors = {}
    assert benchmark.command("nvcc", "--version", errors=errors) is None
    assert errors["nvcc --version"]


def test_metadata_tool_uses_path_resolution(monkeypatch):
    monkeypatch.setattr(benchmark.shutil, "which", lambda name: "/custom/bin/nvcc")

    def capture(args, **kwargs):
        assert args == ["/custom/bin/nvcc", "--version"]
        assert kwargs["timeout"] == 10
        return "CUDA version\n"

    monkeypatch.setattr(benchmark.subprocess, "check_output", capture)
    errors = {}
    assert benchmark.command("nvcc", "--version", errors=errors) == "CUDA version"
    assert errors == {}
