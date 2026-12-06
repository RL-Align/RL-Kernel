# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the H3 benchmark CLIs' output paths, labels and gates."""

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.models import benchmark_h3_conditioning as conditioning
from benchmarks.models import benchmark_h3_sigma_schedule as sigma
from benchmarks.operators.attention import benchmark_deterministic_attention as attention

ROOT = Path(__file__).resolve().parents[2]


def _run_conditioning(monkeypatch, *extra):
    row = {
        "op": "fake_op",
        "case": "c0",
        "backend": "stub",
        "execution_order": {
            "iteration_0": ["candidate", "candidate_backward"],
            "iteration_1": ["candidate_backward", "candidate"],
        },
    }
    for key in ("candidate", "candidate_backward"):
        row.update({f"{key}_us": 2.0, f"{key}_gbps": 3.0, f"{key}_peak_mib": 1.0})
    monkeypatch.setattr(conditioning, "PERF_CASES", {"fake_op": lambda registry: [{}]})
    monkeypatch.setattr(conditioning, "measure", lambda case, warmup, iters: row)
    monkeypatch.setattr(
        conditioning, "environment", lambda: {"gpu": "g", "torch": "t", "cuda": "c"}
    )
    monkeypatch.setattr(conditioning, "KernelRegistry", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32
    )
    monkeypatch.setattr(sys, "argv", ["bench", "--op", "fake_op", *extra])
    conditioning.main()
    return row


def test_conditioning_labels_backward_gbps_as_forward_bytes(monkeypatch, capsys):
    _run_conditioning(monkeypatch)

    printed = capsys.readouterr().out
    assert "candidate=2.00us (3.0 GB/s, peak 1.00 MiB)" in printed
    # The backward rate divides forward I/O bytes by the backward median.
    assert "candidate_backward=2.00us (3.0 GB/s fwd bytes, peak 1.00 MiB)" in printed


def test_conditioning_json_parent_is_created(tmp_path, monkeypatch):
    output = tmp_path / "missing" / "nested" / "out.json"
    row = _run_conditioning(monkeypatch, "--json", str(output))

    assert json.loads(output.read_text())["results"] == [row]


def test_sigma_json_parent_is_created(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sigma, "_SIZES", [25])
    output = tmp_path / "missing" / "nested" / "sigma.json"

    assert sigma.main(["--samples", "2", "--warmup", "1", "--json", str(output)]) == 0
    assert json.loads(output.read_text())["operator"] == "h3_sigma_schedule"


def _changed_timesteps(ref):
    return SimpleNamespace(
        sigmas=ref.sigmas, timesteps=ref.timesteps + 1.0, num_model_evals=ref.num_model_evals
    )


def _bit_equal_prefix(ref):
    return SimpleNamespace(
        sigmas=ref.sigmas[:-1], timesteps=ref.timesteps, num_model_evals=ref.num_model_evals - 1
    )


@pytest.mark.parametrize(
    ("mutate", "expected", "absent"),
    [
        (
            _changed_timesteps,
            ["timesteps: length 24 (triton) vs 24 (reference), first mismatching index 0"],
            ["sigmas:", "num_model_evals:"],
        ),
        (
            _bit_equal_prefix,
            [
                "sigmas: length 24 (triton) vs 25 (reference), first mismatching index 24",
                "num_model_evals: 23 (triton) vs 24 (reference)",
            ],
            ["timesteps:"],
        ),
    ],
    ids=["timesteps-only", "length-and-eval-count"],
)
def test_sigma_gate_names_the_failing_field(monkeypatch, capsys, mutate, expected, absent):
    from rl_engine.backends.cuda.model_specific.minimax_h3 import sigma_schedule

    reference = sigma._reference_op()

    class MutatedOp:
        def __call__(self, n, *, shift):
            return mutate(reference(n, shift=shift))

    monkeypatch.setattr(sigma_schedule, "H3SigmaScheduleCudaOp", MutatedOp)
    monkeypatch.setattr(sigma, "_SIZES", [25])

    with pytest.raises(SystemExit) as exit_info:
        sigma._verify_triton_matches_reference()

    assert exit_info.value.code == 2
    printed = capsys.readouterr().out
    assert "correctness gate FAILED at N=25, shift=3.0" in printed
    for text in expected:
        assert text in printed
    for text in absent:
        assert text not in printed


def test_h3_matrix_parity_gate_is_not_a_bare_assert():
    tree = ast.parse(Path(attention.__file__).read_text())
    h3_main = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "h3_main"
    )
    assert not [node.lineno for node in ast.walk(h3_main) if isinstance(node, ast.Assert)]


def test_h3_parity_helper_raises_under_python_optimize():
    code = (
        "import torch\n"
        "from benchmarks.operators.attention import benchmark_deterministic_attention as b\n"
        "golden = [torch.zeros(2) for _ in range(4)]\n"
        "b.h3_require_bit_parity([t.clone() for t in golden], golden, 'equal')\n"
        "actual = [t.clone() for t in golden]\n"
        "actual[2] = torch.tensor([0.0, -0.0])\n"
        "b.h3_require_bit_parity(actual, golden, '1x129 cuda-c64')\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "RuntimeError: 1x129 cuda-c64: raw bits differ from strict native in ['dK']" in (
        result.stderr
    )


class _StopAtGuard(Exception):
    pass


def test_h3_memory_guard_releases_cached_blocks_before_reading_free_memory(tmp_path, monkeypatch):
    from rl_engine.backends.cuda.attention import h3_full_attention

    class FakeOp:
        def __init__(self, chunk_rows):
            self.chunk_rows = chunk_rows

        def provenance(self):
            return {"chunk_rows": self.chunk_rows}

    calls = []

    def mem_get_info():
        calls.append("mem_get_info")
        raise _StopAtGuard

    monkeypatch.setattr(h3_full_attention, "H3FullAttentionOp", FakeOp)
    monkeypatch.setattr(
        h3_full_attention, "_extension", lambda: SimpleNamespace(__file__=attention.__file__)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(sys, "path", list(sys.path))

    with pytest.raises(_StopAtGuard):
        attention.h3_main(["--output", str(tmp_path / "matrix"), "--shapes", "1x129"])

    # Blocks cached by an earlier case count as used in cudaMemGetInfo.
    assert calls == ["empty_cache", "mem_get_info"]
