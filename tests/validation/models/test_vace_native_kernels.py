# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.validation.models import vace_native_inputs as contract
from tools.validation.models import vace_native_kernels as tool


class FakeArm:
    """All values are 1 + step (+ 100 for the positive branch), times 1 + error."""

    def __init__(self, error, calls):
        self.error, self.calls = error, calls

    def __call__(self, trajectory, step, branch):
        self.calls.append((self.error, step, branch))
        value = (1.0 + step + 100 * (branch == "positive")) * (1 + self.error)
        return torch.full((1, 4), value), [torch.full((2, 4), value + i) for i in range(15)]


def test_every_kernel_is_measured_against_one_reference():
    layout, calls = contract.CaseLayout("vace-noref"), []
    natives = {"flash": FakeArm(0.25, calls), "cudnn": FakeArm(0.5, calls)}
    found = tool.measure_calls(layout, None, natives, FakeArm(0.0, calls))
    assert found.keys() == natives.keys()
    for kernel, error in (("flash", 0.25), ("cudnn", 0.5)):
        assert found[kernel].keys() == layout.errors["base"].keys()
        for position, base in (("step-00/negative", 1), ("step-00/positive", 101)):
            errors = found[kernel][position]
            assert errors.keys() == layout.errors["base"][position]
            assert errors["velocity"] == pytest.approx([error, error])
            assert errors["hint.3"] == pytest.approx([error * base / (base + 3)] * 2)
    # The reference runs once for all kernels.
    assert sorted(calls) == sorted((e, 0, b) for e in (0.0, 0.25, 0.5) for b in contract.BRANCHES)


def test_a_process_has_the_format_of_the_metrics(monkeypatch, tmp_path):
    """Every kernel gives the runs and errors that ``check_metrics`` wants of one process."""
    layout = contract.CaseLayout("vace-recipe")
    used = []

    def measure_blocks(root, layout, condition, arms, store, *, kernel):
        used.append((arms[0].name, arms[0].kernel, arms[1].name, store, kernel))
        errors = layout.errors["adapter" if arms[0].adapted else "base"]
        return {
            "errors": {k: {n: (0.1, 0.2) for n in v} for k, v in errors.items() if "pass" in k},
            "kernels": {arm.name: {"forward": arm.name, "backward": arm.name} for arm in arms},
            "block_inputs": {arm.name: {"step-00": arm.name} for arm in arms},
        }

    def measure_calls(layout, trajectory, natives, fp32):
        assert {kernel: arm.kernel for kernel, arm in natives.items()} == {
            kernel: kernel for kernel in contract.NATIVE_KERNELS
        }
        errors = layout.errors["adapter" if fp32.adapted else "base"]
        calls = {k: {n: (0.1, 0.2) for n in v} for k, v in errors.items() if "pass" not in k}
        return {kernel: calls for kernel in natives}

    monkeypatch.setattr(tool.recorder, "measure_blocks", measure_blocks)
    monkeypatch.setattr(tool, "measure_calls", measure_calls)
    monkeypatch.setattr(tool.recorder.Arm, "forward_kernel", lambda arm, _: arm.kernel or "own")
    monkeypatch.setattr(
        tool.recorder, "run_record", lambda key, condition, **fields: {"key": key, **fields}
    )
    models = {x: (None, None, {"weight_dtype": x}) for x in ("bf16", "fp32")}
    results = tool.measure_case(tmp_path, layout, None, "c", models, "digest", sources="s")
    assert results.keys() == set(contract.NATIVE_KERNELS)
    for kernel, result in results.items():
        expected = {k for k in layout.runs() if k.removesuffix("/blocks") in contract.LIMIT_ARMS}
        assert result["runs"].keys() == expected
        for key, run in result["runs"].items():
            assert (run["key"], run["sources"]) == (key, "s")
            assert run["adapter_sha256"] == ("digest" if "_adapter" in key else "none")
            assert run["weight_dtype"] == key.split("_")[1].split("/")[0]
        assert result["runs"]["diffusers_bf16"]["kernels"]["forward"] == kernel
        assert result["runs"]["diffusers_fp32"]["kernels"]["forward"] == "own"
        found = {k: {p: set(n) for p, n in v.items()} for k, v in result["errors"].items()}
        assert found == layout.errors
    assert used == [
        (f"diffusers_bf16{x}", kernel, f"diffusers_fp32{x}", False, kernel)
        for x in ("", "_adapter")
        for kernel in contract.NATIVE_KERNELS
    ]
