# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Model-independent checks for paired native measurements."""

from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.nn.functional as F

from rl_engine.validation.models.native_reference import (
    check_sdpa_backends,
    differences,
    environment,
    measure_steps,
    profile_sdpa,
    provenance,
)

pytestmark = pytest.mark.unit


def test_differences_requires_aligned_tensors():
    observed = {"q": torch.ones(1, 3)}
    assert differences(observed, {"q": torch.zeros(1, 3)}) == {"q": 1.0}
    precise = observed["q"].double() + 2.0**-30
    assert differences(observed, {"q": precise}) == {"q": 2.0**-30}
    with pytest.raises(ValueError, match="unpaired"):
        differences(observed, {"k": torch.ones(1, 3)})
    with pytest.raises(ValueError, match="q:"):
        differences(observed, {"q": torch.ones(3)})


def test_profile_sdpa_counts_the_lowered_operator():
    x = torch.ones(1, 1, 2, 8)
    out, calls = profile_sdpa(lambda: F.scaled_dot_product_attention(x, x, x), expected_calls=1)
    torch.testing.assert_close(out, x)
    with pytest.raises(ValueError, match="expected 1 SDPA"):
        check_sdpa_backends(calls, expected_calls=1, allowed_backends=set())


@patch.dict("sys.modules")
def test_source_only_provenance(tmp_path, monkeypatch):
    name = "native_test_pkg"
    package = tmp_path / "src" / name
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    monkeypatch.syspath_prepend(tmp_path / "src")
    monkeypatch.setenv(name.upper() + "_REVISION", "archive")
    (tmp_path / ".git").touch()  # A worktree containing an unpacked source archive.
    git = Mock(return_value=Mock(returncode=1))
    monkeypatch.setattr("subprocess.run", git)
    info = provenance(name, packages=(name, "torch"))
    assert list(info["versions"]) == ["torch"]
    assert info["revisions"] == {name: "archive"}

    git.return_value = Mock(returncode=0, stdout="checkout\nblob\n")
    assert provenance(name, packages=())["revisions"] == {name: "checkout"}
    assert git.call_args.args[0][-1] == f"HEAD:src/{name}/__init__.py"
    git.side_effect = FileNotFoundError("git")
    assert provenance(name, packages=())["revisions"] == {name: "archive"}


def test_measure_steps_uses_the_declared_devices(monkeypatch):
    cuda = Mock()
    cuda.memory_allocated.return_value = 30
    cuda.max_memory_allocated.return_value = 50
    monkeypatch.setattr(torch, "cuda", cuda)
    monkeypatch.setattr("subprocess.check_output", Mock(return_value="620.70\n620.70\n"))
    info = environment(packages=(), sources=(), device=1)
    cuda.get_device_name.assert_called_once_with(1)
    cuda.get_device_capability.assert_called_once_with(1)
    assert info["driver"] == "620.70"

    timing = measure_steps(
        {"step": lambda: None}, device=1, extra_devices=(2,), warmup=0, repeats=2, rounds=1
    )
    assert cuda.synchronize.call_args_list == [call(1), call(2)] * 3
    cuda.memory_allocated.assert_called_once_with(1)
    cuda.reset_peak_memory_stats.assert_called_once_with(1)
    cuda.max_memory_allocated.assert_called_once_with(1)
    assert timing["peak_extra_bytes"] == {"step": 20}
