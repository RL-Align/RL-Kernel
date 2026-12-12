# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""A device name must not override the runtime that actually executes (RFC #642 task 50).

ROCm and MUSA expose their devices under the CUDA-shaped API. Detection and
dispatch therefore have to trust the vendor runtime, otherwise a MUSA machine
would select an NVIDIA backend for a request that says ``cuda``.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

import rl_engine.platforms.device as device_module
import rl_engine.runtime.registry as registry_module
from rl_engine.platforms.device import DeviceContext, resolve_device_type, runtime_device_type


def _patch_probe(
    monkeypatch,
    *,
    musa: bool,
    cuda: bool,
    hip: str | None,
    npu: bool = False,
) -> None:
    """Simulate the platform probe used once, when the process starts."""

    monkeypatch.setattr(device_module, "is_musa_available", lambda: musa)
    monkeypatch.setattr(device_module, "_npu_available", lambda: npu)
    monkeypatch.setattr(device_module.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(device_module.torch.version, "hip", hip, raising=False)


def _patch_process_runtime(monkeypatch, *, device_type: str, hip: str | None = None) -> None:
    """Simulate the runtime the process-wide context already recorded."""

    monkeypatch.setattr(device_module.device_ctx, "device_type", device_type)
    monkeypatch.setattr(device_module.torch.version, "hip", hip, raising=False)


def test_cpu_only_probe_reports_cpu(monkeypatch):
    _patch_probe(monkeypatch, musa=False, cuda=False, hip=None)

    assert runtime_device_type() == "cpu"


def test_nvidia_probe_reports_cuda(monkeypatch):
    _patch_probe(monkeypatch, musa=False, cuda=True, hip=None)

    assert runtime_device_type() == "cuda"


def test_rocm_probe_reports_rocm(monkeypatch):
    _patch_probe(monkeypatch, musa=False, cuda=True, hip="6.1.0")

    assert runtime_device_type() == "rocm"


def test_musa_probe_wins_over_the_cuda_alias(monkeypatch):
    _patch_probe(monkeypatch, musa=True, cuda=True, hip=None)

    assert runtime_device_type() == "musa"


def test_headless_rocm_reports_intent_and_executable_hardware_separately(monkeypatch):
    # A ROCm wheel with no visible device: the request still means rocm, but
    # there is no executable hardware, so the process context stays cpu.
    _patch_probe(monkeypatch, musa=False, cuda=False, hip="6.1.0")
    assert runtime_device_type() == "cpu"
    _patch_process_runtime(monkeypatch, device_type="cpu", hip="6.1.0")
    assert resolve_device_type("cuda") == "rocm"


def test_cpu_only_process_keeps_the_requested_device_name(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="cpu")

    # "cuda" still describes the caller's intent; it is not rewritten to cpu.
    assert resolve_device_type("cuda") == "cuda"
    assert resolve_device_type("cuda:7") == "cuda"
    assert resolve_device_type("gpu") == "cuda"


def test_rocm_build_resolves_cuda_even_without_a_visible_device(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="cpu", hip="6.1.0")

    assert resolve_device_type("cuda") == "rocm"
    assert resolve_device_type("gpu") == "rocm"
    assert resolve_device_type("hip") == "rocm"


def test_musa_process_resolves_the_cuda_alias_to_musa(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="musa")

    assert resolve_device_type("cuda") == "musa"
    assert resolve_device_type("cuda:3") == "musa"
    assert resolve_device_type("gpu") == "musa"
    assert resolve_device_type("musa") == "musa"


def test_absent_torch_musa_is_silent(monkeypatch):
    warnings = []

    def missing_import(name):
        raise ModuleNotFoundError("No module named 'torch_musa'", name="torch_musa")

    monkeypatch.setattr(device_module.importlib, "import_module", missing_import)
    monkeypatch.setattr(device_module.logger, "warning", lambda *args: warnings.append(args))

    assert device_module.is_musa_available() is False
    assert warnings == []


def test_broken_torch_musa_install_warns(monkeypatch):
    warnings = []

    def broken_import(name):
        raise ModuleNotFoundError("No module named 'torch_musa._C'", name="torch_musa._C")

    monkeypatch.setattr(device_module.importlib, "import_module", broken_import)
    monkeypatch.setattr(device_module.logger, "warning", lambda *args: warnings.append(args))

    assert device_module.is_musa_available() is False
    assert len(warnings) == 1


def test_torch_musa_without_a_musa_module_warns(monkeypatch):
    warnings = []
    monkeypatch.setattr(device_module.importlib, "import_module", lambda name: object())
    monkeypatch.setattr(device_module.logger, "warning", lambda *args: warnings.append(args))
    monkeypatch.delattr(device_module.torch, "musa", raising=False)

    assert device_module.is_musa_available() is False
    assert len(warnings) == 1


def test_device_context_reports_the_vendor_runtime(monkeypatch):
    real_device = device_module.torch.device

    class FakeMusaDevice:
        type = "musa"

    def fake_device(value):
        if value == "musa":
            return FakeMusaDevice()
        return real_device(value)

    _patch_probe(monkeypatch, musa=True, cuda=True, hip=None)
    monkeypatch.setattr(device_module.torch, "device", fake_device)

    context = DeviceContext()

    assert context.device_type == "musa"
    assert context.is_musa is True
    assert context.is_rocm is False
    assert context.device.type == "musa"


def test_registry_maps_an_aliased_cuda_device_to_the_vendor_platform(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="musa")
    registry = registry_module.KernelRegistry()

    assert registry._platform_for_device("cuda:0") == "musa"
    assert registry._platform_for_device("gpu") == "musa"


def test_registry_keeps_cuda_without_a_vendor_runtime(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="cpu")
    registry = registry_module.KernelRegistry()

    assert registry._platform_for_device("cuda") == "cuda"


def test_registry_resolves_a_rocm_context(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="rocm", hip="6.1.0")
    registry = registry_module.KernelRegistry()

    assert registry._platform_for_device("cuda") == "rocm"
    assert registry._platform_for_device("rocm") == "rocm"
    assert registry._platform_for_device("hip") == "rocm"


def test_registry_trusts_an_explicit_vendor_request(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="cpu")
    registry = registry_module.KernelRegistry()

    # Explicit vendor names are documented as trusted, not rewritten to cuda.
    assert registry._platform_for_device("rocm") == "rocm"


def test_registry_rejects_a_malformed_device_index(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="cpu")
    registry = registry_module.KernelRegistry()

    for value in (
        "cuda:abc",
        "cuda:",
        "cuda:0:1",
        "cuda:00",
        "cuda:01",
        "cuda:+1",
        "cuda:\u0663",
        "cuda:2147483648",
        "cuda:999999999999999999999",
        "cuda:" + "9" * 4301,
        "CUDA:0",
        " cuda:0",
        "cuda:0 ",
    ):
        with pytest.raises(RuntimeError, match="(?i)invalid device string|expected one of"):
            registry._platform_for_device(value)

    # The same grammar torch accepts must keep working.
    assert registry._platform_for_device("cuda:0") == "cuda"
    assert registry._platform_for_device("cuda:2147483647") == "cuda"
    assert registry._platform_for_device(torch.device("cuda:0")) == "cuda"
    assert registry._platform_for_device(torch.device("cuda")) == "cuda"


def test_registry_rejects_a_device_type_it_has_no_platform_for(monkeypatch):
    # A valid torch device type is still unsupported by dispatch; borrowing the
    # CPU priority list would run the wrong backend instead of failing.
    _patch_process_runtime(monkeypatch, device_type="cpu")
    registry = registry_module.KernelRegistry()

    for value in ("meta", "xpu", "mps"):
        with pytest.raises(RuntimeError, match="unsupported device type"):
            registry._platform_for_device(value)

    assert registry._platform_for_device("cpu") == "cpu"


def test_registry_refuses_a_musa_request_without_a_musa_runtime(monkeypatch):
    monkeypatch.setattr(device_module.device_ctx, "device_type", "cpu")
    monkeypatch.setattr(device_module.device_ctx, "is_musa", False)
    registry = registry_module.KernelRegistry()

    with pytest.raises(RuntimeError, match="MUSA device was requested"):
        registry._platform_for_device("musa")


def test_registry_dispatches_musa_without_importing_torch_musa(monkeypatch):
    _patch_process_runtime(monkeypatch, device_type="musa")
    registry = registry_module.KernelRegistry()

    # ``torch.device("musa")`` does not exist unless torch_musa was imported;
    # dispatch must not depend on that import.
    assert registry._platform_for_device("musa") == "musa"


def _expected_executable_runtime() -> str:
    """Classify the hardware from torch's own signals, not from the probe."""

    if getattr(torch.version, "hip", None) is not None:
        return "rocm"
    if importlib.util.find_spec("torch_musa") is not None:
        import torch_musa  # noqa: F401

        if hasattr(torch, "musa") and torch.musa.is_available():
            return "musa"
    return "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA/ROCm/MUSA device required")
def test_real_device_identity_matches_the_executable_runtime():
    """One real-device case: the probe and dispatch agree with the hardware.

    The mocked tests above pin the branching rules; this one compares them with
    an independent classification built from torch's runtime signals, so a
    vendor runtime exposed through the aliased ``torch.cuda`` API cannot pass
    by merely agreeing with itself.
    """

    expected = _expected_executable_runtime()
    assert runtime_device_type() == expected
    assert device_module.device_ctx.device_type == expected
    assert resolve_device_type("cuda") == expected
    assert registry_module.KernelRegistry()._platform_for_device("cuda:0") == expected
