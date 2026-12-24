# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-safe checks for the ``--miles`` options of the CI smoke check."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tools.checks import ci_smoke


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("90", "90"),
        ("sm90", "90"),
        ("sm_90", "90"),
        ("9.0", "90"),
        ("sm9.0", "90"),
        ("sm_9.0", "90"),
        ("100", "100"),
        ("sm100", "100"),
        ("sm_100", "100"),
        ("10.0", "100"),
        ("sm10.0", "100"),
        ("sm_10.0", "100"),
        ("120", "120"),
        ("sm120", "120"),
        ("sm_120", "120"),
        ("12.0", "120"),
        ("sm12.0", "120"),
        ("sm_12.0", "120"),
        (" SM_9.0 ", "90"),
        ("Sm120", "120"),
    ],
)
def test_normalize_sm_accepts_every_documented_spelling(value, expected):
    assert ci_smoke._normalize_sm(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "  ",
        "sm",
        "sm_",
        "sm_bad",
        "hopper",
        "9,0",
        "9..0",
        ".90",
        "90.",
        "9.0.0",
        "1.00",
        "0",
        "0.0",
        "09",
        "09.0",
        "90a",
        "9",
        "sm_9",
        "sm__90",
        "⁹⁰",
        "²",
        "٣",
    ],
)
def test_normalize_sm_rejects_anything_but_ascii_digits(value):
    with pytest.raises(ValueError, match="invalid compute capability"):
        ci_smoke._normalize_sm(value)


def test_parse_args_rejects_expect_sm_without_miles(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ci_smoke.py", "--expect-sm", "9.0"])

    with pytest.raises(SystemExit) as excinfo:
        ci_smoke._parse_args()

    assert excinfo.value.code == 2
    assert "--expect-sm requires --miles" in capsys.readouterr().err


def test_parse_args_keeps_the_expect_sm_value_as_written(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ci_smoke.py", "--miles", "--expect-sm", "sm_9.0"])

    args = ci_smoke._parse_args()

    assert args.miles is True
    assert args.expect_sm == "sm_9.0"


def test_parse_args_accepts_explicit_argv():
    args = ci_smoke._parse_args(["--miles", "--expect-sm", "sm_9.0"])

    assert args.miles is True
    assert args.expect_sm == "sm_9.0"


_MILES_MODULES = ("miles", "megatron.core", "sglang", "transformer_engine", "fla")


def test_miles_modules_matches_ci_smoke_imports():
    assert ci_smoke._MILES_IMPORTS == _MILES_MODULES


@pytest.fixture
def fake_smoke(monkeypatch):
    """Stand in for the extension, CUDA and Miles imports without allocating tensors."""
    calls = Mock()
    calls.is_available.return_value = True
    calls.get_device_name.return_value = "NVIDIA Fake H100"
    calls.get_device_capability.return_value = (9, 0)
    calls.randn.return_value = object()
    calls.randint.return_value = object()
    calls.fused_logp.return_value = SimpleNamespace(shape=(4,))

    modules = {}
    for name in ("rl_engine._C", *_MILES_MODULES):
        module = ModuleType(name)
        module.__file__ = f"/fake/{name}.py"
        modules[name] = module
    extension = modules["rl_engine._C"]
    extension.fused_logp = calls.fused_logp
    package = ModuleType("rl_engine")
    package.__file__ = "/fake/rl_engine/__init__.py"
    package._C = extension
    monkeypatch.setitem(sys.modules, "rl_engine", package)

    def import_module(name):
        if name not in modules:
            raise ImportError(f"missing {name}")
        return modules[name]

    calls.import_module.side_effect = import_module
    monkeypatch.setattr(ci_smoke, "import_module", calls.import_module)
    for name in ("get_device_name", "get_device_capability", "is_available", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, getattr(calls, name))
    monkeypatch.setattr(torch, "randn", calls.randn)
    monkeypatch.setattr(torch, "randint", calls.randint)
    return calls, modules


def _assert_all_imports_attempted(calls):
    assert [call.args for call in calls.import_module.call_args_list] == [
        (name,) for name in ("rl_engine._C", *_MILES_MODULES)
    ]


def _assert_fused_logp_ran(calls):
    calls.randn.assert_called_once_with(4, 32, device="cuda", dtype=torch.float32)
    calls.randint.assert_called_once_with(0, 32, (4,), device="cuda", dtype=torch.long)
    calls.fused_logp.assert_called_once_with(calls.randn.return_value, calls.randint.return_value)
    calls.synchronize.assert_called_once_with()


def _assert_no_launch(calls):
    calls.randn.assert_not_called()
    calls.randint.assert_not_called()
    calls.fused_logp.assert_not_called()
    calls.synchronize.assert_not_called()


def _assert_summary(
    output, *, cuda="PASS", extension="PASS", fused_logp="PASS", sm="PASS", imports="PASS"
):
    assert output.splitlines()[-1] == (
        f"[smoke] summary: cuda={cuda} extension={extension} fused_logp={fused_logp} "
        f"expect-sm={sm} miles-imports={imports}"
    )


def test_miles_import_failure_still_runs_all_checks(fake_smoke, capsys):
    calls, modules = fake_smoke
    del modules["miles"]

    assert ci_smoke.main(["--miles", "--expect-sm", "9.0"]) == 1

    _assert_all_imports_attempted(calls)
    _assert_fused_logp_ran(calls)
    out, err = capsys.readouterr()
    assert "FATAL: import miles failed: ImportError: missing miles" in err
    assert "[smoke] expected: sm_90" in out
    assert "[smoke] import fla: OK" in out
    _assert_summary(out, imports="FAIL")


@pytest.mark.parametrize(
    ("expect_sm", "diagnostic"),
    [
        ("120", "expected sm_120 but device is sm_90 (NVIDIA Fake H100)"),
        ("9..0", "FATAL: --expect-sm: invalid compute capability '9..0'"),
    ],
)
def test_sm_failure_still_checks_extension_and_miles(fake_smoke, capsys, expect_sm, diagnostic):
    calls, _ = fake_smoke

    assert ci_smoke.main(["--miles", "--expect-sm", expect_sm]) == 1

    _assert_all_imports_attempted(calls)
    _assert_fused_logp_ran(calls)
    calls.get_device_name.assert_called_once_with()
    calls.get_device_capability.assert_called_once_with()
    out, err = capsys.readouterr()
    assert diagnostic in err
    _assert_summary(out, sm="FAIL")


def test_extension_import_failure_skips_launch_and_checks_sm_and_miles(fake_smoke, capsys):
    calls, modules = fake_smoke
    del modules["rl_engine._C"]

    assert ci_smoke.main(["--miles", "--expect-sm", "90"]) == 1

    _assert_all_imports_attempted(calls)
    _assert_no_launch(calls)
    out, err = capsys.readouterr()
    assert "FATAL: import rl_engine._C failed: ImportError: missing rl_engine._C" in err
    assert "[smoke] rl_engine file: /fake/rl_engine/__init__.py" in out
    _assert_summary(out, extension="FAIL", fused_logp="SKIP")


@pytest.mark.parametrize(
    "fail_sync", [True, False], ids=["synchronize-error", "unexpected-output-shape"]
)
def test_fused_logp_failure_still_checks_sm_and_miles(fake_smoke, capsys, fail_sync):
    calls, _ = fake_smoke
    if fail_sync:
        calls.synchronize.side_effect = RuntimeError("CUDA kernel launch failed")
        diagnostic = "Underlying error: RuntimeError: CUDA kernel launch failed"
    else:
        calls.fused_logp.return_value.shape = (3,)
        diagnostic = "unexpected fused_logp output shape (3,)"

    assert ci_smoke.main(["--miles", "--expect-sm", "90"]) == 1

    _assert_all_imports_attempted(calls)
    _assert_fused_logp_ran(calls)
    out, err = capsys.readouterr()
    assert diagnostic in err
    _assert_summary(out, fused_logp="FAIL")


@pytest.mark.parametrize(
    ("expect_sm", "exit_code", "sm_status"),
    [("9.0", 2, "SKIP"), ("9..0", 1, "FAIL")],
)
def test_no_cuda_still_checks_extension_sm_syntax_and_miles(
    fake_smoke, capsys, expect_sm, exit_code, sm_status
):
    calls, _ = fake_smoke
    calls.is_available.return_value = False

    assert ci_smoke.main(["--miles", "--expect-sm", expect_sm]) == exit_code

    _assert_all_imports_attempted(calls)
    _assert_no_launch(calls)
    calls.get_device_name.assert_not_called()
    calls.get_device_capability.assert_not_called()
    out, err = capsys.readouterr()
    assert "CUDA is not available" in err
    if sm_status == "FAIL":
        assert "invalid compute capability" in err
    _assert_summary(out, cuda="UNAVAILABLE", fused_logp="SKIP", sm=sm_status)


@pytest.mark.parametrize(("expect_sm", "sm_status"), [("9.0", "SKIP"), ("9..0", "FAIL")])
def test_cuda_query_failure_still_checks_extension_sm_syntax_and_miles(
    fake_smoke, monkeypatch, capsys, expect_sm, sm_status
):
    calls, _ = fake_smoke
    calls.get_device_name.side_effect = RuntimeError("CUDA device query broke")
    normalize_sm = Mock(wraps=ci_smoke._normalize_sm)
    monkeypatch.setattr(ci_smoke, "_normalize_sm", normalize_sm)

    assert ci_smoke.main(["--miles", "--expect-sm", expect_sm]) == 1

    calls.get_device_name.assert_called_once_with()
    normalize_sm.assert_called_once_with(expect_sm)
    _assert_all_imports_attempted(calls)
    _assert_no_launch(calls)
    out, err = capsys.readouterr()
    assert "[smoke] FATAL: CUDA device query failed: RuntimeError: CUDA device query broke" in err
    assert "[smoke] expected:" not in out
    if sm_status == "FAIL":
        assert "FATAL: --expect-sm: invalid compute capability '9..0'" in err
    _assert_summary(out, cuda="FAIL", fused_logp="SKIP", sm=sm_status)


@pytest.mark.parametrize(
    ("argv", "sm_status"),
    [(["--expect-sm", "sm_9.0"], "PASS"), ([], "SKIP")],
)
def test_miles_passes_with_or_without_expect_sm(fake_smoke, capsys, argv, sm_status):
    calls, _ = fake_smoke

    assert ci_smoke.main(["--miles", *argv]) == 0

    _assert_all_imports_attempted(calls)
    _assert_fused_logp_ran(calls)
    calls.get_device_name.assert_called_once_with()
    calls.get_device_capability.assert_called_once_with()
    out, err = capsys.readouterr()
    assert not err
    assert "[smoke] rl_engine file: /fake/rl_engine/__init__.py" in out
    assert "[smoke] _C file: /fake/rl_engine._C.py" in out
    _assert_summary(out, sm=sm_status)


def test_default_cuda_smoke_checks_only_the_extension(fake_smoke, capsys):
    calls, _ = fake_smoke

    assert ci_smoke.main([]) == 0

    calls.import_module.assert_not_called()
    _assert_fused_logp_ran(calls)
    out, err = capsys.readouterr()
    assert not err
    assert "[smoke] OK: rl_engine._C built and fused_logp ran on sm_90." in out
    assert "[smoke] summary:" not in out


def test_default_smoke_fails_cleanly_when_extension_is_missing(fake_smoke, monkeypatch, capsys):
    calls, _ = fake_smoke
    monkeypatch.delattr(sys.modules["rl_engine"], "_C")
    monkeypatch.delitem(sys.modules, "rl_engine._C", raising=False)

    assert ci_smoke.main([]) == 1

    calls.import_module.assert_not_called()
    _assert_no_launch(calls)
    out, err = capsys.readouterr()
    assert "[smoke] FATAL: compiled extension rl_engine._C is missing" in err
    assert "Underlying error: cannot import name '_C'" in err
    assert "[smoke] summary:" not in out


def test_default_smoke_exits_before_imports_when_cuda_is_unavailable(fake_smoke, capsys):
    calls, _ = fake_smoke
    calls.is_available.return_value = False

    assert ci_smoke.main([]) == 2

    calls.import_module.assert_not_called()
    calls.get_device_name.assert_not_called()
    calls.get_device_capability.assert_not_called()
    _assert_no_launch(calls)
    out, err = capsys.readouterr()
    assert not out
    assert "FATAL: CUDA is not available" in err
