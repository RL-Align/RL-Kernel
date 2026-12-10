# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-safe checks for the ``--miles`` options of the CI smoke check."""

from __future__ import annotations

import sys
import types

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


@pytest.fixture
def fake_miles_environment(monkeypatch):
    """Answer every import and the device name without a GPU or the Miles stack."""

    for name in ("rl_engine", *ci_smoke._MILES_IMPORTS):
        module = types.ModuleType(name)
        module.__file__ = f"/fake/{name}.py"
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA Fake GPU")


@pytest.mark.parametrize("expect_sm", ["9.0", "sm90", "sm_9.0", "90"])
def test_check_miles_environment_matches_every_spelling(capsys, fake_miles_environment, expect_sm):
    assert ci_smoke._check_miles_environment((9, 0), expect_sm) == 0

    assert "[smoke] expected: sm_90" in capsys.readouterr().out


def test_check_miles_environment_skips_the_architecture_without_expect_sm(
    capsys, fake_miles_environment
):
    assert ci_smoke._check_miles_environment((9, 0), None) == 0

    assert "expected:" not in capsys.readouterr().out


@pytest.mark.parametrize("expect_sm", ["120", "sm_120", "12.0"])
def test_check_miles_environment_fails_closed_on_a_mismatch(
    capsys, fake_miles_environment, expect_sm
):
    assert ci_smoke._check_miles_environment((9, 0), expect_sm) == 1

    assert "expected sm_120 but device is sm_90 (NVIDIA Fake GPU)" in capsys.readouterr().err


@pytest.mark.parametrize("expect_sm", ["hopper", "sm_", "", "9..0", "1.00"])
def test_check_miles_environment_fails_closed_on_an_invalid_capability(
    capsys, fake_miles_environment, expect_sm
):
    assert ci_smoke._check_miles_environment((9, 0), expect_sm) == 1

    assert "FATAL: --expect-sm: invalid compute capability" in capsys.readouterr().err


def test_parse_args_accepts_explicit_argv():
    args = ci_smoke._parse_args(["--miles", "--expect-sm", "sm_9.0"])

    assert args.miles is True
    assert args.expect_sm == "sm_9.0"


def test_main_accepts_explicit_argv_and_checks_expect_sm(monkeypatch, capsys):
    for name in ci_smoke._MILES_IMPORTS:
        module = types.ModuleType(name)
        module.__file__ = f"/fake/{name}.py"
        monkeypatch.setitem(sys.modules, name, module)

    fake_ext = types.SimpleNamespace(
        fused_logp=lambda logits, token_ids: torch.zeros(logits.shape[0])
    )
    fake_rl_engine = types.ModuleType("rl_engine")
    fake_rl_engine.__file__ = "/fake/rl_engine.py"
    fake_rl_engine._C = fake_ext
    monkeypatch.setitem(sys.modules, "rl_engine", fake_rl_engine)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA Fake H100")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    real_randn = torch.randn
    real_randint = torch.randint
    monkeypatch.setattr(
        torch,
        "randn",
        lambda *size, device=None, **kwargs: real_randn(*size, **kwargs),
    )
    monkeypatch.setattr(
        torch,
        "randint",
        lambda low, high, size, device=None, **kwargs: real_randint(low, high, size, **kwargs),
    )

    assert ci_smoke.main(["--miles", "--expect-sm", "9.0"]) == 0
    out = capsys.readouterr().out
    assert "[smoke] expected: sm_90" in out
    assert "[smoke] OK: rl_engine._C built and fused_logp ran on sm_90." in out

    assert ci_smoke.main(["--miles", "--expect-sm", "9..0"]) == 1
    assert "FATAL: --expect-sm: invalid compute capability '9..0'" in capsys.readouterr().err
