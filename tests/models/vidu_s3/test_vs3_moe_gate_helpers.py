# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rows 18-20 gate helpers (RFC #1015): what may be skipped and what must fail."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

_PATH = pathlib.Path(__file__).resolve().parents[3] / "benchmarks/vidu_s3/_moe_common.py"
_SPEC = importlib.util.spec_from_file_location("vs3_moe_common", _PATH)
common = importlib.util.module_from_spec(_SPEC)  # type: ignore[arg-type]
_SPEC.loader.exec_module(common)  # type: ignore[union-attr]


def test_missing_checkpoint_path_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("VIDU_S3_CHECKPOINT", raising=False)
    assert common.checkpoint_root(None) is None
    with pytest.raises(FileNotFoundError):
        common.checkpoint_root(str(tmp_path))
    monkeypatch.setenv("VIDU_S3_CHECKPOINT", str(tmp_path / "typo"))
    with pytest.raises(FileNotFoundError):
        common.checkpoint_root(None)
    good = tmp_path / "avatar-pro/backbone/bf16"
    good.mkdir(parents=True)
    assert common.checkpoint_root(str(tmp_path)) == good


def test_accuracy_bound_catches_a_wrong_but_deterministic_output():
    ref = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    near = common.diff_stats(ref * (1 + 1e-4), ref)
    assert common.within(5e-3, near)
    assert not common.within(5e-3, near, common.diff_stats(2 * ref, ref))
    assert not common.within(5e-3, common.diff_stats(ref * float("nan"), ref))
