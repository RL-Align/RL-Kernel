# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the AReaL#3 rollout/train consistency stats compatibility fallback."""

from __future__ import annotations

import importlib
import logging
import os
import sys
import types
from collections.abc import Iterator
from enum import Enum, auto
from pathlib import Path
from typing import Any

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration, set_active_integration
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.orchestrators.areal import consistency_stats as stats_module
from rl_engine.integrations.orchestrators.areal import install as install_module
from rl_engine.integrations.orchestrators.areal.config import (
    MODE_ENV,
    MODE_FIELD,
    READBACK_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import (
    EXPORTED_ENVIRON,
    PROVIDER_STRICT_ENV,
    install_from_config,
)

PREFIX = "compute_logp/consistency/"
THRESHOLD_TAGS = ("0", "1e_6", "1e_4", "1e_2", "1")


def _areal_owned_module(name: str) -> bool:
    return name == "areal" or name.startswith("areal.")


@pytest.fixture(autouse=True)
def _isolate_process_state() -> Iterator[None]:
    saved_meta_path = list(sys.meta_path)
    saved_modules = {
        name: module for name, module in sys.modules.items() if _areal_owned_module(name)
    }
    watched_env = {MODE_ENV, *EXPORTED_ENVIRON}
    saved_env = {name: os.environ.get(name) for name in watched_env}
    saved_warned = set(stats_module._WARNED)
    clear_active_integration("megatron")
    stats_module._WARNED.clear()
    try:
        yield
    finally:
        clear_active_integration("megatron")
        sys.meta_path[:] = saved_meta_path
        for name in [name for name in sys.modules if _areal_owned_module(name)]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        stats_module._WARNED.clear()
        stats_module._WARNED.update(saved_warned)


class _FakeReduceType(Enum):
    AVG_MIN_MAX = auto()
    AVG = auto()
    SUM = auto()


class _FakeScope:
    def __init__(self, tracker: _FakeStatsTracker, name: str) -> None:
        self.tracker = tracker
        self.name = name.strip("/")

    def __enter__(self) -> _FakeScope:
        self.tracker.scope_stack.append(self.name)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.tracker.scope_stack.pop()


class _FakeStatsTracker:
    """In-memory subset of AReaL's DistributedStatsTracker compact stats."""

    def __init__(self) -> None:
        self.scope_stack: list[str] = []
        self.records: dict[str, list[tuple[torch.Tensor, ...]]] = {}
        self.reduce_types: dict[str, _FakeReduceType] = {}

    def scope(self, name: str) -> _FakeScope:
        return _FakeScope(self, name)

    def stat_compact(
        self,
        mask: torch.Tensor,
        reduce_type: _FakeReduceType,
        **kwargs: torch.Tensor,
    ) -> None:
        if mask.dtype != torch.bool or mask.numel() == 0:
            raise ValueError("mask must be a nonempty bool tensor")
        if reduce_type not in (
            _FakeReduceType.AVG_MIN_MAX,
            _FakeReduceType.AVG,
            _FakeReduceType.SUM,
        ):
            raise ValueError("stat_compact requires a tensor reduction type")
        count = mask.sum(dtype=torch.float64)
        for key, value in kwargs.items():
            if not isinstance(value, torch.Tensor) or value.shape != mask.shape:
                raise ValueError(f"`{key}` must match the mask shape")
            if value.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"`{key}` must be float32 or float64")
            full_key = "/".join((*self.scope_stack, key))
            total = torch.where(mask, value.detach(), 0.0).sum(dtype=torch.float64)
            minimum = (
                torch.where(mask, value.detach(), float("inf")).min().double()
                if reduce_type is _FakeReduceType.AVG_MIN_MAX
                else count.new_full((), float("inf"))
            )
            maximum = (
                torch.where(mask, value.detach(), float("-inf")).max().double()
                if reduce_type is _FakeReduceType.AVG_MIN_MAX
                else count.new_full((), float("-inf"))
            )
            self.records.setdefault(full_key, []).append(
                torch.stack((total, count, minimum, maximum))
            )
            self.reduce_types[full_key] = reduce_type

    def export(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for key, values in self.records.items():
            local = torch.stack(values)
            total = local[:, 0].sum()
            count = local[:, 1].sum()
            minimum = local[:, 2].min()
            maximum = local[:, 3].max()
            reduce_type = self.reduce_types[key]
            if reduce_type is _FakeReduceType.SUM:
                result[key] = float(total)
            elif reduce_type is _FakeReduceType.AVG:
                if float(count) != 0:
                    result[key] = float(total / count)
            elif reduce_type is _FakeReduceType.AVG_MIN_MAX:
                if float(count) != 0:
                    result[f"{key}/avg"] = float(total / count)
                    result[f"{key}/min"] = float(minimum)
                    result[f"{key}/max"] = float(maximum)
        return result


def _make_module(name: str, *, package: bool = False, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    if package:
        module.__path__ = []
        module.__package__ = name
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _install_fake_areal(
    *,
    tracker: _FakeStatsTracker | None = None,
    stats_has_function: bool = False,
    actor_class: type[Any] | None = None,
) -> tuple[_FakeStatsTracker, types.ModuleType, types.ModuleType]:
    tracker = tracker if tracker is not None else _FakeStatsTracker()
    areal = _make_module("areal", package=True)
    utils = _make_module("areal.utils", package=True)
    stats_tracker = _make_module(
        "areal.utils.stats_tracker",
        ReduceType=_FakeReduceType,
        stats_tracker=tracker,
        scope=tracker.scope,
        stat_compact=tracker.stat_compact,
    )
    utils.stats_tracker = stats_tracker
    areal.utils = utils
    trainer = _make_module("areal.trainer", package=True)
    ppo = _make_module("areal.trainer.ppo", package=True)
    stats = _make_module("areal.trainer.ppo.stats")
    if stats_has_function:
        stats.log_rollout_train_consistency_stats = lambda *args, **kwargs: None
    actor = _make_module("areal.trainer.ppo.actor")
    if actor_class is not None:
        actor.PPOActor = actor_class
    areal.trainer = trainer
    trainer.ppo = ppo
    ppo.stats = stats
    ppo.actor = actor
    for name, module in {
        "areal": areal,
        "areal.utils": utils,
        "areal.utils.stats_tracker": stats_tracker,
        "areal.trainer": trainer,
        "areal.trainer.ppo": ppo,
        "areal.trainer.ppo.stats": stats,
        "areal.trainer.ppo.actor": actor,
    }.items():
        sys.modules[name] = module
    return tracker, stats, actor


# --- Verbatim RL-Align/AReaL#3 (a62d183d) reference implementation (lazy imports) ---

_REFERENCE_THRESHOLDS = (
    ("0", 0.0),
    ("1e_6", 1e-6),
    ("1e_4", 1e-4),
    ("1e_2", 1e-2),
    ("1", 1.0),
)


def _reference_rows(value: torch.Tensor) -> torch.Tensor:
    return value.unsqueeze(0) if value.ndim == 1 else value


def _reference_rollout_train_version_masks(
    versions: torch.Tensor,
    current_version: int,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    versions = versions.to(device=mask.device, dtype=torch.int64)
    generated = mask & (versions >= 0)
    same = generated & (versions == int(current_version))
    stale = generated & (versions < int(current_version))
    rows_generated = _reference_rows(generated)
    rows_versions = _reference_rows(versions)
    high = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).min)
    low = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).max)
    mixed_rows = rows_generated.any(dim=-1) & (high.amax(dim=-1) > low.amin(dim=-1))
    mixed = (rows_generated & mixed_rows.unsqueeze(-1)).reshape(generated.shape)
    return {
        "same_version": same,
        "stale": stale,
        "mixed_seq_same_version": same & mixed,
    }


def _reference_log_rollout_train_consistency_stats(
    train_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
    versions: torch.Tensor | None = None,
    current_version: int | None = None,
) -> None:
    from areal.utils import stats_tracker
    from areal.utils.stats_tracker import ReduceType

    if train_logp.shape != rollout_logp.shape or train_logp.shape != mask.shape:
        raise ValueError("Trainer logprobs, rollout logprobs, and mask must match")
    mask = mask.bool()
    delta = train_logp.detach().double() - rollout_logp.detach().double()
    finite = torch.isfinite(delta)
    abs_delta = torch.where(finite, delta.abs(), 0.0)
    ratio_dev = torch.where(finite, delta.expm1().abs(), 0.0)
    finite_ratio = finite & torch.isfinite(ratio_dev)
    ones = torch.ones_like(delta)
    mismatch = (delta != 0).double()

    splits: dict[str, torch.Tensor] = {"": mask}
    if versions is not None and current_version is not None:
        if versions.shape != mask.shape:
            raise ValueError("versions must match the logprob shape")
        splits.update(_reference_rollout_train_version_masks(versions, current_version, mask))

    with stats_tracker.scope("compute_logp"):
        with stats_tracker.scope("consistency"):
            stats_tracker.stat_compact(
                mask,
                ReduceType.SUM,
                n_valid_tokens=ones,
                mismatch_tokens=mismatch,
                nonfinite_tokens=(~finite).double(),
            )
            for name, split in splits.items():
                prefix = f"{name}_" if name else ""
                if name:
                    stats_tracker.stat_compact(
                        split,
                        ReduceType.SUM,
                        **{
                            f"n_{name}_tokens": ones,
                            f"{name}_mismatch_tokens": mismatch,
                        },
                    )
                stats_tracker.stat_compact(
                    split & finite,
                    ReduceType.AVG_MIN_MAX,
                    **{f"{prefix}logp_abs_diff": abs_delta},
                )
                stats_tracker.stat_compact(
                    split & finite_ratio,
                    ReduceType.AVG_MIN_MAX,
                    **{f"{prefix}importance_ratio_abs_dev": ratio_dev},
                )
                stats_tracker.stat_compact(
                    split & finite,
                    ReduceType.AVG,
                    **{
                        f"{prefix}logp_abs_diff_le_{tag}_fraction": (
                            abs_delta <= threshold
                        ).double()
                        for tag, threshold in _REFERENCE_THRESHOLDS
                    },
                )


def _export_with(function: Any, *args: Any, **kwargs: Any) -> dict[str, float]:
    tracker, _, _ = _install_fake_areal()
    function(*args, **kwargs)
    return tracker.export()


def _build_parity_cases() -> dict[str, tuple[Any, ...]]:
    equal = torch.tensor([-0.5, -1.25, -3.0])
    small_train = torch.full((4,), -1.0, dtype=torch.float64)
    small_rollout = small_train + torch.tensor([0.0, 1e-8, 1e-3, 2.0], dtype=torch.float64)
    masked_train = torch.tensor([-1.0, float("nan")])
    masked_rollout = torch.tensor([-1.0, float("inf")])
    inf_train = torch.tensor([float("inf"), -float("inf"), float("nan"), -1.0])
    inf_rollout = torch.tensor([float("inf"), float("inf"), -2.0, -1.5])
    versions_2d = torch.tensor([[-1, 3, 3, 3], [-1, 2, 2, 3]])
    mask_2d = torch.tensor([[False, True, True, True], [False, True, True, True]])
    train_2d = torch.full((2, 4), -1.0)
    rollout_2d = train_2d.clone()
    rollout_2d[0, 2] = -1.5
    rollout_2d[1, 1] = -2.0
    versions_1d = torch.tensor([-1, 4, 5, 5])
    mask_1d = torch.tensor([False, True, True, True])
    train_1d = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    rollout_1d = torch.tensor([-1.0, -2.5, -3.0, -4.0])
    empty_same_versions = torch.tensor([1, 1])
    empty_same_mask = torch.ones(2, dtype=torch.bool)
    empty_stale_versions = torch.tensor([3, 3])
    empty_mixed_versions = torch.tensor([[3, 3], [2, 2]])
    empty_mixed_mask = torch.ones((2, 2), dtype=torch.bool)
    return {
        "bitwise_equal": (equal, equal.clone(), torch.ones(3, dtype=torch.bool), None, None),
        "small_diffs": (
            small_train,
            small_rollout,
            torch.ones(4, dtype=torch.bool),
            None,
            None,
        ),
        "masked_nonfinite": (
            masked_train,
            masked_rollout,
            torch.tensor([True, False]),
            None,
            None,
        ),
        "valid_nonfinite": (
            inf_train,
            inf_rollout,
            torch.ones(4, dtype=torch.bool),
            None,
            None,
        ),
        "version_splits_2d_mixed": (
            train_2d,
            rollout_2d,
            mask_2d,
            versions_2d,
            3,
        ),
        "packed_1d": (
            train_1d,
            rollout_1d,
            mask_1d,
            versions_1d,
            5,
        ),
        "missing_versions": (
            train_2d,
            rollout_2d,
            mask_2d,
            None,
            3,
        ),
        "missing_current_version": (
            train_1d,
            rollout_1d,
            mask_1d,
            versions_1d,
            None,
        ),
        "empty_same_version": (
            torch.tensor([-1.0, -1.0]),
            torch.tensor([-1.0, -2.0]),
            empty_same_mask,
            empty_same_versions,
            5,
        ),
        "empty_stale": (
            torch.tensor([-1.0, -1.0]),
            torch.tensor([-1.0, -1.5]),
            empty_same_mask,
            empty_stale_versions,
            3,
        ),
        "empty_mixed_seq": (
            torch.tensor([[-1.0, -1.0], [-1.0, -1.0]]),
            torch.tensor([[-1.0, -1.5], [-1.0, -1.0]]),
            empty_mixed_mask,
            empty_mixed_versions,
            3,
        ),
        "ratio_overflow_denominator": (
            torch.tensor([1000.0, 1.0, -1.0]),
            torch.tensor([0.0, 1.0, -1.0]),
            torch.ones(3, dtype=torch.bool),
            None,
            None,
        ),
        "all_masked": (
            torch.tensor([-1.0, -2.0]),
            torch.tensor([-1.5, -2.0]),
            torch.tensor([False, False]),
            torch.tensor([1, 1]),
            1,
        ),
    }


_PARITY_CASES = _build_parity_cases()


@pytest.mark.parametrize("case_id", list(_PARITY_CASES))
def test_reference_parity(case_id: str) -> None:
    train, rollout, mask, versions, current_version = _PARITY_CASES[case_id]

    expected = _export_with(
        _reference_log_rollout_train_consistency_stats,
        train.clone(),
        rollout.clone(),
        mask.clone(),
        versions=None if versions is None else versions.clone(),
        current_version=current_version,
    )
    actual = _export_with(
        stats_module.log_rollout_train_consistency_stats,
        train.clone(),
        rollout.clone(),
        mask.clone(),
        versions=None if versions is None else versions.clone(),
        current_version=current_version,
    )

    assert actual == expected


@pytest.mark.parametrize("case_id", ["version_splits_2d_mixed", "packed_1d", "empty_mixed_seq"])
def test_version_masks_match_reference(case_id: str) -> None:
    _, _, mask, versions, current_version = _PARITY_CASES[case_id]
    assert versions is not None and current_version is not None
    expected = _reference_rollout_train_version_masks(
        versions.clone(), current_version, mask.clone()
    )
    actual = stats_module.rollout_train_version_masks(
        versions.clone(), current_version, mask.clone()
    )
    assert actual.keys() == expected.keys()
    for name in expected:
        assert torch.equal(actual[name], expected[name])


def test_empty_splits_keep_counts_and_omit_magnitude_keys() -> None:
    cases = {
        "empty_same_version": "same_version",
        "empty_stale": "stale",
        "empty_mixed_seq": "mixed_seq_same_version",
    }
    for case_id, empty_name in cases.items():
        train, rollout, mask, versions, current_version = _PARITY_CASES[case_id]
        stats = _export_with(
            stats_module.log_rollout_train_consistency_stats,
            train.clone(),
            rollout.clone(),
            mask.clone(),
            versions=versions.clone(),
            current_version=current_version,
        )
        assert stats[f"{PREFIX}n_{empty_name}_tokens"] == 0.0
        assert stats[f"{PREFIX}{empty_name}_mismatch_tokens"] == 0.0
        assert not any(
            key.startswith((f"{PREFIX}{empty_name}_logp_abs_diff",))
            or key.startswith((f"{PREFIX}{empty_name}_importance_ratio_abs_dev",))
            for key in stats
        )
        for tag in THRESHOLD_TAGS:
            assert f"{PREFIX}{empty_name}_logp_abs_diff_le_{tag}_fraction" not in stats


def test_all_masked_totals_omit_magnitudes() -> None:
    train, rollout, mask, versions, current_version = _PARITY_CASES["all_masked"]
    stats = _export_with(
        stats_module.log_rollout_train_consistency_stats,
        train.clone(),
        rollout.clone(),
        mask.clone(),
        versions=versions.clone(),
        current_version=current_version,
    )
    assert stats[f"{PREFIX}n_valid_tokens"] == 0.0
    assert stats[f"{PREFIX}mismatch_tokens"] == 0.0
    assert stats[f"{PREFIX}nonfinite_tokens"] == 0.0
    assert f"{PREFIX}logp_abs_diff/avg" not in stats
    assert f"{PREFIX}importance_ratio_abs_dev/avg" not in stats
    assert f"{PREFIX}logp_abs_diff_le_0_fraction" not in stats


def test_upstream_presence_guard_leaves_actor_untouched() -> None:
    calls: list[tuple[Any, ...]] = []

    class FakePPOActor:
        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None,
            data: dict[str, Any],
            r3_enabled: bool = False,
        ) -> None:
            calls.append((train_logp, data, r3_enabled))

        def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor | None:
            return torch.zeros(1)

    original_log = FakePPOActor.__dict__["_log_r3_rollout_train_logp_stats"]
    original_compute = FakePPOActor.__dict__["_compute_logp"]
    tracker, _, _ = _install_fake_areal(stats_has_function=True, actor_class=FakePPOActor)

    stats_module.install_consistency_stats_fallback()
    stats_module.install_consistency_stats_fallback()

    assert FakePPOActor.__dict__["_log_r3_rollout_train_logp_stats"] is original_log
    assert FakePPOActor.__dict__["_compute_logp"] is original_compute
    assert not hasattr(original_log, stats_module._ORIGINAL_ATTR)
    finders = [
        finder for finder in sys.meta_path if getattr(finder, stats_module._FINDER_MARKER, False)
    ]
    assert len(finders) == 1

    data = {
        "logprobs": torch.tensor([[0.0, -1.0, -2.0, -3.0]]),
        "loss_mask": torch.tensor([[0, 1, 1, 1]]),
        "versions": torch.tensor([[-1, 6, 7, 7]]),
    }
    actor = FakePPOActor()
    actor._log_r3_rollout_train_logp_stats(
        train_logp=torch.tensor([[-1.0, -2.5, -3.0, 0.0]]),
        data=data,
        r3_enabled=False,
    )
    assert len(calls) == 1
    assert tracker.export() == {}


def test_log_r3_wrapper_installs_once_and_records_reference_metrics() -> None:
    calls: list[tuple[Any, ...]] = []

    class FakePPOActor:
        def __init__(self) -> None:
            self.engine = types.SimpleNamespace(get_version=lambda: 7)

        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None = None,
            data: dict[str, Any] | None = None,
            r3_enabled: bool = False,
        ) -> None:
            calls.append((train_logp, data, r3_enabled))

    original = FakePPOActor.__dict__["_log_r3_rollout_train_logp_stats"]
    tracker, _, _ = _install_fake_areal(actor_class=FakePPOActor)

    stats_module.install_consistency_stats_fallback()
    stats_module.install_consistency_stats_fallback()

    wrapped = FakePPOActor.__dict__["_log_r3_rollout_train_logp_stats"]
    assert getattr(wrapped, stats_module._ORIGINAL_ATTR) is original
    assert (
        len(
            [
                finder
                for finder in sys.meta_path
                if getattr(finder, stats_module._FINDER_MARKER, False)
            ]
        )
        == 1
    )

    data = {
        "logprobs": torch.tensor([[0.0, -1.0, -2.0, -3.0]]),
        "loss_mask": torch.tensor([[0, 1, 1, 1]]),
        "versions": torch.tensor([[-1, 6, 7, 7]]),
    }
    train_logp = torch.tensor([[-1.0, -2.5, -3.0, 0.0]])
    actor = FakePPOActor()
    actor._log_r3_rollout_train_logp_stats(train_logp=train_logp, data=data, r3_enabled=False)
    assert len(calls) == 1
    stats = tracker.export()

    assert stats[f"{PREFIX}n_valid_tokens"] == 3.0
    assert stats[f"{PREFIX}mismatch_tokens"] == 1.0
    assert stats[f"{PREFIX}nonfinite_tokens"] == 0.0
    assert stats[f"{PREFIX}n_same_version_tokens"] == 2.0
    assert stats[f"{PREFIX}same_version_mismatch_tokens"] == 1.0
    assert stats[f"{PREFIX}n_stale_tokens"] == 1.0
    assert stats[f"{PREFIX}stale_mismatch_tokens"] == 0.0
    assert stats[f"{PREFIX}same_version_logp_abs_diff/max"] == pytest.approx(0.5)
    assert stats[f"{PREFIX}stale_logp_abs_diff/max"] == pytest.approx(0.0)

    actor._log_r3_rollout_train_logp_stats(train_logp, data, True)
    assert len(calls) == 2
    assert calls[-1][2] is True


def test_log_r3_wrapper_propagates_upstream_exception() -> None:
    class FakePPOActor:
        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None = None,
            data: dict[str, Any] | None = None,
            r3_enabled: bool = False,
        ) -> None:
            raise RuntimeError("upstream stats failure")

    tracker, _, _ = _install_fake_areal(actor_class=FakePPOActor)
    stats_module.install_consistency_stats_fallback()
    actor = FakePPOActor()

    with pytest.raises(RuntimeError, match="upstream stats failure"):
        actor._log_r3_rollout_train_logp_stats(
            train_logp=torch.zeros(2),
            data={
                "logprobs": torch.zeros(2),
                "loss_mask": torch.ones(2, dtype=torch.bool),
            },
            r3_enabled=False,
        )
    assert tracker.export() == {}


@pytest.mark.parametrize("configured_version", [7, None])
def test_compute_logp_fallback_path(configured_version: int | None) -> None:
    calls: list[dict[str, Any]] = []
    train_logp = torch.tensor([-1.0, -2.5, -3.0, 0.0])

    class FakePPOActor:
        def __init__(self) -> None:
            if configured_version is None:
                self.engine = types.SimpleNamespace()
            else:
                self.engine = types.SimpleNamespace(get_version=lambda: configured_version)

        def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor:
            calls.append(data)
            return train_logp

    original = FakePPOActor.__dict__["_compute_logp"]
    tracker, _, _ = _install_fake_areal(actor_class=FakePPOActor)
    stats_module.install_consistency_stats_fallback()
    stats_module.install_consistency_stats_fallback()

    wrapped = FakePPOActor.__dict__["_compute_logp"]
    assert getattr(wrapped, stats_module._ORIGINAL_ATTR) is original

    data = {
        "logprobs": torch.tensor([0.0, -1.0, -2.0, -3.0]),
        "loss_mask": torch.tensor([0, 1, 1, 1]),
        "versions": torch.tensor([-1, 6, 7, 7]),
    }
    actor = FakePPOActor()
    result = actor._compute_logp(data)

    assert result is train_logp
    assert calls == [data]
    stats = tracker.export()
    assert stats[f"{PREFIX}n_valid_tokens"] == 3.0
    assert stats[f"{PREFIX}mismatch_tokens"] == 1.0
    if configured_version is None:
        assert not any("same_version" in key or "stale" in key for key in stats)
    else:
        assert stats[f"{PREFIX}n_same_version_tokens"] == 2.0
        assert stats[f"{PREFIX}same_version_mismatch_tokens"] == 1.0
        assert stats[f"{PREFIX}n_stale_tokens"] == 1.0


def test_shape_mismatch_warns_once_and_skips_stats(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[Any] = []

    class FakePPOActor:
        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None = None,
            data: dict[str, Any] | None = None,
            r3_enabled: bool = False,
        ) -> None:
            calls.append((train_logp, data, r3_enabled))

    tracker, _, _ = _install_fake_areal(actor_class=FakePPOActor)
    stats_module.install_consistency_stats_fallback()
    actor = FakePPOActor()
    data = {
        "logprobs": torch.zeros((2, 4)),
        "loss_mask": torch.ones((2, 3), dtype=torch.bool),
    }
    train_logp = torch.zeros((2, 4))

    with caplog.at_level(logging.WARNING, logger=stats_module.__name__):
        actor._log_r3_rollout_train_logp_stats(train_logp=train_logp, data=data, r3_enabled=False)
        actor._log_r3_rollout_train_logp_stats(train_logp=train_logp, data=data, r3_enabled=False)

    assert len(calls) == 2
    assert tracker.export() == {}
    warnings = [
        record
        for record in caplog.records
        if record.name == stats_module.__name__ and "shape mismatch" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_version_shape_mismatch_warns_once_and_logs_totals_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakePPOActor:
        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None = None,
            data: dict[str, Any] | None = None,
            r3_enabled: bool = False,
        ) -> None:
            return None

    tracker, _, _ = _install_fake_areal(actor_class=FakePPOActor)
    stats_module.install_consistency_stats_fallback()
    actor = FakePPOActor()
    data = {
        "logprobs": torch.zeros((2, 4)),
        "loss_mask": torch.ones((2, 4), dtype=torch.bool),
        "versions": torch.ones((2, 3), dtype=torch.int64),
    }
    train_logp = torch.zeros((2, 4))

    with caplog.at_level(logging.WARNING, logger=stats_module.__name__):
        actor._log_r3_rollout_train_logp_stats(train_logp=train_logp, data=data, r3_enabled=False)
        actor._log_r3_rollout_train_logp_stats(train_logp=train_logp, data=data, r3_enabled=False)

    stats = tracker.export()
    assert stats[f"{PREFIX}n_valid_tokens"] == 12.0
    assert not any("same_version" in key or "stale" in key or "mixed_seq" in key for key in stats)
    warnings = [
        record
        for record in caplog.records
        if record.name == stats_module.__name__ and "shape mismatch" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_direct_log_shape_mismatch_warns_once_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tracker, _, _ = _install_fake_areal()
    with caplog.at_level(logging.WARNING, logger=stats_module.__name__):
        stats_module.log_rollout_train_consistency_stats(
            torch.zeros(3), torch.zeros(2), torch.ones(3, dtype=torch.bool)
        )
        stats_module.log_rollout_train_consistency_stats(
            torch.zeros(3), torch.zeros(2), torch.ones(3, dtype=torch.bool)
        )
    assert tracker.export() == {}
    warnings = [
        record
        for record in caplog.records
        if record.name == stats_module.__name__ and "shape mismatch" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_metric_logging_runtime_failure_is_observation_only(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_KERNEL_MODE", "strict")
    monkeypatch.setenv(PROVIDER_STRICT_ENV, "1")
    _, _, _ = _install_fake_areal()
    boom_calls: list[int] = []

    def boom(*args: Any, **kwargs: Any) -> None:
        boom_calls.append(1)
        raise RuntimeError("stats backend down")

    sys.modules["areal.utils.stats_tracker"].stat_compact = boom
    with caplog.at_level(logging.WARNING, logger=stats_module.__name__):
        stats_module.log_rollout_train_consistency_stats(
            torch.zeros(2), torch.zeros(2), torch.ones(2, dtype=torch.bool)
        )
        stats_module.log_rollout_train_consistency_stats(
            torch.zeros(2), torch.zeros(2), torch.ones(2, dtype=torch.bool)
        )
    assert len(boom_calls) == 2
    warnings = [
        record
        for record in caplog.records
        if record.name == stats_module.__name__ and "stats backend down" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_missing_stats_module_warns_once_and_does_not_raise(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakePPOActor:
        def _log_r3_rollout_train_logp_stats(
            self,
            train_logp: torch.Tensor | None = None,
            data: dict[str, Any] | None = None,
            r3_enabled: bool = False,
        ) -> None:
            return None

    _install_fake_areal(actor_class=FakePPOActor)
    sys.modules.pop("areal.trainer.ppo.stats")
    del sys.modules["areal.trainer.ppo"].stats
    with caplog.at_level(logging.WARNING, logger=stats_module.__name__):
        stats_module.install_consistency_stats_fallback()
        stats_module.install_consistency_stats_fallback()
    assert not hasattr(FakePPOActor._log_r3_rollout_train_logp_stats, stats_module._ORIGINAL_ATTR)
    warnings = [
        record
        for record in caplog.records
        if record.name == stats_module.__name__ and "areal.trainer.ppo.stats" in record.getMessage()
    ]
    assert len(warnings) == 1


def _write_fake_package(root: Path, stats_mode: str) -> None:
    pkg = root / "areal"
    (pkg / "trainer" / "ppo").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "trainer" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "trainer" / "ppo" / "__init__.py").write_text("", encoding="utf-8")
    if stats_mode != "missing":
        body = (
            "def log_rollout_train_consistency_stats(*args, **kwargs):\n    return None\n"
            if stats_mode == "present"
            else ""
        )
        (pkg / "trainer" / "ppo" / "stats.py").write_text(body, encoding="utf-8")
    actor_body = (
        "class PPOActor:\n"
        "    def _log_r3_rollout_train_logp_stats(\n"
        "        self, train_logp=None, data=None, r3_enabled=False\n"
        "    ):\n"
        "        self.called = True\n"
    )
    (pkg / "trainer" / "ppo" / "actor.py").write_text(actor_body, encoding="utf-8")


@pytest.mark.parametrize(
    ("stats_mode", "expect_wrapped"),
    [("missing", False), ("absent", True), ("present", False)],
)
def test_post_import_finder_patches_actor_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stats_mode: str,
    expect_wrapped: bool,
) -> None:
    _write_fake_package(tmp_path, stats_mode)
    monkeypatch.syspath_prepend(str(tmp_path))
    stats_module.install_consistency_stats_fallback()
    stats_module.install_consistency_stats_fallback()
    assert (
        len(
            [
                finder
                for finder in sys.meta_path
                if getattr(finder, stats_module._FINDER_MARKER, False)
            ]
        )
        == 1
    )

    actor_module = importlib.import_module("areal.trainer.ppo.actor")

    method = actor_module.PPOActor._log_r3_rollout_train_logp_stats
    assert hasattr(method, stats_module._ORIGINAL_ATTR) is expect_wrapped
    actor = actor_module.PPOActor()
    actor._log_r3_rollout_train_logp_stats(
        train_logp=torch.zeros(2),
        data={
            "logprobs": torch.zeros(2),
            "loss_mask": torch.ones(2, dtype=torch.bool),
        },
        r3_enabled=False,
    )
    assert actor.called is True


class _Installed:
    def __init__(self, plan: Any, *hooks: str) -> None:
        self._payload = {
            "framework": "megatron",
            "target": "training",
            "plan": plan.to_dict(),
            "installed_hooks": {module: f"stub.{module}" for module in hooks},
            "fallbacks": [],
            "profile_calls": {},
            "operators": {},
        }

    def readback(self) -> dict[str, Any]:
        return self._payload


def _fake_ffn_class(name: str) -> type[Any]:
    def forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        return hidden_states

    return type(name, (), {"forward": forward, "__module__": "fake_megatron.mlp"})


@pytest.mark.parametrize("mode", ["off", "observe", "strict"])
def test_install_from_config_invokes_consistency_stats_hook(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        install_module,
        "install_consistency_stats_fallback",
        lambda: calls.append(mode),
    )
    if mode == "off":
        result = install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"}))
        assert result is None
    elif mode == "observe":
        result = install_from_config(
            ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)}),
            attention_classes=(),
            ffn_classes=(_fake_ffn_class("MLP"),),
        )
        assert result is not None
    else:
        config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
        monkeypatch.setattr(
            install_module,
            "install_megatron_integration",
            lambda plan, **kwargs: _Installed(plan, "attention", "ffn", "logp"),
        )
        result = install_from_config(config, attention_classes=(), ffn_classes=())
        assert result is not None
    assert calls == [mode]


def test_install_from_config_survives_hook_import_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def broken_hook() -> None:
        calls.append(1)
        raise ImportError("areal.trainer.ppo.stats missing")

    monkeypatch.setattr(install_module, "install_consistency_stats_fallback", broken_hook)
    config = ArealConfig.from_mapping({MODE_FIELD: "off"})

    assert install_from_config(config) is None
    assert calls == [1]


def test_hook_runs_before_install_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def record_hook() -> None:
        calls.append(1)
        raise RuntimeError("hook failure must not matter")

    monkeypatch.setattr(install_module, "install_consistency_stats_fallback", record_hook)
    observe = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)})
    active = MegatronIntegration(observe.plan, rl_kernel_operators={})
    set_active_integration("megatron", active)

    with pytest.raises(RuntimeError, match="off but a Megatron integration is already active"):
        install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"}))

    assert calls == [1]


def test_reference_import_is_isolated_from_upstream_stats_function() -> None:
    # The fallback module must be importable without AReaL installed.
    assert "areal" not in sys.modules
