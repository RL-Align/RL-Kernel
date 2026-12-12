# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Configuration coverage for the AReaL orchestrator integration.

Pure parsing tests: no Megatron, no AReaL, no GPU.  They pin the properties the
launcher depends on -- the mode alone decides the routes, the mapping wins over
the environment field by field, and a configuration that could not produce
evidence is refused instead of accepted silently.
"""

from __future__ import annotations

import dataclasses

import pytest

from rl_engine.integrations.orchestrators.areal.config import (
    MODE_ENV,
    MODE_FIELD,
    MODES,
    READBACK_ENV,
    READBACK_FIELD,
    ArealConfig,
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (MODE_ENV, READBACK_ENV):
        monkeypatch.delenv(name, raising=False)


def _cases(config: ArealConfig) -> dict[str, str]:
    return {module: case.case_id for module, case in config.plan.cases.items()}


def test_default_is_off_and_native() -> None:
    config = ArealConfig.from_environment()

    assert config.mode == "off"
    assert config.enabled is False
    assert config.readback_dir is None
    assert _cases(config) == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}


def test_from_mapping_without_arguments_matches_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv(MODE_ENV, "observe")
    monkeypatch.setenv(READBACK_ENV, str(tmp_path))

    assert ArealConfig.from_environment() == ArealConfig.from_mapping(None)


def test_strict_selects_every_group() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    assert config.mode == "strict"
    assert config.enabled is True
    assert _cases(config) == {"attention": "R/R", "ffn": "R/R", "logp": "R/R"}


def test_observe_selects_no_strict_group() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: "/tmp/readbacks"})

    assert config.mode == "observe"
    assert config.enabled is True
    assert _cases(config) == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}


def test_off_selects_no_group() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "off"})

    assert config.enabled is False
    assert _cases(config) == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}


@pytest.mark.parametrize("mode", MODES)
def test_mode_is_case_insensitive(mode: str) -> None:
    readback = {READBACK_FIELD: "/tmp/readbacks"} if mode == "observe" else {}
    config = ArealConfig.from_mapping({MODE_FIELD: f"  {mode.upper()}  ", **readback})
    assert config.mode == mode


@pytest.mark.parametrize("mode", ["", "on", "1", "native", "strictly"])
def test_unknown_modes_are_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        ArealConfig.from_mapping({MODE_FIELD: mode})


def test_relaxed_points_at_the_task_that_adds_it() -> None:
    with pytest.raises(ValueError, match="#872 task 2"):
        ArealConfig.from_mapping({MODE_FIELD: "relaxed"})


def test_mapping_wins_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MODE_ENV, "strict")

    assert ArealConfig.from_mapping({MODE_FIELD: "off"}).mode == "off"


def test_environment_is_used_when_the_mapping_omits_the_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv(MODE_ENV, "observe")
    monkeypatch.setenv(READBACK_ENV, str(tmp_path / "env-readbacks"))

    config = ArealConfig.from_mapping({})

    assert config.mode == "observe"
    assert config.readback_dir == str(tmp_path / "env-readbacks")


def test_observe_requires_a_readback_directory() -> None:
    with pytest.raises(ValueError, match="only product is the execution evidence"):
        ArealConfig.from_mapping({MODE_FIELD: "observe"})


def test_strict_does_not_require_a_readback_directory() -> None:
    assert ArealConfig.from_mapping({MODE_FIELD: "strict"}).readback_dir is None


def test_absolute_readback_directory_is_accepted() -> None:
    config = ArealConfig.from_mapping(
        {MODE_FIELD: "strict", READBACK_FIELD: "/var/tmp/rlk/readbacks"}
    )

    assert config.readback_dir == "/var/tmp/rlk/readbacks"


@pytest.mark.parametrize("value", ["readbacks", "./readbacks", "../readbacks"])
@pytest.mark.parametrize("mode", ["observe", "strict"])
def test_relative_readback_directory_is_rejected(value: str, mode: str) -> None:
    with pytest.raises(ValueError, match="must be an absolute path"):
        ArealConfig.from_mapping({MODE_FIELD: mode, READBACK_FIELD: value})


def test_off_does_not_read_the_readback_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """An off run installs and records nothing, so a stale value must not abort it."""
    monkeypatch.setenv(READBACK_ENV, "relative/readbacks")

    config = ArealConfig.from_mapping({MODE_FIELD: "off"})

    assert config.readback_dir is None


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_readback_directory_means_none(value: str) -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: value})

    assert config.readback_dir is None


def test_policy_mode_keeps_observe_on_native_arithmetic() -> None:
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    observe = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: "/tmp/r"})

    assert strict.policy_mode == "strict"
    assert strict.provider_strict is True
    assert observe.policy_mode == "off"
    assert observe.provider_strict is False


def test_configuration_is_frozen() -> None:
    config = ArealConfig.from_environment()

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.mode = "strict"  # type: ignore[misc]
