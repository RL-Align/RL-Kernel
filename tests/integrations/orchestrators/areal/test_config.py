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
import json
from pathlib import Path

import pytest

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.orchestrators.areal import config as config_module
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    GROUPS_FIELD,
    MODE_ENV,
    MODE_FIELD,
    MODES,
    NUMERICS_BACKEND_NAME,
    PADDED_VOCAB_ENV,
    READBACK_ENV,
    READBACK_FIELD,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    ArealConfig,
)
from rl_engine.runtime.consistency import ConsistencyMode, resolve_consistency


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        MODE_ENV,
        READBACK_ENV,
        CANONICAL_TP_ENV,
        CANONICAL_VOCAB_ENV,
        REAL_VOCAB_ENV,
        PADDED_VOCAB_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def _cases(config: ArealConfig) -> dict[str, str]:
    return {module: case.case_id for module, case in config.plan.cases.items()}


def test_numerics_backend_name_is_exported() -> None:
    assert NUMERICS_BACKEND_NAME == "rl_kernel"
    assert "NUMERICS_BACKEND_NAME" in config_module.__all__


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
    extra = {READBACK_FIELD: "/tmp/readbacks"} if mode in ("observe", "relaxed") else {}
    if mode == "relaxed":
        extra[GROUPS_FIELD] = "G1"
    config = ArealConfig.from_mapping({MODE_FIELD: f"  {mode.upper()}  ", **extra})
    assert config.mode == mode


@pytest.mark.parametrize("mode", ["", "on", "1", "native", "strictly"])
def test_unknown_modes_are_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        ArealConfig.from_mapping({MODE_FIELD: mode})


def test_relaxed_needs_a_preset_or_a_group_list() -> None:
    with pytest.raises(ValueError, match="exactly one of"):
        ArealConfig.from_mapping({MODE_FIELD: "relaxed", READBACK_FIELD: "/tmp/readbacks"})
    with pytest.raises(ValueError, match="exactly one of"):
        ArealConfig(mode="relaxed")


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


def test_off_construction_drops_the_readback_directory() -> None:
    """A hand-built off config cannot leak RL_KERNEL_READBACK_DIR either."""
    config = ArealConfig("off", readback_dir=str(Path("/tmp/rb")))

    assert config.readback_dir is None


def test_off_does_not_read_the_readback_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """An off run installs and records nothing, so a stale value must not abort it."""
    monkeypatch.setenv(READBACK_ENV, "relative/readbacks")

    config = ArealConfig.from_mapping({MODE_FIELD: "off"})

    assert config.readback_dir is None


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_readback_directory_means_none(value: str) -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: value})

    assert config.readback_dir is None


def test_policy_mode_comes_from_the_consistency_selection() -> None:
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    observe = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: "/tmp/r"})

    assert strict.policy_mode == "strict"
    assert strict.provider_strict is True
    # observe keeps its own mode: the policy layer sees diagnostics, not off.
    assert observe.policy_mode == "observe"
    assert observe.provider_strict is False


def test_selection_is_reused_from_the_consistency_module() -> None:
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    observe = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: "/tmp/r"})
    off = ArealConfig.from_mapping({MODE_FIELD: "off"})

    assert strict.selection == resolve_consistency("strict")
    assert strict.selection.mode is ConsistencyMode.STRICT
    assert strict.selection.rl_kernel_groups == ("attention", "ffn", "logp")
    assert observe.selection == resolve_consistency("observe")
    assert observe.selection.mode is ConsistencyMode.OBSERVE
    assert observe.selection.diagnostics is True
    assert observe.selection.native_groups == ("attention", "ffn", "logp")
    assert off.selection == resolve_consistency("off")
    assert off.selection.diagnostics is False


def test_construction_resolves_the_selection_from_the_mode() -> None:
    derived = ArealConfig(mode="strict")

    assert derived.selection == resolve_consistency("strict")
    assert derived.enabled is True
    assert derived.provider_strict is True
    assert derived.policy_mode == "strict"


def test_enabled_and_provider_strict_come_from_the_selection() -> None:
    off = ArealConfig(mode="off")
    observe = ArealConfig(mode="observe", readback_dir="/tmp/r")

    assert off.enabled is False
    assert off.provider_strict is False
    assert observe.enabled is True
    assert observe.provider_strict is False


def test_mismatched_mode_and_selection_are_rejected() -> None:
    with pytest.raises(ValueError, match="does not match the selection mode"):
        ArealConfig(mode="off", selection=resolve_consistency("strict"))


def test_configuration_is_frozen() -> None:
    config = ArealConfig.from_environment()

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.mode = "strict"  # type: ignore[misc]


def test_strict_reads_the_canonical_layout_from_the_mapping() -> None:
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            CANONICAL_TP_FIELD: 4,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    assert config.canonical_tp == 4
    assert config.canonical_vocab_size == 151936


def test_strict_falls_back_to_the_environment_for_the_canonical_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, "8")
    monkeypatch.setenv(CANONICAL_VOCAB_ENV, "151936")

    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    assert config.canonical_tp == 8
    assert config.canonical_vocab_size == 151936


def test_the_mapping_wins_over_the_environment_for_the_canonical_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, "8")

    config = ArealConfig.from_mapping({MODE_FIELD: "strict", CANONICAL_TP_FIELD: 4})

    assert config.canonical_tp == 4


@pytest.mark.parametrize("mode", ["off", "observe"])
def test_a_mode_without_strict_kernels_ignores_the_canonical_layout(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``observe`` and ``off`` reduce nothing, so a stale shell value must not ride along."""
    monkeypatch.setenv(CANONICAL_TP_ENV, "8")
    monkeypatch.setenv(REAL_VOCAB_ENV, "151643")

    extra = {READBACK_FIELD: "/tmp/readbacks"} if mode == "observe" else {}
    config = ArealConfig.from_mapping({MODE_FIELD: mode, **extra})

    assert config.canonical_tp is None
    assert config.canonical_vocab_size is None
    assert config.real_vocab_size is None


@pytest.mark.parametrize("value", [0, -2, "four"])
def test_an_unusable_canonical_layout_is_refused(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ArealConfig.from_mapping({MODE_FIELD: "strict", CANONICAL_TP_FIELD: value})


@pytest.mark.parametrize("real", [151643, 151936])
def test_strict_reads_the_real_vocabulary_paired_with_the_padded_one(real: int) -> None:
    config = ArealConfig.from_mapping(
        {MODE_FIELD: "strict", REAL_VOCAB_FIELD: real, CANONICAL_VOCAB_FIELD: 151936}
    )

    assert config.real_vocab_size == real
    assert config.canonical_vocab_size == 151936


def test_strict_falls_back_to_the_environment_for_the_real_vocabulary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(REAL_VOCAB_ENV, "151643")
    monkeypatch.setenv(CANONICAL_VOCAB_ENV, "151936")

    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    assert config.real_vocab_size == 151643
    assert config.canonical_vocab_size == 151936


def test_the_mapping_wins_over_the_environment_for_the_real_vocabulary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(REAL_VOCAB_ENV, "151643")

    config = ArealConfig.from_mapping({MODE_FIELD: "strict", REAL_VOCAB_FIELD: 32000})

    assert config.real_vocab_size == 32000


@pytest.mark.parametrize("value", [0, -2, "four", 4.5, True, False])
def test_an_unusable_real_vocabulary_is_refused(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ArealConfig.from_mapping(
            {MODE_FIELD: "strict", REAL_VOCAB_FIELD: value, CANONICAL_VOCAB_FIELD: 151936}
        )


@pytest.mark.parametrize("real, padded", [(151937, 151936), (151643, 151937)])
def test_a_vocabulary_pair_the_lm_head_cannot_shard_is_refused(real: int, padded: int) -> None:
    with pytest.raises(ValueError, match="positive and at most the even"):
        ArealConfig.from_mapping(
            {MODE_FIELD: "strict", REAL_VOCAB_FIELD: real, CANONICAL_VOCAB_FIELD: padded}
        )


def test_a_padded_vocabulary_on_its_own_selects_no_lm_head_patch() -> None:
    """Only the pair names a layout, so a padded size alone is read exactly as before."""
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", CANONICAL_VOCAB_FIELD: 151937})

    assert config.canonical_vocab_size == 151937
    assert config.real_vocab_size is None


def test_a_real_vocabulary_on_its_own_is_read_for_the_rollout_channel_to_refuse() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", REAL_VOCAB_FIELD: 151643})

    assert config.real_vocab_size == 151643
    assert config.canonical_vocab_size is None


@pytest.mark.parametrize(
    "mapping",
    [
        {MODE_FIELD: "off"},
        {MODE_FIELD: "observe", READBACK_FIELD: "/tmp/readbacks"},
        {MODE_FIELD: "strict"},
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: "/tmp/readbacks",
            CANONICAL_TP_FIELD: 4,
            CANONICAL_VOCAB_FIELD: 151936,
            REAL_VOCAB_FIELD: 151643,
        },
    ],
)
def test_numerics_options_carry_exactly_the_fields_from_mapping_reads(mapping: dict) -> None:
    config = ArealConfig.from_mapping(mapping)

    options = config.to_numerics_options()

    assert options == mapping
    assert ArealConfig.from_mapping(options) == config
    # The worker-side JSON path: the same document after a serialization round trip.
    assert ArealConfig.from_mapping(json.loads(json.dumps(options))) == config
