# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Configuration for the AReaL orchestrator integration.

The launcher injects the backend name and numerics_options mapping into the
AReaL actor and reference engine configs. The backend resolves that mapping
with the environment as a per-field fallback for standalone workers.
This module does not import AReaL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.runtime.plan import IntegrationPlan

NUMERICS_BACKEND_NAME = "rl_kernel"

MODE_FIELD = "rl_kernel_areal_mode"
VARIANT_FIELD = "rl_kernel_areal_variant"
VARIANTS = ("default", "strict-no-attention")
MODE_ENV = "RL_KERNEL_AREAL_MODE"
READBACK_FIELD = "rl_kernel_readback_dir"
READBACK_ENV = "RL_KERNEL_READBACK_DIR"

#: The canonical reduction layout, resolved by the launcher from the two declared
#: topologies (see ``topology.py``) and read back here from either channel: the
#: worker's JSON (mapping) or, for the rollout servers, the environment.
CANONICAL_TP_FIELD = "rl_kernel_canonical_tp"
CANONICAL_VOCAB_FIELD = "rl_kernel_canonical_vocab_size"

#: The vocabulary behind a padded LM head: the real one carries tokens, the
#: canonical one above is the padded layout both engines shard.  The rollout
#: side needs the pair, and reads it from the environment.
REAL_VOCAB_FIELD = "rl_kernel_real_vocab_size"
REAL_VOCAB_ENV = "RL_KERNEL_VLLM_REAL_VOCAB_SIZE"
PADDED_VOCAB_ENV = "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"

#: ``off`` does not install; ``observe`` installs pass-through hooks that change
#: no arithmetic; ``strict`` installs every operator group the model defines.
MODES = ("off", "observe", "strict")

_STRICT_CASE = "R/R"
_NATIVE_CASE = "P/P"


def _resolve_mode(value: Any, *, source: str) -> str:
    text = str(value).strip().lower()
    if text in MODES:
        return text
    if text == "relaxed":
        raise ValueError(
            f"{source}: relaxed mode needs per-operator-group selection, which issue "
            "#872 task 2 adds; only off, observe and strict exist today"
        )
    raise ValueError(f"{source} must be one of {', '.join(MODES)}; got {text!r}")


def _resolve_readback_dir(value: Any) -> str | None:
    """A relative readback directory is a configuration error.

    Megatron workers, rollout workers and the launcher run with different
    working directories, so a relative path would scatter records into
    unrelated places and silently look like "no evidence".
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not os.path.isabs(text):
        raise ValueError(f"{READBACK_FIELD} must be an absolute path, got {text!r}")
    return text


def _resolve_positive_int(value: Any, *, source: str) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = int(text)
    except ValueError as error:
        raise ValueError(f"{source} must be a positive integer, got {text!r}") from error
    if number < 1:
        raise ValueError(f"{source} must be a positive integer, got {text!r}")
    return number


def tied_qwen_embeddings(model_config: Mapping[str, Any]) -> bool:
    return (
        model_config.get("model_type") in ("qwen2", "qwen3")
        and model_config.get("tie_word_embeddings") is True
    )


def check_vocab_layout(
    real_vocab_size: int | None, padded_vocab_size: int | None, *, tied_embeddings: bool = False
) -> None:
    """Refuse a real/padded vocabulary pair the strict LM head cannot shard.

    The rollout LM head uses the padded size, with tokens in its real prefix.
    The padded size must be even and at least as large as the real size.
    The rollout patch validates the same layout. A padded size on its own is
    left alone.
    """
    if real_vocab_size is None or padded_vocab_size is None:
        return
    if tied_embeddings and padded_vocab_size % 64:
        raise ValueError("tied Qwen embeddings require padded_vocab_size to be a multiple of 64")
    if not 0 < real_vocab_size <= padded_vocab_size or padded_vocab_size % 2:
        raise ValueError(
            f"{REAL_VOCAB_FIELD} must be positive and at most the even {CANONICAL_VOCAB_FIELD}; "
            f"real={real_vocab_size}, padded={padded_vocab_size}"
        )


def _field_or_environment(mapping: Mapping[str, Any] | None, field: str, variable: str) -> Any:
    """The mapping wins field by field; the environment is the fallback.

    An empty string counts as unset, so a JSON that carries ``""`` and a shell
    that exports an empty variable both mean "not configured".
    """
    if mapping is not None and mapping.get(field) is not None:
        return mapping[field]
    return os.getenv(variable, "") or None


def _plan_for(mode: str, variant: str) -> IntegrationPlan:
    case = _STRICT_CASE if mode == "strict" else _NATIVE_CASE
    attention = _NATIVE_CASE if variant == "strict-no-attention" else case
    return IntegrationPlan.from_case_ids(attention=attention, ffn=case, logp=case)


@dataclass(frozen=True)
class ArealConfig:
    """Which numerics policy to install and where execution records go."""

    mode: str
    plan: IntegrationPlan
    readback_dir: str | None
    canonical_tp: int | None = None
    canonical_vocab_size: int | None = None
    real_vocab_size: int | None = None
    variant: str = "default"

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def policy_mode(self) -> str:
        """The ``RL_KERNEL_MODE`` this configuration is consistent with.

        ``observe`` keeps native arithmetic, so for RL-Kernel it is ``off``; the
        word "observe" is this integration's label for the run record, not a
        numerics policy.
        """
        return "strict" if self.mode == "strict" else "off"

    @property
    def provider_strict(self) -> bool:
        """Whether the selected-logprob provider must refuse partial context.

        The provider reads its own switch, ``VIME_RL_KERNEL_STRICT``, and never
        consults ``RL_KERNEL_MODE``; leaving it unset would install strict routes
        next to a provider that degrades instead of failing closed.
        """
        return self.mode == "strict"

    def to_numerics_options(self) -> dict[str, Any]:
        """The mapping ``from_mapping`` reads back to this configuration.

        AReaL hands a numerics backend a free-form ``numerics_options`` dict, so
        this is the document that travels through ``actor.megatron`` and
        ``ref.megatron`` to reach the same configuration inside the worker.
        """
        options: dict[str, Any] = {MODE_FIELD: self.mode}
        if self.variant != "default":
            options[VARIANT_FIELD] = self.variant
        for field, value in (
            (READBACK_FIELD, self.readback_dir),
            (CANONICAL_TP_FIELD, self.canonical_tp),
            (CANONICAL_VOCAB_FIELD, self.canonical_vocab_size),
            (REAL_VOCAB_FIELD, self.real_vocab_size),
        ):
            if value is not None:
                options[field] = value
        return options

    @classmethod
    def from_environment(cls) -> "ArealConfig":
        return cls.from_mapping(None)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "ArealConfig":
        """Read the mapping field by field, falling back per field to the environment."""
        raw_mode = None if mapping is None else mapping.get(MODE_FIELD)
        if raw_mode is not None:
            mode = _resolve_mode(raw_mode, source=MODE_FIELD)
        else:
            mode = _resolve_mode(os.getenv(MODE_ENV, "off"), source=MODE_ENV)

        variant = mapping.get(VARIANT_FIELD, "default") if mapping is not None else "default"
        if variant not in VARIANTS:
            raise ValueError(f"{VARIANT_FIELD} must be one of {', '.join(VARIANTS)}")
        if variant != "default" and mode != "strict":
            raise ValueError(f"{variant} requires mode=strict")

        # ``off`` reads nothing but the mode: a run that installs nothing and
        # records nothing must not fail on a field it will never use (a stale
        # relative RL_KERNEL_READBACK_DIR in the shell would otherwise abort it).
        readback_dir: str | None = None
        if mode != "off":
            readback_value = None if mapping is None else mapping.get(READBACK_FIELD)
            if readback_value is None:
                readback_value = os.getenv(READBACK_ENV, "")
            readback_dir = _resolve_readback_dir(readback_value)

        if mode == "observe" and readback_dir is None:
            raise ValueError(
                f"{MODE_FIELD}=observe changes no arithmetic, so its only product is the "
                f"execution evidence written under {READBACK_FIELD}; set an absolute "
                "directory or use mode=off"
            )

        # The canonical layout is a strict concept: observe and off install no
        # strict kernel, so a stale shell value must not travel with them. ``strict``
        # reads both channels -- the launcher's JSON field first, the environment for
        # a hand-started worker -- and the two are one value by construction (the
        # launcher derives it once and writes it to both).
        canonical_tp: int | None = None
        canonical_vocab_size: int | None = None
        real_vocab_size: int | None = None
        if mode == "strict":
            canonical_tp, canonical_vocab_size, real_vocab_size = (
                _resolve_positive_int(_field_or_environment(mapping, field, variable), source=field)
                for field, variable in (
                    (CANONICAL_TP_FIELD, CANONICAL_TP_ENV),
                    (CANONICAL_VOCAB_FIELD, CANONICAL_VOCAB_ENV),
                    (REAL_VOCAB_FIELD, REAL_VOCAB_ENV),
                )
            )
            check_vocab_layout(real_vocab_size, canonical_vocab_size)

        return cls(
            mode=mode,
            plan=_plan_for(mode, variant),
            variant=variant,
            readback_dir=readback_dir,
            canonical_tp=canonical_tp,
            canonical_vocab_size=canonical_vocab_size,
            real_vocab_size=real_vocab_size,
        )


__all__ = [
    "CANONICAL_TP_FIELD",
    "CANONICAL_VOCAB_FIELD",
    "MODE_ENV",
    "MODE_FIELD",
    "MODES",
    "NUMERICS_BACKEND_NAME",
    "PADDED_VOCAB_ENV",
    "READBACK_ENV",
    "READBACK_FIELD",
    "REAL_VOCAB_ENV",
    "REAL_VOCAB_FIELD",
    "VARIANTS",
    "VARIANT_FIELD",
    "ArealConfig",
    "check_vocab_layout",
]
