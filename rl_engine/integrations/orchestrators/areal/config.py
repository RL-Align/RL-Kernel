# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Configuration for the AReaL orchestrator integration.

The launcher injects the backend name and numerics_options mapping into the
AReaL actor and reference engine configs. The backend resolves that mapping
with the environment as a per-field fallback for standalone workers.
This module does not import AReaL.

The adapter supports off, observe and strict, resolved through the shared
consistency machinery of :mod:`rl_engine.runtime.consistency`: strict enables
every operator group the model defines, while observe keeps every group native
and exports its own mode (``RL_KERNEL_MODE=observe``) so the policy layer
treats the run as diagnostics-enabled (``report_only=True``) instead of off.

``relaxed`` switches the operator groups G1-G5 of :mod:`rl_engine.runtime.groups`
one by one, the same way on both sides. It needs a named group preset or an
explicit group list, and resolves to a group plan; the other modes keep the
module plan (attention, ffn, logp) of the consistency selection. The
``strict-groups`` variant runs strict through the same group plan, which also
aligns RoPE on CUDA.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.runtime.consistency import ConsistencyMode, ConsistencySelection, resolve_consistency
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan
from rl_engine.runtime.policy import RLKernelMode

NUMERICS_BACKEND_NAME = "rl_kernel"

MODE_FIELD = "rl_kernel_areal_mode"
VARIANT_FIELD = "rl_kernel_areal_variant"
VARIANTS = ("default", "strict-no-attention", "strict-groups")
MODE_ENV = "RL_KERNEL_AREAL_MODE"
#: What a relaxed run enables: a preset of ``rl_engine.runtime.groups`` by name, or a
#: comma-separated list of groups. Exactly one of them, and only for relaxed.
PRESET_FIELD = "rl_kernel_areal_preset"
GROUPS_FIELD = "rl_kernel_areal_groups"
#: Relaxed with G1 native: let Megatron use Transformer Engine's fused RoPE.
NATIVE_ROPE_FUSION_FIELD = "rl_kernel_areal_native_rope_fusion"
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

#: The modes this adapter exposes: ``off`` installs nothing, ``observe``
#: installs pass-through hooks that change no arithmetic, ``strict`` installs
#: every operator group the model defines, and ``relaxed`` installs the groups
#: of a preset or group list and keeps the others native.
MODES = tuple(
    mode.value
    for mode in (
        ConsistencyMode.OFF,
        ConsistencyMode.OBSERVE,
        ConsistencyMode.STRICT,
        ConsistencyMode.RELAXED,
    )
)


def _resolve_mode(value: Any, *, source: str) -> str:
    text = str(value).strip().lower()
    if text in MODES:
        return text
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


def _resolve_groups(value: Any) -> tuple[str, ...] | None:
    """Group names in canonical order, from ``"G1,G3"`` or a sequence of names."""
    if value is None:
        return None
    if not isinstance(value, (str, Iterable)):
        raise ValueError(f"{GROUPS_FIELD} must be a list of groups, got {value!r}")
    names = value.split(",") if isinstance(value, str) else list(value)
    return tuple(sorted({OperatorGroup.parse(name).value for name in names}))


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


@dataclass(frozen=True)
class ArealConfig:
    """Which consistency selection to install and where execution records go."""

    mode: str
    selection: ConsistencySelection | None = None
    readback_dir: str | None = None
    canonical_tp: int | None = None
    canonical_vocab_size: int | None = None
    real_vocab_size: int | None = None
    variant: str = "default"
    preset: str | None = None
    groups: tuple[str, ...] | None = None
    native_rope_fusion: bool = False

    def __post_init__(self) -> None:
        """Resolve the selection once so ``mode`` and ``selection`` cannot disagree."""
        if self.variant not in VARIANTS:
            raise ValueError(f"{VARIANT_FIELD} must be one of {', '.join(VARIANTS)}")
        if self.variant != "default" and self.mode != "strict":
            raise ValueError(f"{self.variant} requires mode=strict")
        if self.mode == ConsistencyMode.RELAXED.value:
            self._check_relaxed()
            return
        if self.preset is not None or self.groups is not None or self.native_rope_fusion:
            raise ValueError(
                f"{PRESET_FIELD}, {GROUPS_FIELD} and {NATIVE_ROPE_FUSION_FIELD} "
                "require mode=relaxed"
            )
        resolved = self.selection if self.selection is not None else resolve_consistency(self.mode)
        if resolved.mode.value != self.mode:
            raise ValueError(
                f"{MODE_FIELD}={self.mode!r} does not match the selection mode "
                f"{resolved.mode.value!r}"
            )
        object.__setattr__(self, "selection", resolved)
        if resolved.mode is ConsistencyMode.OFF and self.readback_dir is not None:
            # ``off`` records nothing, so a hand-built configuration cannot leak
            # a readback directory into RL_KERNEL_READBACK_DIR.
            object.__setattr__(self, "readback_dir", None)

    def _check_relaxed(self) -> None:
        if (self.preset is None) == (self.groups is None):
            raise ValueError(
                f"{MODE_FIELD}=relaxed needs exactly one of {PRESET_FIELD} and {GROUPS_FIELD}"
            )
        if self.selection is not None:
            # The module selection (attention, ffn, logp) cannot name G1-G5.
            raise ValueError(f"{MODE_FIELD}=relaxed is selected by group, not by module")
        object.__setattr__(self, "groups", _resolve_groups(self.groups))
        # Unknown presets, empty or complete selections and G5 without G2 fail here.
        plan = self.plan
        if self.native_rope_fusion and plan.group_enabled(OperatorGroup.G1):
            raise ValueError(f"{NATIVE_ROPE_FUSION_FIELD} needs G1 native: the aligned RoPE is G1")

    @property
    def _relaxed(self) -> bool:
        return self.mode == ConsistencyMode.RELAXED.value

    @property
    def _consistency(self) -> ConsistencySelection:
        """The resolved selection; ``__post_init__`` guarantees it is set."""
        assert self.selection is not None
        return self.selection

    @property
    def plan(self) -> IntegrationPlan:
        """The integration plan the selected consistency mode resolves to."""
        if self._relaxed:
            return IntegrationPlan.from_mode(
                RLKernelMode.RELAXED, preset=self.preset, groups_override=self.groups
            )
        if self.variant == "strict-groups":
            return IntegrationPlan.from_mode(RLKernelMode.STRICT)
        base = self._consistency.integration_plan()
        if self.variant == "strict-no-attention":
            cases = {module: case.case_id for module, case in base.cases.items()}
            cases["attention"] = "P/P"
            return IntegrationPlan.from_case_ids(**cases)
        return base

    @property
    def enabled(self) -> bool:
        """Whether this configuration installs anything (``off`` does not)."""
        return self.mode != ConsistencyMode.OFF.value

    @property
    def installs_kernels(self) -> bool:
        """Whether any group runs RL-Kernel (``off`` and ``observe`` run none)."""
        return self._relaxed or self.provider_strict

    def group_enabled(self, group: OperatorGroup) -> bool:
        """Whether ``group`` runs RL-Kernel; a module plan maps G2, G3 and G4 to its cases."""
        plan = self.plan
        if plan.uses_group_routing:
            return plan.group_enabled(group)
        if not self.provider_strict:
            return False
        module = {
            OperatorGroup.G2: "ffn",
            OperatorGroup.G3: "attention",
            OperatorGroup.G4: "logp",
        }.get(group)
        return module is None or plan.cases[module].case_id == "R/R"

    @property
    def replaces_lm_head(self) -> bool:
        """Whether the training LM head and selected logp are RL-Kernel's (G4)."""
        return self.group_enabled(OperatorGroup.G4)

    @property
    def deterministic_collectives(self) -> bool:
        """Whether TP reductions use RL-Kernel's fixed tree (G5)."""
        return self.group_enabled(OperatorGroup.G5)

    @property
    def requires_canonical_layout(self) -> bool:
        """Whether both sides must share one reduction tree and one padded vocabulary."""
        return self.provider_strict or self.replaces_lm_head or self.deterministic_collectives

    @property
    def policy_mode(self) -> str:
        """The ``RL_KERNEL_MODE`` this configuration exports.

        Taken from the selection, so this integration cannot drift from the
        policy layer: ``observe`` stays ``observe`` (native arithmetic with
        ``report_only=True`` diagnostics), ``strict`` stays ``strict``, and
        ``off`` exports ``off`` so the policy layer never falls back to its
        absent-variable ``strict`` default.
        """
        if self._relaxed:
            return RLKernelMode.RELAXED.value
        return self._consistency.runtime_mode.value

    @property
    def consistency_environment(self) -> str | None:
        """The ``RL_KERNEL_CONSISTENCY`` payload of the selection.

        A group plan travels as ``RL_KERNEL_GROUPS*`` instead: the payload names
        modules and would contradict it.
        """
        if self.variant != "default" or self._relaxed:
            return None
        return self._consistency.to_environment_value()

    @property
    def provider_strict(self) -> bool:
        """Whether the strict contract (and with it ``VIME_RL_KERNEL_STRICT``) is on.

        Only the ``strict`` selection fails closed on fallback, so this -- not
        the ``RL_KERNEL_MODE`` word -- decides the strict-only environment
        toggles the installer exports.  The provider reads its own switch and
        never consults ``RL_KERNEL_MODE``, so a stale ``VIME_RL_KERNEL_STRICT``
        from an earlier strict export must not survive into a non-strict run.
        """
        return not self._relaxed and self._consistency.fail_on_fallback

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
            (PRESET_FIELD, self.preset),
            (GROUPS_FIELD, None if self.groups is None else ",".join(self.groups)),
            (NATIVE_ROPE_FUSION_FIELD, self.native_rope_fusion or None),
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
            readback_value = (
                mapping[READBACK_FIELD]
                if mapping is not None and READBACK_FIELD in mapping
                else os.getenv(READBACK_ENV, "")
            )
            readback_dir = _resolve_readback_dir(readback_value)

        if mode == "observe" and readback_dir is None:
            raise ValueError(
                f"{MODE_FIELD}=observe changes no arithmetic, so its only product is the "
                f"execution evidence written under {READBACK_FIELD}; set an absolute "
                "directory or use mode=off"
            )
        if mode == "relaxed" and readback_dir is None:
            raise ValueError(
                f"{MODE_FIELD}=relaxed records which groups ran and which fell back; set "
                f"{READBACK_FIELD} to an absolute directory"
            )

        selected: dict[str, Any] = {}
        for name, field in (("preset", PRESET_FIELD), ("groups", GROUPS_FIELD)):
            value = None if mapping is None else mapping.get(field)
            if value is not None:
                selected[name] = value
        fusion = None if mapping is None else mapping.get(NATIVE_ROPE_FUSION_FIELD)
        if fusion is not None:
            if not isinstance(fusion, bool):
                raise ValueError(f"{NATIVE_ROPE_FUSION_FIELD} must be a boolean, got {fusion!r}")
            selected["native_rope_fusion"] = fusion
        # Resolve the groups before reading the layout they decide.
        layout = cls(mode=mode, variant=variant, **selected).requires_canonical_layout

        # The canonical layout belongs to the kernels that reduce (strict, or relaxed
        # with G4 or G5): the other configurations install none of them, so a stale
        # shell value must not travel with them. This reads both channels -- the
        # launcher's JSON field first, the environment for a hand-started worker --
        # and the two are one value by construction (the launcher derives it once and
        # writes it to both).
        canonical_tp: int | None = None
        canonical_vocab_size: int | None = None
        real_vocab_size: int | None = None
        if layout:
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
            variant=variant,
            readback_dir=readback_dir,
            canonical_tp=canonical_tp,
            canonical_vocab_size=canonical_vocab_size,
            real_vocab_size=real_vocab_size,
            **selected,
        )


__all__ = [
    "CANONICAL_TP_FIELD",
    "CANONICAL_VOCAB_FIELD",
    "GROUPS_FIELD",
    "MODE_ENV",
    "MODE_FIELD",
    "MODES",
    "NATIVE_ROPE_FUSION_FIELD",
    "NUMERICS_BACKEND_NAME",
    "PADDED_VOCAB_ENV",
    "PRESET_FIELD",
    "READBACK_ENV",
    "READBACK_FIELD",
    "REAL_VOCAB_ENV",
    "REAL_VOCAB_FIELD",
    "VARIANTS",
    "VARIANT_FIELD",
    "ArealConfig",
    "check_vocab_layout",
]
