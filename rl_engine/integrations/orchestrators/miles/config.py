# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Configuration for the miles orchestrator integration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from rl_engine.runtime.plan import IntegrationPlan, OperatorAblationCase, operator_ablation_case

CALLBACK_ENABLED_FIELD = "rl_kernel_miles_enabled"
CALLBACK_CASE_FIELDS = {
    "attention": "rl_kernel_attention_case",
    "ffn": "rl_kernel_ffn_case",
    "logp": "rl_kernel_logp_case",
}
CALLBACK_READBACK_FIELD = "rl_kernel_readback_dir"

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def parse_flag(value: Any, *, source: str) -> bool:
    """Parse one documented boolean spelling; anything else is an error, not a guess."""
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"{source} must be a boolean (1/0, true/false, yes/no, or on/off)")


def _callback_value(args: Any, field: str) -> Any:
    return None if args is None else getattr(args, field, None)


def _resolve_readback(args: Any) -> tuple[str | None, bool]:
    """Return the readback directory and whether an explicit empty value disabled it."""

    value = _callback_value(args, CALLBACK_READBACK_FIELD)
    if value is None:
        return os.getenv("RL_KERNEL_READBACK_DIR", "").strip() or None, False
    directory = str(value).strip()
    return (directory, False) if directory else (None, True)


def _resolve_case(module: str, args: Any) -> OperatorAblationCase:
    field = CALLBACK_CASE_FIELDS[module]
    value = _callback_value(args, field)
    if value is None:
        source = f"RL_KERNEL_{module.upper()}_CASE"
        case_id = os.getenv(source, "P/P").strip()
    else:
        source = field
        case_id = str(value).strip()
    try:
        return operator_ablation_case(module, case_id)
    except ValueError as exc:
        raise ValueError(f"{source} has invalid integration case {case_id!r}") from exc


@dataclass(frozen=True)
class MilesConfig:
    """A resolved installation request.

    ``readback_dir`` is either a stripped path or ``None``.  ``readback_disabled``
    marks an explicit empty callback value, which must not fall back to an
    inherited ``RL_KERNEL_READBACK_DIR``.
    """

    enabled: bool
    plan: IntegrationPlan
    readback_dir: str | None
    readback_disabled: bool = False

    def __post_init__(self) -> None:
        if self.readback_disabled and str(self.readback_dir or "").strip():
            raise ValueError("readback_disabled cannot be combined with a readback_dir")
        if self.readback_dir is None:
            return
        directory = str(self.readback_dir).strip()
        object.__setattr__(self, "readback_dir", directory or None)
        if not directory:
            object.__setattr__(self, "readback_disabled", True)

    @classmethod
    def from_environment(cls) -> MilesConfig:
        """Resolve the documented ``RL_KERNEL_*`` variables without callback arguments."""

        return cls.resolve(None)

    @classmethod
    def resolve(cls, args: Any = None) -> MilesConfig:
        """Read the Miles callback config field by field, falling back to the environment.

        Miles merges ``custom_megatron_init_path.config`` into the callback args after
        validating it against the fields declared by ``add_arguments``, so those fields
        reach every worker through the orchestration config instead of process
        inheritance. A field left out of the callback config falls back to its
        environment variable, which keeps local debugging independent of Miles.
        """
        enabled_value = _callback_value(args, CALLBACK_ENABLED_FIELD)
        enabled = (
            parse_flag(enabled_value, source=CALLBACK_ENABLED_FIELD)
            if enabled_value is not None
            else parse_flag(
                os.getenv("RL_KERNEL_MILES_INTEGRATION", "0"),
                source="RL_KERNEL_MILES_INTEGRATION",
            )
        )
        readback_dir, readback_disabled = _resolve_readback(args)
        if not enabled:
            # A disabled worker never installs, so an invalid case setting must not
            # keep it from starting.
            return cls(
                enabled=False,
                plan=IntegrationPlan.from_case_ids(),
                readback_dir=readback_dir,
                readback_disabled=readback_disabled,
            )
        return cls(
            enabled=True,
            plan=IntegrationPlan(
                {module: _resolve_case(module, args) for module in CALLBACK_CASE_FIELDS}
            ),
            readback_dir=readback_dir,
            readback_disabled=readback_disabled,
        )
