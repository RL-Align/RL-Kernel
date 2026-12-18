# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Configuration for the AReaL orchestrator integration.

AReaL exposes no numerics-backend hook yet (issue #872 task 3/5), so the
integration is configured from one place RL-Kernel controls: an explicit mapping
passed by the launcher, with the ``RL_KERNEL_AREAL_*`` environment variables as
the per-field fallback.  Nothing is read from AReaL configuration objects, and
no AReaL import happens here.

The mapping is the primary interface because a launch wrapper can hand it over
verbatim and a later AReaL-side hook (U1) can forward the same fields; the
environment stays as the local-debugging path.

The adapter supports off, observe and strict, resolved through the shared
consistency machinery of :mod:`rl_engine.runtime.consistency`: strict enables
every operator group the model defines, while observe keeps every group native
and exports its own mode (``RL_KERNEL_MODE=observe``) so the policy layer
treats the run as diagnostics-enabled (``report_only=True``) instead of off.
``relaxed`` exists in the consistency module but needs a preset or per-group
overrides, which this adapter's mapping does not expose yet, so it is rejected
rather than approximated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from rl_engine.runtime.consistency import (
    ConsistencyMode,
    ConsistencySelection,
    resolve_consistency,
)
from rl_engine.runtime.plan import IntegrationPlan

MODE_FIELD = "rl_kernel_areal_mode"
MODE_ENV = "RL_KERNEL_AREAL_MODE"
READBACK_FIELD = "rl_kernel_readback_dir"
READBACK_ENV = "RL_KERNEL_READBACK_DIR"

#: The modes this adapter exposes: ``off`` installs nothing, ``observe``
#: installs pass-through hooks that change no arithmetic, and ``strict``
#: installs every operator group the model defines.
MODES = tuple(
    mode.value for mode in (ConsistencyMode.OFF, ConsistencyMode.OBSERVE, ConsistencyMode.STRICT)
)


def _resolve_mode(value: Any, *, source: str) -> str:
    text = str(value).strip().lower()
    if text in MODES:
        return text
    if text == "relaxed":
        raise ValueError(
            f"{source}: relaxed mode needs a preset or per-group overrides, which this "
            "adapter does not expose yet; only off, observe and strict exist today"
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


@dataclass(frozen=True)
class ArealConfig:
    """Which consistency selection to install and where execution records go."""

    mode: str
    selection: ConsistencySelection | None = None
    readback_dir: str | None = None

    def __post_init__(self) -> None:
        """Resolve the selection once so ``mode`` and ``selection`` cannot disagree."""
        resolved = (
            self.selection if self.selection is not None else resolve_consistency(self.mode)
        )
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

    @property
    def _consistency(self) -> ConsistencySelection:
        """The resolved selection; ``__post_init__`` guarantees it is set."""
        assert self.selection is not None
        return self.selection

    @property
    def plan(self) -> IntegrationPlan:
        """The integration plan the selected consistency mode resolves to."""
        return self._consistency.integration_plan()

    @property
    def enabled(self) -> bool:
        """Whether this configuration installs anything (``off`` does not)."""
        return self._consistency.mode is not ConsistencyMode.OFF

    @property
    def policy_mode(self) -> str:
        """The ``RL_KERNEL_MODE`` this configuration exports.

        Taken from the selection, so this integration cannot drift from the
        policy layer: ``observe`` stays ``observe`` (native arithmetic with
        ``report_only=True`` diagnostics), ``strict`` stays ``strict``, and
        ``off`` exports ``off`` so the policy layer never falls back to its
        absent-variable ``strict`` default.
        """
        return self._consistency.runtime_mode.value

    @property
    def consistency_environment(self) -> str:
        """The ``RL_KERNEL_CONSISTENCY`` payload of the selection."""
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
        return self._consistency.fail_on_fallback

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

        return cls(mode=mode, readback_dir=readback_dir)


__all__ = [
    "MODE_ENV",
    "MODE_FIELD",
    "MODES",
    "READBACK_ENV",
    "READBACK_FIELD",
    "ArealConfig",
]
