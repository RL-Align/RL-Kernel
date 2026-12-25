# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""How each protocol arm (B0, B0+, B1, B2) is launched.

The AReaL keys that differ between arms (decoupled loss, behaviour-weight truncation) come
from the protocol (``arms.<arm>.areal_overrides`` via ``arm_overrides``). This module only
says which launcher arm and numerics each one needs:

- ``launcher_arm``: the prototype launcher's arm (``native`` or ``rlkernel``);
- ``numerics``: native, strict or relaxed (the protocol's ``consistency_mode``);
- ``native_fused_kernels``: groups left native keep their fused kernels. This is Megatron's
  fused RoPE, so it only acts where RoPE is native (strict, and relaxed with G1, replace it);
- ``preset`` / ``groups``: what a relaxed arm enables. ``run_arm`` fills in the protocol's
  preset; a group list is a deviation, for smoke runs;
- ``requires``: what must exist before a launcher can run the arm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

B0 = "B0"
B0_PLUS = "B0+"
B1 = "B1"
B2 = "B2"


@dataclass(frozen=True)
class Arm:
    name: str
    launcher_arm: str
    numerics: str  # native | strict | relaxed
    native_fused_kernels: bool
    requires: tuple[str, ...] = ()
    preset: str | None = None
    groups: tuple[str, ...] | None = None

    @property
    def is_native(self) -> bool:
        return self.numerics == "native"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "launcher_arm": self.launcher_arm,
            "numerics": self.numerics,
            "native_fused_kernels": self.native_fused_kernels,
            "requires": list(self.requires),
            "preset": self.preset,
            "groups": None if self.groups is None else list(self.groups),
        }


ARMS: dict[str, Arm] = {
    B0: Arm(B0, "native", "native", native_fused_kernels=True),
    B0_PLUS: Arm(B0_PLUS, "native", "native", native_fused_kernels=True),
    B1: Arm(
        B1,
        "rlkernel",
        "strict",
        native_fused_kernels=False,
        requires=("strict launcher (prototype rlkernel arm, or the adapter)",),
    ),
    B2: Arm(
        B2,
        "rlkernel",
        "relaxed",
        native_fused_kernels=True,
        requires=("the adapter launcher", "relaxed preset relaxed-dense-v0 (task 14)"),
    ),
}
CONSISTENCY_MODE = {"native": "off", "strict": "strict", "relaxed": "relaxed"}


class ArmUnavailable(RuntimeError):
    """The arm's numerics are not implemented by the selected launcher yet."""


def get_arm(name: str) -> Arm:
    try:
        return ARMS[name]
    except KeyError:
        raise ValueError(f"unknown arm {name!r}; known: {sorted(ARMS)}") from None


def check_against_protocol(arm: Arm, protocol_arm: dict[str, Any]) -> None:
    """The launcher's numerics must be the protocol arm's consistency mode."""

    expected = CONSISTENCY_MODE[arm.numerics]
    if protocol_arm.get("consistency_mode") != expected:
        raise ValueError(
            f"arm {arm.name}: protocol consistency_mode {protocol_arm.get('consistency_mode')!r}"
            f" but the launcher runs {expected!r}"
        )


__all__ = ["ARMS", "Arm", "ArmUnavailable", "B0", "B0_PLUS", "B1", "B2", "get_arm"]
