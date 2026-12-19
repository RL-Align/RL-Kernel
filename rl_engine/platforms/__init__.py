# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Device discovery, SoC classification, software-stack schema, and capability checks."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from rl_engine.platforms.capabilities import (
    KNOWN_CAPABILITY_NAMES,
    PLATFORM_CAPABILITIES_SCHEMA_VERSION,
    AscendSocProfile,
    CandidateFilterResult,
    CapabilityCheckResult,
    CapabilityExclusion,
    CapabilityFlags,
    CapabilityRequirements,
    DeviceIdentity,
    ExcludedCandidate,
    PlatformCapabilities,
    SoftwareStackInfo,
    check_capabilities,
    classify_ascend_soc,
    derive_capabilities,
    filter_candidates,
    normalize_ascend_soc_version,
    parse_version_tuple,
    version_at_least,
)
from rl_engine.platforms.constants import BackendLib, Constants, DeviceType, PrecisionType

if TYPE_CHECKING:
    from rl_engine.platforms.device import DeviceContext, device_ctx, is_musa_available

_LAZY_DEVICE_EXPORTS = frozenset({"DeviceContext", "device_ctx", "is_musa_available"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_DEVICE_EXPORTS:
        device_mod = importlib.import_module("rl_engine.platforms.device")
        return getattr(device_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AscendSocProfile",
    "BackendLib",
    "CandidateFilterResult",
    "CapabilityCheckResult",
    "CapabilityExclusion",
    "CapabilityFlags",
    "CapabilityRequirements",
    "Constants",
    "DeviceContext",
    "DeviceIdentity",
    "DeviceType",
    "ExcludedCandidate",
    "KNOWN_CAPABILITY_NAMES",
    "PLATFORM_CAPABILITIES_SCHEMA_VERSION",
    "PlatformCapabilities",
    "PrecisionType",
    "SoftwareStackInfo",
    "check_capabilities",
    "classify_ascend_soc",
    "derive_capabilities",
    "device_ctx",
    "filter_candidates",
    "is_musa_available",
    "normalize_ascend_soc_version",
    "parse_version_tuple",
    "version_at_least",
]
