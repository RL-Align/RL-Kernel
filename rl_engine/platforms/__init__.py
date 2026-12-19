# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Device discovery, SoC classification, software-stack schema, and capability checks."""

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
from rl_engine.platforms.device import DeviceContext, device_ctx, is_musa_available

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
