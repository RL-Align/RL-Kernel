# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reproducible device, SoC, software-stack, and fail-closed capability detection.

This module provides a deterministic hardware and software capability snapshot
for platform-aware candidate filtering, runtime selection constraints, and
offline/startup tuning cache invalidation. Unknown or unverified capabilities
are conservatively excluded (default ``False``).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from dataclasses import dataclass, field, fields
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Generic, Iterable, Mapping, Optional, TypeVar

import torch

from rl_engine.platforms.constants import DeviceType

PLATFORM_CAPABILITIES_SCHEMA_VERSION = "rlkernel.platform.capabilities.v1"

_T = TypeVar("_T")

_UNKNOWN = "unknown"

_VALID_DEVICE_KINDS = frozenset(
    {
        DeviceType.NPU.value,
        DeviceType.CUDA.value,
        DeviceType.ROCM.value,
        DeviceType.MUSA.value,
        DeviceType.CPU.value,
    }
)

_GIB_BYTES = 1024**3

# Official torch_npu SocVersion enum fallback mapping
# (Ascend/pytorch@19c2f8c5: torch_npu/csrc/core/npu/NpuVariables.h).
# Runtime SocVersion enums exposed by torch_npu are checked first.
_ASCEND_SOC_VERSION_ENUM_MAP: Mapping[int, str] = MappingProxyType(
    {
        100: "Ascend910PremiumA",
        101: "Ascend910ProA",
        102: "Ascend910A",
        103: "Ascend910ProB",
        104: "Ascend910B",
        200: "Ascend310P1",
        201: "Ascend310P2",
        202: "Ascend310P3",
        203: "Ascend310P4",
        204: "Ascend310P5",
        205: "Ascend310P7",
        220: "Ascend910B1",
        221: "Ascend910B2",
        222: "Ascend910B2C",
        223: "Ascend910B3",
        224: "Ascend910B4",
        225: "Ascend910B4_1",
        240: "Ascend310B1",
        241: "Ascend310B2",
        242: "Ascend310B3",
        243: "Ascend310B4",
        250: "Ascend910_9391",
        251: "Ascend910_9392",
        252: "Ascend910_9381",
        253: "Ascend910_9382",
        254: "Ascend910_9372",
        255: "Ascend910_9362",
        256: "Ascend910_9363",
        260: "Ascend950",
    }
)

# Strict anchored regexes for Ascend SoC & architecture normalization.
# Every pattern uses fullmatch so malformed suffixes/prefixes fail closed as unknown.
_ASCEND_910_93XX_RE = re.compile(r"(?:ascend)?910[_-]?93(\d{2})")
_ASCEND_910_95XX_RE = re.compile(r"(?:ascend)?910[_-]?95(\d{2})")
_ASCEND_950_RE = re.compile(r"(?:ascend)?950")
_ASCEND_910C_RE = re.compile(r"(?:ascend)?910c([1-4][a-z]?)?")
_ASCEND_A3_RE = re.compile(r"(?:atlas\s*(?:800t?|900)\s*a3|ascend\s*910\s*a3|ascend\s*a3)")
_ASCEND_910B_RE = re.compile(r"(?:ascend)?910b(?:([1-4][a-z]?|4[_-]1))?")
_ASCEND_DAV_C310_RE = re.compile(r"dav[_-]?(?:c310|3510)")
_ASCEND_DAV_C220_RE = re.compile(r"dav[_-]?(?:c220|2201)(?:[_-]?(?:cube|vec))?")
_ASCEND_910A_RE = re.compile(r"(?:ascend)?910(pro[ab]|premiuma|a)?")
_ASCEND_310P_RE = re.compile(r"(?:ascend)?310p([1-9][a-z]?)?")
_ASCEND_310B_RE = re.compile(r"(?:ascend)?310b([1-9][a-z]?)?")

_ROCM_GCN_ARCH_RE = re.compile(
    r"(gfx(?:[89][0-9a-f]{2}|1[0-2][0-9a-f]{2}))(?::(?:sramecc|xnack)[+-])*"
)
_ROCM_CDNA4_ARCHS = frozenset({"gfx950"})
_ROCM_CDNA3_ARCHS = frozenset({"gfx940", "gfx941", "gfx942"})

_GENERIC_MUSA_PLACEHOLDERS = frozenset({"musa", "musa_gpu", "unknown", "generic", "device"})
_MUSA_MODEL_TO_ARCH: Mapping[str, str] = MappingProxyType(
    {"s80": "mp_21", "s3000": "mp_21", "s4000": "mp_22", "s5000": "mp_31"}
)
_MUSA_MODEL_RE = re.compile(r"(?:moore[\s_-]*threads[\s_-]*)?mtt[\s_-]*(s(?:80|3000|4000|5000))")
_MUSA_ARCH_RE = re.compile(r"mp[_-]?(21|22|31)")

_VERSION_QUALIFIER_TOKEN = (
    r"(?:rc\d+|alpha\d*|beta\d*|post\d+|dev\d+|patch\d*|hotfix\d*|nightly\d*|"
    r"spc?\d+|p\d+|t\d+|b\d+|a\d+|c\d+)"
)
_VERSION_TUPLE_RE = re.compile(
    rf"v?(\d+(?:\.\d+)*)"
    rf"(?:(?:a|b|rc)\d+)?"
    rf"(?:[._-]{_VERSION_QUALIFIER_TOKEN})*"
    rf"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?",
    re.IGNORECASE,
)


def _unwrap_balanced_quotes(raw: str) -> Optional[str]:
    """Unwrap one matching outer quote pair ('...' or \"...\"); reject unbalanced quotes."""

    text = raw.strip()
    if not text:
        return None
    if text[0] in {"'", '"'}:
        if len(text) < 2 or text[-1] != text[0]:
            return None
        inner = text[1:-1].strip()
        if not inner or "'" in inner or '"' in inner:
            return None
        return inner
    if "'" in text or '"' in text:
        return None
    return text


def _validate_whole_version_string(value: Any) -> Optional[str]:
    """Validate that an entire trimmed value is a well-formed version string.

    Never extracts substrings from malformed values such as ``"8.2garbage"``
    or ``"junk8.2"``, and rejects unbalanced quotes such as ``"8.2``.
    """

    cleaned = _clean_optional_str(value)
    if cleaned is None:
        return None
    unwrapped = _unwrap_balanced_quotes(cleaned)
    if unwrapped is None or parse_version_tuple(unwrapped) is None:
        return None
    return unwrapped


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"n/a", "none", "null", "unknown"}:
        return None
    return text


def parse_version_tuple(version: Optional[str]) -> Optional[tuple[int, ...]]:
    """Parse leading dotted numeric components of a version string.

    Examples:
        ``"8.0.RC3"`` -> ``(8, 0)``
        ``"2.5.1+cu124"`` -> ``(2, 5, 1)``
        ``None`` / ``"N/A"`` -> ``None``
    """

    cleaned = _clean_optional_str(version)
    if cleaned is None:
        return None
    match = _VERSION_TUPLE_RE.fullmatch(cleaned)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def version_at_least(actual: Optional[str], minimum: str) -> bool:
    """Return True iff ``actual`` parses to a version >= ``minimum`` (fail-closed)."""

    actual_tuple = parse_version_tuple(actual)
    min_tuple = parse_version_tuple(minimum)
    if actual_tuple is None or min_tuple is None:
        return False
    width = max(len(actual_tuple), len(min_tuple))
    padded_actual = actual_tuple + (0,) * (width - len(actual_tuple))
    padded_min = min_tuple + (0,) * (width - len(min_tuple))
    return padded_actual >= padded_min


@dataclass(frozen=True)
class AscendSocProfile:
    """Normalized Huawei Ascend chip model and architecture classification."""

    soc_model: str
    chip_family: str
    architecture: str
    generation: str
    is_known_soc: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "soc_model": self.soc_model,
            "chip_family": self.chip_family,
            "architecture": self.architecture,
            "generation": self.generation,
            "is_known_soc": self.is_known_soc,
        }


def _classify_single_ascend_token(raw: str) -> tuple[int, AscendSocProfile]:
    """Classify one Ascend name/SoC string and return ``(specificity, profile)``."""

    lowered = raw.strip().lower()
    compact = re.sub(r"\s+", "", lowered)

    match = _ASCEND_910_93XX_RE.fullmatch(compact)
    if match is not None:
        model = f"ascend910_93{match.group(1)}"
        return (
            4,
            AscendSocProfile(
                soc_model=model,
                chip_family="ascend_910c",
                architecture="dav_c220",
                generation="a3",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_910_95XX_RE.fullmatch(compact)
    if match is not None:
        model = f"ascend910_95{match.group(1)}"
        return (
            4,
            AscendSocProfile(
                soc_model=model,
                chip_family="ascend_c310",
                architecture="dav_c310",
                generation="a5",
                is_known_soc=True,
            ),
        )

    if _ASCEND_950_RE.fullmatch(compact) is not None:
        return (
            3,
            AscendSocProfile(
                soc_model="ascend950",
                chip_family="ascend_c310",
                architecture="dav_c310",
                generation="a5",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_910B_RE.fullmatch(compact)
    if match is not None:
        variant = (match.group(1) or "").replace("-", "_")
        model = f"ascend910b{variant}"
        specificity = 4 if variant else 3
        return (
            specificity,
            AscendSocProfile(
                soc_model=model,
                chip_family="ascend_910b",
                architecture="dav_c220",
                generation="a2",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_910C_RE.fullmatch(compact)
    if match is not None:
        variant = match.group(1) or ""
        model = f"ascend910c{variant}"
        specificity = 4 if variant else 3
        return (
            specificity,
            AscendSocProfile(
                soc_model=model,
                chip_family="ascend_910c",
                architecture="dav_c220",
                generation="a3",
                is_known_soc=True,
            ),
        )

    if _ASCEND_A3_RE.fullmatch(lowered) is not None:
        return (
            3,
            AscendSocProfile(
                soc_model="ascend910c",
                chip_family="ascend_910c",
                architecture="dav_c220",
                generation="a3",
                is_known_soc=True,
            ),
        )

    if _ASCEND_DAV_C310_RE.fullmatch(compact) is not None:
        return (
            2,
            AscendSocProfile(
                soc_model="dav_c310",
                chip_family="ascend_c310",
                architecture="dav_c310",
                generation="a5",
                is_known_soc=True,
            ),
        )

    if _ASCEND_DAV_C220_RE.fullmatch(compact) is not None:
        return (
            2,
            AscendSocProfile(
                soc_model="dav_c220",
                chip_family="ascend_910b",
                architecture="dav_c220",
                generation="a2",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_310P_RE.fullmatch(compact)
    if match is not None:
        variant = match.group(1) or ""
        return (
            4 if variant else 3,
            AscendSocProfile(
                soc_model=f"ascend310p{variant}",
                chip_family="ascend_310p",
                architecture="dav_m200",
                generation="310p",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_310B_RE.fullmatch(compact)
    if match is not None:
        variant = match.group(1) or ""
        return (
            4 if variant else 3,
            AscendSocProfile(
                soc_model=f"ascend310b{variant}",
                chip_family="ascend_310b",
                architecture="dav_m300",
                generation="310b",
                is_known_soc=True,
            ),
        )

    match = _ASCEND_910A_RE.fullmatch(compact)
    if match is not None:
        variant = match.group(1) or "a"
        return (
            3,
            AscendSocProfile(
                soc_model=f"ascend910{variant}",
                chip_family="ascend_910a",
                architecture="dav_c100",
                generation="a1",
                is_known_soc=True,
            ),
        )

    return (
        0,
        AscendSocProfile(
            soc_model=_UNKNOWN,
            chip_family=_UNKNOWN,
            architecture=_UNKNOWN,
            generation=_UNKNOWN,
            is_known_soc=False,
        ),
    )


def _unknown_ascend_profile() -> AscendSocProfile:
    return AscendSocProfile(
        soc_model=_UNKNOWN,
        chip_family=_UNKNOWN,
        architecture=_UNKNOWN,
        generation=_UNKNOWN,
        is_known_soc=False,
    )


def _lookup_runtime_soc_version_enum_name(code: int) -> Optional[str]:
    """Resolve an integer SoC code via runtime ``torch_npu`` SocVersion enum if present."""

    torch_npu: Any = None
    try:
        torch_npu = importlib.import_module("torch_npu")
    except Exception:
        torch_npu = None

    torch_npu_ns = getattr(torch_npu, "npu", None) if torch_npu is not None else None
    torch_npu_utils = getattr(torch_npu_ns, "utils", None) if torch_npu_ns is not None else None
    torch_npu_c = getattr(torch_npu, "_C", None) if torch_npu is not None else None
    torch_ns = getattr(torch, "npu", None)
    torch_ns_utils = getattr(torch_ns, "utils", None) if torch_ns is not None else None

    for container in (
        torch_npu_ns,
        torch_npu_utils,
        torch_npu,
        torch_npu_c,
        torch_ns,
        torch_ns_utils,
    ):
        if container is None:
            continue
        enum_cls = getattr(container, "SocVersion", None)
        if enum_cls is None:
            continue
        # Handle Python Enum / IntEnum or pybind11 enum with __members__.
        if isinstance(enum_cls, type) and issubclass(enum_cls, Enum):
            try:
                member = enum_cls(code)
                return str(member.name)
            except Exception:
                continue
        members = getattr(enum_cls, "__members__", None)
        if isinstance(members, Mapping):
            for name, member in members.items():
                try:
                    member_val = getattr(member, "value", member)
                    if member_val is not None and int(member_val) == code:
                        return str(name)
                except Exception:
                    continue
        elif isinstance(enum_cls, Mapping):
            val = enum_cls.get(code)
            if val is not None:
                return str(val)
    return None


def normalize_ascend_soc_version(value: Any) -> Optional[str]:
    """Normalize a raw Ascend SoC version (string, int, or Enum) to a token string.

    Integer/Enum codes check any runtime ``torch_npu`` ``SocVersion`` enum first
    and fall back to the verified ``Ascend/pytorch@19c2f8c5`` enum table.
    Unknown or unsupported integer codes (such as ``-1`` or ``999``) return an
    unrecognized sentinel token so downstream classification fails closed.
    """

    if value is None:
        return None
    if isinstance(value, Enum):
        name = _clean_optional_str(value.name)
        if name is not None and name.lower() != "unsupportedsocversion":
            return name
        if isinstance(value.value, int) and not isinstance(value.value, bool):
            return f"unsupported_soc_version_{value.value}"
        return "unsupported_soc_version"
    if isinstance(value, int) and not isinstance(value, bool):
        runtime_name = _lookup_runtime_soc_version_enum_name(value)
        if runtime_name is not None:
            if runtime_name.strip().lower() == "unsupportedsocversion":
                return f"unsupported_soc_version_{value}"
            return runtime_name
        mapped = _ASCEND_SOC_VERSION_ENUM_MAP.get(value)
        if mapped is not None:
            return mapped
        return f"unsupported_soc_version_{value}"
    return _clean_optional_str(value)


def classify_ascend_soc(
    raw_name: Optional[str] = None,
    soc_version: Optional[str | int | Enum] = None,
) -> AscendSocProfile:
    """Normalize Ascend device name and/or SoC version into a structured profile.

    Accepts string names as well as integer/Enum ``SocVersion`` codes returned
    by ``torch_npu``. Unrecognized chip names, unknown integer codes, or
    conflicting chip-model / architecture tokens return ``is_known_soc=False``
    with ``"unknown"`` fields so downstream capability derivation stays strictly
    fail-closed.
    """

    normalized_soc = normalize_ascend_soc_version(soc_version)
    normalized_raw = _clean_optional_str(raw_name)
    candidates = [token for token in (normalized_soc, normalized_raw) if token is not None]
    if not candidates:
        return _unknown_ascend_profile()

    scored = [_classify_single_ascend_token(token) for token in candidates]

    # Fail closed if any provided identifier is unrecognized/malformed.
    if any(specificity == 0 or not profile.is_known_soc for specificity, profile in scored):
        return _unknown_ascend_profile()

    # Fail closed if any two provided identifiers disagree on architecture,
    # chip family (for non-ISA tokens), or specific model (for exact-SKU tokens).
    for idx, (spec_a, prof_a) in enumerate(scored):
        for spec_b, prof_b in scored[idx + 1 :]:
            if prof_a.architecture != prof_b.architecture:
                return _unknown_ascend_profile()
            if spec_a >= 3 and spec_b >= 3 and prof_a.chip_family != prof_b.chip_family:
                return _unknown_ascend_profile()
            if spec_a == 4 and spec_b == 4 and prof_a.soc_model != prof_b.soc_model:
                return _unknown_ascend_profile()

    _, best_profile = max(scored, key=lambda item: item[0])
    return best_profile


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or _UNKNOWN


def _classify_cuda_device(
    raw_name: Optional[str],
    compute_capability: Optional[tuple[int, int]],
) -> tuple[str, str, str, str, bool]:
    arch = f"sm{compute_capability[0]}{compute_capability[1]}" if compute_capability else _UNKNOWN
    family = _UNKNOWN
    generation = _UNKNOWN
    is_known = compute_capability is not None
    if compute_capability is not None:
        major, minor = compute_capability
        if major >= 10:
            family, generation = "nvidia_blackwell", "blackwell"
        elif major == 9:
            family, generation = "nvidia_hopper", "hopper"
        elif (major, minor) == (8, 9):
            family, generation = "nvidia_ada", "ada"
        elif major == 8:
            family, generation = "nvidia_ampere", "ampere"
        elif major == 7:
            family, generation = "nvidia_volta_turing", "volta_turing"
        else:
            family, generation = "nvidia_legacy", f"sm{major}"
    cleaned_name = _clean_optional_str(raw_name)
    soc_model = _slugify(cleaned_name) if cleaned_name is not None else arch
    return soc_model, family, arch, generation, is_known


def _classify_rocm_device(
    raw_name: Optional[str],
    gcn_arch_name: Optional[str],
) -> tuple[str, str, str, str, bool]:
    cleaned_arch = _clean_optional_str(gcn_arch_name)
    match = _ROCM_GCN_ARCH_RE.fullmatch(cleaned_arch.lower()) if cleaned_arch else None
    if match is None:
        return _UNKNOWN, _UNKNOWN, _UNKNOWN, _UNKNOWN, False

    arch = match.group(1)
    if arch in _ROCM_CDNA4_ARCHS:
        family, generation = "amd_cdna4", "cdna4"
    elif arch in _ROCM_CDNA3_ARCHS:
        family, generation = "amd_cdna3", "cdna3"
    elif arch == "gfx90a":
        family, generation = "amd_cdna2", "cdna2"
    elif arch == "gfx908":
        family, generation = "amd_cdna1", "cdna1"
    else:
        family, generation = "amd_other", arch
    cleaned_name = _clean_optional_str(raw_name)
    soc_model = _slugify(cleaned_name) if cleaned_name is not None else arch
    return soc_model, family, arch, generation, True


def _classify_musa_device(
    raw_name: Optional[str],
    arch_hint: Optional[str],
) -> tuple[str, str, str, str, bool]:
    cleaned_name = _clean_optional_str(raw_name)
    cleaned_arch = _clean_optional_str(arch_hint)
    if cleaned_name and _slugify(cleaned_name) in _GENERIC_MUSA_PLACEHOLDERS:
        cleaned_name = None
    if cleaned_arch and _slugify(cleaned_arch) in _GENERIC_MUSA_PLACEHOLDERS:
        cleaned_arch = None

    name_match = _MUSA_MODEL_RE.fullmatch(cleaned_name.lower()) if cleaned_name else None
    arch_match = _MUSA_ARCH_RE.fullmatch(cleaned_arch.lower()) if cleaned_arch else None
    if (cleaned_name and not name_match) or (cleaned_arch and not arch_match):
        return _UNKNOWN, _UNKNOWN, _UNKNOWN, _UNKNOWN, False

    sku = name_match.group(1) if name_match else None
    model_arch = _MUSA_MODEL_TO_ARCH[sku] if sku else None
    parsed_arch = f"mp_{arch_match.group(1)}" if arch_match else None
    if model_arch and parsed_arch and model_arch != parsed_arch:
        return _UNKNOWN, _UNKNOWN, _UNKNOWN, _UNKNOWN, False

    arch = parsed_arch or model_arch
    if arch is None:
        return _UNKNOWN, _UNKNOWN, _UNKNOWN, _UNKNOWN, False
    return (f"mtt_{sku}" if sku else arch), "musa_gpu", arch, arch, True


@dataclass(frozen=True)
class DeviceIdentity:
    """Reproducible actual-device and SoC identification."""

    device_kind: str
    raw_device_name: str
    soc_model: str
    chip_family: str
    architecture: str
    generation: str = _UNKNOWN
    is_known_soc: bool = False
    device_index: int = 0
    visible_device_count: int = 0
    total_memory_bytes: Optional[int] = None
    memory_gb: Optional[float] = None
    compute_capability: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        kind = self.device_kind.strip().lower()
        if kind not in _VALID_DEVICE_KINDS:
            raise ValueError(
                f"unsupported device_kind {self.device_kind!r}; expected one of "
                f"{sorted(_VALID_DEVICE_KINDS)}"
            )
        object.__setattr__(self, "device_kind", kind)

        mem_bytes = self.total_memory_bytes
        if mem_bytes is not None and mem_bytes <= 0:
            mem_bytes = None
        object.__setattr__(self, "total_memory_bytes", mem_bytes)
        if mem_bytes is not None and self.memory_gb is None:
            object.__setattr__(self, "memory_gb", round(mem_bytes / float(1024**3), 3))
        elif mem_bytes is None:
            object.__setattr__(self, "memory_gb", None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_kind": self.device_kind,
            "raw_device_name": self.raw_device_name,
            "soc_model": self.soc_model,
            "chip_family": self.chip_family,
            "architecture": self.architecture,
            "generation": self.generation,
            "is_known_soc": self.is_known_soc,
            "device_index": self.device_index,
            "visible_device_count": self.visible_device_count,
            "total_memory_bytes": self.total_memory_bytes,
            "memory_gb": self.memory_gb,
            "compute_capability": (
                list(self.compute_capability) if self.compute_capability is not None else None
            ),
        }


@dataclass(frozen=True)
class SoftwareStackInfo:
    """Detected Python, PyTorch, accelerator toolkit, driver, and extension versions."""

    python_version: str
    torch_version: str
    torch_npu_version: Optional[str] = None
    cann_version: Optional[str] = None
    driver_version: Optional[str] = None
    firmware_version: Optional[str] = None
    backend_runtime_version: Optional[str] = None
    hccl_available: bool = False
    nccl_available: bool = False
    distributed_backends: tuple[str, ...] = ()
    native_c_available: bool = False
    native_c_npu_available: bool = False
    native_extensions: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_backends = tuple(
            sorted({str(b).strip().lower() for b in self.distributed_backends if b})
        )
        object.__setattr__(self, "distributed_backends", normalized_backends)
        ext_map = {str(k): bool(v) for k, v in self.native_extensions.items()}
        ext_map.setdefault("_C", bool(self.native_c_available))
        ext_map.setdefault("_C_npu", bool(self.native_c_npu_available))
        object.__setattr__(self, "native_c_available", bool(ext_map["_C"]))
        object.__setattr__(self, "native_c_npu_available", bool(ext_map["_C_npu"]))
        object.__setattr__(
            self,
            "native_extensions",
            MappingProxyType(dict(sorted(ext_map.items()))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "torch_npu_version": self.torch_npu_version,
            "cann_version": self.cann_version,
            "driver_version": self.driver_version,
            "firmware_version": self.firmware_version,
            "backend_runtime_version": self.backend_runtime_version,
            "hccl_available": self.hccl_available,
            "nccl_available": self.nccl_available,
            "distributed_backends": list(self.distributed_backends),
            "native_c_available": self.native_c_available,
            "native_c_npu_available": self.native_c_npu_available,
            "native_extensions": dict(self.native_extensions),
        }


@dataclass(frozen=True)
class CapabilityFlags:
    """Explicit boolean capability matrix. Every flag defaults to False (fail-closed)."""

    fp32: bool = False
    fp16: bool = False
    bf16: bool = False
    fp8: bool = False
    cube_gemm: bool = False
    supernode_interconnect: bool = False
    hccl: bool = False
    nccl: bool = False
    acl_graph_capture: bool = False
    cuda_graph_capture: bool = False
    native_npu_ops: bool = False
    native_gpu_ops: bool = False
    multi_node: bool = False
    multi_device: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {item.name: bool(getattr(self, item.name)) for item in fields(self)}

    def supports(self, capability: str) -> bool:
        """Return whether ``capability`` is supported; unknown names return False."""

        name = capability.strip()
        if name not in KNOWN_CAPABILITY_NAMES:
            return False
        return bool(getattr(self, name))

    def supported_names(self) -> tuple[str, ...]:
        return tuple(name for name, supported in sorted(self.to_dict().items()) if supported)

    def unsupported_names(self) -> tuple[str, ...]:
        return tuple(name for name, supported in sorted(self.to_dict().items()) if not supported)


KNOWN_CAPABILITY_NAMES: frozenset[str] = frozenset(item.name for item in fields(CapabilityFlags))


@dataclass(frozen=True)
class CapabilityExclusion:
    """Structured reason explaining why a capability or constraint failed."""

    capability: str
    required: Any
    actual: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "required": self.required,
            "actual": self.actual,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CapabilityCheckResult:
    """Outcome of checking capability requirements against a platform snapshot."""

    supported: bool
    missing_capabilities: tuple[str, ...]
    exclusions: tuple[CapabilityExclusion, ...]

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(item.reason for item in self.exclusions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": self.supported,
            "missing_capabilities": list(self.missing_capabilities),
            "exclusions": [item.to_dict() for item in self.exclusions],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CapabilityRequirements:
    """Declarative hardware and software constraints for candidate filtering/selection."""

    required_capabilities: tuple[str, ...] = ()
    capability_flags: Mapping[str, bool] = field(default_factory=dict)
    allowed_device_kinds: Optional[tuple[str, ...]] = None
    allowed_chip_families: Optional[tuple[str, ...]] = None
    allowed_soc_models: Optional[tuple[str, ...]] = None
    allowed_architectures: Optional[tuple[str, ...]] = None
    min_memory_gb: Optional[float] = None
    min_memory_bytes: Optional[int] = None
    min_visible_devices: Optional[int] = None
    min_cann_version: Optional[str] = None
    min_torch_npu_version: Optional[str] = None

    def __post_init__(self) -> None:
        raw_caps = (
            (self.required_capabilities,)
            if isinstance(self.required_capabilities, str)
            else self.required_capabilities
        )
        normalized_caps = tuple(dict.fromkeys(str(c).strip() for c in raw_caps if str(c).strip()))
        object.__setattr__(self, "required_capabilities", normalized_caps)
        normalized_flags: dict[str, bool] = {}
        for k, v in self.capability_flags.items():
            key = str(k).strip()
            if not key:
                continue
            val = bool(v)
            if key in normalized_flags and normalized_flags[key] != val:
                raise ValueError(f"contradictory capability_flags for {key!r}")
            normalized_flags[key] = val
        conflicts = sorted(cap for cap in normalized_caps if normalized_flags.get(cap) is False)
        if conflicts:
            raise ValueError(
                f"contradictory capability requirements for {conflicts}: "
                "cannot both require and forbid the same capability"
            )
        object.__setattr__(self, "capability_flags", MappingProxyType(normalized_flags))

        for attr in (
            "allowed_device_kinds",
            "allowed_chip_families",
            "allowed_soc_models",
            "allowed_architectures",
        ):
            value = getattr(self, attr)
            if value is not None:
                normalized = tuple(
                    sorted({str(v).strip().lower() for v in value if str(v).strip()})
                )
                object.__setattr__(self, attr, normalized)


@dataclass(frozen=True)
class ExcludedCandidate(Generic[_T]):
    """A candidate rejected by capability filtering along with exact rejection reasons."""

    candidate: _T
    result: CapabilityCheckResult


@dataclass(frozen=True)
class CandidateFilterResult(Generic[_T]):
    """Partition of candidates into eligible and explicitly excluded entries."""

    eligible: tuple[_T, ...]
    excluded: tuple[ExcludedCandidate[_T], ...]


@dataclass(frozen=True)
class PlatformCapabilities:
    """Complete, serializable hardware + software capability snapshot."""

    device: DeviceIdentity
    software: SoftwareStackInfo
    capabilities: CapabilityFlags
    schema_version: str = PLATFORM_CAPABILITIES_SCHEMA_VERSION

    @property
    def device_kind(self) -> str:
        return self.device.device_kind

    @property
    def soc_model(self) -> str:
        return self.device.soc_model

    @property
    def chip_family(self) -> str:
        return self.device.chip_family

    @property
    def architecture(self) -> str:
        return self.device.architecture

    def supports(self, capability: str) -> bool:
        """Return True iff ``capability`` is known and supported (fail-closed)."""

        return self.capabilities.supports(capability)

    def supported_capabilities(self) -> tuple[str, ...]:
        return self.capabilities.supported_names()

    def unsupported_capabilities(self) -> tuple[str, ...]:
        return self.capabilities.unsupported_names()

    def check(
        self,
        required: Iterable[str] | Mapping[str, bool] | CapabilityRequirements,
    ) -> CapabilityCheckResult:
        return check_capabilities(self, required)

    def missing_capabilities(
        self,
        required: Iterable[str] | Mapping[str, bool] | CapabilityRequirements,
    ) -> tuple[str, ...]:
        return self.check(required).missing_capabilities

    def cache_key_fields(self) -> dict[str, Any]:
        """Structured fields that determine tuning/selection cache validity.

        Excludes ephemeral runtime details such as ``device_index`` so
        identical accelerators in a homogeneous node share cache entries while
        any SoC, memory, software-stack, or capability change invalidates the
        cache key reliably.
        """

        return {
            "schema_version": self.schema_version,
            "device": {
                "device_kind": self.device.device_kind,
                "raw_device_name": self.device.raw_device_name,
                "soc_model": self.device.soc_model,
                "chip_family": self.device.chip_family,
                "architecture": self.device.architecture,
                "generation": self.device.generation,
                "is_known_soc": self.device.is_known_soc,
                "visible_device_count": self.device.visible_device_count,
                "total_memory_bytes": self.device.total_memory_bytes,
                "compute_capability": (
                    list(self.device.compute_capability)
                    if self.device.compute_capability is not None
                    else None
                ),
            },
            "software": {
                "python_version": self.software.python_version,
                "torch_version": self.software.torch_version,
                "torch_npu_version": self.software.torch_npu_version,
                "cann_version": self.software.cann_version,
                "driver_version": self.software.driver_version,
                "firmware_version": self.software.firmware_version,
                "backend_runtime_version": self.software.backend_runtime_version,
                "hccl_available": self.software.hccl_available,
                "nccl_available": self.software.nccl_available,
                "distributed_backends": list(self.software.distributed_backends),
                "native_extensions": dict(self.software.native_extensions),
            },
            "capabilities": self.capabilities.to_dict(),
        }

    def fingerprint(self) -> str:
        """Deterministic SHA-256 hex digest of ``cache_key_fields()``."""

        canonical = json.dumps(
            self.cache_key_fields(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def cache_key(self) -> str:
        """Human-readable structured prefix paired with full SHA-256 digest."""

        return (
            f"{self.device.device_kind}:{self.device.soc_model}:"
            f"{self.device.architecture}:{self.fingerprint()}"
        )

    def to_dict(self, *, include_cache_key: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "device": self.device.to_dict(),
            "software": self.software.to_dict(),
            "capabilities": self.capabilities.to_dict(),
        }
        if include_cache_key:
            payload["fingerprint"] = self.fingerprint()
            payload["cache_key"] = self.cache_key()
        return payload

    def to_json(self, *, indent: Optional[int] = None) -> str:
        if indent is None:
            return json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, ensure_ascii=True)


def derive_capabilities(
    device: DeviceIdentity,
    software: SoftwareStackInfo,
    *,
    acl_graph_api_available: bool = False,
    cuda_graph_api_available: bool = False,
) -> CapabilityFlags:
    """Derive explicit fail-closed capabilities from device identity and software stack."""

    kind = device.device_kind
    known = bool(device.is_known_soc)
    multi_device = kind != DeviceType.CPU.value and known and device.visible_device_count > 1

    if kind == DeviceType.CPU.value:
        if not known:
            return CapabilityFlags()
        return CapabilityFlags(
            fp32=True,
            fp16=True,
            bf16=True,
            fp8=False,
            cube_gemm=False,
            supernode_interconnect=False,
            hccl=False,
            nccl=False,
            acl_graph_capture=False,
            cuda_graph_capture=False,
            native_npu_ops=False,
            native_gpu_ops=False,
            multi_node=False,
            multi_device=False,
        )

    if kind == DeviceType.NPU.value:
        if not known:
            # Fail-closed: unknown Ascend SoC models never get optimistic capabilities.
            return CapabilityFlags()

        family = device.chip_family
        is_training_ascend = family in {"ascend_910b", "ascend_910c", "ascend_c310"}
        bf16 = is_training_ascend
        fp16 = family in {
            "ascend_910a",
            "ascend_910b",
            "ascend_910c",
            "ascend_c310",
            "ascend_310p",
            "ascend_310b",
        }
        fp32 = fp16
        # Only dav_c310 with verified CANN >= 8.2 enables FP8; 910B and 910C/A3 do not.
        fp8 = family == "ascend_c310" and version_at_least(software.cann_version, "8.2")
        cube_gemm = fp16
        supernode_interconnect = family in {"ascend_910c", "ascend_c310"}
        hccl = bool(software.hccl_available)
        acl_graph_capture = (
            is_training_ascend
            and bool(acl_graph_api_available)
            and version_at_least(software.cann_version, "8.0")
        )
        native_npu_ops = is_training_ascend and bool(software.native_c_npu_available)
        multi_node = hccl and family in {
            "ascend_910a",
            "ascend_910b",
            "ascend_910c",
            "ascend_c310",
        }
        return CapabilityFlags(
            fp32=fp32,
            fp16=fp16,
            bf16=bf16,
            fp8=fp8,
            cube_gemm=cube_gemm,
            supernode_interconnect=supernode_interconnect,
            hccl=hccl,
            nccl=False,
            acl_graph_capture=acl_graph_capture,
            cuda_graph_capture=False,
            native_npu_ops=native_npu_ops,
            native_gpu_ops=False,
            multi_node=multi_node,
            multi_device=multi_device,
        )

    if kind == DeviceType.CUDA.value:
        if not known or device.compute_capability is None:
            return CapabilityFlags()
        major, minor = device.compute_capability
        nccl = bool(software.nccl_available)
        return CapabilityFlags(
            fp32=True,
            fp16=major >= 7,
            bf16=major >= 8,
            fp8=(major, minor) >= (8, 9),
            cube_gemm=False,
            supernode_interconnect=False,
            hccl=False,
            nccl=nccl,
            acl_graph_capture=False,
            cuda_graph_capture=bool(cuda_graph_api_available),
            native_npu_ops=False,
            native_gpu_ops=bool(software.native_c_available),
            multi_node=nccl,
            multi_device=multi_device,
        )

    if kind == DeviceType.ROCM.value:
        if not known:
            return CapabilityFlags()
        arch = device.architecture
        is_cdna3_or_4 = arch in _ROCM_CDNA3_ARCHS or arch in _ROCM_CDNA4_ARCHS
        nccl = bool(software.nccl_available)
        return CapabilityFlags(
            fp32=True,
            fp16=arch in {"gfx908", "gfx90a"} or is_cdna3_or_4,
            bf16=arch == "gfx90a" or is_cdna3_or_4,
            fp8=is_cdna3_or_4,
            cube_gemm=False,
            supernode_interconnect=False,
            hccl=False,
            nccl=nccl,
            acl_graph_capture=False,
            cuda_graph_capture=bool(cuda_graph_api_available),
            native_npu_ops=False,
            native_gpu_ops=bool(software.native_c_available),
            multi_node=nccl,
            multi_device=multi_device,
        )

    if kind == DeviceType.MUSA.value:
        if not known:
            return CapabilityFlags()
        return CapabilityFlags(
            fp32=True,
            fp16=True,
            bf16=True,
            fp8=False,
            cube_gemm=False,
            supernode_interconnect=False,
            hccl=False,
            nccl=False,
            acl_graph_capture=False,
            cuda_graph_capture=False,
            native_npu_ops=False,
            native_gpu_ops=False,
            multi_node=False,
            multi_device=multi_device,
        )

    return CapabilityFlags()


def check_capabilities(
    platform_caps: PlatformCapabilities,
    required: Iterable[str] | Mapping[str, bool] | CapabilityRequirements,
) -> CapabilityCheckResult:
    """Validate required capabilities and platform constraints (fail-closed)."""

    if isinstance(required, CapabilityRequirements):
        reqs = required
    elif isinstance(required, Mapping):
        reqs = CapabilityRequirements(capability_flags=required)
    elif isinstance(required, str):
        reqs = CapabilityRequirements(required_capabilities=(required,))
    else:
        reqs = CapabilityRequirements(required_capabilities=tuple(required))

    exclusions: list[CapabilityExclusion] = []
    missing: list[str] = []

    def _add_exclusion(cap: str, req_val: Any, actual_val: Any, reason: str) -> None:
        exclusions.append(
            CapabilityExclusion(
                capability=cap,
                required=req_val,
                actual=actual_val,
                reason=reason,
            )
        )
        if cap not in missing:
            missing.append(cap)

    # Check boolean capability flags without letting a False flag overwrite a required True.
    flag_checks: dict[str, bool] = {cap: True for cap in reqs.required_capabilities}
    conflicts: set[str] = set()
    for cap, expected in reqs.capability_flags.items():
        if cap in flag_checks and flag_checks[cap] != bool(expected):
            conflicts.add(cap)
        else:
            flag_checks[cap] = bool(expected)

    for cap in sorted(flag_checks):
        if cap in conflicts:
            _add_exclusion(
                cap,
                True,
                platform_caps.supports(cap) if cap in KNOWN_CAPABILITY_NAMES else False,
                f"contradictory requirements for capability {cap!r}",
            )
            continue
        expected = flag_checks[cap]
        if cap not in KNOWN_CAPABILITY_NAMES:
            # Unknown capability names are always excluded when required True.
            if expected:
                _add_exclusion(
                    cap,
                    True,
                    False,
                    f"capability {cap!r} is unknown and excluded (fail-closed)",
                )
            continue
        actual = platform_caps.supports(cap)
        if actual != expected:
            state = "unsupported" if expected else "enabled"
            _add_exclusion(
                cap,
                expected,
                actual,
                (
                    f"capability {cap!r} is {state} on "
                    f"{platform_caps.device.soc_model} ({platform_caps.device.architecture})"
                ),
            )

    if reqs.allowed_device_kinds is not None:
        if platform_caps.device.device_kind not in reqs.allowed_device_kinds:
            _add_exclusion(
                "device_kind",
                list(reqs.allowed_device_kinds),
                platform_caps.device.device_kind,
                (
                    f"device_kind {platform_caps.device.device_kind!r} not in allowed "
                    f"{list(reqs.allowed_device_kinds)}"
                ),
            )

    if reqs.allowed_chip_families is not None:
        if platform_caps.device.chip_family not in reqs.allowed_chip_families:
            _add_exclusion(
                "chip_family",
                list(reqs.allowed_chip_families),
                platform_caps.device.chip_family,
                (
                    f"chip_family {platform_caps.device.chip_family!r} not in allowed "
                    f"{list(reqs.allowed_chip_families)}"
                ),
            )

    if reqs.allowed_soc_models is not None:
        if platform_caps.device.soc_model not in reqs.allowed_soc_models:
            _add_exclusion(
                "soc_model",
                list(reqs.allowed_soc_models),
                platform_caps.device.soc_model,
                (
                    f"soc_model {platform_caps.device.soc_model!r} not in allowed "
                    f"{list(reqs.allowed_soc_models)}"
                ),
            )

    if reqs.allowed_architectures is not None:
        if platform_caps.device.architecture not in reqs.allowed_architectures:
            _add_exclusion(
                "architecture",
                list(reqs.allowed_architectures),
                platform_caps.device.architecture,
                (
                    f"architecture {platform_caps.device.architecture!r} not in allowed "
                    f"{list(reqs.allowed_architectures)}"
                ),
            )

    if reqs.min_memory_gb is not None:
        required_bytes = _gib_to_exact_bytes(reqs.min_memory_gb)
        actual_bytes = platform_caps.device.total_memory_bytes
        if required_bytes is None or actual_bytes is None or actual_bytes < required_bytes:
            _add_exclusion(
                "min_memory_gb",
                reqs.min_memory_gb,
                platform_caps.device.memory_gb,
                (
                    f"device total_memory_bytes {actual_bytes!r} is below required minimum "
                    f"{required_bytes!r} bytes ({reqs.min_memory_gb} GiB)"
                ),
            )

    if reqs.min_memory_bytes is not None:
        actual_bytes = platform_caps.device.total_memory_bytes
        if actual_bytes is None or actual_bytes < reqs.min_memory_bytes:
            _add_exclusion(
                "min_memory_bytes",
                reqs.min_memory_bytes,
                actual_bytes,
                (
                    f"device total_memory_bytes {actual_bytes!r} is below required minimum "
                    f"{reqs.min_memory_bytes} bytes"
                ),
            )

    if reqs.min_visible_devices is not None:
        actual_count = platform_caps.device.visible_device_count
        if actual_count < reqs.min_visible_devices:
            _add_exclusion(
                "min_visible_devices",
                reqs.min_visible_devices,
                actual_count,
                (
                    f"visible_device_count {actual_count} is below required minimum "
                    f"{reqs.min_visible_devices}"
                ),
            )

    if reqs.min_cann_version is not None:
        actual_cann = platform_caps.software.cann_version
        if not version_at_least(actual_cann, reqs.min_cann_version):
            _add_exclusion(
                "min_cann_version",
                reqs.min_cann_version,
                actual_cann,
                (
                    f"cann_version {actual_cann!r} does not satisfy minimum "
                    f"{reqs.min_cann_version!r}"
                ),
            )

    if reqs.min_torch_npu_version is not None:
        actual_tnpu = platform_caps.software.torch_npu_version
        if not version_at_least(actual_tnpu, reqs.min_torch_npu_version):
            _add_exclusion(
                "min_torch_npu_version",
                reqs.min_torch_npu_version,
                actual_tnpu,
                (
                    f"torch_npu_version {actual_tnpu!r} does not satisfy minimum "
                    f"{reqs.min_torch_npu_version!r}"
                ),
            )

    return CapabilityCheckResult(
        supported=len(exclusions) == 0,
        missing_capabilities=tuple(missing),
        exclusions=tuple(exclusions),
    )


def filter_candidates(
    platform_caps: PlatformCapabilities,
    candidates: Iterable[_T],
    requirement_fn: Callable[[_T], Iterable[str] | Mapping[str, bool] | CapabilityRequirements],
) -> CandidateFilterResult[_T]:
    """Partition candidates into eligible and explicitly excluded entries."""

    eligible: list[_T] = []
    excluded: list[ExcludedCandidate[_T]] = []
    for candidate in candidates:
        result = check_capabilities(platform_caps, requirement_fn(candidate))
        if result.supported:
            eligible.append(candidate)
        else:
            excluded.append(ExcludedCandidate(candidate=candidate, result=result))
    return CandidateFilterResult(eligible=tuple(eligible), excluded=tuple(excluded))


def _gib_to_exact_bytes(gib: float) -> Optional[int]:
    """Convert a GiB threshold to exact integer bytes (ceiling, fail-closed on invalid input)."""

    try:
        dec = Decimal(str(gib))
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite() or dec < 0:
        return None
    return int((dec * Decimal(_GIB_BYTES)).to_integral_value(rounding=ROUND_CEILING))


__all__ = [
    "AscendSocProfile",
    "CandidateFilterResult",
    "CapabilityCheckResult",
    "CapabilityExclusion",
    "CapabilityFlags",
    "CapabilityRequirements",
    "DeviceIdentity",
    "ExcludedCandidate",
    "KNOWN_CAPABILITY_NAMES",
    "PLATFORM_CAPABILITIES_SCHEMA_VERSION",
    "PlatformCapabilities",
    "SoftwareStackInfo",
    "check_capabilities",
    "classify_ascend_soc",
    "derive_capabilities",
    "filter_candidates",
    "normalize_ascend_soc_version",
    "parse_version_tuple",
    "version_at_least",
]
