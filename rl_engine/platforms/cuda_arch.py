# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""NVIDIA CUDA architecture facts used for kernel gating and Triton tile fitting.

This module answers three questions without needing a GPU at import time:

1. *Which CUDA architecture is this process targeting?*  :func:`current_arch`
   returns a :class:`CudaArch` (compute capability, family, shared-memory
   opt-in budget) for the active device, or for the compute capability named by
   the ``RL_KERNEL_FORCE_CC`` environment variable (testing / simulation only;
   e.g. ``RL_KERNEL_FORCE_CC=12.0``).  Without CUDA (CPU, ROCm) and without the
   override it returns ``None``.

2. *Is a kernel built for this architecture?*  :class:`ArchRequirement`
   (built with :func:`requires_arch`) states which architecture families /
   compute capabilities a backend supports.  :func:`module_binary_runs_on`
   inspects the ``.nv_fatbin`` section of a compiled extension (for example
   ``rl_engine._C``) and reports whether it contains SASS or PTX that can run
   on the device.  The fatbin probe is best effort: it returns ``None`` (no
   verdict) when the module or section cannot be read.  Arch-specific
   (``sm_XYa``) and family-specific (``sm_XYf``) entries are recognised by the
   entry-header flags that ``fatbinary`` sets for them (see
   :func:`parse_fatbin_archs`); a toolkit that does not set the flags yields
   plain entries, i.e. an optimistic ``True``.  The verdict is per module, not
   per kernel: a module that mixes translation units built for different
   targets passes if any of them can load.

3. *Does a Triton tile configuration fit the shared-memory budget?*
   :func:`estimate_matmul_smem_bytes`, :func:`max_num_stages` and
   :func:`fit_triton_config` implement a conservative static estimate for a
   pipelined ``tl.dot`` main loop:

       smem = max(num_stages, 1) * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * dtype_bytes
              + extra_bytes

   Measured against Triton 3.9 ahead-of-time compiles of a plain
   ``tl.dot`` loop (bf16, 4 warps), the real ``shared`` metadata was
   ``num_stages * per_stage`` on sm_90 (wgmma pipeline) and
   ``max(num_stages - 1, 1) * per_stage`` on sm_120 (mma.sync / cp.async
   pipeline); the estimate is therefore an upper bound on both, which is what
   a clamp needs.  ``extra_bytes`` is for operands staged once outside the
   loop or epilogue scratch the caller knows about.  The estimate says nothing
   about register pressure or numerics: changing ``BLOCK_K`` changes the
   reduction order of the accumulation and therefore the bits of the result,
   so the default only halves ``BLOCK_N`` and ``BLOCK_M`` and leaves
   ``BLOCK_K`` alone (opt in with ``shrink=("k", ...)``), and batch-invariant
   kernels must only let this helper change ``num_stages`` (pass
   ``shrink=()``), never a tile that is part of their reduction contract.  The default
   protects the accumulation order of a plain ``tl.dot`` loop only: in an attention-style
   kernel ``BLOCK_N`` is the KV reduction axis, so pass ``shrink=("m",)`` or ``shrink=()`` there.

Shared-memory opt-in budgets (``cudaDevAttrMaxSharedMemoryPerBlockOptin``)
come from a fixed table for the architectures RL-Kernel targets:
sm_90 / sm_100 / sm_103 = 232448 B (227 KiB), sm_120 / sm_121 = 101376 B
(99 KiB).  Other architectures query ``torch.cuda.get_device_properties`` when
the device is real, else fall back to the 48 KiB default that every CUDA
architecture provides without opt-in.
"""

from __future__ import annotations

import importlib.util
import os
import struct
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable, Collection, FrozenSet, Iterable, Optional, Sequence, Tuple, Union

import torch

DeviceLike = Union[torch.device, str, int]

FORCE_CC_ENV = "RL_KERNEL_FORCE_CC"

FAMILY_HOPPER = "hopper"
FAMILY_BLACKWELL_DC = "blackwell_dc"
FAMILY_BLACKWELL_CONSUMER = "blackwell_consumer"
FAMILY_OTHER = "other"
FAMILIES: FrozenSet[str] = frozenset(
    {FAMILY_HOPPER, FAMILY_BLACKWELL_DC, FAMILY_BLACKWELL_CONSUMER, FAMILY_OTHER}
)

# cudaDevAttrMaxSharedMemoryPerBlockOptin, bytes.
MAX_SMEM_OPTIN_BYTES: dict[Tuple[int, int], int] = {
    (9, 0): 232448,
    (10, 0): 232448,
    (10, 3): 232448,
    (12, 0): 101376,
    (12, 1): 101376,
}
# Guaranteed per-block budget without opt-in on every CUDA architecture.
DEFAULT_SMEM_BYTES = 49152


def arch_family(major: int, minor: int) -> str:
    """Classify a compute capability into the families the registry gates on.

    ``hopper`` = 9.x (wgmma / TMA multicast, sm_90a), ``blackwell_dc`` = 10.x
    (sm_100/sm_103: tcgen05, TMEM, 227 KiB smem), ``blackwell_consumer`` = 12.x
    (sm_120/sm_121: mma.sync-class tensor cores, no wgmma / tcgen05, 99 KiB
    smem).  Everything else (Ampere, Ada, Thor 11.x, ...) is ``other``.
    """

    del minor
    if major == 9:
        return FAMILY_HOPPER
    if major == 10:
        return FAMILY_BLACKWELL_DC
    if major == 12:
        return FAMILY_BLACKWELL_CONSUMER
    return FAMILY_OTHER


@dataclass(frozen=True)
class CudaArch:
    """One CUDA device architecture as far as kernel selection is concerned."""

    major: int
    minor: int
    family: str
    max_smem_optin_bytes: int
    source: str = "device"  # "device" | "env"
    device_name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown CUDA arch family {self.family!r}")
        if self.max_smem_optin_bytes <= 0:
            raise ValueError("max_smem_optin_bytes must be positive")

    @property
    def cc(self) -> int:
        """Compute capability as an integer, e.g. 90, 103, 120."""

        return self.major * 10 + self.minor

    @property
    def capability(self) -> Tuple[int, int]:
        return (self.major, self.minor)

    @property
    def sm(self) -> str:
        return f"sm_{self.cc}"

    @property
    def is_simulated(self) -> bool:
        return self.source == "env"

    def to_dict(self) -> dict:
        return {
            "capability": f"{self.major}.{self.minor}",
            "sm": self.sm,
            "family": self.family,
            "max_smem_optin_bytes": self.max_smem_optin_bytes,
            "source": self.source,
            "device_name": self.device_name,
        }


def make_arch(
    major: int,
    minor: int,
    *,
    source: str = "device",
    device_name: Optional[str] = None,
    queried_smem_optin: Optional[int] = None,
) -> CudaArch:
    """Build a :class:`CudaArch`, using the smem table before any device query."""

    smem = MAX_SMEM_OPTIN_BYTES.get((major, minor))
    if smem is None:
        smem = queried_smem_optin if queried_smem_optin else DEFAULT_SMEM_BYTES
    return CudaArch(
        major=int(major),
        minor=int(minor),
        family=arch_family(major, minor),
        max_smem_optin_bytes=int(smem),
        source=source,
        device_name=device_name,
    )


def parse_cc(text: str) -> Tuple[int, int]:
    """Parse ``"12.0"``, ``"12,0"``, ``"120"``, ``"sm_120"``, ``"sm_90a"`` or ``"9"``.

    Two digits starting with 1 are rejected: ``"12"`` may mean 12.0 or 1.2, and
    reading it as ``sm_12`` would gate for an architecture that does not exist.
    """

    raw = str(text).strip().lower()
    value = raw
    for prefix in ("sm_", "sm", "compute_"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    value = value.rstrip("af")  # arch-specific / family-specific suffixes
    try:
        for sep in (".", ","):
            if sep in value:
                major_s, minor_s = value.split(sep, 1)
                return int(major_s), int(minor_s)
        if not value.isdigit():
            raise ValueError
        if len(value) == 1:
            return int(value), 0
        if len(value) == 2 and value[0] == "1":
            raise ValueError
        return int(value[:-1]), int(value[-1])
    except ValueError:
        raise ValueError(
            f"cannot parse CUDA compute capability {text!r}; "
            "expected e.g. '12.0', '120' or 'sm_120'"
        ) from None


def _queried_smem_optin(device: Optional[DeviceLike]) -> Optional[int]:
    try:
        props = (
            torch.cuda.get_device_properties(device)
            if device is not None
            else torch.cuda.get_device_properties(torch.cuda.current_device())
        )
    except Exception:
        return None
    value = getattr(props, "shared_memory_per_block_optin", None)
    return int(value) if value else None


def _device_name(device: Optional[DeviceLike]) -> Optional[str]:
    try:
        return (
            torch.cuda.get_device_name(device)
            if device is not None
            else torch.cuda.get_device_name()
        )
    except Exception:
        return None


def current_arch(device: Optional[DeviceLike] = None) -> Optional[CudaArch]:
    """Return the CUDA architecture of ``device`` (default: current device).

    ``RL_KERNEL_FORCE_CC`` overrides the real device (testing / simulation),
    also on machines without a GPU.  Returns ``None`` on ROCm or when CUDA is
    unavailable and no override is set.  A malformed override raises
    ``ValueError`` instead of being ignored.
    """

    forced = os.getenv(FORCE_CC_ENV, "").strip()
    if forced:
        try:
            major, minor = parse_cc(forced)
        except ValueError as exc:
            raise ValueError(f"{FORCE_CC_ENV}: {exc}") from None
        return make_arch(major, minor, source="env")
    if torch.version.hip is not None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        if device is None:
            major, minor = torch.cuda.get_device_capability()
        else:
            major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return None
    queried = None if (major, minor) in MAX_SMEM_OPTIN_BYTES else _queried_smem_optin(device)
    return make_arch(
        major,
        minor,
        source="device",
        device_name=_device_name(device),
        queried_smem_optin=queried,
    )


# ---------------------------------------------------------------------------
# Architecture requirements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchRequirement:
    """Which CUDA architectures a backend is built for.

    Every given constraint must hold: ``families`` (if set) contains the
    arch family, ``ccs`` (if set) contains the integer compute capability, and
    ``min_cc`` / ``max_cc`` bound it.  ``binary_modules`` names compiled
    modules (e.g. ``"rl_engine._C"``) whose fatbin must contain code runnable
    on the device; a module that is absent or unreadable gives no verdict.
    """

    families: Optional[FrozenSet[str]] = None
    ccs: Optional[FrozenSet[int]] = None
    min_cc: Optional[int] = None
    max_cc: Optional[int] = None
    binary_modules: Tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if self.families is not None:
            unknown = set(self.families) - FAMILIES
            if unknown:
                raise ValueError(f"unknown CUDA arch families: {sorted(unknown)}")

    def arch_mismatch(self, arch: CudaArch) -> Optional[str]:
        """Return why ``arch`` is not supported, or ``None`` if it is."""

        if self.families is not None and arch.family not in self.families:
            return f"family {arch.family} not in {sorted(self.families)}"
        if self.ccs is not None and arch.cc not in self.ccs:
            return f"{arch.sm} not in {sorted('sm_%d' % c for c in self.ccs)}"
        if self.min_cc is not None and arch.cc < self.min_cc:
            return f"{arch.sm} < sm_{self.min_cc}"
        if self.max_cc is not None and arch.cc > self.max_cc:
            return f"{arch.sm} > sm_{self.max_cc}"
        return None

    def allows(self, arch: CudaArch) -> bool:
        return self.arch_mismatch(arch) is None

    def check(
        self,
        arch: CudaArch,
        *,
        binary_probe: Optional[Callable[[str, CudaArch], Optional[bool]]] = None,
    ) -> Optional[str]:
        """Arch check plus the fatbin probe; ``None`` means allowed."""

        mismatch = self.arch_mismatch(arch)
        if mismatch is not None:
            return mismatch + (f" ({self.reason})" if self.reason else "")
        probe = module_binary_runs_on if binary_probe is None else binary_probe
        for module_name in self.binary_modules:
            if probe(module_name, arch) is False:
                return f"{module_name} contains no SASS/PTX runnable on {arch.sm}"
        return None


def requires_arch(
    *,
    families: Optional[Iterable[str]] = None,
    ccs: Optional[Iterable[int]] = None,
    min_cc: Optional[int] = None,
    max_cc: Optional[int] = None,
    binary_modules: Sequence[str] = (),
    reason: str = "",
) -> ArchRequirement:
    """Build an :class:`ArchRequirement`; no argument means "any CUDA arch"."""

    return ArchRequirement(
        families=frozenset(families) if families is not None else None,
        ccs=frozenset(int(c) for c in ccs) if ccs is not None else None,
        min_cc=min_cc,
        max_cc=max_cc,
        binary_modules=tuple(binary_modules),
        reason=reason,
    )


def requires_hopper(**kwargs) -> ArchRequirement:
    return requires_arch(families=(FAMILY_HOPPER,), **kwargs)


# ---------------------------------------------------------------------------
# Fatbin probe
# ---------------------------------------------------------------------------

_FATBIN_MAGIC = 0xBA55ED50
_FATBIN_KIND_PTX = 1
# Entry-header flag bits (u64 at byte 40).  nvcc passes ``sm=XYa`` / ``sm=XYf``
# to fatbinary, which records the suffix here; the arch field itself holds XY.
# The header stays uncompressed under ``-Xfatbin -compress-all``.
_FATBIN_FLAG_ARCH_SPECIFIC = 0x00100000
_FATBIN_FLAG_FAMILY_SPECIFIC = 0x00200000


@dataclass(frozen=True)
class BinaryArchs:
    """Architectures embedded in a CUDA fatbin (integers, e.g. 90, 120).

    ``sass`` / ``ptx`` hold plain ``sm_XY`` entries, ``*_family`` the
    ``sm_XYf`` ones and ``*_specific`` the ``sm_XYa`` ones.
    """

    sass: FrozenSet[int] = field(default_factory=frozenset)
    ptx: FrozenSet[int] = field(default_factory=frozenset)
    sass_family: FrozenSet[int] = field(default_factory=frozenset)
    ptx_family: FrozenSet[int] = field(default_factory=frozenset)
    sass_specific: FrozenSet[int] = field(default_factory=frozenset)
    ptx_specific: FrozenSet[int] = field(default_factory=frozenset)

    @property
    def is_empty(self) -> bool:
        return not (
            self.sass
            or self.ptx
            or self.sass_family
            or self.ptx_family
            or self.sass_specific
            or self.ptx_specific
        )

    def runs_on(self, arch: CudaArch) -> bool:
        """Whether the CUDA driver can load any of these entries on ``arch``.

        * plain SASS, and ``f`` SASS or PTX: same major, minor <= device minor;
        * plain PTX: <= device cc (JIT-compiled for the device);
        * ``a`` SASS or PTX: exactly the device cc.
        """

        if arch.cc in self.sass_specific or arch.cc in self.ptx_specific:
            return True
        if any(
            code // 10 == arch.major and code % 10 <= arch.minor
            for code in self.sass | self.sass_family | self.ptx_family
        ):
            return True
        return any(code <= arch.cc for code in self.ptx)

    def describe(self) -> dict:
        """JSON-friendly listing, e.g. ``{"sass": ["sm_90", "sm_90a"], "ptx": []}``."""

        def names(prefix: str, *groups: Tuple[FrozenSet[int], str]) -> list:
            tagged = sorted((code, suffix) for codes, suffix in groups for code in codes)
            return [f"{prefix}_{code}{suffix}" for code, suffix in tagged]

        return {
            "sass": names(
                "sm", (self.sass, ""), (self.sass_family, "f"), (self.sass_specific, "a")
            ),
            "ptx": names(
                "compute", (self.ptx, ""), (self.ptx_family, "f"), (self.ptx_specific, "a")
            ),
        }


def parse_fatbin_archs(blob: bytes) -> Optional[BinaryArchs]:
    """Parse concatenated fatbin containers; ``None`` if no container is found.

    Each entry header holds the kind (PTX or cubin) at byte 0, its own size at
    byte 4, the payload size at byte 8, the compute capability at byte 28 and
    the flags at byte 40.
    """

    found: dict[str, set] = {name: set() for name in BinaryArchs.__dataclass_fields__}
    seen_container = False
    offset = 0
    size = len(blob)
    while offset + 16 <= size:
        magic, _version, header_size, fat_size = struct.unpack_from("<IHHQ", blob, offset)
        if magic != _FATBIN_MAGIC:
            offset += 8  # containers are 8-byte aligned inside the section
            continue
        seen_container = True
        entry = offset + header_size
        end = min(entry + fat_size, size)
        while entry + 32 <= end:
            kind, _unused, entry_header, payload = struct.unpack_from("<HHIQ", blob, entry)
            (arch_code,) = struct.unpack_from("<I", blob, entry + 28)
            flags = 0
            if entry_header >= 48 and entry + 48 <= end:
                (flags,) = struct.unpack_from("<Q", blob, entry + 40)
            name = "ptx" if kind == _FATBIN_KIND_PTX else "sass"
            if flags & _FATBIN_FLAG_ARCH_SPECIFIC:
                name += "_specific"
            elif flags & _FATBIN_FLAG_FAMILY_SPECIFIC:
                name += "_family"
            found[name].add(int(arch_code))
            if entry_header == 0:
                break
            entry += entry_header + payload
        offset = max(end, offset + 16)
    if not seen_container:
        return None
    return BinaryArchs(**{name: frozenset(codes) for name, codes in found.items()})


def _elf_section(path: str, name: str) -> Optional[bytes]:
    with open(path, "rb") as fh:
        ident = fh.read(64)
        if len(ident) < 64 or ident[:4] != b"\x7fELF" or ident[4] != 2 or ident[5] != 1:
            return None  # only 64-bit little-endian ELF
        (sh_offset,) = struct.unpack_from("<Q", ident, 0x28)
        sh_entsize, sh_num, sh_strndx = struct.unpack_from("<HHH", ident, 0x3A)
        if sh_num == 0 or sh_entsize < 64 or sh_strndx >= sh_num:
            return None
        fh.seek(sh_offset)
        table = fh.read(sh_entsize * sh_num)

        def header(index: int) -> tuple:
            return struct.unpack_from("<IIQQQQIIQQ", table, index * sh_entsize)

        strtab_header = header(sh_strndx)
        fh.seek(strtab_header[4])
        strtab = fh.read(strtab_header[5])
        wanted = name.encode()
        for index in range(sh_num):
            sec = header(index)
            start = sec[0]
            stop = strtab.find(b"\0", start)
            if strtab[start:stop] == wanted:
                fh.seek(sec[4])
                return fh.read(sec[5])
    return None


@lru_cache(maxsize=64)
def _binary_archs_cached(path: str, mtime_ns: int) -> Optional[BinaryArchs]:
    del mtime_ns  # cache key only
    try:
        section = _elf_section(path, ".nv_fatbin")
    except (OSError, struct.error):
        return None
    if section is None:
        return None
    try:
        return parse_fatbin_archs(section)
    except struct.error:
        return None


def cuda_binary_archs(path: str) -> Optional[BinaryArchs]:
    """Architectures in the ``.nv_fatbin`` section of a shared object, or ``None``."""

    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return None
    return _binary_archs_cached(os.path.abspath(path), mtime)


def module_binary_path(module_name: str) -> Optional[str]:
    """File of a compiled module without importing it (``None`` if not found)."""

    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError, AttributeError):
        return None
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or origin in {"built-in", "frozen"} or origin.endswith(".py"):
        return None
    return origin


def module_binary_runs_on(module_name: str, arch: CudaArch) -> Optional[bool]:
    """Whether ``module_name``'s fatbin has code for ``arch``; ``None`` = unknown."""

    path = module_binary_path(module_name)
    if path is None:
        return None
    archs = cuda_binary_archs(path)
    if archs is None or archs.is_empty:
        return None
    return archs.runs_on(arch)


# ---------------------------------------------------------------------------
# Triton shared-memory fitting
# ---------------------------------------------------------------------------


def smem_budget(arch: Optional[CudaArch] = None) -> Optional[int]:
    """Opt-in shared-memory budget of ``arch`` (default: :func:`current_arch`)."""

    resolved = arch if arch is not None else current_arch()
    return None if resolved is None else resolved.max_smem_optin_bytes


def estimate_matmul_smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    dtype_bytes: int,
    *,
    extra_bytes: int = 0,
) -> int:
    """Conservative shared-memory estimate of a pipelined ``tl.dot`` loop (see module doc)."""

    for name, value in (("block_m", block_m), ("block_n", block_n), ("block_k", block_k)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if dtype_bytes <= 0:
        raise ValueError("dtype_bytes must be positive")
    per_stage = (block_m * block_k + block_k * block_n) * dtype_bytes
    return max(int(num_stages), 1) * per_stage + int(extra_bytes)


def max_num_stages(
    smem_per_stage: int,
    arch: Optional[CudaArch] = None,
    *,
    extra_bytes: int = 0,
    budget_bytes: Optional[int] = None,
) -> Optional[int]:
    """Largest ``num_stages`` whose estimate fits the budget (may be 0).

    ``None`` when there is no CUDA arch to size against (CPU / ROCm) and no
    explicit ``budget_bytes``.
    """

    if smem_per_stage <= 0:
        raise ValueError("smem_per_stage must be positive")
    budget = budget_bytes if budget_bytes is not None else smem_budget(arch)
    if budget is None:
        return None
    return max((int(budget) - int(extra_bytes)) // int(smem_per_stage), 0)


@dataclass(frozen=True)
class TritonTileConfig:
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    smem_bytes: int
    budget_bytes: Optional[int]
    changed: bool = False

    def as_kwargs(self) -> dict:
        return {
            "BLOCK_M": self.block_m,
            "BLOCK_N": self.block_n,
            "BLOCK_K": self.block_k,
            "num_stages": self.num_stages,
        }


def fit_triton_config(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    dtype_bytes: int,
    *,
    arch: Optional[CudaArch] = None,
    extra_bytes: int = 0,
    min_stages: int = 1,
    min_block: int = 16,
    shrink: Sequence[str] = ("n", "m"),
    families: Optional[Collection[str]] = None,
    budget_bytes: Optional[int] = None,
) -> TritonTileConfig:
    """Clamp a ``tl.dot`` tile config so its estimate fits the smem budget.

    Order: lower ``num_stages`` down to ``min_stages`` first (no numerical
    effect), then halve the blocks named in ``shrink`` round-robin down to
    ``min_block``.  ``shrink=()`` restricts the fit to ``num_stages``.  The
    default ``("n", "m")`` never touches ``BLOCK_K``: it sets how many k
    iterations the main loop runs and so the accumulation order, hence the
    bits.  That holds for a plain ``tl.dot`` loop; in an attention-style kernel
    ``BLOCK_N`` is the KV reduction axis, so pass ``shrink=("m",)`` or ``()``.
    Pass ``"k"`` explicitly only for a kernel whose results are not bound to a
    reduction-order contract.
    ``families`` limits where the clamp applies (e.g.
    ``("blackwell_consumer",)`` to change nothing on Hopper); outside them, or
    without a CUDA arch, the input is returned unchanged with
    ``changed=False``.  Raises ``ValueError`` if the config cannot fit.
    """

    resolved = arch if arch is not None else (None if budget_bytes is not None else current_arch())
    budget = budget_bytes if budget_bytes is not None else smem_budget(resolved)
    original = (int(block_m), int(block_n), int(block_k), int(num_stages))
    estimate = estimate_matmul_smem_bytes(
        block_m, block_n, block_k, num_stages, dtype_bytes, extra_bytes=extra_bytes
    )
    unchanged = TritonTileConfig(*original, smem_bytes=estimate, budget_bytes=budget)
    if budget is None:
        return unchanged
    if families is not None and (resolved is None or resolved.family not in set(families)):
        return unchanged
    unknown = set(shrink) - {"m", "n", "k"}
    if unknown:
        raise ValueError(f"shrink entries must be 'm', 'n' or 'k', got {sorted(unknown)}")

    blocks = {"m": original[0], "n": original[1], "k": original[2]}
    stages = original[3]

    def estimate_now() -> int:
        return estimate_matmul_smem_bytes(
            blocks["m"], blocks["n"], blocks["k"], stages, dtype_bytes, extra_bytes=extra_bytes
        )

    order = list(shrink)
    cursor = 0
    while estimate_now() > budget:
        if stages > min_stages:
            stages -= 1
            continue
        shrinkable = [d for d in order if blocks[d] // 2 >= min_block]
        if not shrinkable:
            raise ValueError(
                f"tile config {original} ({dtype_bytes}-byte elements, extra {extra_bytes} B) "
                f"cannot fit {budget} B of shared memory"
            )
        dim = order[cursor % len(order)]
        cursor += 1
        if dim in shrinkable:
            blocks[dim] //= 2
    fitted = (blocks["m"], blocks["n"], blocks["k"], stages)
    return replace(
        unchanged,
        block_m=fitted[0],
        block_n=fitted[1],
        block_k=fitted[2],
        num_stages=fitted[3],
        smem_bytes=estimate_now(),
        changed=fitted != original,
    )


__all__ = [
    "ArchRequirement",
    "BinaryArchs",
    "CudaArch",
    "DEFAULT_SMEM_BYTES",
    "FAMILIES",
    "FAMILY_BLACKWELL_CONSUMER",
    "FAMILY_BLACKWELL_DC",
    "FAMILY_HOPPER",
    "FAMILY_OTHER",
    "FORCE_CC_ENV",
    "MAX_SMEM_OPTIN_BYTES",
    "TritonTileConfig",
    "arch_family",
    "cuda_binary_archs",
    "current_arch",
    "estimate_matmul_smem_bytes",
    "fit_triton_config",
    "make_arch",
    "max_num_stages",
    "module_binary_path",
    "module_binary_runs_on",
    "parse_cc",
    "parse_fatbin_archs",
    "requires_arch",
    "requires_hopper",
    "smem_budget",
]
