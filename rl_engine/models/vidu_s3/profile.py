# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 numeric profiles and fail-closed selection (RFC #1015 row 05, ``strict_bf16_profile``).

Two kinds of profile exist and they never mix silently:

* ``strict_bf16``: BF16 checkpoint, BF16 GEMMs and MoE, attention in FA4 (or the eager golden),
  exact collectives. The only profile a strict pass or a training replay may use.
* performance profiles (``released_w4a8``, ``released_int8``): the quantized checkpoint and the
  released kernels (W4A8 / INT8 GEMM, SageAttention INT8 QK / FP8 PV on SM90). Audit and
  throughput arms only (RFC section 4, item 2); selected by name, never as a default or a fallback.

Selection fails closed (:class:`ProfileError`, :class:`ProfileBlocked`):

* ``select_profile(component, None)`` is ``strict_bf16``; an unknown name, or a profile that does
  not apply to the component, raises instead of choosing something else;
* a strict profile for a component whose BF16 weights are not published is **blocked**, not
  downgraded. Today that is both refiners: their ``bf16/`` folder holds only a README
  (:func:`published_precisions` reads this from the checkpoint root, so the block lifts by itself
  once BF16 refiner weights are published);
* :func:`checkpoint_precision` reads ``config.json`` ``gemm_backend`` and the index key set (a
  quantized export carries ``*_scale`` keys) and refuses a directory whose two disagree, so a
  quantized export cannot be loaded as a strict BF16 one (``ViduS3Config.from_json`` ignores
  ``gemm_backend``);
* :func:`check_runtime` compares what actually ran (GEMM, attention, quantization, collectives)
  with the profile; a strict profile rejects anything not on its allow-list, including strings it
  does not know.

Only names, config fields and index key names are read; no tensor data and no weights.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from rl_engine.models.vidu_s3.fingerprint import BACKBONES, REFINERS

COMPONENTS = BACKBONES + REFINERS
STRICT = "strict_bf16"

# released default attention per compute capability (what the released engine imports; row 23 audit)
RELEASED_ATTENTION = {
    (9, 0): "sageattn_qk_int8_pv_fp8_cuda_sm90",
    (10, 0): "flash_attn_func",
    (10, 3): "flash_attn_func",
}
_SAGE_FALLBACK = "sageattn_qk_int8_pv_fp8_cuda"  # (8, 9) and (12, x)


class ProfileError(ValueError):
    """An unknown, mismatched or not applicable profile request."""


class ProfileBlocked(ProfileError):
    """The profile is well formed but cannot run: its inputs are not published."""


@dataclass(frozen=True)
class Profile:
    name: str
    strict: bool
    checkpoint: str  # "bf16" | "w4a8" | "int8"
    gemm: str  # backbone / refiner GEMM backend
    moe: str  # Pro MoE expert GEMM
    attention: tuple[str, ...]  # allowed attention backends
    collectives: str  # "exact" | "quantized"
    applies_to: tuple[str, ...]


PROFILES: dict[str, Profile] = {
    STRICT: Profile(STRICT, True, "bf16", "bf16", "bf16", ("fa4", "eager"), "exact", COMPONENTS),
    "released_w4a8": Profile(
        "released_w4a8",
        False,
        "w4a8",
        "w4a8",
        "w4a8",
        ("sage_sm90", "flash", "sage_sm89", "sparge", "sla"),
        "quantized",
        ("avatar-pro", "editing-pro"),
    ),
    "released_int8": Profile(
        "released_int8",
        False,
        "int8",
        "int8",
        "n/a",
        ("sage_sm90", "flash", "sage_sm89", "sparge", "sla"),
        "quantized",
        ("avatar-mini", "editing-mini") + REFINERS,
    ),
}

_ATTENTION_LABEL = {
    "sageattn_qk_int8_pv_fp8_cuda_sm90": "sage_sm90",
    "sageattn_qk_int8_pv_fp8_cuda": "sage_sm89",
    "flash_attn_func": "flash",
}


def released_attention(capability: tuple[int, int]) -> str:
    """The attention function the released engine picks on this compute capability."""
    if capability in RELEASED_ATTENTION:
        return RELEASED_ATTENTION[capability]
    if capability == (8, 9) or capability[0] == 12:
        return _SAGE_FALLBACK
    raise ProfileError(
        f"no released attention backend recorded for compute capability {capability}"
    )


def attention_label(fn_name: str) -> str:
    """Profile label of a released attention function name (unknown names stay unknown)."""
    return _ATTENTION_LABEL.get(fn_name, fn_name)


# ----------------------------------------------------------------------------- checkpoints
def checkpoint_precision(directory: str | pathlib.Path) -> str:
    """``bf16``, ``w4a8`` or ``int8`` of an exported directory; disagreement raises."""
    d = pathlib.Path(directory)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    declared = cfg.get("gemm_backend")
    if declared not in ("bf16", "w4a8", "int8"):
        raise ProfileError(f"{d.name}: config gemm_backend {declared!r} is not bf16, w4a8 or int8")
    index = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    scaled = sorted(k for k in index["weight_map"] if k.endswith("_scale"))
    if declared == "bf16" and scaled:
        raise ProfileError(f"{d}: config says bf16 but the index has {len(scaled)} *_scale keys")
    if declared != "bf16" and not scaled:
        raise ProfileError(f"{d}: config says {declared} but the index has no *_scale keys")
    return declared


def published_precisions(root: str | pathlib.Path, component: str) -> dict[str, bool]:
    """Which precisions of ``component`` hold weights under a snapshot root (not just a README)."""
    if component not in COMPONENTS:
        raise ProfileError(f"unknown component {component!r}; expected one of {COMPONENTS}")
    r = pathlib.Path(root)
    base = (
        r / "refiner" / component.split("-", 1)[1]
        if component in REFINERS
        else r / component / "backbone"
    )
    return {
        p: any((base / p).glob("*.safetensors")) or _index_only(base / p)
        for p in ("bf16", "quantized")
    }


def _index_only(d: pathlib.Path) -> bool:
    """A metadata-only mirror (config + index, no shards) counts as published."""
    return (d / "config.json").is_file() and (d / "model.safetensors.index.json").is_file()


# ----------------------------------------------------------------------------- selection
@dataclass(frozen=True)
class Selection:
    component: str
    profile: Profile
    directory: pathlib.Path | None


def select_profile(
    component: str,
    requested: str | None = None,
    *,
    root: str | pathlib.Path | None = None,
) -> Selection:
    """The profile to run ``component`` with; fail closed. ``None`` means ``strict_bf16``."""
    if component not in COMPONENTS:
        raise ProfileError(f"unknown component {component!r}; expected one of {COMPONENTS}")
    name = STRICT if requested is None else requested
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}; expected one of {sorted(PROFILES)}")
    prof = PROFILES[name]
    if component not in prof.applies_to:
        raise ProfileError(f"profile {name!r} does not apply to {component!r}")
    directory = None
    if root is not None:
        pub = published_precisions(root, component)
        want = "bf16" if prof.checkpoint == "bf16" else "quantized"
        if not pub[want]:
            raise ProfileBlocked(
                f"{component}: no {want} weights are published under the snapshot root, "
                f"so profile {name!r} is blocked (not downgraded)"
            )
        sub = "bf16" if want == "bf16" else "quantized"
        base = (
            pathlib.Path(root) / "refiner" / component.split("-", 1)[1]
            if component in REFINERS
            else pathlib.Path(root) / component / "backbone"
        )
        directory = base / sub
        got = checkpoint_precision(directory)
        if got != prof.checkpoint:
            raise ProfileError(
                f"{component}: {directory.name} is {got}, profile needs {prof.checkpoint}"
            )
    elif prof.strict and component in REFINERS:
        raise ProfileBlocked(
            f"{component}: BF16 refiner weights are not published; strict is blocked"
        )
    return Selection(component, prof, directory)


def default_for_released(component: str) -> str:
    """The performance profile the released engine runs ``component`` with (never a default)."""
    for name, prof in PROFILES.items():
        if not prof.strict and component in prof.applies_to:
            return name
    raise ProfileError(f"no released profile for {component!r}")


def check_runtime(
    profile: Profile | str,
    *,
    gemm: str = "bf16",
    moe: str = "bf16",
    attention: Iterable[str] = (),
    collectives: str = "exact",
    checkpoint: str = "bf16",
    fallbacks: int = 0,
) -> list[str]:
    """Violations of ``profile`` by a description of what ran; empty means it complies."""
    if isinstance(profile, str) and profile not in PROFILES:
        raise ProfileError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    p = PROFILES[profile] if isinstance(profile, str) else profile
    bad: list[str] = []
    if checkpoint != p.checkpoint:
        bad.append(f"checkpoint precision {checkpoint!r}, profile needs {p.checkpoint!r}")
    if gemm != p.gemm:
        bad.append(f"GEMM backend {gemm!r}, profile needs {p.gemm!r}")
    if moe not in (p.moe, "n/a"):
        bad.append(f"MoE backend {moe!r}, profile needs {p.moe!r}")
    if collectives != p.collectives:
        bad.append(f"collectives {collectives!r}, profile needs {p.collectives!r}")
    for a in sorted(set(attention)):
        if a not in p.attention:
            bad.append(f"attention backend {a!r} is not allowed by {p.name}")
    if p.strict and fallbacks:
        bad.append(f"{fallbacks} fallback(s) to another implementation; strict forbids any")
    return bad


def require(profile: Profile | str, **runtime: object) -> None:
    """:func:`check_runtime` that raises :class:`ProfileError` listing every violation."""
    bad = check_runtime(profile, **runtime)  # type: ignore[arg-type]
    if bad:
        name = profile if isinstance(profile, str) else profile.name
        raise ProfileError(f"{name}: " + "; ".join(bad))


def describe(profiles: Mapping[str, Profile] = PROFILES) -> list[dict[str, object]]:
    """JSON-able table of the profiles (for the gate report and docs)."""
    return [
        {
            "name": p.name,
            "strict": p.strict,
            "checkpoint": p.checkpoint,
            "gemm": p.gemm,
            "moe": p.moe,
            "attention": list(p.attention),
            "collectives": p.collectives,
            "applies_to": list(p.applies_to),
        }
        for p in profiles.values()
    ]
