# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan Phase A fixture identity, geometry and checkpoint binding (row 01).

The prompt/seed/negative-prompt literals in ``phase_a_fixtures.json`` follow
the design §4.6 proposal and remain gated pending owner confirmation (design
§8 #4/#7); see ``reports/experiments/wan-checkpoint-identity/implementation-report.md``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.models.wan.checkpoint_identity import (
    CheckpointIdentityError,
    CheckpointProfile,
    CheckResult,
    canonical_json_bytes,
    load_checkpoint_profile,
    parse_strict_json_bytes,
    sha256_hex,
)

FIXTURES_PATH = Path(__file__).parent / "phase_a_fixtures.json"

SCHEMA_VERSION = "wan-phase-a-fixtures-v1"
_FIXTURE_IDS = ("wan13-short", "wan13-long", "wan5-recipe")
_FIXTURE_ID_SET = frozenset(_FIXTURE_IDS)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EXPECTED_TEXT_TOKENS = {
    "wan2.1-t2v-1.3b": 512,
    "wan2.2-ti2v-5b": 1024,
}
_EXPECTED_FIXTURE_CHECKPOINT = {
    "wan13-short": "wan2.1-t2v-1.3b",
    "wan13-long": "wan2.1-t2v-1.3b",
    "wan5-recipe": "wan2.2-ti2v-5b",
}


@dataclass(frozen=True)
class VaeGeometry:
    z_dim: int
    latent_spatial_stride: int
    latent_temporal_stride: int


@dataclass(frozen=True)
class PhaseAFixture:
    fixture_id: str
    checkpoint_id: str
    prompt: str
    negative_prompt: str
    seeds: Mapping[str, int]
    pixels: Mapping[str, int]
    latent: Mapping[str, Any]
    tokens: int
    text_tokens: int
    sampler: Mapping[str, Any]


@dataclass(frozen=True)
class PhaseAFixtures:
    fixtures: Mapping[str, PhaseAFixture]
    identity_sha256: str


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CheckpointIdentityError(f"{label}: expected JSON object")
    for key in value:
        if not isinstance(key, str):
            raise CheckpointIdentityError(f"{label}: object key {key!r} is not a string")
    return value


def _require_exact_keys(
    mapping: Mapping[str, Any], expected: frozenset[str], *, label: str
) -> None:
    keys = set(mapping)
    if keys == expected:
        return
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    parts = []
    if missing:
        parts.append(f"missing keys {missing}")
    if extra:
        parts.append(f"unexpected keys {extra}")
    raise CheckpointIdentityError(f"{label}: {'; '.join(parts)}")


def _require_positive_int(value: Any, *, label: str) -> int:
    if not _is_int(value) or value <= 0:
        raise CheckpointIdentityError(f"{label}: expected positive int, got {value!r}")
    return value


def _require_non_negative_int(value: Any, *, label: str) -> int:
    if not _is_int(value) or value < 0:
        raise CheckpointIdentityError(f"{label}: expected non-negative int, got {value!r}")
    return value


def _validate_sampler(fixture_id: str, raw: Any) -> dict[str, Any]:
    sampler = _require_mapping(raw, label=f"{fixture_id}.sampler")
    if fixture_id.startswith("wan13-"):
        expected_keys = _frozenset_of({"num_inference_steps", "shift", "cfg_scale"})
        _require_exact_keys(sampler, expected_keys, label=f"{fixture_id}.sampler")
        _require_positive_int(
            sampler["num_inference_steps"], label=f"{fixture_id}.sampler.num_inference_steps"
        )
        if not _is_number(sampler["shift"]):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.shift: expected int/float, got {sampler['shift']!r}"
            )
        if not _is_number(sampler["cfg_scale"]):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.cfg_scale: expected int/float, got "
                f"{sampler['cfg_scale']!r}"
            )
    else:
        expected_keys = frozenset(
            {
                "num_inference_steps",
                "shift",
                "cfg_scale",
                "sde_type",
                "noise_level",
                "sde_window_size",
                "sde_window_range",
            }
        )
        _require_exact_keys(sampler, expected_keys, label=f"{fixture_id}.sampler")
        _require_positive_int(
            sampler["num_inference_steps"], label=f"{fixture_id}.sampler.num_inference_steps"
        )
        if not _is_number(sampler["shift"]):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.shift: expected int/float, got {sampler['shift']!r}"
            )
        if not _is_number(sampler["cfg_scale"]):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.cfg_scale: expected int/float, got "
                f"{sampler['cfg_scale']!r}"
            )
        if not isinstance(sampler["sde_type"], str) or not sampler["sde_type"].strip():
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.sde_type: expected non-empty string, got "
                f"{sampler['sde_type']!r}"
            )
        if not _is_number(sampler["noise_level"]):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.noise_level: expected int/float, got "
                f"{sampler['noise_level']!r}"
            )
        window_size = _require_positive_int(
            sampler["sde_window_size"], label=f"{fixture_id}.sampler.sde_window_size"
        )
        window_range = sampler["sde_window_range"]
        if (
            not isinstance(window_range, list)
            or len(window_range) != 2
            or any(not _is_int(item) for item in window_range)
        ):
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.sde_window_range: expected [int, int], got "
                f"{window_range!r}"
            )
        start, end = window_range
        if start < 0 or end <= start:
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.sde_window_range: expected half-open [start, end) "
                f"with 0 <= start < end, got {window_range!r}"
            )
        if window_size > end - start:
            raise CheckpointIdentityError(
                f"{fixture_id}.sampler.sde_window_size {window_size} exceeds window range "
                f"length {end - start}"
            )
    return dict(sampler)


def _frozenset_of(values: set[str]) -> frozenset[str]:
    return frozenset(values)


def _validate_fixture_raw(fixture_id: str, raw: Any) -> PhaseAFixture:
    fixture = _require_mapping(raw, label=f"fixture {fixture_id!r}")
    _require_exact_keys(
        fixture,
        frozenset(
            {
                "fixture_id",
                "checkpoint_id",
                "prompt",
                "negative_prompt",
                "seeds",
                "pixels",
                "latent",
                "tokens",
                "text_tokens",
                "sampler",
            }
        ),
        label=f"fixture {fixture_id!r}",
    )
    if fixture["fixture_id"] != fixture_id:
        raise CheckpointIdentityError(
            f"fixtures[{fixture_id!r}].fixture_id must equal map key, got "
            f"{fixture['fixture_id']!r}"
        )
    checkpoint_id = fixture["checkpoint_id"]
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise CheckpointIdentityError(
            f"{fixture_id}.checkpoint_id: expected non-empty string, got {checkpoint_id!r}"
        )
    expected_checkpoint = _EXPECTED_FIXTURE_CHECKPOINT[fixture_id]
    if checkpoint_id != expected_checkpoint:
        raise CheckpointIdentityError(
            f"{fixture_id}.checkpoint_id: expected {expected_checkpoint!r}, got "
            f"{checkpoint_id!r}"
        )
    prompt = fixture["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise CheckpointIdentityError(
            f"{fixture_id}.prompt: expected non-empty non-whitespace UTF-8 string"
        )
    negative_prompt = fixture["negative_prompt"]
    if negative_prompt != " ":
        raise CheckpointIdentityError(
            f"{fixture_id}.negative_prompt: expected exactly one ASCII space, got "
            f"{negative_prompt!r}"
        )
    seeds = _require_mapping(fixture["seeds"], label=f"{fixture_id}.seeds")
    _require_exact_keys(seeds, frozenset({"data", "rollout"}), label=f"{fixture_id}.seeds")
    for key in ("data", "rollout"):
        _require_non_negative_int(seeds[key], label=f"{fixture_id}.seeds.{key}")
    pixels = _require_mapping(fixture["pixels"], label=f"{fixture_id}.pixels")
    _require_exact_keys(
        pixels, frozenset({"height", "width", "frames"}), label=f"{fixture_id}.pixels"
    )
    for key in ("height", "width", "frames"):
        _require_positive_int(pixels[key], label=f"{fixture_id}.pixels.{key}")
    latent = _require_mapping(fixture["latent"], label=f"{fixture_id}.latent")
    _require_exact_keys(
        latent,
        frozenset({"channels", "frames", "height", "width"}),
        label=f"{fixture_id}.latent",
    )
    for key in ("channels", "frames", "height", "width"):
        _require_positive_int(latent[key], label=f"{fixture_id}.latent.{key}")
    tokens = _require_positive_int(fixture["tokens"], label=f"{fixture_id}.tokens")
    text_tokens = _require_positive_int(
        fixture["text_tokens"], label=f"{fixture_id}.text_tokens"
    )
    sampler = _validate_sampler(fixture_id, fixture["sampler"])
    return PhaseAFixture(
        fixture_id=fixture_id,
        checkpoint_id=checkpoint_id,
        prompt=prompt,
        negative_prompt=negative_prompt,
        seeds={"data": seeds["data"], "rollout": seeds["rollout"]},
        pixels={
            "height": pixels["height"],
            "width": pixels["width"],
            "frames": pixels["frames"],
        },
        latent={
            "channels": latent["channels"],
            "frames": latent["frames"],
            "height": latent["height"],
            "width": latent["width"],
        },
        tokens=tokens,
        text_tokens=text_tokens,
        sampler=sampler,
    )


def _fixture_to_dict(fixture: PhaseAFixture) -> dict[str, Any]:
    return {
        "fixture_id": fixture.fixture_id,
        "checkpoint_id": fixture.checkpoint_id,
        "prompt": fixture.prompt,
        "negative_prompt": fixture.negative_prompt,
        "seeds": {
            "data": fixture.seeds["data"],
            "rollout": fixture.seeds["rollout"],
        },
        "pixels": {
            "height": fixture.pixels["height"],
            "width": fixture.pixels["width"],
            "frames": fixture.pixels["frames"],
        },
        "latent": {
            "channels": fixture.latent["channels"],
            "frames": fixture.latent["frames"],
            "height": fixture.latent["height"],
            "width": fixture.latent["width"],
        },
        "tokens": fixture.tokens,
        "text_tokens": fixture.text_tokens,
        "sampler": _validate_sampler(fixture.fixture_id, fixture.sampler),
    }


def fixture_fingerprint(fixture: PhaseAFixture) -> str:
    return sha256_hex(canonical_json_bytes(_fixture_to_dict(fixture)))


def load_phase_a_fixtures() -> PhaseAFixtures:
    try:
        data = FIXTURES_PATH.read_bytes()
    except OSError as exc:
        raise CheckpointIdentityError(
            f"failed to read phase_a_fixtures.json at {FIXTURES_PATH}: {exc}"
        ) from exc
    document = parse_strict_json_bytes(data, label="phase_a_fixtures.json")
    document = _require_mapping(document, label="phase_a_fixtures.json")
    _require_exact_keys(
        document,
        frozenset({"schema_version", "fixture_identity_sha256", "fixtures"}),
        label="phase_a_fixtures.json",
    )
    if document["schema_version"] != SCHEMA_VERSION:
        raise CheckpointIdentityError(
            f"phase_a_fixtures.json schema_version expected {SCHEMA_VERSION!r}, got "
            f"{document['schema_version']!r}"
        )
    stored_identity = document["fixture_identity_sha256"]
    if not isinstance(stored_identity, str) or not _HEX64.fullmatch(stored_identity):
        raise CheckpointIdentityError(
            "phase_a_fixtures.json fixture_identity_sha256 must be 64 lowercase hex characters"
        )
    raw_fixtures = _require_mapping(
        document["fixtures"], label="phase_a_fixtures.json fixtures"
    )
    if set(raw_fixtures) != _FIXTURE_ID_SET:
        raise CheckpointIdentityError(
            f"phase_a_fixtures.json fixtures expected keys {list(_FIXTURE_IDS)}, got "
            f"{sorted(raw_fixtures)}"
        )
    fixtures: dict[str, PhaseAFixture] = {}
    for fixture_id in _FIXTURE_IDS:
        fixtures[fixture_id] = _validate_fixture_raw(fixture_id, raw_fixtures[fixture_id])
    expected_identity = sha256_hex(
        canonical_json_bytes(
            {
                "schema_version": document["schema_version"],
                "fixtures": raw_fixtures,
            }
        )
    )
    if stored_identity != expected_identity:
        raise CheckpointIdentityError(
            "phase_a_fixtures.json fixture_identity_sha256 mismatch: expected "
            f"{expected_identity}, got {stored_identity}"
        )
    return PhaseAFixtures(fixtures=fixtures, identity_sha256=stored_identity)


def require_fixture(fixture_id: str, checkpoint_id: str) -> PhaseAFixture:
    fixtures = load_phase_a_fixtures()
    if fixture_id not in fixtures.fixtures:
        raise CheckpointIdentityError(f"unknown Phase A fixture {fixture_id!r}")
    fixture = fixtures.fixtures[fixture_id]
    if fixture.checkpoint_id != checkpoint_id:
        raise CheckpointIdentityError(
            f"fixture {fixture_id!r} requires checkpoint {fixture.checkpoint_id!r}, got "
            f"{checkpoint_id!r}"
        )
    load_checkpoint_profile(checkpoint_id)
    return fixture


def derive_vae_geometry(vae_config: Mapping[str, Any]) -> VaeGeometry:
    cfg = _require_mapping(vae_config, label="vae config")
    if "z_dim" not in cfg:
        raise CheckpointIdentityError("vae config missing z_dim")
    z_dim = _require_positive_int(cfg["z_dim"], label="vae config z_dim")
    if "dim_mult" not in cfg:
        raise CheckpointIdentityError("vae config missing dim_mult")
    dim_mult = cfg["dim_mult"]
    if (
        not isinstance(dim_mult, list)
        or not dim_mult
        or any(not _is_int(item) or item <= 0 for item in dim_mult)
    ):
        raise CheckpointIdentityError(
            f"vae config dim_mult must be a non-empty list of positive ints, got {dim_mult!r}"
        )
    if "temperal_downsample" not in cfg:
        raise CheckpointIdentityError("vae config missing temperal_downsample")
    temperal = cfg["temperal_downsample"]
    if not isinstance(temperal, list) or not temperal or any(
        not isinstance(item, bool) for item in temperal
    ):
        raise CheckpointIdentityError(
            "vae config temperal_downsample must be a non-empty list of bools, got "
            f"{temperal!r}"
        )
    patch_size = cfg.get("patch_size")
    if patch_size is not None:
        _require_positive_int(patch_size, label="vae config patch_size")
    patch_factor = patch_size if patch_size is not None else 1
    derived_spatial = (2 ** (len(dim_mult) - 1)) * patch_factor
    derived_temporal = 2 ** sum(1 for item in temperal if item)
    if "scale_factor_spatial" in cfg:
        explicit_spatial = _require_positive_int(
            cfg["scale_factor_spatial"], label="vae config scale_factor_spatial"
        )
        if explicit_spatial != derived_spatial:
            raise CheckpointIdentityError(
                "vae config scale_factor_spatial mismatch: explicit "
                f"{explicit_spatial} != derived {derived_spatial} "
                f"(2^(len(dim_mult)-1) * patch_size)"
            )
        spatial = explicit_spatial
    else:
        spatial = 2 ** (len(dim_mult) - 1)
    if "scale_factor_temporal" in cfg:
        explicit_temporal = _require_positive_int(
            cfg["scale_factor_temporal"], label="vae config scale_factor_temporal"
        )
        if explicit_temporal != derived_temporal:
            raise CheckpointIdentityError(
                "vae config scale_factor_temporal mismatch: explicit "
                f"{explicit_temporal} != derived {derived_temporal} "
                "(2^sum(temperal_downsample))"
            )
        temporal = explicit_temporal
    else:
        temporal = derived_temporal
    return VaeGeometry(
        z_dim=z_dim,
        latent_spatial_stride=spatial,
        latent_temporal_stride=temporal,
    )


def _profile_geometry(profile: CheckpointProfile) -> tuple[int, int, int, Mapping[str, Any]]:
    vae_raw = profile.config_fingerprint["vae"]["raw_fields"]
    vae_derived = profile.config_fingerprint["vae"]["derived"]
    transformer_raw = profile.config_fingerprint["transformer"]["raw_fields"]
    return (
        vae_raw["z_dim"],
        vae_derived["latent_spatial_stride"],
        vae_derived["latent_temporal_stride"],
        transformer_raw,
    )


def validate_fixture_geometry(
    fixture: PhaseAFixture,
    profile: CheckpointProfile,
    *,
    vae_config: Mapping[str, Any] | None = None,
    require_vae_config: bool = False,
) -> list[CheckResult]:
    if not isinstance(fixture, PhaseAFixture):
        raise CheckpointIdentityError("fixture must be PhaseAFixture")
    if fixture.checkpoint_id != profile.checkpoint_id:
        raise CheckpointIdentityError(
            f"fixture {fixture.fixture_id!r} expects checkpoint {fixture.checkpoint_id!r}, "
            f"not {profile.checkpoint_id!r}"
        )
    checks: list[CheckResult] = []
    prefix = f"fixture.{fixture.fixture_id}"
    z_dim, spatial_stride, temporal_stride, transformer_raw = _profile_geometry(profile)
    profile_geom = {
        "z_dim": z_dim,
        "latent_spatial_stride": spatial_stride,
        "latent_temporal_stride": temporal_stride,
    }
    if vae_config is not None:
        derived = derive_vae_geometry(vae_config)
        actual_geom = {
            "z_dim": derived.z_dim,
            "latent_spatial_stride": derived.latent_spatial_stride,
            "latent_temporal_stride": derived.latent_temporal_stride,
        }
        matched = actual_geom == profile_geom
        checks.append(
            CheckResult(
                f"{prefix}.config_geometry",
                "passed" if matched else "failed",
                profile_geom,
                actual_geom,
                "derived from vae/config.json",
            )
        )
    elif require_vae_config:
        raise CheckpointIdentityError(
            f"fixture {fixture.fixture_id!r} requires vae/config.json for geometry derivation"
        )
    else:
        checks.append(
            CheckResult(
                f"{prefix}.config_geometry",
                "skipped",
                profile_geom,
                None,
                "vae/config.json unavailable in transformer scope; using profile pin",
            )
        )

    frames = fixture.pixels["frames"]
    latent_frames = fixture.latent["frames"]
    temporal_ok = (frames - 1) % temporal_stride == 0 and latent_frames == (
        (frames - 1) // temporal_stride + 1
    )
    expected_temporal = {"latent_frames": (frames - 1) // temporal_stride + 1}
    checks.append(
        CheckResult(
            f"{prefix}.temporal",
            "passed" if temporal_ok else "failed",
            expected_temporal,
            {
                "frames": frames,
                "latent_frames": latent_frames,
                "stride": temporal_stride,
            },
        )
    )

    height = fixture.pixels["height"]
    width = fixture.pixels["width"]
    latent_height = fixture.latent["height"]
    latent_width = fixture.latent["width"]
    spatial_ok = (
        height % spatial_stride == 0
        and width % spatial_stride == 0
        and latent_height == height // spatial_stride
        and latent_width == width // spatial_stride
    )
    checks.append(
        CheckResult(
            f"{prefix}.spatial",
            "passed" if spatial_ok else "failed",
            {
                "latent_height": height // spatial_stride,
                "latent_width": width // spatial_stride,
            },
            {
                "height": height,
                "width": width,
                "latent_height": latent_height,
                "latent_width": latent_width,
                "spatial_stride": spatial_stride,
            },
        )
    )

    channels_ok = (
        fixture.latent["channels"]
        == transformer_raw["in_channels"]
        == z_dim
    )
    checks.append(
        CheckResult(
            f"{prefix}.channels",
            "passed" if channels_ok else "failed",
            {
                "vae_z_dim": z_dim,
                "transformer_in_channels": transformer_raw["in_channels"],
            },
            {"latent_channels": fixture.latent["channels"]},
        )
    )

    patch_size = transformer_raw["patch_size"]
    p_t, p_h, p_w = patch_size
    patch_ok = (
        latent_frames % p_t == 0
        and latent_height % p_h == 0
        and latent_width % p_w == 0
    )
    ppf = latent_frames // p_t if patch_ok else None
    pph = latent_height // p_h if patch_ok else None
    ppw = latent_width // p_w if patch_ok else None
    tokens_ok = patch_ok and fixture.tokens == ppf * pph * ppw
    checks.append(
        CheckResult(
            f"{prefix}.tokens",
            "passed" if tokens_ok else "failed",
            (ppf * pph * ppw) if patch_ok else "divisible latent grid",
            {
                "latent_frames": latent_frames,
                "latent_height": latent_height,
                "latent_width": latent_width,
                "patch_size": patch_size,
                "tokens": fixture.tokens,
            },
        )
    )
    rope_max = transformer_raw["rope_max_seq_len"]
    axes_ok = patch_ok and max(ppf, pph, ppw) <= rope_max
    checks.append(
        CheckResult(
            f"{prefix}.axes",
            "passed" if axes_ok else "failed",
            {"max": rope_max},
            {"ppf": ppf, "pph": pph, "ppw": ppw},
        )
    )
    expected_text = _EXPECTED_TEXT_TOKENS[profile.checkpoint_id]
    checks.append(
        CheckResult(
            f"{prefix}.text_tokens",
            "passed" if fixture.text_tokens == expected_text else "failed",
            expected_text,
            fixture.text_tokens,
        )
    )
    return checks


def fixture_checks(
    profile: CheckpointProfile,
    *,
    vae_config: Mapping[str, Any] | None = None,
    require_vae_config: bool = False,
) -> list[CheckResult]:
    """Validate all three fixtures and their checkpoint bindings for a report."""

    try:
        loaded = load_phase_a_fixtures()
    except CheckpointIdentityError as exc:
        return [
            CheckResult(
                "fixtures.load",
                "failed",
                "valid phase_a_fixtures.json",
                str(exc),
            )
        ]
    checks: list[CheckResult] = []
    recomputed = sha256_hex(
        canonical_json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                "fixtures": {
                    fixture_id: _fixture_to_dict(fixture)
                    for fixture_id, fixture in loaded.fixtures.items()
                },
            }
        )
    )
    checks.append(
        CheckResult(
            "fixtures.identity_sha256",
            "passed" if recomputed == loaded.identity_sha256 else "failed",
            loaded.identity_sha256,
            recomputed,
        )
    )
    profiles: dict[str, CheckpointProfile] = {profile.checkpoint_id: profile}
    for fixture_id in _FIXTURE_IDS:
        fixture = loaded.fixtures[fixture_id]
        try:
            fixture_profile = profiles.get(fixture.checkpoint_id)
            if fixture_profile is None:
                fixture_profile = load_checkpoint_profile(fixture.checkpoint_id)
                profiles[fixture.checkpoint_id] = fixture_profile
        except CheckpointIdentityError as exc:
            checks.append(
                CheckResult(
                    f"fixtures.{fixture_id}.checkpoint_binding",
                    "failed",
                    "known checkpoint_id",
                    str(exc),
                )
            )
            continue
        uses_target = fixture_profile.checkpoint_id == profile.checkpoint_id
        try:
            geometry_checks = validate_fixture_geometry(
                fixture,
                fixture_profile,
                vae_config=vae_config if uses_target else None,
                require_vae_config=require_vae_config if uses_target else False,
            )
        except CheckpointIdentityError as exc:
            checks.append(
                CheckResult(
                    f"fixtures.{fixture_id}.validation",
                    "failed",
                    "valid fixture geometry",
                    str(exc),
                )
            )
            continue
        for item in geometry_checks:
            name = item.name
            if name.startswith("fixture."):
                name = "fixtures." + name[len("fixture.") :]
            checks.append(
                CheckResult(
                    name=name,
                    status=item.status,
                    expected=item.expected,
                    actual=item.actual,
                    detail=item.detail,
                )
            )
    return checks
