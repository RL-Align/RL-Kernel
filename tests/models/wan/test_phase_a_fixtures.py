# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.models.wan import (
    CheckpointIdentityError,
    PhaseAFixture,
    PhaseAFixtures,
    derive_vae_geometry,
    fixture_fingerprint,
    load_checkpoint_profile,
    load_phase_a_fixtures,
    require_fixture,
    validate_fixture_geometry,
)
from rl_engine.models.wan import fixtures as wan_fixtures

from .helpers import real_json

GOLDEN_FIXTURE_IDENTITY = "664c14e0ea27378754c2319d8706b8f3f642a454a8c7388d0e9a7852bc43e033"
GOLDEN_FINGERPRINTS = {
    "wan13-short": "73ea42099c7e88f3466abb55eae9e1b08bb3794b46f0ab92db4f56c4e3710abd",
    "wan13-long": "b40e690428d66bb115f87f75978b4131bbec3adce28f7985e14a9ed7e53eaf90",
    "wan5-recipe": "903ccf5ae71aef32a137371c3865d20f8d1907d6d3ea77154445f053d4500836",
}
CONFIRMED = os.environ.get("WAN_FIXTURE_LITERALS_CONFIRMED") == "1"
REAL_FIXTURES_PATH = wan_fixtures.FIXTURES_PATH


def raw_fixture_document() -> dict:
    data = REAL_FIXTURES_PATH.read_bytes()
    return json.loads(data.decode("utf-8"))


def canonical_identity(document: dict) -> str:
    body = {
        "schema_version": document["schema_version"],
        "fixtures": document["fixtures"],
    }
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def install_document(tmp_path: Path, monkeypatch, document: dict, *, update_identity: bool) -> None:
    if update_identity:
        document["fixture_identity_sha256"] = canonical_identity(document)
    path = tmp_path / "phase_a_fixtures.json"
    path.write_text(json.dumps(document, sort_keys=True) + "\n")
    monkeypatch.setattr(wan_fixtures, "FIXTURES_PATH", path)


def test_load_phase_a_fixtures_and_identity_matches_stored():
    loaded = load_phase_a_fixtures()
    assert isinstance(loaded, PhaseAFixtures)
    assert set(loaded.fixtures) == {"wan13-short", "wan13-long", "wan5-recipe"}
    assert len(loaded.identity_sha256) == 64
    assert canonical_identity(raw_fixture_document()) == loaded.identity_sha256
    for fixture_id, fixture in loaded.fixtures.items():
        assert isinstance(fixture, PhaseAFixture)
        assert fixture.fixture_id == fixture_id
        assert fixture.negative_prompt == " "


@pytest.mark.skipif(
    not CONFIRMED,
    reason=(
        "fixture prompt/seed/negative literals pending owner confirmation "
        "(design §8 #4/#7); set WAN_FIXTURE_LITERALS_CONFIRMED=1 after freeze"
    ),
)
def test_fixture_identity_and_fingerprints_golden_proposed():
    loaded = load_phase_a_fixtures()
    assert loaded.identity_sha256 == GOLDEN_FIXTURE_IDENTITY
    for fixture_id, expected in GOLDEN_FINGERPRINTS.items():
        assert fixture_fingerprint(loaded.fixtures[fixture_id]) == expected


def test_fixture_identity_tamper_rejected(tmp_path, monkeypatch):
    base = load_phase_a_fixtures()
    base_identity = base.identity_sha256
    base_fingerprint = fixture_fingerprint(base.fixtures["wan13-short"])
    document = raw_fixture_document()
    document["fixtures"]["wan13-short"]["prompt"] = "Changed prompt."
    install_document(tmp_path, monkeypatch, document, update_identity=False)
    with pytest.raises(CheckpointIdentityError, match="fixture_identity_sha256 mismatch"):
        load_phase_a_fixtures()

    document = raw_fixture_document()
    document["fixtures"]["wan13-short"]["prompt"] = "Changed prompt."
    install_document(tmp_path, monkeypatch, document, update_identity=True)
    loaded = load_phase_a_fixtures()
    assert loaded.identity_sha256 != base_identity
    assert fixture_fingerprint(loaded.fixtures["wan13-short"]) != base_fingerprint


@pytest.mark.parametrize(
    "field",
    ["prompt", "negative_prompt", "seeds", "sampler", "pixels", "latent", "tokens"],
)
def test_tampering_any_fixture_field_is_detected(tmp_path, monkeypatch, field):
    document = raw_fixture_document()
    fixture = document["fixtures"]["wan13-short"]
    if field == "prompt":
        fixture["prompt"] = "A different prompt."
    elif field == "negative_prompt":
        fixture["negative_prompt"] = "  "
    elif field == "seeds":
        fixture["seeds"]["data"] = 1
    elif field == "sampler":
        fixture["sampler"]["shift"] = 4.0
    elif field == "pixels":
        fixture["pixels"]["height"] = 832
    elif field == "latent":
        fixture["latent"]["height"] = 104
    elif field == "tokens":
        fixture["tokens"] = 9361
    install_document(tmp_path, monkeypatch, document, update_identity=False)
    with pytest.raises(CheckpointIdentityError):
        load_phase_a_fixtures()


def test_fixture_exact_schema_key_sets_and_types(tmp_path, monkeypatch):
    def failure(mutator, *, update_identity=True) -> str:
        document = raw_fixture_document()
        mutator(document)
        install_document(tmp_path, monkeypatch, document, update_identity=update_identity)
        with pytest.raises(CheckpointIdentityError) as excinfo:
            load_phase_a_fixtures()
        return str(excinfo.value)

    assert "unexpected keys" in failure(lambda d: d.__setitem__("extra", 1))
    assert "fixtures expected keys" in failure(
        lambda d: d["fixtures"].pop("wan5-recipe")
    )
    assert "must equal map key" in failure(
        lambda d: d["fixtures"]["wan13-short"].__setitem__("fixture_id", "other")
    )
    assert "unexpected keys" in failure(
        lambda d: d["fixtures"]["wan13-short"]["latent"].__setitem__("dtype", "float32")
    )
    assert "unexpected keys" in failure(
        lambda d: d["fixtures"]["wan13-short"]["sampler"].__setitem__("sde_type", "dance_sde")
    )
    assert "missing keys" in failure(
        lambda d: d["fixtures"]["wan5-recipe"]["sampler"].pop("sde_window_size")
    )
    assert "expected 'wan2.1-t2v-1.3b'" in failure(
        lambda d: d["fixtures"]["wan13-short"].__setitem__(
            "checkpoint_id", "wan2.2-ti2v-5b"
        )
    )
    assert "non-whitespace" in failure(
        lambda d: d["fixtures"]["wan13-short"].__setitem__("prompt", "   ")
    )
    assert "one ASCII space" in failure(
        lambda d: d["fixtures"]["wan13-short"].__setitem__("negative_prompt", "")
    )
    assert "positive int" in failure(
        lambda d: d["fixtures"]["wan13-short"].__setitem__("tokens", True)
    )
    assert "non-negative int" in failure(
        lambda d: d["fixtures"]["wan13-short"]["seeds"].__setitem__("data", True)
    )
    assert "positive int" in failure(
        lambda d: d["fixtures"]["wan13-short"]["pixels"].__setitem__("frames", False)
    )
    assert "positive int" in failure(
        lambda d: d["fixtures"]["wan13-short"]["latent"].__setitem__("channels", 0)
    )
    assert "expected [int, int]" in failure(
        lambda d: d["fixtures"]["wan5-recipe"]["sampler"].__setitem__(
            "sde_window_range", "[0,5]"
        )
    )
    assert "half-open" in failure(
        lambda d: d["fixtures"]["wan5-recipe"]["sampler"].__setitem__("sde_window_range", [5, 5])
    )
    assert "exceeds window range" in failure(
        lambda d: d["fixtures"]["wan5-recipe"]["sampler"].__setitem__("sde_window_size", 6)
    )
    assert "int/float" in failure(
        lambda d: d["fixtures"]["wan13-short"]["sampler"].__setitem__("shift", "5")
    )
    assert "schema_version" in failure(
        lambda d: d.__setitem__("schema_version", "wan-phase-a-fixtures-v2")
    )


def test_require_fixture_rejects_checkpoint_mismatch():
    fixture = require_fixture("wan5-recipe", "wan2.2-ti2v-5b")
    assert fixture.fixture_id == "wan5-recipe"
    with pytest.raises(CheckpointIdentityError, match="requires checkpoint"):
        require_fixture("wan5-recipe", "wan2.1-t2v-1.3b")
    with pytest.raises(CheckpointIdentityError, match="unknown Phase A fixture"):
        require_fixture("missing", "wan2.1-t2v-1.3b")


def test_derive_vae_geometry_real_configs_and_errors():
    vae_13 = real_json("wan2.1-t2v-1.3b", "vae/config.json")
    vae_5 = real_json("wan2.2-ti2v-5b", "vae/config.json")
    geom_13 = derive_vae_geometry(vae_13)
    geom_5 = derive_vae_geometry(vae_5)
    assert (geom_13.z_dim, geom_13.latent_spatial_stride, geom_13.latent_temporal_stride) == (
        16,
        8,
        4,
    )
    assert (geom_5.z_dim, geom_5.latent_spatial_stride, geom_5.latent_temporal_stride) == (
        48,
        16,
        4,
    )

    def expect_error(config: dict, match: str) -> None:
        with pytest.raises(CheckpointIdentityError, match=match):
            derive_vae_geometry(config)

    missing = dict(vae_13)
    missing.pop("z_dim")
    expect_error(missing, "missing z_dim")
    missing = dict(vae_13)
    missing.pop("dim_mult")
    expect_error(missing, "missing dim_mult")
    missing = dict(vae_13)
    missing.pop("temperal_downsample")
    expect_error(missing, "missing temperal_downsample")
    bad = dict(vae_13)
    bad["z_dim"] = True
    expect_error(bad, "z_dim")
    bad = dict(vae_13)
    bad["dim_mult"] = [1, 0, 4, 4]
    expect_error(bad, "dim_mult")
    bad = dict(vae_13)
    bad["temperal_downsample"] = [0, 1, 1]
    expect_error(bad, "list of bools")
    bad = dict(vae_5)
    bad["scale_factor_spatial"] = 8
    expect_error(bad, "scale_factor_spatial mismatch")
    bad = dict(vae_5)
    bad["scale_factor_temporal"] = 8
    expect_error(bad, "scale_factor_temporal mismatch")
    bad = dict(vae_5)
    bad["patch_size"] = True
    expect_error(bad, "patch_size")


def _replace_fixture(fixture: PhaseAFixture, **overrides) -> PhaseAFixture:
    updates = {}
    for key, value in overrides.items():
        if key in ("pixels", "latent", "seeds", "sampler"):
            merged = dict(getattr(fixture, key))
            merged.update(value)
            updates[key] = merged
        else:
            updates[key] = value
    return replace(fixture, **updates)


def test_fixture_geometry_all_three_with_and_without_vae_config():
    loaded = load_phase_a_fixtures()
    for fixture_id, fixture in loaded.fixtures.items():
        profile = load_checkpoint_profile(fixture.checkpoint_id)
        vae_config = real_json(fixture.checkpoint_id, "vae/config.json")
        checks_with = validate_fixture_geometry(
            fixture, profile, vae_config=vae_config, require_vae_config=True
        )
        assert all(check.status == "passed" for check in checks_with), fixture_id
        by_name = {check.name: check for check in checks_with}
        assert by_name[f"fixture.{fixture_id}.config_geometry"].status == "passed"
        checks_without = validate_fixture_geometry(fixture, profile)
        assert checks_without[0].status == "skipped"
        assert all(check.status == "passed" for check in checks_without[1:])
        with pytest.raises(CheckpointIdentityError, match="requires vae/config.json"):
            validate_fixture_geometry(fixture, profile, require_vae_config=True)


def test_fixture_geometry_rejects_hw_swap_and_other_mutations():
    loaded = load_phase_a_fixtures()
    short = loaded.fixtures["wan13-short"]
    profile = load_checkpoint_profile("wan2.1-t2v-1.3b")
    # Swapping only pixels keeps the token count 9360, so token-only checks miss it.
    swapped_pixels = _replace_fixture(short, pixels={"height": 832, "width": 480})
    checks = {check.name: check for check in validate_fixture_geometry(swapped_pixels, profile)}
    assert checks["fixture.wan13-short.spatial"].status == "failed"
    assert checks["fixture.wan13-short.tokens"].status == "passed"
    swapped_latent = _replace_fixture(short, latent={"height": 104, "width": 60})
    checks = {check.name: check for check in validate_fixture_geometry(swapped_latent, profile)}
    assert checks["fixture.wan13-short.spatial"].status == "failed"
    assert checks["fixture.wan13-short.tokens"].status == "passed"

    five = loaded.fixtures["wan5-recipe"]
    profile_5 = load_checkpoint_profile("wan2.2-ti2v-5b")
    eight_frames = _replace_fixture(
        five, pixels={"frames": 8}, latent={"frames": 2}
    )
    checks = {
        check.name: check
        for check in validate_fixture_geometry(
            eight_frames, profile_5, vae_config=real_json("wan2.2-ti2v-5b", "vae/config.json")
        )
    }
    assert checks["fixture.wan5-recipe.temporal"].status == "failed"
    assert checks["fixture.wan5-recipe.config_geometry"].status == "passed"

    wrong_channels = _replace_fixture(five, latent={"channels": 16})
    checks = {
        check.name: check
        for check in validate_fixture_geometry(wrong_channels, profile_5)
    }
    assert checks["fixture.wan5-recipe.channels"].status == "failed"

    wrong_text = _replace_fixture(five, text_tokens=512)
    checks = {
        check.name: check
        for check in validate_fixture_geometry(wrong_text, profile_5)
    }
    assert checks["fixture.wan5-recipe.text_tokens"].status == "failed"

    long_axes = _replace_fixture(
        short,
        pixels={"frames": 4097},
        latent={"frames": 1025},
        tokens=1025 * 30 * 52,
    )
    checks = {
        check.name: check
        for check in validate_fixture_geometry(long_axes, profile)
    }
    assert checks["fixture.wan13-short.axes"].status == "failed"
    assert checks["fixture.wan13-short.tokens"].status == "passed"

    # A 5B VAE config paired with a 1.3B fixture produces a failed config_geometry check.
    checks = {
        check.name: check
        for check in validate_fixture_geometry(
            short, profile, vae_config=real_json("wan2.2-ti2v-5b", "vae/config.json")
        )
    }
    assert checks["fixture.wan13-short.config_geometry"].status == "failed"

    with pytest.raises(CheckpointIdentityError, match="expects checkpoint"):
        validate_fixture_geometry(five, profile)
