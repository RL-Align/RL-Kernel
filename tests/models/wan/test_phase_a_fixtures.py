# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from rl_engine.models.wan import fixture_fingerprint
from rl_engine.models.wan import fixtures as wan_fixtures
from rl_engine.models.wan import require_fixture

from .helpers import PROFILES, real_json

SAMPLER_13B = {"cfg_scale": 5.0, "num_inference_steps": 10, "shift": 5.0}
SAMPLER_5B = {
    "cfg_scale": 5.0,
    "noise_level": 1.2,
    "num_inference_steps": 10,
    "sde_type": "dance_sde",
    "sde_window_range": [0, 5],
    "sde_window_size": 2,
    "shift": 5.0,
}
EXPECTED = {
    "wan13-short": {
        "checkpoint": "wan2.1-t2v-1.3b",
        "prompt_sha256": "5fefea378cdf1e21887d025e5c46e2a0a025fb86fa3c96b9d4f259665bbe0fea",
        "seeds": {"data": 135201, "rollout": 135201},
        "sampler": SAMPLER_13B,
        "text_tokens": 512,
        "pixels": {"height": 480, "width": 832, "frames": 21},
        "latent": {"channels": 16, "frames": 6, "height": 60, "width": 104},
        "tokens": 9360,
        "fingerprint": "73ea42099c7e88f3466abb55eae9e1b08bb3794b46f0ab92db4f56c4e3710abd",
    },
    "wan13-long": {
        "checkpoint": "wan2.1-t2v-1.3b",
        "prompt_sha256": "9b54444de8500acaa5e2b68ba4fb97509ef8cd6f2bd2c687350c3721e93f5fda",
        "seeds": {"data": 135202, "rollout": 135202},
        "sampler": SAMPLER_13B,
        "text_tokens": 512,
        "pixels": {"height": 480, "width": 832, "frames": 81},
        "latent": {"channels": 16, "frames": 21, "height": 60, "width": 104},
        "tokens": 32760,
        "fingerprint": "b40e690428d66bb115f87f75978b4131bbec3adce28f7985e14a9ed7e53eaf90",
    },
    "wan5-recipe": {
        "checkpoint": "wan2.2-ti2v-5b",
        "prompt_sha256": "0a9434b78ce0ad3a957a36c55a022fed636e319131fd3303eca4ad7b53ab7b6b",
        "seeds": {"data": 42, "rollout": 42},
        "sampler": SAMPLER_5B,
        "text_tokens": 1024,
        "pixels": {"height": 704, "width": 1280, "frames": 9},
        "latent": {"channels": 48, "frames": 3, "height": 44, "width": 80},
        "tokens": 2640,
        "fingerprint": "903ccf5ae71aef32a137371c3865d20f8d1907d6d3ea77154445f053d4500836",
    },
}


def test_fixture_literals_fingerprints_and_binding():
    for fixture_id, expected in EXPECTED.items():
        fixture = require_fixture(fixture_id, expected["checkpoint"])
        assert fixture["fixture_id"] == fixture_id
        assert fixture["checkpoint_id"] == expected["checkpoint"]
        assert fixture["negative_prompt"] == " "
        assert (
            hashlib.sha256(fixture["prompt"].encode("utf-8")).hexdigest()
            == expected["prompt_sha256"]
        )
        assert fixture["seeds"] == expected["seeds"]
        assert fixture["sampler"] == expected["sampler"]
        assert fixture["text_tokens"] == expected["text_tokens"]
        assert fixture["pixels"] == expected["pixels"]
        assert fixture["latent"] == expected["latent"]
        assert fixture["tokens"] == expected["tokens"]
        assert fixture_fingerprint(fixture) == expected["fingerprint"]
        changed = copy.deepcopy(fixture)
        changed["prompt"] += " changed"
        assert fixture_fingerprint(changed) != expected["fingerprint"]
        changed = copy.deepcopy(fixture)
        changed["seeds"]["data"] += 1
        assert fixture_fingerprint(changed) != expected["fingerprint"]


def test_fixture_wrong_model_and_unknown_id_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        require_fixture("wan13-short", "wan2.2-ti2v-5b")
    with pytest.raises(ValueError):
        require_fixture("missing", "wan2.1-t2v-1.3b")
    document = json.loads(wan_fixtures.FIXTURES_PATH.read_text())
    document["fixtures"]["wan13-short"]["checkpoint_id"] = "wan2.2-ti2v-5b"
    path = tmp_path / "phase_a_fixtures.json"
    path.write_text(json.dumps(document))
    monkeypatch.setattr(wan_fixtures, "FIXTURES_PATH", path)
    with pytest.raises(ValueError):
        require_fixture("wan13-short", "wan2.2-ti2v-5b")


def derived_geometry(checkpoint_id):
    vae = real_json(checkpoint_id, "vae/config.json")
    transformer = real_json(checkpoint_id, "transformer/config.json")
    spatial = (2 ** (len(vae["dim_mult"]) - 1)) * vae.get("patch_size", 1)
    temporal = 2 ** sum(1 for item in vae["temperal_downsample"] if item)
    if "scale_factor_spatial" in vae:
        assert vae["scale_factor_spatial"] == spatial
    if "scale_factor_temporal" in vae:
        assert vae["scale_factor_temporal"] == temporal
    return vae["z_dim"], spatial, temporal, transformer


def test_geometry_derived_in_tests_matches_fixtures():
    geometry = {
        "wan2.1-t2v-1.3b": derived_geometry("wan2.1-t2v-1.3b"),
        "wan2.2-ti2v-5b": derived_geometry("wan2.2-ti2v-5b"),
    }
    assert geometry["wan2.1-t2v-1.3b"][:3] == (16, 8, 4)
    assert geometry["wan2.2-ti2v-5b"][:3] == (48, 16, 4)
    for fixture_id, expected in EXPECTED.items():
        cid = expected["checkpoint"]
        z_dim, spatial, temporal, transformer = geometry[cid]
        fixture = require_fixture(fixture_id, cid)
        assert fixture["latent"]["channels"] == z_dim == transformer["in_channels"]
        frames = fixture["pixels"]["frames"]
        assert (frames - 1) % temporal == 0
        assert fixture["latent"]["frames"] == (frames - 1) // temporal + 1
        assert fixture["pixels"]["height"] % spatial == 0
        assert fixture["pixels"]["width"] % spatial == 0
        assert fixture["latent"]["height"] == fixture["pixels"]["height"] // spatial
        assert fixture["latent"]["width"] == fixture["pixels"]["width"] // spatial
        p_t, p_h, p_w = transformer["patch_size"]
        latent = fixture["latent"]
        assert latent["frames"] % p_t == 0
        assert latent["height"] % p_h == 0
        assert latent["width"] % p_w == 0
        assert fixture["tokens"] == (
            latent["frames"] // p_t * (latent["height"] // p_h) * (latent["width"] // p_w)
        )
        assert (latent["frames"], latent["height"], latent["width"]) == {
            "wan13-short": (6, 60, 104),
            "wan13-long": (21, 60, 104),
            "wan5-recipe": (3, 44, 80),
        }[fixture_id]
    assert {cid for cid in geometry} == set(PROFILES)
