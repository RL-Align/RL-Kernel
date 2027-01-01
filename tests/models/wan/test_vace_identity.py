# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json

import numpy as np
import pytest

from rl_engine.models.wan import checkpoint_identity as identity
from rl_engine.models.wan import fixture_fingerprint, require_fixture
from rl_engine.models.wan.fixtures import IDENTITY_GRPO, reference_images
from tools.weights import verify_wan_checkpoint as cli

from .helpers import TINY_CONFIG, real_file_bytes, write_tiny_snapshot
from .stub_hub import StubHub

SMALL, LARGE, T2V = "wan2.1-vace-1.3b", "wan2.1-vace-14b", "wan2.1-t2v-1.3b"
SMALL_LIST = list(range(0, 30, 2))
LARGE_LIST = list(range(0, 40, 5))
TINY_VACE = TINY_CONFIG | {"num_layers": 40, "vace_in_channels": 6, "vace_layers": LARGE_LIST}
# From the headers of the released files.
LAYOUT_SHA = {
    SMALL: "1f59df2dd7fee22e52b0b228d2e2692e58f67a9b0d6d7a423409b66ba59c735c",
    LARGE: "42963e00923b1dca6092c73e9ad93f4c5ff2ae2f7da30866317ec3fda6be3701",
}
FINGERPRINT = {
    "vace-recipe": "1784822c64dc5cf1e641e66a253f5db272750ca0d5f9bc719aede50f0966d796",
    "vace-noref": "a2de24eed1563bf228255e3f578ef46c68d46da3f943a80fdd1dfcd957746a25",
    "vace-long": "2b650e3931c51befb7bd0b15ab078076941075214975140e8355e5949d7324d2",
}


def test_pins():
    """The pins are unchanged since they were compared with Hugging Face and GitHub."""
    pins = [identity.load_checkpoint_profile(cid) for cid in (SMALL, LARGE)] + [IDENTITY_GRPO]
    digest = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    assert digest == "0f17cb4019765df8a458adc971d22beab05834c0455fd39d99d31c6181d0d47d"


def test_tool_checks_every_profile():
    manifest = json.loads(identity.MANIFEST_PATH.read_bytes())
    assert sorted(cli.PROFILES) == sorted(manifest["checkpoints"])


@pytest.mark.parametrize(
    "cid, blocks, count", [(SMALL, SMALL_LIST, 1264), (LARGE, LARGE_LIST, 1331)]
)
def test_schema(cid, blocks, count):
    config = identity.load_checkpoint_profile(cid)["config"]
    schema = identity.expected_transformer_schema(config)
    assert config["vace_layers"] == blocks
    assert len(schema) == count
    assert identity.tensor_layout_sha256(schema) == LAYOUT_SHA[cid]
    # Names, shapes and dtypes show only the length of the list.
    other = config | {"vace_layers": list(range(len(blocks)))}
    assert identity.expected_transformer_schema(other) == schema


@pytest.mark.parametrize(
    "blocks",
    [SMALL_LIST, SMALL_LIST[:8], LARGE_LIST[:-1] + [39]],
    ids=["1.3B", "8 of 1.3B", "last"],
)
def test_other_block_list(tmp_path, monkeypatch, blocks):
    """The other list is the only change between the accepted and the rejected call."""
    tiny = write_tiny_snapshot(tmp_path, config=TINY_VACE)
    monkeypatch.setattr(identity, "MANIFEST_PATH", tiny["manifest"])
    profile = identity.verify_snapshot(tiny["root"], "tiny")
    index = json.loads((tiny["root"] / identity.INDEX_PATH).read_bytes())
    headers = {
        f"transformer/{path.name}": identity.read_safetensors_header(path)
        for path in tiny["shards"]
    }
    identity.verify_config_and_weights(profile, TINY_VACE, index, headers)
    config = TINY_VACE | {"vace_layers": blocks}
    with pytest.raises(identity.CheckpointIdentityError, match="config differs"):
        identity.verify_config_and_weights(profile, config, index, headers)
    if len(blocks) != len(LARGE_LIST):
        with pytest.raises(identity.CheckpointIdentityError, match="total_size"):
            identity.verify_config_and_weights(profile | {"config": config}, config, index, headers)


def rename(state):
    state["vace_blocks.8.proj_out.bias"] = state.pop("vace_blocks.7.proj_out.bias")


def to_fp32(state):
    state.update({name: tensor.float() for name, tensor in state.items()})


def to_fp16(state):
    state.update({name: t.half() for name, t in state.items() if name.startswith("vace_")})


def reshape(state):
    state["vace_blocks.0.proj_in.bias"] = state["vace_blocks.0.proj_in.bias"][None]


@pytest.mark.parametrize(
    "change, message",
    [
        (rename, "missing .*vace_blocks.7.proj_out.bias"),
        (to_fp32, "total_size"),
        (to_fp16, "schema differs"),
        (reshape, "schema differs"),
    ],
)
def test_control_tensors(tmp_path, monkeypatch, change, message):
    """A wrong control tensor is rejected even if the manifest pins the file that holds it."""
    tiny = write_tiny_snapshot(tmp_path, config=TINY_VACE, change=change)
    monkeypatch.setattr(identity, "MANIFEST_PATH", tiny["manifest"])
    with pytest.raises(identity.CheckpointIdentityError, match=message):
        identity.verify_snapshot(tiny["root"], "tiny")


def test_cli_without_bf16_pin(tmp_path, monkeypatch, capsys):
    tiny = write_tiny_snapshot(tmp_path, config=TINY_VACE)
    monkeypatch.setattr(identity, "MANIFEST_PATH", tiny["manifest"])
    arguments = ["--root", str(tiny["root"]), "--profile", "tiny"]
    strict = [*arguments, "--require-bf16-digest"]
    for passing in (arguments, strict):
        assert cli.main(passing) == 0
        assert capsys.readouterr().out.endswith(" ok\n")
    del tiny["document"]["checkpoints"]["tiny"]["bf16_sha256"]
    tiny["manifest"].write_text(json.dumps(tiny["document"]))
    assert cli.main(arguments) == 0
    assert capsys.readouterr().out.endswith(" not pinned\n")
    assert cli.main(strict) == 1
    output = capsys.readouterr()
    assert not output.out and output.err.endswith(" is not pinned\n")
    with pytest.raises(SystemExit):
        cli.main(["--remote-metadata", "--require-bf16-digest"])


@pytest.mark.parametrize(
    "old, new, code",
    [
        (b"", b"", 0),
        (b"license: apache-2.0\n", b"license: mit\n", 1),
        (b"license: apache-2.0\n", b"base_license: apache-2.0\n", 1),
        (b"---\nlicense: apache-2.0\n", b"---\n---\nlicense: apache-2.0\n", 1),
        (b"---\nlicense", b"text\n---\nlicense", 1),
        (b"---", b"", 1),
    ],
    ids=["unchanged", "other", "other key", "only in the text", "not at the start", "none"],
)
def test_remote_license(tmp_path, monkeypatch, capsys, old, new, code):
    """The manifest pins each README as it is, so only its license can be wrong."""
    readme = real_file_bytes(T2V, "README.md").replace(old, new)
    document = json.loads(identity.MANIFEST_PATH.read_bytes())
    profile = document["checkpoints"][T2V]
    pin = {"size_bytes": len(readme), "sha256": identity.sha256_hex(readme)}
    profile["files"]["README.md"].update(pin)
    manifest = tmp_path / "checkpoint.json"
    manifest.write_text(json.dumps(document))
    monkeypatch.setattr(identity, "MANIFEST_PATH", manifest)
    monkeypatch.setenv("no_proxy", "*")
    with StubHub(contents={(profile["hf_repo"], "README.md"): readme}) as hub:
        hub.checkpoints = document["checkpoints"]
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata", "--profile", T2V]) == code
    assert ("README.md: license is not Apache-2.0" in capsys.readouterr().err) == bool(code)


def recipe_sigmas(steps, shift):
    """Sigma table of Diffusers 0.35.0, which the recipe requires. v0.43.0 has another one."""
    sigmas = 1.0 - np.linspace(1, 1 / 1000, steps + 1)
    sigmas = np.flip(shift * sigmas / (1 + (shift - 1) * sigmas))[:-1]
    return np.append(sigmas, 0).astype(np.float32).tolist()


@pytest.mark.parametrize(
    "name, images, latent, tokens, steps",
    [
        ("vace-recipe", 2, (11, 30, 52), 4290, (25, 25)),
        ("vace-noref", 0, (9, 30, 52), 3510, (25, 1)),
        ("vace-long", 1, (22, 60, 104), 34320, (10, 10)),
    ],
)
def test_fixtures(name, images, latent, tokens, steps):
    fixture = require_fixture(name, SMALL)
    assert fixture_fingerprint(fixture) == FINGERPRINT[name]
    frames, height, width = (fixture["pixels"][key] for key in ("frames", "height", "width"))
    assert latent == ((frames - 1) // 4 + 1 + images, height // 8, width // 8)
    assert latent == tuple(fixture["latent"][key] for key in ("frames", "height", "width"))
    assert fixture["tokens"] == tokens == latent[0] * (latent[1] // 2) * (latent[2] // 2)
    sampler = fixture["sampler"]
    assert (sampler["num_inference_steps"], sampler["run_steps"]) == steps
    assert sampler["diffusers"] == IDENTITY_GRPO["diffusers"]
    assert sampler["sigmas"] == recipe_sigmas(steps[0], sampler["shift"])
    # The scheduler truncates; rounding gives other timesteps.
    assert sampler["timesteps"] == [int(1000 * sigma) for sigma in sampler["sigmas"][:-1]]
    assert len(reference_images(fixture)) == images
    with pytest.raises(ValueError):
        require_fixture(name, LARGE)


def test_recipe_fixture_uses_the_recipe_settings():
    fixture, settings = require_fixture("vace-recipe", SMALL), IDENTITY_GRPO["settings"]
    assert fixture["pixels"] == {key: settings[key] for key in ("frames", "height", "width")}
    assert fixture["sampler"]["num_inference_steps"] == settings["sample.num_steps"]
    assert fixture["sampler"]["cfg_scale"] == settings["sample.guidance_scale"]
    assert set(fixture["seeds"].values()) == {settings["seed"]}


def test_reference_images():
    fixture = require_fixture("vace-recipe", SMALL)
    first, second = reference_images(fixture)
    assert first.shape == (240, 416, 3) and first.dtype == np.uint8
    assert first[0, -1].tolist()[:2] == [255, 0] and first[-1, 0].tolist()[:2] == [0, 255]
    for other in (second, first[::-1], first[:, ::-1], first[..., ::-1]):
        assert not np.array_equal(first, other)
    digests = fixture["reference_images"]
    for wrong in (digests[::-1], digests[:1], digests * 2, []):
        with pytest.raises(identity.CheckpointIdentityError, match="reference images differ"):
            reference_images(fixture | {"reference_images": wrong})
    # Three rolls of the channels are distinct; a fourth repeats the first image.
    for count, error in ((3, "images differ"), (4, "at most 3 distinct")):
        latent = fixture["latent"] | {"frames": fixture["latent"]["frames"] - 2 + count}
        with pytest.raises(identity.CheckpointIdentityError, match=error):
            reference_images(fixture | {"latent": latent})
