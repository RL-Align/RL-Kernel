# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

import pytest

from rl_engine.models.wan import checkpoint_identity as identity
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
    assert cli.main(arguments) == 0
    assert capsys.readouterr().out.endswith(" ok\n")
    del tiny["document"]["checkpoints"]["tiny"]["bf16_sha256"]
    tiny["manifest"].write_text(json.dumps(tiny["document"]))
    assert cli.main(arguments) == 0
    assert capsys.readouterr().out.endswith(" not pinned\n")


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
