# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. Set ``COSMOS3_EDGE`` to a download of the pinned revision to check it as well."""

import hashlib
import json
import math
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save, save_file

from rl_engine.models.cosmos3.checkpoint_identity import (
    EDGE_T2I,
    RELEASE,
    parameter_dtype,
    tensor_shapes,
    verify_headers,
    verify_snapshot,
    weights_digest,
)

pytestmark = pytest.mark.unit
EDGE = {
    "action_dim": 64,
    "head_dim": 128,
    "hidden_size": 2048,
    "intermediate_size": 9216,
    "num_attention_heads": 16,
    "num_embodiment_domains": 32,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "patch_latent_dim": 192,
    "vocab_size": 131072,
}
# The fields in which Cosmos3-Nano at 2cb71cf6 differs.
NANO = {
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "vocab_size": 151936,
}
SMALL = dict(zip(EDGE, (2, 4, 6, 10, 3, 3, 2, 1, 5, 7)))
EXPECTED_BIAS = ("proj_in.bias", ("BF16", (6,)))


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The file pins are those of Hugging Face, and both files are as generated."""
    assert (
        json_digest(RELEASE) == "9060e42e41946b6cfe626915a6ab4d0f69138135b5b6b733467ee65062990090"
    )
    assert (
        json_digest(EDGE_T2I) == "f97de1be029379a06f4c3ad2156955d89f6bdf4f177c5fb2a7bcb10f34a0f4c8"
    )


def test_tensor_shapes():
    """The digest is that of the names and shapes in the headers of the pinned transformer files."""
    shapes = tensor_shapes(EDGE)
    assert json_digest(shapes) == "c5a2aa89863291d85768bc656073863ed3187274bea1385e2dc831a3a419aea9"
    assert {name for names in RELEASE["unused_heads"].values() for name in names} < shapes.keys()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A small release with two transformer shards."""
    weights = {
        name: torch.zeros(shape, dtype=torch.bfloat16)
        for name, shape in tensor_shapes(SMALL).items()
    }
    second = ("norm.weight", "proj_in.bias")
    (tmp_path / "transformer").mkdir()
    contents = {
        "transformer/config.json": json.dumps(SMALL).encode(),
        "transformer/2.safetensors": save({name: weights.pop(name) for name in second}),
        "transformer/1.safetensors": save(weights),
        "vae.safetensors": b"0123",
    }
    files = {}
    for path, content in contents.items():
        (tmp_path / path).write_bytes(content)
        files[path] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASE, "files", files)
    verify_snapshot(tmp_path)
    return tmp_path


def test_nano_config(root):
    """The sizes of Nano do not fit the small release. No file is hashed."""
    (root / "transformer/config.json").write_text(json.dumps(SMALL | NANO))
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    missing, unexpected = (
        [
            ("action_modality_embed", ("BF16", (width,))),
            ("action_proj_in.bias.weight", ("BF16", (3, width))),
            ("action_proj_in.fc.weight", ("BF16", (3, 2 * width))),
        ]
        for width in (4096, 6)
    )
    assert str(error.value) == f"transformer: missing {missing}, unexpected {unexpected}"


@pytest.mark.parametrize("field", EDGE)
def test_config_fields(root, field):
    """Every size that the shapes depend on is compared."""
    (root / "transformer/config.json").write_text(json.dumps(SMALL | {field: SMALL[field] + 1}))
    with pytest.raises(ValueError, match="^transformer: missing "):
        verify_headers(root)


@pytest.mark.parametrize(
    "tensors, missing, unexpected",
    [
        ({"proj_in.bias": None}, [EXPECTED_BIAS], []),
        ({"proj_in.bias": torch.zeros(6)}, [EXPECTED_BIAS], [("proj_in.bias", ("F32", (6,)))]),
        (
            {"sound.weight": torch.zeros(6, dtype=torch.bfloat16)},
            [],
            [("sound.weight", ("BF16", (6,)))],
        ),
    ],
    ids=["missing", "dtype", "extra"],
)
def test_wrong_header(root, tensors, missing, unexpected):
    path = root / "transformer/2.safetensors"
    tensors = load_file(path) | tensors
    save_file({name: x for name, x in tensors.items() if x is not None}, path)
    with pytest.raises(ValueError) as error:
        verify_headers(root)
    assert str(error.value) == f"transformer: missing {missing}, unexpected {unexpected}"


@pytest.mark.parametrize(
    "path, offset",
    [("transformer/1.safetensors", 1), ("transformer/config.json", 1), ("vae.safetensors", -1)],
)
def test_wrong_file(root, path, offset):
    """Every file is checked, with or without a header, by size and by content."""
    content, pin = (root / path).read_bytes(), RELEASE["files"][path]
    # In the config a tab replaces a space, so it stays valid.
    changed = content.replace(b" ", b"\t", 1) if path.endswith("json") else content[:-1] + b"5"
    (root / path).write_bytes(changed)
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    digest = hashlib.sha256(changed).hexdigest()
    assert str(error.value) == f"{path}: SHA-256 {digest}, pinned {pin['sha256']}"
    RELEASE["files"][path] = pin | {"size": len(content) + offset}
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    assert str(error.value) == f"{path}: {len(content)} bytes, pinned {len(content) + offset}"


def test_weights_digest():
    """The digest covers name, dtype, shape and bits, and not the order of the tensors."""
    weights = {"b": torch.tensor([[1.0, 0.0]]), "a": torch.tensor([2.0], dtype=torch.bfloat16)}
    # BF16 has 2.0 as 0x4000, FP32 has 1.0 as 0x3f800000, both little-endian.
    digest_a = hashlib.sha256(b"\x00\x40").hexdigest()
    digest_b = hashlib.sha256(b"\x00\x00\x80\x3f" + bytes(4)).hexdigest()
    lines = f"a torch.bfloat16[1] {digest_a}\nb torch.float32[1, 2] {digest_b}\n"
    assert weights_digest(weights) == hashlib.sha256(lines.encode()).hexdigest()


def test_precision_map():
    fp32 = {f"time_embedder.linear_{i}.{x}" for i in (1, 2) for x in ("weight", "bias")}
    for name in tensor_shapes(EDGE):
        assert parameter_dtype(name) == (torch.float32 if name in fp32 else torch.bfloat16)
    for factor in ("lora_A", "lora_B"):
        name = f"layers.0.self_attn.add_q_proj.{factor}.default.weight"
        assert parameter_dtype(name) == torch.float32


def test_fixture():
    """The latent has 256 patches. The prompts differ in length and end as the recipe ends them."""
    height, width = EDGE_T2I["height"], EDGE_T2I["width"]
    assert EDGE_T2I["latent_shape"] == [48, 1, height // 16, width // 16]
    assert math.prod(EDGE_T2I["latent_shape"]) == 256 * EDGE["patch_latent_dim"]
    cases = [case["token_ids"] for case in EDGE_T2I["cases"]]
    assert len({len(tokens) for tokens in cases}) == len(cases)
    assert all(tokens[-2:] == [11, 20] for tokens in [*cases, EDGE_T2I["negative_token_ids"]])


@pytest.mark.skipif("COSMOS3_EDGE" not in os.environ, reason="COSMOS3_EDGE is not set")
def test_pinned_release(tmp_path):
    root = Path(os.environ["COSMOS3_EDGE"])
    verify_snapshot(root)
    # The Edge files with the sizes of Nano.
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer/config.json").write_text(json.dumps(EDGE | NANO))
    weights = {}
    for path in root.glob("transformer/*.safetensors"):
        weights |= load_file(path)
        (tmp_path / "transformer" / path.name).symlink_to(path.resolve())
    with pytest.raises(ValueError, match="^transformer: missing "):
        verify_headers(tmp_path)
    converted = {name: x.to(parameter_dtype(name)) for name, x in weights.items()}
    assert weights_digest(converted) == RELEASE["weights_sha256"]
    assert weights_digest(weights) != RELEASE["weights_sha256"]
