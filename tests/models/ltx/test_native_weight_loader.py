# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 08 tests. The tiny files have every name and stored dtype of the release files."""

import hashlib
import json
import math
import struct
from collections import Counter
from itertools import product

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.ltx.checkpoint_identity import COMPONENTS
from rl_engine.models.ltx.weight_loader import INVENTORY, component_tensors, load_component

pytestmark = pytest.mark.unit

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
STORED_DTYPES = {  # by file and component
    "transformer": {"transformer": {"BF16": 3801, "F32": 290}, "text_connectors": {"BF16": 258}},
    "text_encoder": {
        "text_encoder": {"BF16": 677},
        "text_projection": {"BF16": 4},
        "gemma_assets": {"U8": 5},
    },
    "video_vae": {
        "video_encoder": {"BF16": 84},
        "video_decoder": {"BF16": 310},
        "video_statistics": {"BF16": 2},
    },
    "audio_vae": {
        "audio_encoder": {"BF16": 44},
        "audio_decoder": {"BF16": 56},
        "audio_statistics": {"BF16": 2},
        "vocoder": {"BF16": 1227},
    },
}
METADATA = {"model_version": "2.5.0"}


def test_inventory_pin():
    """The inventory is unchanged since its components were compared with the official key maps."""
    sha256 = hashlib.sha256(json.dumps(INVENTORY, sort_keys=True).encode()).hexdigest()
    assert sha256 == "361d3c447e63d97168274d153736c2517081b9938e97f7b92faa156a9b3634c9"


@pytest.mark.parametrize(
    "role, sha256",
    [
        ("transformer", "08172e5d40251ae016cda740aca96164db131e6f62dca14842c727e27b3fb430"),
        ("text_encoder", "43963e196dc8d20af65f092386876c70ec002033c4365974cefc2f039b4ded1e"),
        ("video_vae", "97b598854a9fb06a83c8399bf757df08de3acd9f7d15a97a336fc394b8f1e04b"),
        ("audio_vae", "08084687b1707274344b0044cfcbeb54a26e65f9cfec5a2e618c64721d402c02"),
    ],
)
def test_tensor_inventory(role, sha256):
    """The digests are those of the sorted names, dtypes and shapes in the released headers."""
    tensors = []
    for component, counts in STORED_DTYPES[role].items():
        assert INVENTORY[component]["role"] == role
        stored = component_tensors(component)
        assert Counter(dtype for dtype, _ in stored.values()) == counts
        prefix = INVENTORY[component]["prefix"]
        tensors += [(prefix + name, dtype, shape) for name, (dtype, shape) in stored.items()]
    assert hashlib.sha256(json.dumps(sorted(tensors)).encode()).hexdigest() == sha256
    size = sum(DTYPES[dtype].itemsize * math.prod(shape) for _, dtype, shape in tensors)
    assert COMPONENTS[role]["header_size"] + size == COMPONENTS[role]["size"]


@pytest.fixture(params=STORED_DTYPES)
def role(request, monkeypatch):
    """All tensors of this file have the shape [2] in the inventory."""
    for component in STORED_DTYPES[request.param]:
        entry = INVENTORY[component]
        tensors = {pattern: [dtype, [2]] for pattern, (dtype, _) in entry["tensors"].items()}
        monkeypatch.setitem(INVENTORY, component, {**entry, "tensors": tensors})
    return request.param


@pytest.fixture
def tensors(role):
    """Two numbers that no other tensor of the file has, by the name in the file."""
    names = [
        (INVENTORY[component]["prefix"] + name, DTYPES[dtype])
        for component in STORED_DTYPES[role]
        for name, (dtype, _) in component_tensors(component).items()
    ]
    return {name: torch.tensor(divmod(i, 256), dtype=t) for i, (name, t) in enumerate(names)}


@pytest.fixture
def path(role, tensors, tmp_path, monkeypatch):
    """A file with these tensors, pinned as the release file."""
    path = tmp_path / "tiny.safetensors"
    save_file(tensors, path, METADATA)
    content = path.read_bytes()
    header_size = 8 + int.from_bytes(content[:8], "little")
    pin = {
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "header_size": header_size,
        "header_sha256": hashlib.sha256(content[:header_size]).hexdigest(),
    }
    monkeypatch.setitem(COMPONENTS, role, pin)
    return path


@pytest.mark.parametrize("dtype", [None, torch.bfloat16, torch.float32])
def test_load_component(role, tensors, path, dtype):
    """Each tensor is loaded once. Only a requested dtype changes it, and never the assets."""
    for component in STORED_DTYPES[role]:
        for name, tensor in load_component(component, path, dtype).items():
            expected = tensors.pop(INVENTORY[component]["prefix"] + name)
            if dtype and component != "gemma_assets":
                expected = expected.to(dtype)
            assert tensor.dtype == expected.dtype and torch.equal(tensor, expected)
    assert not tensors


TABLES = sorted(
    "model.diffusion_model." + name
    for name, (dtype, _) in component_tensors("transformer").items()
    if dtype == "F32"
)
TOKENIZER = ("tokenizer_json", ("U8", (2,)))


@pytest.mark.parametrize(
    "role, missing, unexpected",
    [
        (
            "transformer",
            [(name, ("F32", (2,))) for name in TABLES],
            [(name, ("BF16", (2,))) for name in TABLES],
        ),
        ("text_encoder", [TOKENIZER], []),
        ("text_encoder", [TOKENIZER], [("tokenizer.json", ("U8", (2,)))]),
        ("video_vae", [], [("decoder.extra", ("BF16", (2,)))]),
        (
            "audio_vae",
            [("vocoder.mel_stft.mel_basis", ("BF16", (2,)))],
            [("vocoder.mel_stft.mel_basis", ("BF16", (1, 2)))],
        ),
    ],
    ids=["tables in BF16", "missing", "renamed", "unexpected", "reshaped"],
    indirect=["role"],
)
def test_wrong_tensor(role, tensors, tmp_path, missing, unexpected):
    """No component of the file is loaded. The error lists up to three tensors of each kind."""
    for name, _ in missing:
        del tensors[name]
    for name, (dtype, shape) in unexpected:
        tensors[name] = torch.zeros(shape, dtype=DTYPES[dtype])
    path = tmp_path / "wrong.safetensors"
    save_file(tensors, path)
    for component, dtype in product(STORED_DTYPES[role], (None, torch.bfloat16)):
        with pytest.raises(ValueError) as error:
            load_component(component, path, dtype)
        assert str(error.value) == f"{role}: missing {missing[:3]}, unexpected {unexpected[:3]}"


@pytest.mark.parametrize(
    "fault, message",
    [
        ("metadata", "prefix SHA-256 "),
        ("duplicate name", "[0-9]+ bytes, pinned "),
        ("last byte", "SHA-256 "),
    ],
)
def test_wrong_bytes(role, path, fault, message):
    """Names, dtypes and shapes are right, so only the pins of row 01 refuse these files."""
    content = path.read_bytes()
    if fault == "metadata":
        path.write_bytes(content.replace(b"2.5.0", b"2.3.0", 1))
    elif fault == "duplicate name":
        header_size = COMPONENTS[role]["header_size"]
        header = content[8:header_size].decode().rstrip()
        name, entry = json.loads(header).popitem()
        header = f"{header[:-1]}, {json.dumps(name)}: {json.dumps(entry)}}}"
        path.write_bytes(struct.pack("<Q", len(header)) + header.encode() + content[header_size:])
    else:
        path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    for component in STORED_DTYPES[role]:
        with pytest.raises(ValueError, match=f"^{role}: {message}"):
            load_component(component, path)
