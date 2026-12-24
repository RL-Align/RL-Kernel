# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import struct

import pytest

from rl_engine.models.ltx.checkpoint_identity import COMPONENTS, RELEASE, verify_file, verify_header

pytestmark = pytest.mark.unit

TRANSFORMER = COMPONENTS["transformer"]["metadata"]
ENCODER = COMPONENTS["text_encoder"]["metadata"]
STOCK_GEMMA = {k: v for k, v in ENCODER["gemma_config"].items() if k != "gemma_version"}
WEIGHT = "model.diffusion_model.proj_out.weight"
HEADER_SIZE = 1 << 13


def file_content(metadata, name=WEIGHT):
    """A small safetensors file. The padded header gives all of them the same size."""
    header = {
        "__metadata__": {k: v if type(v) is str else json.dumps(v) for k, v in metadata.items()},
        name: {"dtype": "BF16", "shape": [1 << 20], "data_offsets": [0, 1 << 21]},
    }
    content = json.dumps(header).ljust(HEADER_SIZE - 8).encode()
    return struct.pack("<Q", len(content)) + content + bytes(1 << 21)


def pin_file(monkeypatch, role, content):
    sha256 = hashlib.sha256(content[:HEADER_SIZE]).hexdigest()
    pin = {"size": len(content), "header_size": HEADER_SIZE, "header_sha256": sha256}
    monkeypatch.setitem(COMPONENTS, role, pin)
    return pin


def test_release_pins():
    """The pins are unchanged since they were compared with GitHub and Hugging Face."""
    sha256 = hashlib.sha256(json.dumps(RELEASE, sort_keys=True).encode()).hexdigest()
    assert sha256 == "8dfc954e230722c56c14b3f640c3e0dc11b14edd97c9b4ff4e823006d800a9fe"
    gemma_version = TRANSFORMER["gemma_source_checkpoint"]["gemma_version"]
    assert gemma_version == ENCODER["gemma_config"]["gemma_version"]


@pytest.mark.parametrize(
    "role, metadata, name",
    [
        ("transformer", {"config": TRANSFORMER["config"]}, WEIGHT),
        ("transformer", {**TRANSFORMER, "model_version": "2.3.0"}, WEIGHT),
        ("transformer", dict(reversed(TRANSFORMER.items())), WEIGHT),
        ("transformer", TRANSFORMER, "proj_out.weight"),
        ("transformer", {**TRANSFORMER, "_quantization_metadata": {}}, WEIGHT),
        ("text_encoder", {**ENCODER, "gemma_config": STOCK_GEMMA}, WEIGHT),
    ],
    ids=["2.0", "2.3", "distilled", "converted", "quantized", "stock Gemma 4"],
)
def test_wrong_header(tmp_path, monkeypatch, role, metadata, name):
    pin = pin_file(monkeypatch, role, file_content(COMPONENTS[role]["metadata"]))
    path = tmp_path / "wrong.safetensors"
    path.write_bytes(file_content(metadata, name))
    message = f"^{role}: prefix SHA-256 [0-9a-f]{{64}}, pinned {pin['header_sha256']}$"
    for verify in (verify_header, verify_file):
        with pytest.raises(ValueError, match=message):
            verify(role, path)


def test_file_content(tmp_path, monkeypatch):
    content, path = file_content(TRANSFORMER), tmp_path / "dev.safetensors"
    pin = pin_file(monkeypatch, "transformer", content)
    pin["sha256"] = hashlib.sha256(content).hexdigest()
    path.write_bytes(content)
    verify_file("transformer", path)
    path.write_bytes(content[:-1] + b"1")
    verify_header("transformer", path)
    message = f"^transformer: SHA-256 [0-9a-f]{{64}}, pinned {pin['sha256']}$"
    with pytest.raises(ValueError, match=message):
        verify_file("transformer", path)
    for size, wrong in ((len(content) - 1, content[:-1]), (len(content) + 1, content + b"0")):
        path.write_bytes(wrong)
        with pytest.raises(ValueError, match=f"^transformer: {size} bytes, pinned {len(content)}$"):
            verify_header("transformer", path)
