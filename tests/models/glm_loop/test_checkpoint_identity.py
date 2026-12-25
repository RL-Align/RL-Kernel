# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json

import pytest

from rl_engine.models.glm_loop.checkpoint_identity import RELEASES, map_scales, verify_files

pytestmark = pytest.mark.unit

EXPERT = "model.language_model.layers.3.mlp.experts.0.up_proj.weight"
ROUTER = "model.language_model.layers.3.mlp.gate"
BIAS = f"{ROUTER}.e_score_correction_bias"
GATE = "loop_region_gate_1_0"
LISTED = [ROUTER, BIAS, "model.language_model.loop_damp_gates.0"]
INDEX = [EXPERT, f"{EXPERT}_scale_inv", f"{ROUTER}.weight", BIAS, f"{GATE}.weight", f"{GATE}.bias"]


def test_release_pins():
    """The pins are unchanged since they were compared with Hugging Face."""
    digest = hashlib.sha256(json.dumps(RELEASES, sort_keys=True).encode())
    assert digest.hexdigest() == "629abca0a9b2b21432cdf9fbeaee2e6a7390f0873d4a04dbb2282234709ade97"


def test_mixed_directory(tmp_path, monkeypatch):
    pins, shard = {}, "model-00001-of-00282.safetensors"
    for name, content in {"config.json": b"mxfp8", shard: bytes((1 << 20) + 1)}.items():
        (tmp_path / name).write_bytes(content)
        pins[name] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASES, "mxfp8", {"files": pins})
    verify_files(tmp_path, "mxfp8")
    with pytest.raises(ValueError, match="README.md: not pinned for mxfp8"):
        verify_files(tmp_path, "mxfp8", ["README.md"])
    (tmp_path / shard).write_bytes(bytes(1 << 20) + b"1")  # differs after the first read
    message = f"{shard}: SHA-256 [0-9a-f]{{64}}, pinned {pins[shard]['sha256']} for mxfp8"
    with pytest.raises(ValueError, match=message):
        verify_files(tmp_path, "mxfp8")
    verify_files(tmp_path, "mxfp8", ["config.json"])  # reads only the files it is given
    (tmp_path / "config.json").write_bytes(b"bf16")
    with pytest.raises(ValueError, match="config.json: 4 bytes, pinned 5 for mxfp8"):
        verify_files(tmp_path, "mxfp8")


def write_metadata(root, listed, index):
    config = {"quantization_config": {"modules_to_not_convert": listed}}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(index, "model-00001-of-00282.safetensors")})
    )


def test_scale_map(tmp_path):
    write_metadata(tmp_path, LISTED, INDEX)
    assert map_scales(tmp_path) == {EXPERT: f"{EXPERT}_scale_inv"}


@pytest.mark.parametrize(
    "listed, index, name",
    [
        pytest.param(LISTED, INDEX[:1] + INDEX[2:], EXPERT, id="missing scale"),
        pytest.param(LISTED, INDEX[1:], f"{EXPERT}_scale_inv", id="missing weight"),
        pytest.param([*LISTED, EXPERT], INDEX, EXPERT, id="listed but quantized"),
        pytest.param(LISTED[1:], INDEX, f"{ROUTER}.weight", id="not listed"),
    ],
)
def test_scale_mismatch(tmp_path, listed, index, name):
    write_metadata(tmp_path, listed, index)
    with pytest.raises(ValueError, match=f"^{name}: config and shard index disagree"):
        map_scales(tmp_path)
