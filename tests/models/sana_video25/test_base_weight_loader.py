# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.sana_video25 import base_weight_loader as loader
from rl_engine.models.sana_video25 import checkpoint_identity as identity

pytestmark = pytest.mark.unit
SHAPES = {"video.proj.weight": (2, 3), "video.proj.bias": (2,), "audio.table": (5, 2)}
TENSORS = {name: torch.rand(shape).bfloat16() for name, shape in SHAPES.items()}
SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def test_base_shapes():
    """Names and shapes are those of the 2,494 tensors in the released base file."""
    shapes = json.dumps(loader.base_shapes(), sort_keys=True).encode()
    assert hashlib.sha256(shapes).hexdigest() == (
        "c3ce026435cd639d5055f583bbb2e815ecd79dc2b9d35a102310ac7629338c18"
    )


def save(root, tensors, sharded):
    """Write one file, or an index with the first tensor in one shard and the rest in the other."""
    if not sharded:
        save_file(tensors, root / "model.safetensors")
        return root / "model.safetensors"
    weight_map = {name: SHARDS[i > 0] for i, name in enumerate(tensors)}
    for shard in SHARDS:
        save_file({n: t for n, t in tensors.items() if weight_map[n] == shard}, root / shard)
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    return index


@pytest.mark.parametrize("sharded", [False, True], ids=["file", "index"])
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"audio.table": None}, r"missing \[.*audio.table.*\], unexpected \[\]"),
        (
            {"audio.table": None, "audio.tables": torch.zeros(5, 2).bfloat16()},
            r"missing \[.*audio.table'.* unexpected \[.*audio.tables'",
        ),
        ({"audio.table": torch.zeros(2, 5).bfloat16()}, r"\(5, 2\).* unexpected .*\(2, 5\)"),
        ({"audio.table": torch.zeros(5, 2).half()}, r"bfloat16.* unexpected .*torch.float16"),
        ({"audio.bias": torch.zeros(2).bfloat16()}, r"missing \[\], unexpected \[.*audio.bias"),
        # The few-step file has the base layout plus 12 tensors like this one.
        ({"audio.t_delta_embedder.0.bias": torch.zeros(2).bfloat16()}, r"missing \[\], .*t_delta"),
    ],
    ids=["missing", "key", "shape", "dtype", "extra", "few-step"],
)
def test_other_weights(tmp_path, sharded, change, match):
    changed = {name: t for name, t in (TENSORS | change).items() if t is not None}
    with pytest.raises(ValueError, match=match):
        loader.load_weights(save(tmp_path, changed, sharded), SHAPES)


def test_sharded_weights(tmp_path):
    index = save(tmp_path, TENSORS, sharded=True)
    torch.testing.assert_close(loader.load_weights(index, SHAPES), TENSORS, rtol=0, atol=0)
    save_file(TENSORS, tmp_path / SHARDS[1])  # the first tensor is now in both shards
    with pytest.raises(ValueError, match=r"missing \[\], unexpected .*video.proj.weight"):
        loader.load_weights(index, SHAPES)


def test_base_weights(tmp_path, monkeypatch):
    path = tmp_path / identity.BASE_WEIGHTS
    path.parent.mkdir()
    save_file(TENSORS, path)
    content = path.read_bytes()
    pin = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setattr(identity, "FILES", {identity.BASE_WEIGHTS: pin})
    monkeypatch.setattr(loader, "base_shapes", lambda: SHAPES)
    torch.testing.assert_close(loader.load_base_weights(tmp_path), TENSORS, rtol=0, atol=0)
    path.write_bytes(content[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        loader.load_base_weights(tmp_path)
