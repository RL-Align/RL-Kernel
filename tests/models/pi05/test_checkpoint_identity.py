# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. To check the downloads as well, set ``PI05_LIBERO`` to the folder of the pinned
revision and ``PI05_VALUE_HEAD`` to the stored value head."""

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save, save_file

from rl_engine.models.pi05.checkpoint_identity import (
    RELEASE,
    SPATIAL,
    make_spatial_inputs,
    make_value_head,
    rlinf_weights,
    tensor_pins,
    verify_header,
    verify_snapshot,
    verify_weights,
    weights_digest,
)

pytestmark = pytest.mark.unit
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16}
SMALL: dict[str, Any] = {
    "vision": {"width": 2, "depth": 2, "mlp_dim": 3, "patch_size": 4, "num_patches": 5},
    "prefix": {
        "width": 6,
        "depth": 1,
        "mlp_dim": 7,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
    },
    "expert": {
        "width": 3,
        "depth": 2,
        "mlp_dim": 5,
        "num_heads": 3,
        "num_kv_heads": 1,
        "head_dim": 2,
    },
    "vocab_size": 11,
    "action_dim": 4,
}
EXPERT_NORM = "paligemma_with_expert.gemma_expert.model.norm.dense.weight"
UNUSED_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The file pins are those of Hugging Face, and both files are as generated."""
    assert (
        json_digest(RELEASE) == "ba2dbe054db501cd0b5a6be6baf6bd585683f239a8662348c9405595a284ec7e"
    )
    assert (
        json_digest(SPATIAL) == "61fb48aaef2cc67317407408383df6609b127caa5c4f621b756b821f6a2b7b1e"
    )


def test_tensor_pins():
    """The digest is that of the names, shapes and dtypes in the header of the pinned file, with the
    names that the converter of RLinf and ``resolve_parameter_name`` of vLLM-Omni give for it."""
    pins = tensor_pins(RELEASE["config"])
    assert json_digest(pins) == "73b4169c646f10d983c5d4d04087095c8a3f750d5fb03c2628c21de0d4bd5e50"
    assert len({pin.omni_name for pin in pins.values()}) == len(pins)
    assert RELEASE["unused_heads"] == [name for name, x in pins.items() if x.rlinf_name is None]


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A small release. No FP32 value in it fits in BF16."""
    monkeypatch.setitem(RELEASE, "config", copy.deepcopy(SMALL))
    weights = {
        name: torch.full(x.shape, 1 + 2**-20, dtype=DTYPES[x.dtype])
        for name, x in tensor_pins(SMALL).items()
    }
    contents = {"model.safetensors": save(weights), "norm_stats.json": b"0123"}
    files = {}
    for path, content in contents.items():
        (tmp_path / path).write_bytes(content)
        files[path] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASE, "files", files)
    verify_snapshot(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "part, field",
    [(part, field) for part in ("vision", "prefix", "expert") for field in SMALL[part]]
    + [(None, "vocab_size"), (None, "action_dim")],
)
def test_config_fields(root, part, field):
    """Every size that the shapes depend on is compared."""
    config = RELEASE["config"]
    (config[part] if part else config)[field] += 1
    with pytest.raises(ValueError, match="^model.safetensors: missing "):
        verify_header(root)


@pytest.mark.parametrize(
    "tensors, missing, unexpected",
    [
        ({"time_mlp_in.bias": None}, [("time_mlp_in.bias", ("F32", (3,)))], []),
        (
            {"time_mlp_in.bias": torch.zeros(3, dtype=torch.bfloat16)},
            [("time_mlp_in.bias", ("F32", (3,)))],
            [("time_mlp_in.bias", ("BF16", (3,)))],
        ),
        (
            {f"state_proj.{i}": torch.zeros(3) for i in range(4)},
            [],
            [(f"state_proj.{i}", ("F32", (3,))) for i in range(3)],
        ),
        (
            {
                f"time_mlp_{name}": None
                for name in ("in.bias", "in.weight", "out.bias", "out.weight")
            },
            [
                ("time_mlp_in.bias", ("F32", (3,))),
                ("time_mlp_in.weight", ("F32", (3, 3))),
                ("time_mlp_out.bias", ("F32", (3,))),
            ],
            [],
        ),
    ],
    ids=["missing", "dtype", "four-extra", "four-missing"],
)
def test_wrong_header(root, tensors, missing, unexpected):
    """The header is compared first, and the error names up to three tensors of each kind."""
    path = root / "model.safetensors"
    tensors = load_file(path) | tensors
    save_file({name: x for name, x in tensors.items() if x is not None}, path)
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    assert str(error.value) == f"model.safetensors: missing {missing}, unexpected {unexpected}"


@pytest.mark.parametrize("path, offset", [("model.safetensors", 1), ("norm_stats.json", -1)])
def test_wrong_file(root, path, offset):
    """Every file is checked by size and by content."""
    content, pin = (root / path).read_bytes(), RELEASE["files"][path]
    changed = content[:-1] + b"5"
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


def test_rlinf_weights(root):
    """FP32 weights of the towers lose the bits below BF16, the four projections keep them."""
    weights = load_file(root / "model.safetensors")
    converted = rlinf_weights(weights)
    assert converted.keys() == weights.keys() - {UNUSED_HEAD}
    for name, weight in converted.items():
        assert weight.dtype == weights[name].dtype
        exact = name.startswith(("action_in_proj.", "action_out_proj.", "time_mlp_"))
        torch.testing.assert_close(
            weight, weights[name] if exact else torch.ones_like(weight), rtol=0, atol=0
        )


def test_raw_weights(root, monkeypatch):
    """One FP32 tower weight straight from the file is rejected."""
    weights = load_file(root / "model.safetensors")
    converted = rlinf_weights(weights) | make_value_head()
    pinned = weights_digest(converted)
    monkeypatch.setitem(RELEASE, "weights_sha256", pinned)
    verify_weights(converted)
    raw = converted | {EXPERT_NORM: weights[EXPERT_NORM]}
    with pytest.raises(ValueError) as error:
        verify_weights(raw)
    assert str(error.value) == f"weights: SHA-256 {weights_digest(raw)}, pinned {pinned}"


def test_value_head():
    """The bits are the same on every CPU, and the scales are those of RLinf's ``ValueHead``."""
    head = make_value_head()
    assert (
        weights_digest(head) == "3411cc88dae15632ee8e355c10490ace6e2c1ab8c24afda8bbccff6ec8512299"
    )
    # Kaiming with fan-out and the ReLU gain, and 0.02 in the last layer.
    scales = (2 / 1024) ** 0.5, (2 / 512) ** 0.5, (2 / 256) ** 0.5, 0.02
    for index, (width, output_width, scale) in enumerate(
        zip((2048, 1024, 512, 256), (1024, 512, 256, 1), scales)
    ):
        weight = head[f"value_head.mlp.{2 * index}.weight"]
        assert weight.shape == (output_width, width)
        assert weight.std().item() == pytest.approx(scale, rel=0.1)
        bias = head[f"value_head.mlp.{2 * index}.bias"]
        torch.testing.assert_close(bias, torch.zeros(output_width), rtol=0, atol=0)


@pytest.mark.skipif("PI05_VALUE_HEAD" not in os.environ, reason="PI05_VALUE_HEAD is not set")
def test_stored_head():
    """The stored file has the pinned bytes and the drawn weights."""
    path = Path(os.environ["PI05_VALUE_HEAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RELEASE["value_head"]["sha256"]
    assert weights_digest(load_file(path)) == weights_digest(make_value_head())


def test_spatial_inputs():
    """Two cameras and an empty masked slot, and each prompt padded with zeros to 200 tokens."""
    inputs = make_spatial_inputs()
    slots = "base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"
    for slot, valid in zip(slots, (True, True, False)):
        assert inputs["image"][slot].shape == (10, 224, 224, 3)
        assert inputs["image_mask"][slot].tolist() == [valid] * 10
        assert inputs["image_mask"][slot].dtype == torch.bool
    assert not inputs["image"]["right_wrist_0_rgb"].any()
    assert inputs["tokenized_prompt"].dtype == torch.int64
    assert inputs["tokenized_prompt_mask"].dtype == torch.bool
    assert (
        weights_digest(inputs["image"])
        == "0864b1f0af6ab44e8c05f7f140732962b97bca243c8f5af662f4e317c8f4f94b"
    )
    for case, tokens, mask in zip(
        SPATIAL["cases"], inputs["tokenized_prompt"], inputs["tokenized_prompt_mask"]
    ):
        token_ids = case["token_ids"]
        padding = 200 - len(token_ids)
        assert tokens.tolist() == token_ids + [0] * padding
        assert mask.tolist() == [True] * len(token_ids) + [False] * padding


@pytest.mark.skipif("PI05_LIBERO" not in os.environ, reason="PI05_LIBERO is not set")
def test_pinned_release():
    root = Path(os.environ["PI05_LIBERO"])
    verify_snapshot(root)
    stats = json.loads((root / "physical-intelligence/libero/norm_stats.json").read_bytes())
    assert SPATIAL["norm_stats"] == stats["norm_stats"]
    weights = load_file(root / "model.safetensors")
    converted = rlinf_weights(weights) | make_value_head()
    verify_weights(converted)
    assert not torch.equal(converted[EXPERT_NORM], weights[EXPERT_NORM])
