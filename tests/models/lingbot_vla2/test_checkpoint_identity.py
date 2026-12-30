# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. Optional inputs: ``LINGBOT_ROBOTWIN`` and ``LINGBOT_VALUE_HEAD``."""

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save, save_file

from rl_engine.models.lingbot_vla2.checkpoint_identity import (
    FIXTURES,
    RELEASE,
    TEXT_ROTARY,
    VISUAL_ROTARY,
    fixture_settings,
    frequency_tables,
    load_value_head,
    make_robotwin_inputs,
    make_value_head,
    rlinf_weights,
    tensor_pins,
    tensor_shapes,
    verify_frequency_tables,
    verify_headers,
    verify_qwen_snapshot,
    verify_snapshot,
    verify_support_files,
    verify_weights,
    weights_digest,
    weights_digest_from_shards,
)

pytestmark = pytest.mark.unit
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16}
SMALL: dict[str, Any] = {
    "vision": {
        "width": 2,
        "depth": 1,
        "mlp_dim": 3,
        "num_heads": 2,
        "head_dim": 1,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "in_channels": 2,
        "num_position_embeddings": 4,
        "spatial_merge_size": 2,
        "out_hidden_size": 3,
        "deepstack_visual_indexes": [0],
    },
    "prefix": {
        "width": 3,
        "depth": 1,
        "mlp_dim": 4,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 2,
        "vocab_size": 5,
    },
    "expert": {
        "width": 4,
        "depth": 1,
        "heads": 2,
        "kv_heads": 1,
        "head_dim": 2,
        "experts": 2,
        "top_k": 1,
        "expert_intermediate": 3,
        "shared_intermediate": 5,
    },
    "action": {
        "max_action_dim": 4,
        "max_state_dim": 5,
        "chunk_size": 3,
        "align_tokens": 2,
        "num_task_tokens": 1,
        "align_dim_out": 3,
        "align_dim_head": 1,
        "align_heads": 1,
        "align_mlp_mult": 1,
    },
}
UNUSED_HEAD = "model.depth_align_head.projector.proj_in1.weight"


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The JSON pins and the generated fixtures have stable digests."""
    assert (
        json_digest(RELEASE) == "f7bf12310c95a2db3f8090be97a5d622f49e46ba512b194d0de523793bc2bc7d"
    )
    assert (
        json_digest(FIXTURES) == "0be1ac5b67cc57e40a55e120a5bcb159c067f1383c7c00af837410673a8cd1a5"
    )


def test_tensor_pins():
    """The digest is that of the names, shapes and dtypes in the real shard headers."""
    pins = tensor_pins(RELEASE["config"])
    assert len(pins) == 1708
    assert json_digest({name: pin for name, pin in pins.items()}) == (
        "c86ab84d05c413e4213f43c5264deca86523e1488bff9b11b3c9655e0f501d0e"
    )
    assert {name for name, pin in pins.items() if pin.sglang_name is None} == set(
        RELEASE["unused_heads"]
    )
    assert len({pin.sglang_name for pin in pins.values() if pin.sglang_name}) == 1632
    assert set(RELEASE["tensor_shapes"]) == set(pins)
    for pin in pins.values():
        if pin.sglang_name is None:
            continue
        if pin.sglang_name.startswith("prefix_model.qwen."):
            assert pin.rlinf_name == (
                "model.qwenvl_with_expert.qwenvl.model."
                + pin.sglang_name[len("prefix_model.qwen.") :]
            )
        elif pin.sglang_name.startswith(("action_model.layers.", "action_model.norm.")):
            assert pin.rlinf_name == (
                "model.qwenvl_with_expert.qwen_expert.model."
                + pin.sglang_name[len("action_model.") :]
            )
        elif pin.sglang_name.startswith(("prefix_model.", "action_model.")):
            assert pin.rlinf_name == "model." + pin.sglang_name.split(".", 1)[1]
        else:
            assert pin.rlinf_name == "model." + pin.sglang_name


def test_fixtures():
    """The fixtures fix the RoboTwin state, tokenization and both samplers."""
    spec = FIXTURES["robotwin"]
    assert spec["image_shape"] == [256, 256, 3]
    assert spec["prefix_token_count"] == 286
    assert spec["latent_shape"] == [50, 55]
    assert spec["decoded_action_shape"] == [50, 14]
    assert len(spec["cases"]) == 4
    assert len({case["image_seed"] for case in spec["cases"]}) == 4
    assert all(case["token_ids"][:3] == [151644, 872, 198] for case in spec["cases"])
    assert all(
        all(
            token == 151643
            for token, valid in zip(case["token_ids"], case["token_mask"])
            if not valid
        )
        for case in spec["cases"]
    )
    assert len(spec["robot_state_normalized"]) == 55
    assert spec["state_joint_mask_indices"] == list(range(12)) + [28, 29]
    assert spec["action_joint_mask_indices"] == list(range(12)) + [28, 29]
    assert fixture_settings("lingbot-ppo")["value_head"]
    assert not fixture_settings("lingbot-grpo")["value_head"]
    ppo, grpo = fixture_settings("lingbot-ppo"), fixture_settings("lingbot-grpo")
    assert ppo["num_steps"] == grpo["num_steps"] == 10
    assert ppo["noise_level"] == grpo["noise_level"] == 0.3
    assert ppo["group_size"] == 1 and grpo["group_size"] == 8
    assert torch.equal(ppo["time_grid"], torch.linspace(1, 0, 11, dtype=torch.float32))
    assert len(ppo["time_grid"]) == 11
    state = spec["robot_state_normalized"]
    assert all(state[i] == 0 for i in range(55) if i not in spec["state_joint_mask_indices"])


def test_robotwin_inputs():
    """The synthetic camera images, token IDs, masks and state are deterministic."""
    spec = FIXTURES["robotwin"]
    inputs = make_robotwin_inputs()
    assert list(inputs["image"]) == spec["cameras"]
    for camera, image in inputs["image"].items():
        assert image.shape == (4, 256, 256, 3) and image.dtype == torch.uint8
        assert hashlib.sha256(image.numpy().tobytes()).hexdigest() == (
            FIXTURES["robotwin"]["image_sha256"][camera]
        )
    assert inputs["token_ids"].shape == (4, 72) and inputs["token_ids"].dtype == torch.int64
    assert inputs["token_mask"].dtype == torch.bool
    assert inputs["state"].shape == (4, 55) and inputs["state"].dtype == torch.float32
    assert hashlib.sha256(inputs["state"][0].numpy().tobytes()).hexdigest() == (
        spec["robot_state_normalized_sha256"]
    )
    assert inputs["image_grid_thw"].tolist() == [1, 16, 16]
    expected_per_camera = torch.tensor(spec["image_grid_thw_per_camera"], dtype=torch.long)
    assert expected_per_camera.shape == (3,)
    assert inputs["state_joint_mask"][0, :12].all() and inputs["state_joint_mask"][0, 28:30].all()
    assert inputs["action_joint_mask"][0, :12].all() and inputs["action_joint_mask"][0, 28:30].all()


def test_frequency_tables(tmp_path):
    """The BF16 frequency tables pass and an FP32 table gives another digest."""
    tables = frequency_tables(torch.bfloat16)
    assert set(tables) == {VISUAL_ROTARY, TEXT_ROTARY}
    assert tables[VISUAL_ROTARY].tolist()[0] == 1.0
    verify_frequency_tables(tables)
    assert weights_digest(tables) == RELEASE["frequency_tables"]["bf16_sha256"]["combined"]
    fp32 = frequency_tables(torch.float32)
    assert weights_digest(fp32) == RELEASE["frequency_tables"]["fp32_sha256"]["combined"]
    with pytest.raises(ValueError, match="^frequency tables: SHA-256 "):
        verify_frequency_tables(fp32)
    with pytest.raises(ValueError, match="^frequency tables: unexpected names"):
        verify_frequency_tables({VISUAL_ROTARY: tables[VISUAL_ROTARY]})
    with pytest.raises(ValueError, match="expected bfloat16 or float32"):
        frequency_tables(torch.float16)


def test_value_head():
    """The generated FP32 value head matches the pinned digest and scales."""
    head = make_value_head()
    assert weights_digest(head) == RELEASE["value_head"]["weights_sha256"]
    assert len(head) == 6
    for index, (width, output_width) in enumerate(zip((2615, 512, 128), (512, 128, 1))):
        weight = head[f"value_head.mlp.{2 * index}.weight"]
        assert weight.shape == (output_width, width)
        assert weight.dtype == torch.float32
        assert head[f"value_head.mlp.{2 * index}.bias"].dtype == torch.float32
        assert torch.count_nonzero(head[f"value_head.mlp.{2 * index}.bias"]) == 0


def test_weights_digest():
    """The digest covers name, dtype, shape and bits, and not the order of the tensors."""
    weights = {"b": torch.tensor([[1.0, 0.0]]), "a": torch.tensor([2.0], dtype=torch.bfloat16)}
    digest_a = hashlib.sha256(b"\x00\x40").hexdigest()
    digest_b = hashlib.sha256(b"\x00\x00\x80\x3f" + bytes(4)).hexdigest()
    lines = f"a torch.bfloat16[1] {digest_a}\nb torch.float32[1, 2] {digest_b}\n"
    assert weights_digest(weights) == hashlib.sha256(lines.encode()).hexdigest()


def _shapes():
    return tensor_shapes(SMALL)


def _write_root(root: Path) -> None:
    shapes = _shapes()
    weights = {
        name: torch.full(shape, 1 + 2**-20, dtype=torch.float32) for name, shape in shapes.items()
    }
    names = sorted(weights)
    first, second = names[: len(names) // 2], names[len(names) // 2 :]
    (root / "sub").mkdir(parents=True, exist_ok=True)
    contents = {
        "sub/1.safetensors": save({name: weights[name] for name in first}),
        "sub/2.safetensors": save({name: weights[name] for name in second}),
    }
    weight_map = {name: "1.safetensors" for name in first} | {
        name: "2.safetensors" for name in second
    }
    contents["sub/model.safetensors.index.json"] = json.dumps(
        {
            "metadata": {"total_size": sum(x.numel() * 4 for x in weights.values())},
            "weight_map": weight_map,
        }
    ).encode()
    for path, content in contents.items():
        target = root / path
        target.write_bytes(content)


def _pin_files(root: Path, monkeypatch) -> None:
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        content = path.read_bytes()
        files[rel] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASE, "files", files)
    monkeypatch.setitem(RELEASE, "subdir", "sub")


def _pin_small(monkeypatch):
    monkeypatch.setitem(RELEASE, "config", copy.deepcopy(SMALL))
    monkeypatch.setitem(RELEASE, "unused_heads", [UNUSED_HEAD])


@pytest.fixture
def root(tmp_path, monkeypatch):
    _pin_small(monkeypatch)
    _write_root(tmp_path)
    _pin_files(tmp_path, monkeypatch)
    verify_snapshot(tmp_path)
    return tmp_path


def test_small_snapshot(root):
    assert verify_snapshot(root) is None
    found = tensor_pins(RELEASE["config"])
    assert found[UNUSED_HEAD].sglang_name is None


@pytest.mark.parametrize(
    "part, field",
    [
        ("vision", field)
        for field in (
            "width",
            "depth",
            "mlp_dim",
            "patch_size",
            "temporal_patch_size",
            "in_channels",
            "num_position_embeddings",
            "spatial_merge_size",
            "out_hidden_size",
        )
    ]
    + [
        ("prefix", field)
        for field in (
            "width",
            "depth",
            "mlp_dim",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "vocab_size",
        )
    ]
    + [
        ("expert", field)
        for field in (
            "width",
            "depth",
            "heads",
            "kv_heads",
            "head_dim",
            "experts",
            "expert_intermediate",
            "shared_intermediate",
        )
    ]
    + [
        ("action", field)
        for field in (
            "max_action_dim",
            "max_state_dim",
            "align_tokens",
            "align_dim_out",
            "align_dim_head",
            "align_heads",
            "align_mlp_mult",
        )
    ],
)
def test_config_fields(root, part, field):
    """Every size that the shapes depend on is compared."""
    RELEASE["config"][part][field] += 1
    with pytest.raises(ValueError):
        verify_headers(root)


def test_wrong_index(root):
    """The index must list every pinned tensor and no other."""
    path = root / "sub/model.safetensors.index.json"
    document = json.loads(path.read_text())
    document["weight_map"]["extra.weight"] = "1.safetensors"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="^model.safetensors.index.json: missing "):
        verify_headers(root)


def test_wrong_header(root):
    path = root / "sub/1.safetensors"
    weights = load_file(path)
    name = sorted(weights)[0]
    weights[name] = torch.zeros(tuple(weights[name].shape), dtype=torch.bfloat16)
    save_file(weights, path)
    with pytest.raises(ValueError, match="^model.safetensors: missing "):
        verify_headers(root)


def test_wrong_file(root, monkeypatch):
    path = root / "sub/2.safetensors"
    content = path.read_bytes()
    changed = content[:-1] + b"\x01"
    path.write_bytes(changed)
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    digest = hashlib.sha256(changed).hexdigest()
    assert str(error.value) == (
        f"sub/2.safetensors: SHA-256 {digest}, "
        f"pinned {RELEASE['files']['sub/2.safetensors']['sha256']}"
    )


def test_rlinf_weights_and_value_head(root):
    """All model weights are rounded to BF16, while the FP32 value head keeps its dtype."""
    weights = load_file(root / "sub/1.safetensors") | load_file(root / "sub/2.safetensors")
    converted = rlinf_weights(weights, make_value_head())
    assert set(converted) == set(weights) | set(make_value_head())
    assert all(converted[name].dtype == torch.bfloat16 for name in weights)
    assert all(converted[name].dtype == torch.float32 for name in make_value_head())
    # FP32 values below BF16 lose their bits in the BF16 map.
    assert any(not torch.equal(converted[name], weights[name]) for name in weights)


def test_verify_weights(root, monkeypatch):
    weights = load_file(root / "sub/1.safetensors") | load_file(root / "sub/2.safetensors")
    converted = rlinf_weights(weights, make_value_head())
    pinned = weights_digest(converted)
    monkeypatch.setitem(RELEASE, "weights_sha256", pinned)
    verify_weights(converted)
    changed = converted | {"value_head.mlp.0.weight": torch.zeros(512, 2615)}
    with pytest.raises(ValueError) as error:
        verify_weights(changed)
    assert str(error.value) == f"weights: SHA-256 {weights_digest(changed)}, pinned {pinned}"


@pytest.mark.skipif("LINGBOT_VALUE_HEAD" not in os.environ, reason="LINGBOT_VALUE_HEAD is not set")
def test_stored_value_head():
    """The stored FP32 file is byte-identical and matches the generator."""
    path = Path(os.environ["LINGBOT_VALUE_HEAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RELEASE["value_head"]["sha256"]
    assert path.stat().st_size == RELEASE["value_head"]["size"]
    assert weights_digest(load_value_head(path)) == weights_digest(make_value_head())


@pytest.mark.skipif("LINGBOT_ROBOTWIN" not in os.environ, reason="LINGBOT_ROBOTWIN is not set")
def test_pinned_release():
    """Check a real RoboTwin download and its support files."""
    root = Path(os.environ["LINGBOT_ROBOTWIN"])
    verify_snapshot(root)
    verify_support_files(Path(os.environ["LINGBOT_SUPPORT"]))
    if "LINGBOT_QWEN3VL" in os.environ:
        verify_qwen_snapshot(Path(os.environ["LINGBOT_QWEN3VL"]))
    shards = sorted(Path(root, RELEASE["subdir"]).glob("model-*.safetensors"))
    assert len(shards) == 6
    digest = weights_digest_from_shards(shards, make_value_head())
    assert digest == RELEASE["weights_sha256"]
    verify_frequency_tables(frequency_tables(torch.bfloat16))
