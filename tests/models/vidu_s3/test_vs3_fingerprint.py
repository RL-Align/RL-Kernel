# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 03 ``vidu_arch_fingerprint``: variants match their preset, others are rejected."""

from __future__ import annotations

import json
import os
import pathlib
import shutil

import pytest

from rl_engine.models.vidu_s3 import fingerprint as fp
from rl_engine.models.vidu_s3.config import preset

from ._synthetic_checkpoint import write_snapshot


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory) -> pathlib.Path:
    root = tmp_path_factory.mktemp("vs3-snapshot")
    for name in fp.ALL_CHECKPOINTS:
        write_snapshot(root, name)
    return root


def _copy(snapshot: pathlib.Path, tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    dst = fp.checkpoint_dir(tmp_path, name)
    shutil.copytree(fp.checkpoint_dir(snapshot, name), dst)
    return dst


def _edit_index(d: pathlib.Path, fn) -> None:
    p = d / "model.safetensors.index.json"
    idx = json.loads(p.read_text())
    fn(idx["weight_map"])
    p.write_text(json.dumps(idx))


@pytest.mark.parametrize("name", fp.ALL_CHECKPOINTS)
def test_released_layout_passes(snapshot, name):
    rep = fp.check_checkpoint(snapshot, name, require_all_shards=True)
    assert rep.ok and rep.tensors == len(fp.expected_keys(name))
    assert rep.shards_checked == rep.shards_total == 2


def test_pro_dense_block0_then_moe_blocks():
    for name in ("avatar-pro", "editing-pro"):
        moe = fp.expected_moe_layers(name)
        assert moe == list(range(1, 29))
        keys = fp.expected_keys(name)
        assert "vidu_blocks.0.x_mlp.linear_fc1.weight" in keys
        assert "vidu_blocks.0.x_mlp.experts.linear_fc1.weight" not in keys
        assert keys["vidu_blocks.0.x_mlp.linear_fc1.weight"][0] == (24576, 4096)
        assert keys["vidu_blocks.1.x_mlp.experts.linear_fc1.weight"][0] == (256, 4096, 1920)
    assert fp.expected_moe_layers("avatar-mini") == []


def test_stream_sets_and_ffn_sizes():
    k = fp.expected_keys("avatar-pro")
    assert k["vidu_blocks.5.a_mlp.linear_fc1.weight"][0] == (16320, 4096)
    assert "vidu_blocks.5.c_mlp.linear_fc1.weight" in k
    assert "vidu_blocks.28.c_mlp.linear_fc1.weight" not in k  # last block: no c output path
    assert "vidu_blocks.28.self_attention.c_proj.weight" not in k
    mini = fp.expected_keys("avatar-mini")
    assert mini["vidu_blocks.0.x_mlp.linear_fc1.weight"][0] == (2 * 10880, 4096)
    ed = fp.expected_keys("editing-mini")
    assert not any(".a_" in x or x.startswith("a_embed") for x in ed)
    assert not any(x.startswith("vidu_blocks.0.a_") for x in ed)
    assert "vidu_blocks.0.c_mlp.linear_fc1.weight" in ed
    assert not any(".a_" in x for x in fp.expected_keys("editing-pro"))
    assert "a_embed.0.weight" in k and "a_embed.0.weight" not in ed


def test_dropped_final_layer_keys_are_not_expected():
    for name in fp.BACKBONES:
        assert not set(fp.DROPPED_FINAL_KEYS) & set(fp.expected_keys(name))


def test_expected_config_matches_preset():
    for name in fp.BACKBONES:
        c, p = fp.expected_config(name), preset(name)  # type: ignore[arg-type]
        assert c["num_layers"] == p.num_layers and c["ffn_hidden_size"] == p.ffn_hidden_size
        assert c.get("num_experts", 0) == p.num_experts
    assert fp.expected_config("refiner-avatar")["upscaler_blocks"] == 4
    assert "text_dim" not in fp.expected_config("refiner-editing")


@pytest.mark.parametrize(
    "field, value",
    [("num_layers", 24), ("ffn_hidden_size", 10880), ("num_experts", 128), ("top_k", 4)],
)
def test_config_value_mismatch_is_rejected(snapshot, tmp_path, field, value):
    d = _copy(snapshot, tmp_path, "avatar-pro")
    cfg = json.loads((d / "config.json").read_text())
    cfg[field] = value
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(fp.FingerprintMismatch, match=field):
        fp.check_checkpoint(tmp_path, "avatar-pro")


def test_unknown_or_missing_config_field_is_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "editing-mini")
    cfg = json.loads((d / "config.json").read_text())
    cfg["sliding_window"] = 7
    del cfg["text_dim"]
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(fp.FingerprintMismatch) as e:
        fp.check_checkpoint(tmp_path, "editing-mini")
    assert any("unexpected sliding_window" in v for v in e.value.violations)
    assert any("missing text_dim" in v for v in e.value.violations)


def test_wrong_variant_is_rejected(snapshot, tmp_path):
    """An Editing Pro snapshot presented as Avatar Pro fails closed."""
    dst = fp.checkpoint_dir(tmp_path, "avatar-pro")
    shutil.copytree(fp.checkpoint_dir(snapshot, "editing-pro"), dst)
    with pytest.raises(fp.FingerprintMismatch) as e:
        fp.check_checkpoint(tmp_path, "avatar-pro")
    assert any(v.startswith("config: task=") for v in e.value.violations)
    assert any("missing" in v for v in e.value.violations)
    # mini presented as pro: wrong depth and FFN
    shutil.rmtree(dst)
    shutil.copytree(fp.checkpoint_dir(snapshot, "avatar-mini"), dst)
    with pytest.raises(fp.FingerprintMismatch, match="num_layers"):
        fp.check_checkpoint(tmp_path, "avatar-pro")


def test_moe_in_block_zero_is_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "avatar-pro")

    def swap(wm):
        wm["vidu_blocks.0.x_mlp.experts.linear_fc1.weight"] = wm.pop(
            "vidu_blocks.0.x_mlp.linear_fc1.weight"
        )

    _edit_index(d, swap)
    with pytest.raises(fp.FingerprintMismatch) as e:
        fp.check_checkpoint(tmp_path, "avatar-pro", check_headers=False)
    assert any(v.startswith("moe:") for v in e.value.violations)


def test_present_dropped_final_keys_are_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "avatar-mini")
    _edit_index(
        d, lambda wm: wm.update({fp.DROPPED_FINAL_KEYS[0]: "model-00001-of-00002.safetensors"})
    )
    with pytest.raises(fp.FingerprintMismatch, match="dropped final_layer"):
        fp.check_checkpoint(tmp_path, "avatar-mini", check_headers=False)


def test_missing_key_and_missing_block_are_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "editing-pro")

    def drop(wm):
        del wm["vidu_blocks.3.x_mlp.router.expert_bias"]
        for k in [k for k in wm if k.startswith("vidu_blocks.28.")]:
            del wm[k]

    _edit_index(d, drop)
    with pytest.raises(fp.FingerprintMismatch) as e:
        fp.check_checkpoint(tmp_path, "editing-pro", check_headers=False)
    assert any("missing" in v for v in e.value.violations)
    assert any(v.startswith("layers:") for v in e.value.violations)


def test_refiner_key_set_is_fingerprinted(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "refiner-avatar")
    _edit_index(d, lambda wm: wm.pop("upscaler.res_blocks.3.conv2.weight"))
    with pytest.raises(fp.FingerprintMismatch, match="missing"):
        fp.check_checkpoint(tmp_path, "refiner-avatar", check_headers=False)
    # an Editing refiner is not an Avatar refiner
    dst = fp.checkpoint_dir(tmp_path / "x", "refiner-avatar")
    shutil.copytree(fp.checkpoint_dir(snapshot, "refiner-editing"), dst)
    with pytest.raises(fp.FingerprintMismatch):
        fp.check_checkpoint(tmp_path / "x", "refiner-avatar")


def _edit_headers(d: pathlib.Path, fn) -> None:
    import struct

    for f in d.glob("*.safetensors"):
        raw = f.read_bytes()
        (n,) = struct.unpack("<Q", raw[:8])
        hdr = json.loads(raw[8 : 8 + n])
        fn(hdr)
        blob = json.dumps(hdr).encode()
        f.write_bytes(struct.pack("<Q", len(blob)) + blob)


def test_header_shape_and_dtype_mismatch_is_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "avatar-pro")
    key = "vidu_blocks.1.x_mlp.experts.linear_fc1.weight"

    def halve_experts(h):
        if key in h:
            h[key]["shape"][1] //= 2  # 128 experts per rank instead of 256

    _edit_headers(d, halve_experts)
    with pytest.raises(fp.FingerprintMismatch, match="shape: " + key):
        fp.check_checkpoint(tmp_path, "avatar-pro")

    d2 = _copy(snapshot, tmp_path / "b", "avatar-mini")
    _edit_headers(
        d2,
        lambda h: (
            h["vidu_blocks.0.x_mlp.linear_fc1.weight"].update(dtype="F32")
            if "vidu_blocks.0.x_mlp.linear_fc1.weight" in h
            else None
        ),
    )
    with pytest.raises(fp.FingerprintMismatch, match="dtype"):
        fp.check_checkpoint(tmp_path / "b", "avatar-mini")


def test_manifest_disagreement_is_rejected(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "avatar-mini")
    man = json.loads((d / "export_manifest.json").read_text())
    man["dropped_source_keys"] = []
    man["tensor_bytes"] += 2
    (d / "export_manifest.json").write_text(json.dumps(man))
    with pytest.raises(fp.FingerprintMismatch) as e:
        fp.check_checkpoint(tmp_path, "avatar-mini", check_headers=False)
    assert any("tensor_bytes" in v for v in e.value.violations)
    assert any("dropped_source_keys" in v for v in e.value.violations)


def test_partial_shards_are_reported_and_optionally_refused(snapshot, tmp_path):
    d = _copy(snapshot, tmp_path, "editing-mini")
    next(d.glob("model-00002-*")).unlink()
    rep = fp.check_checkpoint(tmp_path, "editing-mini")
    assert rep.ok and rep.shards_checked == 1 and rep.shards_total == 2
    with pytest.raises(fp.FingerprintMismatch, match="shard"):
        fp.check_checkpoint(tmp_path, "editing-mini", require_all_shards=True)


def test_unknown_checkpoint_name():
    with pytest.raises(KeyError):
        fp.check_checkpoint(".", "avatar-ultra")


@pytest.mark.skipif(
    not os.environ.get("VIDU_S3_CHECKPOINT"), reason="set VIDU_S3_CHECKPOINT to a Vidu-S3 snapshot"
)
def test_real_snapshot_fingerprint():
    for name, rep in fp.check_all(os.environ["VIDU_S3_CHECKPOINT"]).items():
        assert rep.ok, rep.violations
