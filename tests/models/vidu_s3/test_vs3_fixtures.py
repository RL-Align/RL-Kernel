# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 06 ``capacity_and_fixture``: capacity table and hash-pinned fixture builder."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.vidu_s3 import capacity as cap
from rl_engine.models.vidu_s3 import fingerprint as fp
from rl_engine.models.vidu_s3 import fixtures as fx
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.loader import _partition_axis
from rl_engine.reference.vidu_s3.block import random_block_weights

# --------------------------------------------------------------------------- capacity


def test_derived_bytes_equal_pinned_manifests():
    assert cap.check_capacity() == []


def test_capacity_table_headline_numbers():
    rows = {r["name"]: r for r in cap.capacity_table()}
    assert 265 < rows["avatar-pro"]["gb"] < 267  # Pro BF16 ~266 GB
    assert 38 < rows["avatar-mini"]["gb"] < 39  # Mini ~38 GB
    assert rows["editing-pro"]["gb"] < rows["avatar-pro"]["gb"]
    assert rows["refiner-avatar"]["precision"] == "int8"
    # TP shrinks the per-rank footprint; replicated tensors keep it above bytes / tp
    pro = rows["avatar-pro"]
    assert pro["per_rank_gb"][1] > pro["per_rank_gb"][4] > pro["per_rank_gb"][8]
    assert pro["per_rank_gb"][4] > pro["gb"] / 4
    assert rows["avatar-mini"]["expert_bytes"] == 0 < pro["expert_bytes"]


def test_encoder_rows_carry_no_invented_sizes():
    rows = cap.encoder_table()
    assert {r["name"] for r in rows} >= {"text_encoder", "video_vae", "wav2vec", "audio_vae"}
    assert all(r["bytes"] is None for r in rows)
    sized = cap.encoder_table({"lightvae": 123})
    assert [r["bytes"] for r in sized if r["name"] == "lightvae"] == [123]


def test_fixture_capacity_is_a_small_fraction():
    full = cap.PINNED["avatar-pro"][0]
    assert cap.fixture_bytes("avatar-pro", (0, 1)) < 0.05 * full
    assert cap.fixture_bytes("avatar-pro", (0, 1, 2, 3)) < 0.15 * full
    assert cap.fixture_bytes("avatar-mini", (0, 1)) < cap.fixture_bytes("avatar-mini", range(4))


# --------------------------------------------------------------------------- fixtures


def _shard(name: str, t: torch.Tensor) -> torch.Tensor:
    axis = _partition_axis(name)
    if axis is None:
        return t
    return torch.stack(list(t.chunk(fp.TP, dim=axis)))


def _write_checkpoint(root: pathlib.Path, variant: str, cfg, layers: int, *, tp_sharded: bool):
    d = fp.checkpoint_dir(root, variant)
    d.mkdir(parents=True)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(layers):
        for k, t in random_block_weights(cfg, layer, seed=3).items():
            tensors[f"vidu_blocks.{layer}.{k}"] = _shard(k, t) if tp_sharded else t
    for k, t in S.random_global_weights(cfg, seed=3).items():
        tensors[k] = t
    names = sorted(tensors)
    wm = {}
    for i, half in enumerate((names[::2], names[1::2])):
        f = f"model-0000{i + 1}-of-00002.safetensors"
        save_file({k: tensors[k].contiguous() for k in half}, str(d / f))
        wm.update({k: f for k in half})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))


def _spec(name: str, variant: str, layers: int, ids: tuple[int, ...]) -> fx.FixtureSpec:
    return fx.FixtureSpec(name, variant, ids, config=S.tiny_config(variant, layers))


@pytest.fixture(scope="module")
def pro_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("pro")
    _write_checkpoint(root, "avatar-pro", S.tiny_config("avatar-pro", 4), 4, tp_sharded=True)
    return root


@pytest.fixture(scope="module")
def mini_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("mini")
    _write_checkpoint(root, "avatar-mini", S.tiny_config("avatar-mini", 4), 4, tp_sharded=False)
    return root


def test_fixture_registry():
    assert set(fx.FIXTURES) == {
        "avatar-pro-2L",
        "avatar-pro-4L",
        "avatar-mini-2L",
        "avatar-mini-4L",
    }
    two = fx.FIXTURES["avatar-pro-2L"]
    assert two.layer_ids == (0, 1)
    assert not two.cfg.is_moe_layer(0) and two.cfg.is_moe_layer(1)  # dense block 0 + MoE block 1
    assert fx.FIXTURES["avatar-pro-4L"].layer_ids == (0, 1, 2, 3)
    assert not fx.FIXTURES["avatar-mini-2L"].cfg.is_moe


def test_tp4_unshard_roundtrip_matches_source_weights(pro_root):
    spec = _spec("t", "avatar-pro", 4, (0, 1))
    blocks, globals_ = fx.load_tensors(pro_root, spec)
    cfg = spec.cfg
    for layer, w in zip(spec.layer_ids, blocks):
        for k, t in random_block_weights(cfg, layer, seed=3).items():
            assert torch.equal(w[k], t), k
    # the pinned fixtures leave the audio embed out (row 24): their inputs are hidden states
    pinned = {k for k in S.global_weight_shapes(cfg) if k.startswith(fx.GLOBAL_PREFIXES)}
    assert set(globals_) == pinned
    assert (
        any(not cfg.is_moe_layer(i) for i in spec.layer_ids)
        and "x_mlp.experts.linear_fc1.weight" in blocks[1]
    )


@pytest.mark.parametrize(
    "variant,root_fixture", [("avatar-pro", "pro_root"), ("avatar-mini", "mini_root")]
)
def test_pin_is_reproducible_and_builds_a_fixture(variant, root_fixture, request):
    root = request.getfixturevalue(root_fixture)
    spec = _spec("t", variant, 4, (0, 1, 2, 3))
    f1, pin1 = fx.build_fixture(root, "t", spec=spec)
    f2, pin2 = fx.build_fixture(root, "t", pin=pin1, spec=spec)  # pin verifies
    assert pin1 == pin2 and fx.verify_pin(pin1, pin2) == []
    assert f1.layer_ids == (0, 1, 2, 3) and f1.is_pro == (variant == "avatar-pro")
    assert pin1["schema"] == fx.PIN_SCHEMA
    assert pin1["code_revision"].startswith("8bbc0e7f") and pin1["weights_revision"].startswith(
        "7c4b7ba8"
    )


def test_changed_tensor_breaks_the_pin(pro_root, tmp_path):
    spec = _spec("t", "avatar-pro", 4, (0, 1))
    _, pin = fx.build_fixture(pro_root, "t", spec=spec)
    blocks, globals_ = fx.load_tensors(pro_root, spec)
    blocks[1]["x_adamod.modulate_proj.bias"] = blocks[1]["x_adamod.modulate_proj.bias"].clone()
    blocks[1]["x_adamod.modulate_proj.bias"][0] += 1
    bad = fx.verify_pin(pin, fx.compute_pin(spec, blocks, globals_))
    assert any("x_adamod.modulate_proj.bias" in b for b in bad) and "overall digest differs" in bad
    other = dict(pin, layer_ids=[0, 1, 2])
    assert any(b.startswith("layer_ids") for b in fx.verify_pin(other, pin))
    with pytest.raises(ValueError, match="does not match its pin"):
        fx.build_fixture(pro_root, "t", pin=dict(pin, digest="0" * 64), spec=spec)


def test_wrong_layer_count_or_missing_block_fails_closed(pro_root):
    spec = fx.FixtureSpec("t", "avatar-pro", (0, 1, 2, 3, 4), config=S.tiny_config("avatar-pro", 5))
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        fx.load_tensors(pro_root, spec)


def test_released_fixtures_require_the_fingerprint(pro_root):
    # the tiny checkpoint is not the released architecture: the real spec must refuse it
    with pytest.raises(Exception):
        fx.build_fixture(pro_root, "avatar-pro-2L")


def test_pin_is_never_written_inside_the_repo(tmp_path):
    repo = pathlib.Path(__file__).resolve().parents[3]
    with pytest.raises(ValueError, match="inside the repo"):
        fx.write_pin({"digest": "x"}, repo / "pin.json")
    out = fx.write_pin({"digest": "x"}, tmp_path / "pins" / "p.json")
    assert json.loads(out.read_text()) == {"digest": "x"}


def test_no_weight_artifacts_are_tracked():
    repo = pathlib.Path(__file__).resolve().parents[3]
    ls = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True)
    if ls.returncode:
        pytest.skip("not a git checkout (source snapshot)")
    files = ls.stdout.split()
    vidu = [f for f in files if "vidu_s3" in f or "vs3" in f]
    assert not [
        f for f in vidu if f.endswith((".safetensors", ".pt", ".pth", ".bin", ".npy", "pin.json"))
    ]


@pytest.mark.skipif(
    not os.environ.get("VIDU_S3_CHECKPOINT"), reason="set VIDU_S3_CHECKPOINT to a Vidu-S3 snapshot"
)
def test_real_mini_2l_fixture_builds_and_pins():
    root = os.environ["VIDU_S3_CHECKPOINT"]
    f1, pin = fx.build_fixture(root, "avatar-mini-2L")
    _, again = fx.build_fixture(root, "avatar-mini-2L", pin=pin)
    assert again["digest"] == pin["digest"] and f1.layer_ids == (0, 1)
