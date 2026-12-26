# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 weight loading fails closed: wrong variant, config, shape, bytes or provenance."""

from __future__ import annotations

import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.muse_glimmer import workload as w
from rl_engine.models.muse_glimmer.loader import PROVENANCE_FILE, open_weight_source
from rl_engine.models.muse_glimmer.model import MuseConfig, MuseModel, MuseWeights
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from tools.weights.make_museglimmer_toy_checkpoint import make_toy_checkpoint, toy_text_config
from tools.weights.muse_glimmer_layer_cut import cut_checkpoint

Err = w.MuseGlimmerWorkloadError
K_PROJ = "model.language_model.layers.1.self_attn.k_proj.weight"


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return make_toy_checkpoint(tmp_path_factory.mktemp("toy") / "ckpt", layers=8)


@pytest.fixture()
def copy(toy, tmp_path):
    return shutil.copytree(toy, tmp_path / "copy")


def _edit_json(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def _shard(root, name):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    return root / index["weight_map"][name]


def test_toy_requires_explicit_fixture(toy):
    with pytest.raises(Err, match="fixture=True"):
        MuseWeights.from_checkpoint(toy, "1.0")
    weights = MuseWeights.from_checkpoint(toy, "1.0", fixture=True, layers=3)
    assert weights.config.num_layers == 3 and weights.layers[-1].next_input_layernorm is None
    assert weights.provenance["note"] == "toy fixture, not Muse Glimmer weights"
    assert not weights.closeout_eligible


@pytest.mark.parametrize("variant", ["1.5", "2.0"])
def test_wrong_variant_refused(toy, variant):
    with pytest.raises(Err, match="variant"):
        MuseWeights.from_checkpoint(toy, variant, fixture=True)


def test_variant_is_an_input_not_a_constant(tmp_path):
    root = make_toy_checkpoint(tmp_path / "v15", variant="1.5", layers=4)
    weights = MuseWeights.from_checkpoint(root, "1.5", fixture=True)
    assert weights.config.variant.name == "1.5"
    assert weights.config.max_context == 131072  # 1.5 pins 1048576; kernels certify 131072
    with pytest.raises(Err, match="variant"):
        MuseWeights.from_checkpoint(root, "1.0", fixture=True)


@pytest.mark.parametrize(
    "key,value",
    [
        ("qk_scale_factor", 3.0),
        ("head_dim", 64),
        ("sliding_window", 4096),
        ("final_logit_softcapping", 30.0),
        ("max_position_embeddings", 4096),
    ],
)
def test_config_drift_refused(copy, key, value):
    _edit_json(copy / "config.json", lambda c: c["text_config"].update({key: value}))
    with pytest.raises(Err, match=key):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


def test_layer_schedule_refused(copy):
    def edit(c):
        c["text_config"]["layer_types"][3] = "sliding_attention"

    _edit_json(copy / "config.json", edit)
    with pytest.raises(Err, match="schedule"):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


def test_wrong_shape_refused(copy):
    path = _shard(copy, K_PROJ)
    tensors = load_file(str(path))
    tensors[K_PROJ] = tensors[K_PROJ][:-1].contiguous()
    save_file(tensors, str(path))
    with pytest.raises(Err, match="header"):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


def test_tampered_bytes_refused(copy):
    path = _shard(copy, K_PROJ)
    tensors = load_file(str(path))
    tensors[K_PROJ] = tensors[K_PROJ].neg().contiguous()
    save_file(tensors, str(path))
    with pytest.raises(Err, match="sha256"):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


def test_fused_projection_refused(copy):
    def edit(index):
        index["weight_map"]["model.language_model.layers.0.self_attn.qkv_proj.weight"] = "x"

    _edit_json(copy / "model.safetensors.index.json", edit)
    with pytest.raises(Err, match="fused"):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


@pytest.mark.parametrize("kind", ["pinned", "mystery", None])
def test_unknown_provenance_refused(copy, kind):
    _edit_json(copy / PROVENANCE_FILE, lambda p: p.update(kind=kind))
    with pytest.raises(Err, match="provenance kind"):
        MuseWeights.from_checkpoint(copy, "1.0", fixture=True)


def test_layer_cut_claim_needs_the_pinned_source(copy):
    _edit_json(copy / PROVENANCE_FILE, lambda p: p.update(kind="layer_cut", layers=8))
    with pytest.raises(Err, match="pinned snapshot"):
        MuseWeights.from_checkpoint(copy, "1.0")
    identity = w.load_manifest().model_identity
    source = {"revision": identity["revision"], "config_sha256": identity["config_sha256"]}
    _edit_json(copy / PROVENANCE_FILE, lambda p: p.update(source=source))
    with pytest.raises(Err, match="without hashing every pinned shard"):
        MuseWeights.from_checkpoint(copy, "1.0")
    shards = [s["filename"] for s in identity["weight_snapshot"]["shards"]]
    _edit_json(
        copy / PROVENANCE_FILE, lambda p: p.update(source={**source, "shards_hashed": shards})
    )
    with pytest.raises(Err, match="drifts"):  # toy widths are not the pinned config
        MuseWeights.from_checkpoint(copy, "1.0")


def test_pinned_snapshot_needs_pinned_bytes(tmp_path):
    root = tmp_path
    text = w.load_manifest().text_config
    config = {"architectures": ["MuseGlimmerForConditionalGeneration"], "text_config": text}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(Err, match="config.json sha256"):
        open_weight_source(root, "1.0")
    with pytest.raises(Err, match="config.json sha256"):
        MuseWeights.from_checkpoint(root, "1.5")


def test_config_envelope_and_layers():
    text = toy_text_config("1.0", layers=8)
    with pytest.raises(Err, match="layers"):
        MuseConfig.from_text_config(text, "1.0", layers=9)
    cfg = MuseConfig.from_text_config(text, "1.0", layers=5)
    assert cfg.layer_types == tuple(w.expected_layer_types(5))
    with pytest.raises(Err, match="max_position_embeddings"):
        MuseConfig.from_text_config(text, "1.5")


def test_cut_tool_keeps_leading_layers(toy, tmp_path):
    with pytest.raises(Err, match="fixture=True"):
        cut_checkpoint(toy, tmp_path / "refused", layers=4, variant="1.0")
    cut = cut_checkpoint(toy, tmp_path / "cut", layers=4, variant="1.0", fixture=True)
    record = json.loads((cut / PROVENANCE_FILE).read_text())
    assert record["layers"] == 4 and record["source"]["kind"] == "toy_fixture"
    a = MuseModel(MuseWeights.from_checkpoint(cut, "1.0", fixture=True), backend="reference")
    b = MuseModel(
        MuseWeights.from_checkpoint(toy, "1.0", fixture=True, layers=4), backend="reference"
    )
    ids = torch.arange(30) % 512
    layout = MuseStepLayout.from_lens([30])
    assert torch.equal(a.forward_train(ids, layout), b.forward_train(ids, layout))
    with pytest.raises(ValueError, match="fewer"):
        cut_checkpoint(toy, tmp_path / "whole", layers=8, variant="1.0", fixture=True)
