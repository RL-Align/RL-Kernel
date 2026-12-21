# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.8-27B 4- / 8-layer fixtures and length set (RFC #954 row 07)."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import struct
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen3_8.arch_fingerprint import load_arch_fingerprint, load_release_config
from rl_engine.models.qwen3_8.checkpoint_identity import load_checkpoint_manifest
from rl_engine.validation.fixtures import qwen3_8_lengths as lengths
from rl_engine.validation.fixtures import qwen3_8_slices as slices

CHECKPOINT_ENV = "RLK_QWEN38_CHECKPOINT_DIR"
REQUIRE_ENV = "RLK_QWEN38_REQUIRE_REAL"


@pytest.fixture(scope="module")
def manifest():
    return slices.load_slice_manifest()


def _template_shapes():
    """(dtype, shape) of every text-model tensor, from the row 02 fingerprint."""

    shapes = {}
    layer_types = load_release_config()["text_config"]["layer_types"]
    for template in load_arch_fingerprint().weight_schema["tensor_templates"]:
        key = template["key"]
        record = (template["dtype"], list(template["shape"]))
        if "{i}" in key:
            for layer in range(len(layer_types)):
                shapes[key.replace("{i}", str(layer))] = record
        else:
            shapes[key] = record
    return shapes


def test_manifest_is_pinned_to_the_row_01_checkpoint(manifest):
    checkpoint = load_checkpoint_manifest()
    assert manifest["revision"] == checkpoint.revision
    assert manifest["weight_snapshot_content_hash"] == checkpoint.weight_snapshot_content_hash
    assert manifest["full_model_evidence"] is False


def test_manifest_covers_exactly_the_sliced_layers(manifest):
    assert sorted(manifest["tensors"]) == slices.slice_tensor_names("l8")
    assert set(slices.slice_tensor_names("l4")) < set(slices.slice_tensor_names("l8"))
    assert manifest["fixtures"]["l4"]["tensor_count"] == 3 * 14 + 11 + 3
    assert manifest["fixtures"]["l8"]["tensor_count"] == 2 * (3 * 14 + 11) + 3
    assert manifest["fixtures"]["l4"]["layer_types"] == ["linear_attention"] * 3 + [
        "full_attention"
    ]
    assert (
        manifest["fixtures"]["l8"]["layer_types"] == manifest["fixtures"]["l4"]["layer_types"] * 2
    )


def test_manifest_shapes_match_the_row_02_fingerprint(manifest):
    expected = _template_shapes()
    for name, record in manifest["tensors"].items():
        assert (record["dtype"], record["shape"]) == expected[name], name
        assert record["size_bytes"] == 2 * math.prod(record["shape"]), name


def test_manifest_content_hashes_recompute(manifest):
    for fixture, record in manifest["fixtures"].items():
        names = slices.slice_tensor_names(fixture)
        assert slices.content_hash(manifest["tensors"], names) == record["content_sha256"]


def test_sliced_config_changes_only_the_layer_count():
    full = load_release_config()
    config = slices.sliced_config("l4")
    assert config.pop("rlk_fixture") == {"name": "l4", "full_model_evidence": False}
    text = config["text_config"]
    assert text["num_hidden_layers"] == 4 and len(text["layer_types"]) == 4
    for key in ("num_hidden_layers", "layer_types"):
        text[key] = full["text_config"][key]
    assert config == full


def test_unknown_fixture_and_missing_layer_fail_closed():
    with pytest.raises(slices.FixtureError, match="unknown fixture"):
        slices.slice_tensor_names("l64")
    keys = [name for name in slices.slice_tensor_names("l4") if ".layers.2." not in name]
    with pytest.raises(slices.FixtureError, match="checkpoint keys lack"):
        slices.slice_tensor_names("l4", keys)


def test_length_set_covers_both_tiers_within_limits():
    cases = lengths.load_length_set()
    by_tier = {tier: [c for c in cases if c["tier"] == tier] for tier in ("L0", "L1")}
    assert by_tier["L0"] and by_tier["L1"]
    assert max(c["prompt_len"] + c["response_len"] for c in by_tier["L0"]) == 1024
    assert (1024, 7168) in {(c["prompt_len"], c["response_len"]) for c in by_tier["L1"]}
    assert max(max(lengths.case_token_ids(c)) for c in cases) < lengths.TOKEN_ID_LIMIT


def test_length_set_streams_are_prefixes():
    assert lengths.token_ids("l0-full", 16) == lengths.token_ids("l0-full", 1024)[:16]
    assert lengths.token_ids("l0-full", 16) != lengths.token_ids("l0-chunk", 16)


@pytest.mark.parametrize(
    "tier, prompt, response",
    [("L0", 512, 513), ("L1", 1025, 100), ("L1", 1024, 7169), ("L1", 8, 8), ("L2", 8, 8)],
)
def test_length_set_rejects_lengths_outside_the_tier(tmp_path, tier, prompt, response):
    case = {
        "case_id": "bad",
        "tier": tier,
        "sequence_id": "bad",
        "prompt_len": prompt,
        "response_len": response,
    }
    case["token_sha256"] = lengths.token_sha256(lengths.case_token_ids(case))
    path = tmp_path / "length_set.json"
    path.write_text(json.dumps({"schema": lengths.SCHEMA, "cases": [case]}))
    with pytest.raises(ValueError, match="outside tier"):
        lengths.load_length_set(path)


def test_length_set_rejects_an_empty_set(tmp_path):
    path = tmp_path / "length_set.json"
    path.write_text(json.dumps({"schema": lengths.SCHEMA, "cases": []}))
    with pytest.raises(ValueError, match="no cases"):
        lengths.load_length_set(path)


def test_token_hash_is_the_torch_long_bytes():
    ids = lengths.token_ids("l0-short", 9)
    raw = torch.tensor(ids, dtype=torch.long).numpy().tobytes()
    assert lengths.token_sha256(ids) == hashlib.sha256(raw).hexdigest()


def _write_shard(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    save_file(tensors, str(path))


@pytest.fixture()
def synthetic(tmp_path):
    """A two-shard checkpoint with the real tensor names and tiny BF16 payloads."""

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    names = slices.slice_tensor_names("l8")
    generator = torch.Generator().manual_seed(0)
    tensors = {
        name: torch.randn(3, 1 + i % 4, generator=generator).to(torch.bfloat16)
        for i, name in enumerate(names)
    }
    weight_map = {name: f"model-{1 + i % 2}.safetensors" for i, name in enumerate(names)}
    for shard in set(weight_map.values()):
        _write_shard(
            checkpoint / shard, {n: t for n, t in tensors.items() if weight_map[n] == shard}
        )
    (checkpoint / slices.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))
    record = slices.assemble_manifest(
        slices.hash_tensors(checkpoint, names),
        identity={"revision": "synthetic"},
        layer_types=load_release_config()["text_config"]["layer_types"],
    )
    return checkpoint, tensors, weight_map, record


def test_materialize_is_byte_exact_and_verifiable(tmp_path, synthetic):
    checkpoint, tensors, _, record = synthetic
    target = slices.materialize(checkpoint, tmp_path / "l4", "l4", record)
    result = slices.verify_fixture(target, record)
    assert result["tensors_verified"] == 56 and result["full_model_evidence"] is False
    from safetensors.torch import load_file

    loaded = load_file(str(target / slices.WEIGHTS_FILE))
    assert sorted(loaded) == slices.slice_tensor_names("l4")
    for name in loaded:
        assert torch.equal(loaded[name].view(torch.uint16), tensors[name].view(torch.uint16))
    config = json.loads((target / slices.CONFIG_FILE).read_text())
    assert config["text_config"]["num_hidden_layers"] == 4
    with pytest.raises(slices.FixtureError, match="refusing to overwrite"):
        slices.materialize(checkpoint, target, "l4", record)


@pytest.mark.parametrize("key", ["revision", "content_sha256"])
def test_verify_rejects_a_stale_fixture_record(tmp_path, synthetic, key):
    checkpoint, _, _, record = synthetic
    target = slices.materialize(checkpoint, tmp_path / "l4", "l4", record)
    path = target / slices.RECORD_FILE
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale[key] = "0" * 40
    path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(slices.FixtureError, match="disagrees"):
        slices.verify_fixture(target, record)
    (target / slices.WEIGHTS_FILE).unlink()
    with pytest.raises(slices.FixtureError, match="refusing to overwrite"):
        slices.materialize(checkpoint, target, "l4", record)


def test_materialize_leaves_nothing_behind_when_a_write_fails(tmp_path, synthetic, monkeypatch):
    checkpoint, _, _, record = synthetic

    def fail(*args, **kwargs):
        raise OSError("disk full")

    target = tmp_path / "l4"
    with monkeypatch.context() as patch:
        patch.setattr(slices, "sliced_config", fail)
        with pytest.raises(OSError, match="disk full"):
            slices.materialize(checkpoint, target, "l4", record)
    assert not list(target.iterdir())
    slices.materialize(checkpoint, target, "l4", record)


def test_materialize_rejects_changed_source_bytes(tmp_path, synthetic):
    checkpoint, tensors, weight_map, record = synthetic
    name = slices.slice_tensor_names("l4")[0]
    shard = weight_map[name]
    changed = {n: t.clone() for n, t in tensors.items() if weight_map[n] == shard}
    changed[name].view(torch.uint16)[0, 0] ^= 1
    _write_shard(checkpoint / shard, changed)
    with pytest.raises(slices.FixtureError, match="source bytes differ"):
        slices.materialize(checkpoint, tmp_path / "l4", "l4", record)
    assert not list((tmp_path / "l4").glob("*.safetensors*"))


def test_verify_rejects_a_changed_fixture_and_a_changed_manifest(tmp_path, synthetic):
    checkpoint, _, _, record = synthetic
    target = slices.materialize(checkpoint, tmp_path / "l8", "l8", record)
    weights = target / slices.WEIGHTS_FILE
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(bytes(data))
    with pytest.raises(slices.FixtureError, match="differs from the slice manifest"):
        slices.verify_fixture(target, record)
    record["tensors"]["lm_head.weight"]["sha256"] = "0" * 64
    with pytest.raises(slices.FixtureError, match="content hash"):
        slices.materialize(checkpoint, tmp_path / "again", "l4", record)


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("text_config", "num_hidden_layers", 8),
        ("text_config", "hidden_size", 8),
        ("rlk_fixture", "full_model_evidence", True),
    ],
)
def test_verify_rejects_a_changed_config(tmp_path, synthetic, section, key, value):
    checkpoint, _, _, record = synthetic
    target = slices.materialize(checkpoint, tmp_path / "l4", "l4", record)
    path = target / slices.CONFIG_FILE
    config = json.loads(path.read_text())
    config[section][key] = value
    path.write_text(json.dumps(config))
    with pytest.raises(slices.FixtureError, match="sliced pinned config"):
        slices.verify_fixture(target, record)


def _real_checkpoint() -> Path:
    value = os.environ.get(CHECKPOINT_ENV)
    if not value:
        if os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail(f"{REQUIRE_ENV}=1 but {CHECKPOINT_ENV} is unset")
        pytest.skip(f"set {CHECKPOINT_ENV} to check the real slices")
    return Path(value)


def _transformers_qwen3_5():
    try:
        return importlib.import_module("transformers.models.qwen3_5")
    except ImportError as exc:
        if os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail(f"{REQUIRE_ENV}=1 but transformers has no qwen3_5: {exc}")
        pytest.skip(f"transformers has no qwen3_5: {exc}")


@pytest.mark.parametrize(
    "require, outcome", [("1", pytest.fail.Exception), ("0", pytest.skip.Exception)]
)
def test_missing_transformers_model_fails_when_the_real_check_is_required(
    monkeypatch, require, outcome
):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setenv(REQUIRE_ENV, require)
    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(outcome):
        _transformers_qwen3_5()


def _checkpoint_tensors(checkpoint: Path, names):
    from safetensors import safe_open

    weight_map = json.loads((checkpoint / slices.INDEX_FILE).read_text())["weight_map"]
    for shard in sorted({weight_map[name] for name in names}):
        with safe_open(str(checkpoint / shard), framework="pt", device="cuda") as source:
            for name in names:
                if weight_map[name] == shard:
                    yield name, source.get_tensor(name)


@pytest.mark.real_checkpoint
def test_real_checkpoint_matches_the_slice_manifest(manifest):
    assert slices.hash_tensors(_real_checkpoint(), sorted(manifest["tensors"])) == (
        manifest["tensors"]
    )


@pytest.mark.real_checkpoint
@pytest.mark.parametrize("fixture", ["l4", "l8"])
def test_real_slice_loads_as_a_complete_text_model(fixture):
    """Loadability only: transformers' reference path, not strict or native-parity evidence."""

    checkpoint = _real_checkpoint()
    if not torch.cuda.is_available():
        if os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail(f"{REQUIRE_ENV}=1 but no CUDA device is visible")
        pytest.skip("loading a slice needs a GPU")
    transformers = _transformers_qwen3_5()
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(**slices.sliced_config(fixture)["text_config"])
    with torch.device("meta"):
        model = transformers.Qwen3_5ForCausalLM(config)
    state = {
        slices.text_tensor_name(name): tensor
        for name, tensor in _checkpoint_tensors(checkpoint, slices.slice_tensor_names(fixture))
    }
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert (missing, unexpected) == ([], [])
    # Buffers are not in the checkpoint; rebuild the ones created on the meta device.
    model.model.rotary_emb = type(model.model.rotary_emb)(config, device="cuda")
    case = next(c for c in lengths.load_length_set() if c["case_id"] == "l0-chunk-p64-r64")
    input_ids = torch.tensor([lengths.case_token_ids(case)], device="cuda")
    with torch.no_grad():
        logits = model.eval()(input_ids=input_ids, use_cache=False).logits
    assert logits.shape == (1, 128, config.vocab_size)
    assert bool(torch.isfinite(logits.float()).all())
