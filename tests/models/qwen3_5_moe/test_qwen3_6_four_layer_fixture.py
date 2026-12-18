# SPDX-License-Identifier: Apache-2.0
"""Check the hybrid checkpoint slice and its acceptance boundary."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, sleep
from typing import cast

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rl_engine.validation.fixtures import reject_if_diagnostic_fixture
from tests.models.qwen3_5_moe import fixture
from tests.models.qwen3_5_moe._synthetic import build_synthetic_test_checkpoint

LAYERS = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
LM = "model.language_model."
VISUAL = "model.visual.patch_embed.proj.weight"
# Eager transformers and SGLang's triton path agree on the bf16 synthetic fixture
# first-token logprob to ~1.85e-3 on RTX 5060; 1e-2 gives ~5x bf16 rounding margin.
SYNTHETIC_LOGPROB_TOLERANCE = 0.01
# Keep a wider bf16 tolerance for the full 248,320-vocab real-weight slice path.
REAL_LOGPROB_TOLERANCE = 0.05


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data))


def test_official_topology() -> None:
    spec = fixture.DiagnosticTopologySpec.from_manifest()
    assert spec.num_hidden_layers == 40
    assert spec.layer_types == tuple(LAYERS * 10)
    assert spec.synthetic_scaled is False
    expected = {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "tie_word_embeddings": False,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "attn_output_gate": True,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
    }
    assert {key: spec.config_fingerprint[key] for key in expected} == expected


@pytest.mark.parametrize("scaled_marker", [False, True])
def test_official_identity_cannot_mask_a_smaller_topology(
    tmp_path: Path, scaled_marker: bool
) -> None:
    data = _read(fixture.DEFAULT_MANIFEST_PATH)
    data["model_identity"]["config_fingerprint"]["num_hidden_layers"] = 4
    data["synthetic_scaled"] = scaled_marker
    manifest = tmp_path / "manifest.json"
    _write(manifest, data)
    with pytest.raises(fixture.FixtureError, match="40|official"):
        fixture.DiagnosticTopologySpec.from_manifest(manifest)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_synthetic_test_checkpoint(tmp_path_factory.mktemp("qwen36-source"))


def test_include_visual_requires_bool(checkpoint: tuple[Path, Path], tmp_path: Path) -> None:
    root, manifest = checkpoint
    invalid_visual = cast(bool, 1)
    with pytest.raises(fixture.FixtureError, match="include_visual"):
        fixture.build(root, tmp_path / "slice", manifest, include_visual=invalid_visual)


@pytest.mark.parametrize("include_visual", [True, False])
def test_slice_preserves_real_format(
    checkpoint: tuple[Path, Path], tmp_path: Path, include_visual: bool
) -> None:
    source, manifest = checkpoint
    root = tmp_path / "source"
    shutil.copytree(source, root)
    for name in fixture.EXTRA_FILES:
        (root / name).write_bytes(name.encode())
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest, 4, include_visual=include_visual)
    index = _read(root / "model.safetensors.index.json")["weight_map"]
    names = sorted(
        name
        for name in index
        if name.startswith(tuple(f"{LM}layers.{i}." for i in range(4)))
        or name in {f"{LM}embed_tokens.weight", f"{LM}norm.weight", "lm_head.weight"}
        or (include_visual and name.startswith("model.visual."))
    )
    with safe_open(out / "model.safetensors", framework="pt") as sliced:
        assert sorted(sliced.keys()) == names
        assert sliced.metadata() == {"format": "pt"}
        for source_file in sorted({index[name] for name in names}):
            with safe_open(root / source_file, framework="pt") as source:
                for name in names:
                    if index[name] == source_file:
                        assert torch.equal(sliced.get_tensor(name), source.get_tensor(name))

    assert _read(out / fixture.RECORD) == record
    fingerprint = _read(manifest)["model_identity"]["config_fingerprint"]
    if include_visual:
        fingerprint["vision_config"] = _read(root / "config.json")["vision_config"]
    assert record == {
        "fixture": "qwen3_6_35b_a3b_first4_layers",
        "source": fixture.SOURCE,
        "model_id": _read(manifest)["model_identity"]["model_id"],
        "revision": _read(manifest)["model_identity"]["revision"],
        "manifest_id": _read(manifest)["manifest_id"],
        "layers": 4,
        "layer_types": LAYERS,
        "source_shards": {
            name: fixture.sha256_file(root / name) for name in {index[key] for key in names}
        },
        "tensors": len(names),
        "tensor_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "model_safetensors_sha256": fixture.sha256_file(out / "model.safetensors"),
        "config_sha256": fixture.sha256_file(out / "config.json"),
        "config_fingerprint": fingerprint,
        "copied_files": {name: fixture.sha256_file(out / name) for name in fixture.EXTRA_FILES},
        "tokenizer_mismatches": {},
        "config_changes": {
            "text_config.num_hidden_layers": 4,
            "text_config.layer_types": "first 4",
            "text_config.mtp_num_hidden_layers": 0,
        },
        "dropped": (
            "MTP tensors (vision tower kept, unused by text requests)"
            if include_visual
            else "MTP and vision tensors"
        ),
        "include_visual": include_visual,
        "diagnostic_only": True,
        "full_model_acceptance_eligible": False,
    }
    for name in fixture.EXTRA_FILES:
        assert (out / name).read_bytes() == name.encode()

    loaded = fixture.load(out, verify_weights=True)
    assert loaded["diagnostic_topology"] is True
    assert loaded["diagnostic_only"] is True
    assert loaded["full_model_acceptance_eligible"] is False
    assert loaded["weights_verified"] is True
    assert loaded["include_visual"] is include_visual
    assert fixture.describe(out) == {**loaded, "weights_verified": False}
    with pytest.raises(fixture.FixtureError, match="acceptance"):
        reject_if_diagnostic_fixture(out)


def test_default_slice_is_text_only(checkpoint: tuple[Path, Path], tmp_path: Path) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest)
    assert record["include_visual"] is False
    assert record["dropped"] == "MTP and vision tensors"
    with safe_open(out / "model.safetensors", framework="pt") as sliced:
        assert not any(name.startswith("model.visual.") for name in sliced.keys())
    loaded = fixture.load(out)
    assert loaded["include_visual"] is False
    assert loaded["diagnostic_topology"] is True


@pytest.mark.parametrize("layers", [4, 40])
def test_acceptance_requires_full_tensor_inventory(tmp_path: Path, layers: int) -> None:
    root, manifest = build_synthetic_test_checkpoint(tmp_path / "source", layers=40)
    reject_if_diagnostic_fixture(root, manifest_path=manifest)
    out = tmp_path / "slice"
    fixture.build(root, out, manifest, layers)
    (out / fixture.RECORD).unlink()
    assert fixture.describe(out) is None
    config_path = out / "config.json"
    config = _read(config_path)
    config["text_config"]["num_hidden_layers"] = 40
    _write(config_path, config)
    match = "layer_types" if layers == 4 else "mtp_num_hidden_layers"
    with pytest.raises(fixture.FixtureError, match=match):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)

    shutil.copyfile(root / "config.json", config_path)
    with pytest.raises(fixture.FixtureError, match="tensor inventory"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)
    index = "model.safetensors.index.json"
    shutil.copyfile(root / index, out / index)
    with pytest.raises(fixture.FixtureError, match="Cannot read weight header"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)
    for shard in root.glob("model-*.safetensors"):
        shutil.copyfile(shard, out / shard.name)
    with pytest.raises(fixture.FixtureError, match="tensor inventory"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)

    (out / index).write_bytes((out / index).read_bytes() + b" ")
    with pytest.raises(fixture.FixtureError, match="index sha256"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)


def test_acceptance_verifies_pinned_weight_bytes(tmp_path: Path) -> None:
    root, manifest = build_synthetic_test_checkpoint(tmp_path / "source", layers=40)
    out = tmp_path / "slice"
    fixture.build(root, out, manifest, layers=40)
    (out / fixture.RECORD).unlink()
    shutil.copyfile(root / "config.json", out / "config.json")

    snapshot = _read(manifest)["model_identity"]["weight_snapshot"]
    filenames = [shard["filename"] for shard in snapshot["shards"]]
    tensors = {}
    for name in filenames:
        tensors.update(load_file(root / name))
    weights = out / "model.safetensors"
    save_file(tensors, weights)
    with pytest.raises(fixture.FixtureError, match="single-file weights"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)

    index = snapshot["index_file"]
    for name in [index, *filenames]:
        shutil.copyfile(root / name, out / name)
    with pytest.raises(fixture.FixtureError, match="single-file weights"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest)
    weights.unlink()
    reject_if_diagnostic_fixture(out, manifest_path=manifest)

    shard_path = out / filenames[-1]
    original = shard_path.read_bytes()
    shard_path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    reject_if_diagnostic_fixture(out, manifest_path=manifest, verify_weights=False)
    with pytest.raises(fixture.FixtureError, match=f"{shard_path.name}: shard sha256"):
        reject_if_diagnostic_fixture(out, manifest_path=manifest, verify_weights=True)


@pytest.mark.parametrize(
    "field",
    [
        "source",
        "include_visual",
        "diagnostic_only",
        "full_model_acceptance_eligible",
        "config_sha256",
    ],
)
def test_load_requires_record_fields(
    checkpoint: tuple[Path, Path], tmp_path: Path, field: str
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest)
    del record[field]
    _write(out / fixture.RECORD, record)
    with pytest.raises(fixture.FixtureError, match=field):
        fixture.load(out)


def test_tokenizer_mirror_mismatch(
    checkpoint: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, original_manifest = checkpoint
    root = tmp_path / "source"
    shutil.copytree(source, root)
    manifest = _read(original_manifest)
    matching = "tokenizer.json"
    additional = "added_tokens.json"
    differing = "tokenizer_config.json"
    missing = "merges.txt"
    (root / matching).write_text("matching")
    (root / additional).write_text("{}")
    (root / differing).write_text("mirror")
    matching_sha = fixture.sha256_file(root / matching)
    additional_sha = fixture.sha256_file(root / additional)
    expected = "a" * 64
    actual = fixture.sha256_file(root / differing)
    manifest["model_identity"]["tokenizer_snapshot"]["files"] = {
        matching: matching_sha,
        additional: additional_sha,
        differing: expected,
        missing: expected,
    }
    manifest_path = root / "manifest.json"
    _write(manifest_path, manifest)

    out = tmp_path / "relaxed"
    record = fixture.build(root, out, manifest_path)
    assert record["copied_files"] == {
        matching: matching_sha,
        additional: additional_sha,
        differing: actual,
    }
    assert record["tokenizer_mismatches"] == {
        differing: {"expected": expected, "actual": actual, "status": "mismatch"},
        missing: {"expected": expected, "actual": None, "status": "missing"},
    }
    assert fixture.load(out)["tokenizer_mismatches"] == record["tokenizer_mismatches"]

    pins = manifest["model_identity"]["tokenizer_snapshot"]["files"]
    (root / missing).write_text("merges")
    pins[missing] = fixture.sha256_file(root / missing)
    _write(manifest_path, manifest)

    out = tmp_path / "strict"
    args = [
        "slice",
        "--shards",
        str(root),
        "--out",
        str(out),
        "--manifest",
        str(manifest_path),
        "--strict-tokenizer",
        "--skip-source-sha256",
    ]
    assert fixture.main(args) == 1
    assert differing in capsys.readouterr().err
    assert not out.exists()

    (root / differing).unlink()
    assert fixture.main(args) == 1
    assert "missing pinned tokenizer file" in capsys.readouterr().err
    pins[differing] = actual
    (root / differing).write_text("mirror")
    _write(manifest_path, manifest)
    assert fixture.main(args) == 0
    assert json.loads(capsys.readouterr().out)["tokenizer_mismatches"] == {}


def test_smaller_slice_has_no_hybrid_diagnostic(
    checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
    root, manifest = checkpoint
    fixture.build(root, tmp_path / "slice", manifest, 2)
    assert not fixture.load(tmp_path / "slice")["diagnostic_topology"]
    with pytest.raises(fixture.FixtureError, match="topology"):
        fixture.run_forward_diagnostic(tmp_path / "slice", device="cpu")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_hidden_layers", 8),
        ("hidden_size", 128),
        ("num_experts", 8),
        ("linear_num_value_heads", 8),
        ("mtp_num_hidden_layers", 1),
        ("layer_types", ["linear_attention"] * 4),
    ],
)
def test_load_refuses_changed_config(
    checkpoint: tuple[Path, Path], tmp_path: Path, field: str, value: object
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest)
    config = _read(out / "config.json")
    config["text_config"][field] = value
    _write(out / "config.json", config)
    with pytest.raises(fixture.FixtureError, match="config.json sha256"):
        fixture.load(out)
    record["config_sha256"] = fixture.sha256_file(out / "config.json")
    _write(out / fixture.RECORD, record)
    with pytest.raises(fixture.FixtureError, match=field):
        fixture.load(out)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("text_config", "rope_parameters", "mrope_section"), [11.0, 11.0, 10.0]),
        (("text_config", "rope_parameters", "mrope_section"), [1.0, 1.0, 0.0]),
        (("text_config", "rope_parameters", "mrope_section"), [True, True, False]),
        (("vision_config", "num_heads"), 8),
        (("vision_config", "num_heads"), 2.0),
    ],
)
def test_load_rejects_changed_geometry_with_matching_config_sha256(
    checkpoint: tuple[Path, Path], tmp_path: Path, path: tuple[str, ...], value: object
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest, include_visual=True)
    config_path = out / "config.json"
    config = _read(config_path)
    geometry = config
    for key in path[:-1]:
        geometry = geometry[key]
    geometry[path[-1]] = value
    _write(config_path, config)
    record["config_sha256"] = fixture.sha256_file(config_path)
    _write(out / fixture.RECORD, record)
    with pytest.raises(fixture.FixtureError, match=path[-1]):
        fixture.load(out)


@pytest.mark.parametrize(
    ("name", "wrong_shape"),
    [
        (f"{LM}layers.0.linear_attn.in_proj_z.weight", False),
        (f"{LM}layers.3.self_attn.k_norm.weight", False),
        (f"{LM}layers.3.mlp.experts.down_proj", False),
        ("model.visual.blocks.0.attn.qkv.bias", False),
        (VISUAL, True),
    ],
)
def test_load_rejects_invalid_header_even_with_matching_record(
    checkpoint: tuple[Path, Path], tmp_path: Path, name: str, wrong_shape: bool
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest, include_visual=True)
    weights = out / "model.safetensors"
    tensors = load_file(weights)
    if wrong_shape:
        tensors[name] = tensors[name][:1].clone()
    else:
        del tensors[name]
    save_file(tensors, weights, metadata={"format": "pt"})
    record.update(
        tensors=len(tensors),
        tensor_names_sha256=hashlib.sha256("\n".join(sorted(tensors)).encode()).hexdigest(),
        model_safetensors_sha256=fixture.sha256_file(weights),
    )
    _write(out / fixture.RECORD, record)
    with pytest.raises(fixture.FixtureError, match="shape" if wrong_shape else "tensor inventory"):
        fixture.load(out, verify_weights=False)


@pytest.mark.parametrize(
    ("wrong_dtype", "actual_label"),
    [(torch.float32, "F32"), (torch.float16, "F16")],
)
def test_load_rejects_wrong_tensor_dtype_even_with_matching_record(
    checkpoint: tuple[Path, Path],
    tmp_path: Path,
    wrong_dtype: torch.dtype,
    actual_label: str,
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest, include_visual=True)
    weights = out / "model.safetensors"
    tensors = load_file(weights)
    target_name = f"{LM}layers.0.linear_attn.in_proj_z.weight"
    tensors[target_name] = tensors[target_name].to(wrong_dtype)
    save_file(tensors, weights, metadata={"format": "pt"})
    record["model_safetensors_sha256"] = fixture.sha256_file(weights)
    _write(out / fixture.RECORD, record)

    match = rf"{target_name} dtype {actual_label}; expected BF16"
    with pytest.raises(fixture.FixtureError, match=match):
        fixture.load(out, verify_weights=False)
    with pytest.raises(fixture.FixtureError, match=match):
        fixture.load(out, verify_weights=True)


def test_build_refuses_source_tensor_with_wrong_dtype(
    checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
    source, original_manifest = checkpoint
    root = tmp_path / "source"
    shutil.copytree(source, root)
    manifest = _read(original_manifest)
    weight_map = _read(root / "model.safetensors.index.json")["weight_map"]
    target_name = f"{LM}layers.0.linear_attn.in_proj_z.weight"
    shard_name = weight_map[target_name]
    shard_path = root / shard_name
    shard_tensors = load_file(shard_path)
    shard_tensors[target_name] = shard_tensors[target_name].to(torch.float32)
    save_file(shard_tensors, shard_path, metadata={"format": "pt"})
    for shard_entry in manifest["model_identity"]["weight_snapshot"]["shards"]:
        if shard_entry["filename"] == shard_name:
            shard_entry["sha256"] = fixture.sha256_file(shard_path)
            shard_entry["size_bytes"] = shard_path.stat().st_size
    manifest_path = tmp_path / "manifest.json"
    _write(manifest_path, manifest)

    out = tmp_path / "slice"
    with pytest.raises(fixture.FixtureError, match=rf"{target_name} dtype F32; expected BF16"):
        fixture.build(root, out, manifest_path)
    assert not out.exists()


@pytest.mark.parametrize(
    ("invalid", "match"),
    [
        ("index", "index sha256"),
        ("shard", "sha256 differs"),
        ("weight_map", "weight_map"),
        ("config", "linear_key_head_dim"),
    ],
)
def test_build_refuses_changed_source(
    checkpoint: tuple[Path, Path], tmp_path: Path, invalid: str, match: str
) -> None:
    source, original_manifest = checkpoint
    root = tmp_path / "source"
    shutil.copytree(source, root)
    manifest = _read(original_manifest)
    snapshot = manifest["model_identity"]["weight_snapshot"]
    index_path = root / snapshot["index_file"]
    if invalid == "index":
        index_path.write_bytes(index_path.read_bytes() + b" ")
    elif invalid == "shard":
        shard = root / snapshot["shards"][0]["filename"]
        shard.write_bytes(shard.read_bytes() + b" ")
    elif invalid == "weight_map":
        _write(index_path, {"metadata": {}})
        snapshot["index_sha256"] = fixture.sha256_file(index_path)
    else:
        config_path = root / "config.json"
        config = _read(config_path)
        config["text_config"]["linear_key_head_dim"] = 3
        _write(config_path, config)
    manifest_path = tmp_path / "manifest.json"
    _write(manifest_path, manifest)
    out = tmp_path / "slice"
    with pytest.raises(fixture.FixtureError, match=match):
        fixture.build(root, out, manifest_path)
    assert not out.exists()


def test_index_and_shard_digest_checks_can_be_disabled(
    checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
    root, original_manifest = checkpoint
    manifest = _read(original_manifest)
    snapshot = manifest["model_identity"]["weight_snapshot"]
    snapshot["index_sha256"] = "a" * 64
    for shard in snapshot["shards"]:
        shard["sha256"] = "b" * 64
    manifest_path = tmp_path / "manifest.json"
    _write(manifest_path, manifest)
    record = fixture.build(root, tmp_path / "slice", manifest_path, verify_source_sha256=False)
    assert all(sha is None for sha in record["source_shards"].values())


def test_load_requires_the_record_and_optionally_hashes_the_weights(
    checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    fixture.build(root, out, manifest)
    weights = out / "model.safetensors"
    with weights.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        last_byte = handle.read(1)
        handle.seek(-1, os.SEEK_END)
        handle.write(bytes([last_byte[0] ^ 1]))
    assert fixture.load(out)["weights_verified"] is False
    with pytest.raises(fixture.FixtureError, match="model.safetensors sha256"):
        fixture.load(out, verify_weights=True)

    (out / fixture.RECORD).unlink()
    assert fixture.describe(out) is None
    with pytest.raises(fixture.FixtureError, match="not a recorded fixture"):
        fixture.load(out)


def test_record_cannot_claim_the_wrong_visual_policy(
    checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    record = fixture.build(root, out, manifest, include_visual=True)
    record["include_visual"] = False
    _write(out / fixture.RECORD, record)
    with pytest.raises(fixture.FixtureError, match="include_visual"):
        fixture.describe(out)


def test_scaled_checkpoint_has_the_real_projection_layout(
    checkpoint: tuple[Path, Path],
) -> None:
    root, manifest = checkpoint
    spec = fixture.DiagnosticTopologySpec.from_manifest(manifest)
    config = _read(root / "config.json")
    assert spec.synthetic_scaled and config["synthetic_scaled"]
    assert spec.layer_types == tuple(LAYERS * 2)
    spec.verify_source_config(config)

    index = _read(root / "model.safetensors.index.json")["weight_map"]
    expected = {
        f"{LM}layers.0.linear_attn.A_log": [4],
        f"{LM}layers.0.linear_attn.dt_bias": [4],
        f"{LM}layers.0.linear_attn.in_proj_qkv.weight": [64, 32],
        f"{LM}layers.0.linear_attn.in_proj_z.weight": [32, 32],
        f"{LM}layers.0.linear_attn.in_proj_a.weight": [4, 32],
        f"{LM}layers.0.linear_attn.in_proj_b.weight": [4, 32],
        f"{LM}layers.0.linear_attn.conv1d.weight": [64, 1, 4],
        f"{LM}layers.0.linear_attn.norm.weight": [8],
        f"{LM}layers.0.linear_attn.out_proj.weight": [32, 32],
        f"{LM}layers.0.mlp.experts.gate_up_proj": [4, 32, 32],
        f"{LM}layers.0.mlp.experts.down_proj": [4, 32, 16],
        f"{LM}layers.3.self_attn.q_proj.weight": [64, 32],
        f"{LM}layers.3.self_attn.k_proj.weight": [16, 32],
        "mtp.fc.weight": [32, 64],
    }
    for name, shape in expected.items():
        with safe_open(root / index[name], framework="pt") as shard:
            assert shard.get_slice(name).get_shape() == shape


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_diagnostic_kills_its_worker_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    (tmp_path / "diagnostic_stub.py").write_text(
        """
import os
import subprocess
import sys
import time
from pathlib import Path

assert os.getpid() == os.getpgrp()
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path(sys.argv[1], "worker.pid").write_text(str(worker.pid))
if os.environ["DIAGNOSTIC_STUB_FAILURE"] == "exit":
    raise SystemExit(7)
time.sleep(30)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("RLK_QWEN3_6_FIXTURE_FORWARD_TIMEOUT", "2")
    monkeypatch.setenv("DIAGNOSTIC_STUB_FAILURE", failure)
    monkeypatch.setattr(fixture, "_FORWARD_MODULE", "diagnostic_stub")
    match = "status 7" if failure == "exit" else "timed out after 2s"
    with pytest.raises(fixture.FixtureError, match=match):
        fixture._run_isolated(tmp_path, "sglang", "cuda", True)
    pid = (tmp_path / "worker.pid").read_text()
    status = Path("/proc", pid, "stat")
    deadline = monotonic() + 2
    while monotonic() < deadline:
        try:
            if status.read_text().partition(") ")[2].startswith(("Z ", "X ")):
                break
        except FileNotFoundError:
            break
        sleep(0.01)
    else:
        pytest.fail(f"Diagnostic worker {pid} survived group cleanup")


def test_transformers_cpu_forward_from_slice(checkpoint: tuple[Path, Path], tmp_path: Path) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    fixture.build(root, out, manifest)
    result = fixture.run_forward_diagnostic(out, device="cpu")
    assert result["backend"] == "transformers"
    assert result["device"] == "cpu"
    assert result["finite"] is True
    assert result["details"]["logits_shape"] == [1, 4, 64]
    assert result["details"]["logits_min"] < result["details"]["logits_max"]
    assert 0 <= result["next_token_id"] < 64
    assert result["fixture"]["weights_verified"] is True


@pytest.mark.parametrize(
    ("backend", "include_visual"),
    [
        ("sglang", True),
        ("sglang", False),
        ("transformers", True),
    ],
)
def test_synthetic_cuda_forward(
    checkpoint: tuple[Path, Path], tmp_path: Path, backend: str, include_visual: bool
) -> None:
    if not torch.cuda.is_available() or find_spec(backend) is None:
        pytest.skip(f"requires CUDA and {backend}")
    root, manifest = checkpoint
    out = tmp_path / "slice"
    fixture.build(root, out, manifest, include_visual=include_visual)
    result = fixture.run_forward_diagnostic(out, backend=backend, device="cuda")
    assert result["include_visual"] is include_visual
    assert result["layers"] == 4
    assert result["finite"] is True
    assert 0 <= result["next_token_id"] < 64
    if backend == "sglang":
        assert len(result["details"]["output_token_logprobs"]) == 2
        assert result["next_token_id"] == result["details"]["output_ids"][0]
        reference = fixture.run_forward_diagnostic(out, backend="transformers", device="cuda")
        assert reference["include_visual"] is include_visual
        first_token = result["next_token_id"]
        assert reference["next_token_id"] == first_token
        reference_logprob = reference["details"]["first_token_logprobs"][first_token]
        sglang_logprob = result["details"]["output_token_logprobs"][0]
        assert abs(reference_logprob - sglang_logprob) <= SYNTHETIC_LOGPROB_TOLERANCE
    else:
        assert result["details"]["logits_shape"] == [1, 4, 64]


def test_cli_slice_verify_and_smoke(
    checkpoint: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, manifest = checkpoint
    out = tmp_path / "slice"
    assert (
        fixture.main(
            ["slice", "--shards", str(root), "--out", str(out), "--manifest", str(manifest)]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["include_visual"] is False
    visual_out = tmp_path / "slice-visual"
    assert (
        fixture.main(
            [
                "slice",
                "--shards",
                str(root),
                "--out",
                str(visual_out),
                "--manifest",
                str(manifest),
                "--include-visual",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["include_visual"] is True
    assert fixture.main(["verify", str(out), "--verify-weights"]) == 0
    assert json.loads(capsys.readouterr().out)["weights_verified"] is True

    monkeypatch.setenv("RLK_QWEN3_6_FIXTURE_FORWARD_TIMEOUT", "invalid")
    failure = subprocess.run(
        [sys.executable, "-m", fixture.__name__, "smoke", str(out), "--device", "cpu"],
        cwd=fixture.DEFAULT_MANIFEST_PATH.parents[2],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert failure.returncode == 1
    assert not failure.stdout
    assert (
        failure.stderr.strip() == "RLK_QWEN3_6_FIXTURE_FORWARD_TIMEOUT must be a positive integer"
    )

    def smoke(path: Path, *, backend: str, device: str, verify_weights: bool) -> dict:
        assert path == out
        assert backend == "sglang"
        assert device == "cuda:0"
        assert verify_weights
        return {"finite": True}

    monkeypatch.setattr(fixture, "run_forward_diagnostic", smoke)
    assert fixture.main(["smoke", str(out), "--backend", "sglang", "--device", "cuda:0"]) == 0
    assert json.loads(capsys.readouterr().out)["finite"] is True
    assert fixture.main(["verify", str(tmp_path / "missing")]) == 1
    assert "not a recorded fixture" in capsys.readouterr().err


@pytest.mark.skipif(
    not os.environ.get("RLK_QWEN3_6_WEIGHTS"),
    reason="requires RLK_QWEN3_6_WEIGHTS pointing to the pinned source checkpoint",
)
def test_real_weight_slice(tmp_path: Path) -> None:
    root = Path(os.environ["RLK_QWEN3_6_WEIGHTS"])
    reject_if_diagnostic_fixture(root)
    out = tmp_path / "slice"
    record = fixture.build(root, out, include_visual=True)
    assert record["tensors"] == 405
    assert len(record["source_shards"]) == 4
    assert record["include_visual"] is True
    assert fixture.load(out, verify_weights=True)["weights_verified"] is True
    with pytest.raises(fixture.FixtureError, match="acceptance"):
        reject_if_diagnostic_fixture(out)
    if os.environ.get("RLK_QWEN3_6_FIXTURE_RUN_FORWARD") == "1":
        assert torch.cuda.is_available(), "real-weight forward requires CUDA"
        transformers_result = fixture.run_forward_diagnostic(
            out, backend="transformers", device="cuda"
        )
        assert transformers_result["finite"] is True
        assert transformers_result["details"]["logits_shape"] == [1, 4, 248320]
        if find_spec("sglang") is not None:
            sglang_result = fixture.run_forward_diagnostic(out, backend="sglang", device="cuda")
            assert sglang_result["finite"] is True
            assert len(sglang_result["details"]["output_token_logprobs"]) == 2
            first_token = sglang_result["next_token_id"]
            assert transformers_result["next_token_id"] == first_token
            reference_logprob = transformers_result["details"]["first_token_logprobs"][first_token]
            sglang_logprob = sglang_result["details"]["output_token_logprobs"][0]
            assert abs(reference_logprob - sglang_logprob) <= REAL_LOGPROB_TOLERANCE
