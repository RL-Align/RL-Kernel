# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tiny fixture build/validate/round-trip, scale map, and corruption tests (CPU)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.original_checkpoint import OriginalCheckpointSource
from rl_engine.models.glm_loop import fixture
from rl_engine.moe.mx_format import e4m3_decode, e8m0_decode

ROOT = Path(__file__).resolve().parents[3]
TINY_GOLDEN = ROOT / "tests" / "fixtures" / "glm_loop" / "tiny_golden_hashes.json"
CLI = ROOT / "tools" / "weights" / "build_glm54_fixture.py"

FULL_BF16_PAYLOAD_BYTES = 25_632_663_940
FULL_MXFP8_PAYLOAD_BYTES = 15_063_054_724
FULL_FIXTURE_TWO_COPY_BYTES = 2 * (FULL_BF16_PAYLOAD_BYTES + FULL_MXFP8_PAYLOAD_BYTES)
FULL_FIXTURE_MIN_FREE_BYTES = 100 * 10**9


def _full_fixture_disk_skip_reason(free_bytes: int) -> str | None:
    if free_bytes >= FULL_FIXTURE_MIN_FREE_BYTES:
        return None
    return (
        "full 15-layer fixture generation and round-trip need at least 100 GB free disk "
        "(original bf16+mxfp8 payload ~40.7 GB plus round-trip copies ~40.7 GB, "
        f"total >=81.4 GB payload before metadata); free={free_bytes / 10**9:.1f} GB; "
        "set RLK_RUN_GLM54_FULL_FIXTURE=1 on a host with sufficient storage"
    )


@pytest.fixture(scope="module")
def tiny_fixtures(tmp_path_factory):
    base = tmp_path_factory.mktemp("glm54_tiny_fixtures")
    out = {}
    for fmt in ("bf16", "mxfp8"):
        root = base / fmt
        cfg = fixture.fixture_config(format=fmt, tiny=True)
        manifest = fixture.write_fixture(root, cfg, fmt)
        out[fmt] = SimpleNamespace(root=root, config=cfg, manifest=manifest)
    return out


def _schema_keys(cfg, fmt):
    return set(fixture.tensor_schema(cfg, fmt))


def _copy_fixture(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _rewrite_shard(root: Path, mutate, *, metadata: dict[str, str] | None = None):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    shard = next(root.glob("*.safetensors"))
    with safe_open(str(shard), framework="pt") as handle:
        original_metadata = handle.metadata() or {}
    tensors = load_file(str(shard))
    mutate(tensors)
    merged = dict(original_metadata)
    if metadata:
        merged.update(metadata)
    save_file(
        {name: tensor.contiguous() for name, tensor in tensors.items()},
        str(shard),
        metadata=merged,
    )


def _set_manifest(root: Path, mutate) -> None:
    path = root / "fixture_manifest.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _set_index(root: Path, mutate) -> None:
    path = root / "model.safetensors.index.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_tiny_bf16_write_layout_manifest_and_report(tiny_fixtures):
    entry = tiny_fixtures["bf16"]
    root = entry.root
    for name in (
        "config.json",
        "fixture_manifest.json",
        "model.safetensors.index.json",
        "fixture_build_report.json",
        "README.md",
    ):
        assert (root / name).is_file(), name
    shards = sorted(root.glob("*.safetensors"))
    assert len(shards) == 1
    assert shards[0].name == "model-00000-of-00001.safetensors"
    manifest = entry.manifest.data
    assert manifest["schema_version"] == fixture.SCHEMA_VERSION
    assert manifest["generator_version"] == fixture.GENERATOR_VERSION
    assert manifest["fixture_id"] == "glm54-15layer-e4-tiny"
    assert manifest["format"] == "bf16"
    assert manifest["provenance"] == "synthetic"
    assert manifest["synthetic"] is True
    assert manifest["seed"] == fixture.BASE_SEED
    assert manifest["seed_policy"] == fixture.SEED_POLICY
    assert "source" not in manifest
    assert "shards" not in manifest and "payload_sha256" not in manifest
    assert manifest["config_sha256"] == fixture.canonical_sha256(entry.config)
    assert manifest["schema_sha256"] == fixture.schema_sha256(entry.config, "bf16")
    assert manifest["tensor_counts"] == {
        "logical": 385,
        "q_weight": 276,
        "unquantized": 109,
        "scale": 0,
        "entries": 385,
    }
    assert len(manifest["slots"]) == 19
    assert manifest["slots_sha256"] == fixture.slots_sha256(
        fixture.reference_slot_records(entry.config)
    )
    assert manifest["gate_name_map"] == fixture.expected_gate_name_map(entry.config)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == _schema_keys(entry.config, "bf16")
    assert index["metadata"]["total_size"] == manifest["payload_bytes"]
    report = json.loads((root / "fixture_build_report.json").read_text())
    assert report["schema"] == fixture.REPORT_SCHEMA_VERSION
    assert report["payload_bytes"] == manifest["payload_bytes"]
    assert set(report["tensors"]) == _schema_keys(entry.config, "bf16")
    assert report["payload_sha256"] == fixture.payload_sha256(report["tensors"])
    assert "synthetic" in (root / "README.md").read_text().lower()
    from safetensors import safe_open

    with safe_open(str(shards[0]), framework="pt") as handle:
        metadata = handle.metadata()
    assert metadata["rlk_fixture"] == "synthetic-v1"
    assert set(metadata) == {"rlk_fixture"}


def test_tiny_mxfp8_manifest_scales_and_map_scales(tiny_fixtures):
    entry = tiny_fixtures["mxfp8"]
    root = entry.root
    manifest = entry.manifest.data
    assert manifest["format"] == "mxfp8"
    assert manifest["tensor_counts"] == {
        "logical": 385,
        "q_weight": 276,
        "unquantized": 109,
        "scale": 276,
        "entries": 661,
    }
    assert manifest["format_spec"]["dtypes"]["weight"] == "float8_e4m3fn"
    assert manifest["format_spec"]["dtypes"]["scale"] == "uint8"
    assert manifest["format_spec"]["dtypes"]["block_size"] == [1, 32]
    quant = entry.config["quantization_config"]
    assert len(quant["modules_to_not_convert"]) == 109
    mapping = fixture.map_scales(root)
    schema = fixture.tensor_schema(entry.config, "mxfp8")
    qweights = {s.name for s in schema.values() if s.is_qweight}
    assert set(mapping) == qweights
    assert len(mapping) == 276
    for weight, scale in mapping.items():
        assert scale == f"{weight}_scale_inv"
        assert schema[scale].is_scale
    report = fixture.validate_fixture(root)
    assert report.scales_mapped == 276
    assert report.scale_tensors == 276
    assert report.entry_count == 661


def test_validate_reports_bf16_and_mxfp8(tiny_fixtures):
    bf16 = fixture.validate_fixture(tiny_fixtures["bf16"].root)
    assert bf16.format == "bf16"
    assert bf16.provenance == "synthetic"
    assert bf16.logical_tensors == 385
    assert bf16.scale_tensors == 0
    assert bf16.slots_checked == 19
    assert bf16.scales_mapped is None
    assert bf16.report_verified is True
    assert "hashes" in bf16.checks
    assert "row03_cross_check" in bf16.checks
    json.dumps(bf16.as_dict())
    mxfp8 = fixture.validate_fixture(tiny_fixtures["mxfp8"].root)
    assert mxfp8.format == "mxfp8"
    assert mxfp8.scale_tensors == 276
    assert mxfp8.scales_mapped == 276
    assert "scales" in mxfp8.checks
    assert "modules_to_not_convert" in mxfp8.checks
    assert mxfp8.report_verified is True


def test_loader_archive_and_reuse(tiny_fixtures):
    entry = tiny_fixtures["bf16"]
    root = entry.root
    schema = fixture.tensor_schema(entry.config, "bf16")
    archive = fixture.load_fixture(root)
    with archive:
        assert set(archive.keys()) == set(schema)
        assert len(archive) == len(schema)
        name = "model.language_model.layers.0.self_attn.q_a_proj.weight"
        assert name in archive
        tensor = archive[name]
        assert tuple(tensor.shape) == schema[name].shape
        assert tensor.dtype == torch.bfloat16
        assert tuple(archive.shape(name)) == schema[name].shape
        sliced = archive.get_slice(name)[0:2]
        assert torch.equal(sliced, tensor[0:2])
        assert archive.dequantized_bf16(name).dtype == torch.bfloat16
        assert torch.equal(archive.dequantized_bf16(name), tensor)
        with pytest.raises(KeyError):
            _ = archive["missing.weight"]
        with pytest.raises(KeyError):
            archive.dequantized_bf16("model.language_model.norm.weight_scale_inv")
        # OriginalCheckpointSource compatibility.
        with contextlib.ExitStack() as stack:
            source = OriginalCheckpointSource(str(root), stack)
            for sample in (name, "lm_head.weight", "model.language_model.norm.weight"):
                assert torch.equal(source.get_tensor(sample), archive.tensor(sample))
        # SafetensorsDir compatibility.
        from rl_engine.models.deepseek_v4.loader import SafetensorsDir

        safetensors_dir = SafetensorsDir(root)
        for sample in (name, "lm_head.weight"):
            assert torch.equal(safetensors_dir[sample], archive.tensor(sample))

    mxfp8_entry = tiny_fixtures["mxfp8"]
    mxfp8_schema = fixture.tensor_schema(mxfp8_entry.config, "mxfp8")
    with fixture.load_fixture(mxfp8_entry.root) as archive:
        qname = "model.language_model.layers.3.mlp.experts.1.gate_proj.weight"
        scale_name = mxfp8_schema[qname].scale_name
        raw = archive.tensor(qname)
        scale = archive.tensor(scale_name)
        assert raw.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.uint8
        with pytest.raises(fixture.FixtureError):
            archive.dequantized_bf16(scale_name)
        dequant = archive.dequantized_bf16(qname)
        expected_fp32 = fixture.dequantize_mxfp8_rows(raw, scale)
        assert torch.equal(dequant, expected_fp32.to(torch.bfloat16))
        codes = raw.view(torch.uint8)
        elems = e4m3_decode(codes)
        scales = e8m0_decode(scale)
        expanded = scales.repeat_interleave(32, dim=-1)[:, : raw.shape[1]]
        manual = (elems * expanded).to(torch.bfloat16)
        assert torch.equal(dequant, manual)
        assert not bool((scale == 255).any())
        assert torch.isfinite(dequant.float()).all()


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_roundtrip_bitwise_and_deterministic(tiny_fixtures, tmp_path, fmt):
    entry = tiny_fixtures[fmt]
    source_report = json.loads((entry.root / "fixture_build_report.json").read_text())
    out = tmp_path / f"rt_{fmt}"
    report = fixture.roundtrip_fixture(entry.root, out)
    assert report.bitwise_equal is True
    assert report.format == fmt
    assert report.entries_compared == len(_schema_keys(entry.config, fmt))
    assert report.payload_sha256_source == source_report["payload_sha256"]
    assert report.payload_sha256_out == source_report["payload_sha256"]
    out_report = json.loads((out / "fixture_build_report.json").read_text())
    assert out_report["shards"] == source_report["shards"]
    assert out_report["tensors"] == source_report["tensors"]
    assert json.loads((out / "fixture_manifest.json").read_text()) == (
        json.loads((entry.root / "fixture_manifest.json").read_text())
    )
    assert fixture.validate_fixture(out).report_verified is True
    # save -> load -> save is stable.
    out2 = tmp_path / f"rt2_{fmt}"
    fixture.roundtrip_fixture(out, out2)
    out2_report = json.loads((out2 / "fixture_build_report.json").read_text())
    assert out2_report["shards"] == out_report["shards"]
    # Refuses to overwrite non-empty output.
    with pytest.raises(fixture.FixtureError, match="non-empty"):
        fixture.roundtrip_fixture(entry.root, out)


def _manifest_mutations():
    def config_sha(d):
        d["config_sha256"] = "0" * 64

    def schema_sha(d):
        d["schema_sha256"] = "0" * 64

    def provenance(d):
        d["provenance"] = "sliced"

    def synthetic_flag(d):
        d["synthetic"] = False

    def seed_type(d):
        d["seed"] = "bad"

    def fixture_id(d):
        d["fixture_id"] = "other"

    def layer_map(d):
        d["layer_map"][7] = 26

    def slots(d):
        d["slots"][10]["gate"] = None

    def slots_sha(d):
        d["slots_sha256"] = "1" * 64

    def tensor_counts(d):
        d["tensor_counts"]["logical"] = 1

    def payload_bytes(d):
        d["payload_bytes"] += 1

    def gate_map(d):
        d["gate_name_map"]["config_to_shard"]["model.language_model.loop_damp_gates.0"] = "wrong"

    def generator_version(d):
        d["generator_version"] = "other"

    return [
        config_sha,
        schema_sha,
        provenance,
        synthetic_flag,
        seed_type,
        fixture_id,
        layer_map,
        slots,
        slots_sha,
        tensor_counts,
        payload_bytes,
        gate_map,
        generator_version,
    ]


@pytest.mark.parametrize("mutate", _manifest_mutations(), ids=lambda f: f.__name__)
def test_manifest_corruption_is_rejected(tiny_fixtures, tmp_path, mutate):
    root = _copy_fixture(tiny_fixtures["bf16"].root, tmp_path / mutate.__name__)
    _set_manifest(root, mutate)
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)


def test_config_tamper_is_rejected(tiny_fixtures, tmp_path):
    root = _copy_fixture(tiny_fixtures["bf16"].root, tmp_path / "config_tamper")
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["indexer_types"][11] = "full"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    root = _copy_fixture(tiny_fixtures["bf16"].root, tmp_path / "config_tamper_delete_full")
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["indexer_types"][14] = "shared"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)


def test_index_shard_and_readme_corruption_is_rejected(tiny_fixtures, tmp_path):
    base = tiny_fixtures["bf16"].root
    # Missing index entry.
    root = _copy_fixture(base, tmp_path / "missing_entry")
    _set_index(root, lambda d: d["weight_map"].pop(sorted(d["weight_map"])[0]))
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    # Extra index entry.
    root = _copy_fixture(base, tmp_path / "extra_entry")
    _set_index(
        root,
        lambda d: d["weight_map"].__setitem__("extra.weight", "model-00000-of-00001.safetensors"),
    )
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    # Duplicate JSON key in index.
    root = _copy_fixture(base, tmp_path / "duplicate_key")
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    name, shard = next(iter(index["weight_map"].items()))
    raw = index_path.read_text()
    marker = '"weight_map": {'
    pos = raw.index(marker) + len(marker)
    duplicate = raw[:pos] + json.dumps(name) + ": " + json.dumps(shard) + ", " + raw[pos:]
    index_path.write_text(duplicate)
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    # Missing shard referenced by index.
    root = _copy_fixture(base, tmp_path / "missing_shard")
    (root / "model-00000-of-00001.safetensors").unlink()
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    # Unreferenced extra shard.
    root = _copy_fixture(base, tmp_path / "extra_shard")
    shutil.copy(root / "model-00000-of-00001.safetensors", root / "extra.safetensors")
    with pytest.raises(fixture.FixtureError, match="unreferenced"):
        fixture.validate_fixture(root)
    # Corrupted shard bytes.
    root = _copy_fixture(base, tmp_path / "corrupt_shard")
    shard = root / "model-00000-of-00001.safetensors"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root)
    # Missing README.
    root = _copy_fixture(base, tmp_path / "missing_readme")
    (root / "README.md").unlink()
    with pytest.raises(fixture.FixtureError, match="README"):
        fixture.validate_fixture(root)
    # Wrong shard metadata marker.
    root = _copy_fixture(base, tmp_path / "bad_metadata")
    _rewrite_shard(root, lambda t: None, metadata={"rlk_fixture": "other-v1"})
    with pytest.raises(fixture.FixtureError, match="rlk_fixture"):
        fixture.validate_fixture(root)
    # Missing config / manifest / index files.
    for filename in ("config.json", "fixture_manifest.json", "model.safetensors.index.json"):
        root = _copy_fixture(base, tmp_path / f"missing_{filename}")
        (root / filename).unlink()
        with pytest.raises(fixture.FixtureError):
            fixture.validate_fixture(root)


def test_tensor_corruption_is_rejected(tiny_fixtures, tmp_path):
    base = tiny_fixtures["bf16"].root
    name = "lm_head.weight"

    def wrong_shape(tensors):
        tensors[name] = tensors[name][:2, :]

    root = _copy_fixture(base, tmp_path / "wrong_shape")
    _rewrite_shard(root, wrong_shape)
    with pytest.raises(fixture.FixtureError, match="shape"):
        fixture.validate_fixture(root)

    def wrong_dtype(tensors):
        tensors[name] = tensors[name].float()

    root = _copy_fixture(base, tmp_path / "wrong_dtype")
    _rewrite_shard(root, wrong_dtype)
    with pytest.raises(fixture.FixtureError, match="dtype"):
        fixture.validate_fixture(root)

    def nan_value(tensors):
        t = tensors[name].clone()
        t.view(-1)[0] = float("nan")
        tensors[name] = t

    root = _copy_fixture(base, tmp_path / "nan")
    _rewrite_shard(root, nan_value)
    with pytest.raises(fixture.FixtureError, match="non-finite"):
        fixture.validate_fixture(root)

    def inf_value(tensors):
        t = tensors[name].clone()
        t.view(-1)[0] = float("inf")
        tensors[name] = t

    root = _copy_fixture(base, tmp_path / "inf")
    _rewrite_shard(root, inf_value)
    with pytest.raises(fixture.FixtureError, match="non-finite"):
        fixture.validate_fixture(root)

    # MXFP8 specific corruptions: E8M0 code 255, E4M3 NaN, scale shape/dtype.
    mxfp8_base = tiny_fixtures["mxfp8"].root
    schema = fixture.tensor_schema(tiny_fixtures["mxfp8"].config, "mxfp8")
    scale_name = "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv"
    qname = "model.language_model.layers.0.self_attn.q_a_proj.weight"

    def scale_255(tensors):
        t = tensors[scale_name].clone()
        t.view(-1)[0] = 255
        tensors[scale_name] = t

    root = _copy_fixture(mxfp8_base, tmp_path / "scale255")
    _rewrite_shard(root, scale_255)
    with pytest.raises(fixture.FixtureError, match="255"):
        fixture.validate_fixture(root)

    def e4m3_nan(tensors):
        t = tensors[qname].clone()
        t.view(torch.uint8).view(-1)[0] = 0x7F
        tensors[qname] = t

    root = _copy_fixture(mxfp8_base, tmp_path / "e4m3_nan")
    _rewrite_shard(root, e4m3_nan)
    with pytest.raises(fixture.FixtureError, match="non-finite"):
        fixture.validate_fixture(root)

    def scale_shape(tensors):
        tensors[scale_name] = torch.zeros((2, 2), dtype=torch.uint8)

    root = _copy_fixture(mxfp8_base, tmp_path / "scale_shape")
    _rewrite_shard(root, scale_shape)
    with pytest.raises(fixture.FixtureError, match="shape"):
        fixture.validate_fixture(root)

    def scale_dtype(tensors):
        tensors[scale_name] = tensors[scale_name].to(torch.bfloat16)

    root = _copy_fixture(mxfp8_base, tmp_path / "scale_dtype")
    _rewrite_shard(root, scale_dtype)
    with pytest.raises(fixture.FixtureError, match="dtype"):
        fixture.validate_fixture(root)
    assert schema[scale_name].shape[1] == (schema[qname].shape[1] + 31) // 32


def test_missing_build_report_requires_hashes_flag(tiny_fixtures, tmp_path):
    root = _copy_fixture(tiny_fixtures["bf16"].root, tmp_path / "no_report")
    (root / "fixture_build_report.json").unlink()
    with pytest.raises(fixture.FixtureError, match="fixture_build_report.json"):
        fixture.validate_fixture(root)
    # check_weights=False without require_hashes=False still fails (same code path
    # used by 15-layer fixtures without an embedded shard digest).
    with pytest.raises(fixture.FixtureError, match="fixture_build_report.json"):
        fixture.validate_fixture(root, check_weights=False)
    report = fixture.validate_fixture(root, require_hashes=False)
    assert report.report_verified is False
    assert "hashes" not in report.checks
    report = fixture.validate_fixture(root, check_weights=False, require_hashes=False)
    assert report.report_verified is False
    # Stale report tensor hash is rejected.
    root2 = _copy_fixture(tiny_fixtures["bf16"].root, tmp_path / "stale_report")
    report_path = root2 / "fixture_build_report.json"
    report_data = json.loads(report_path.read_text())
    report_data["tensors"]["lm_head.weight"] = "0" * 64
    report_path.write_text(json.dumps(report_data, indent=2, sort_keys=True) + "\n")
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(root2)


def _minimal_mxfp8_root(tmp_path: Path, name: str) -> tuple[Path, dict[str, str]]:
    entry = fixture.fixture_config(format="mxfp8", tiny=True)
    schema = fixture.tensor_schema(entry, "mxfp8")
    root = tmp_path / name
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    weight_map = {key: "model-00000-of-00001.safetensors" for key in sorted(schema)}
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )
    return root, weight_map


def test_map_scales_counterexamples_and_normalization(tmp_path):
    cfg = fixture.fixture_config(format="mxfp8", tiny=True)
    schema = fixture.tensor_schema(cfg, "mxfp8")
    root, weight_map = _minimal_mxfp8_root(tmp_path, "valid")
    mapping = fixture.map_scales(root)
    assert len(mapping) == 276
    assert mapping["model.language_model.layers.0.self_attn.q_a_proj.weight"] == (
        "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv"
    )
    # Direction and tensor-valued variants are normalized identically.
    reversed_map = {v: k for k, v in mapping.items()}
    assert fixture._normalize_scale_map(reversed_map, schema) == mapping
    tensor_map = {k: torch.zeros(1) for k in mapping}
    assert fixture._normalize_scale_map(tensor_map, schema) == mapping
    with pytest.raises(fixture.FixtureError):
        fixture._normalize_scale_map(
            {"model.language_model.layers.0.self_attn.q_a_proj.weight": "wrong_scale_inv"},
            schema,
        )
    # Missing scale entry.
    root, weight_map = _minimal_mxfp8_root(tmp_path, "missing_scale")
    missing_name = "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv"
    weight_map.pop(missing_name)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}) + "\n"
    )
    with pytest.raises(fixture.FixtureError, match="missing weight_scale_inv"):
        fixture.map_scales(root)
    # Unquantized tensor with a scale.
    root, weight_map = _minimal_mxfp8_root(tmp_path, "unq_scale")
    weight_map["model.language_model.norm.weight_scale_inv"] = "model-00000-of-00001.safetensors"
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}) + "\n"
    )
    with pytest.raises(fixture.FixtureError, match="unquantized"):
        fixture.map_scales(root)
    # Missing quantized weight.
    root, weight_map = _minimal_mxfp8_root(tmp_path, "missing_weight")
    weight_map.pop("model.language_model.layers.0.self_attn.q_a_proj.weight")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}) + "\n"
    )
    with pytest.raises(fixture.FixtureError, match="missing q-weight"):
        fixture.map_scales(root)
    # bf16 root is not an MXFP8 scale-map source.
    bf16_cfg = fixture.fixture_config(format="bf16", tiny=True)
    root_bf16 = tmp_path / "bf16_root"
    root_bf16.mkdir()
    (root_bf16 / "config.json").write_text(json.dumps(bf16_cfg) + "\n")
    with pytest.raises(fixture.FixtureError):
        fixture.map_scales(root_bf16)
    # Tampered modules_to_not_convert is rejected.
    root, weight_map = _minimal_mxfp8_root(tmp_path, "bad_not_convert")
    config_path = root / "config.json"
    config_data = json.loads(config_path.read_text())
    config_data["quantization_config"]["modules_to_not_convert"].pop()
    config_path.write_text(json.dumps(config_data) + "\n")
    with pytest.raises(fixture.FixtureError):
        fixture.map_scales(root)


def test_verify_weights_cross_check_and_negatives():
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    schema = fixture.tensor_schema(cfg, "bf16")
    records = fixture.build_slot_records(cfg)
    logical = [name for name in sorted(schema) if not schema[name].is_scale]
    fixture.verify_weights_records(records, logical)
    fixture.compat_verify_weights(records, logical)
    # Missing weight.
    reduced = list(logical)
    reduced.remove("model.language_model.layers.3.mlp.experts.0.gate_proj.weight")
    with pytest.raises(fixture.FixtureError):
        fixture.compat_verify_weights(records, reduced)
    # Unknown name.
    with pytest.raises(fixture.FixtureError, match="unrecognized"):
        fixture.compat_verify_weights(records, logical + ["bogus.weight"])
    # Indexer weight on a shared layer is rejected.
    bad = list(logical) + ["model.language_model.layers.3.self_attn.indexer.wk.weight"]
    with pytest.raises(fixture.FixtureError):
        fixture.compat_verify_weights(records, bad)
    # Router weight on a dense layer is rejected.
    bad = list(logical) + ["model.language_model.layers.0.mlp.gate.weight"]
    with pytest.raises(fixture.FixtureError):
        fixture.compat_verify_weights(records, bad)
    # Missing gate bias.
    reduced = list(logical)
    reduced.remove("model.language_model.loop_region_gate_1_0.bias")
    with pytest.raises(fixture.FixtureError):
        fixture.compat_verify_weights(records, reduced)
    # Duplicate names.
    with pytest.raises(fixture.FixtureError, match="duplicate"):
        fixture.compat_verify_weights(records, list(logical) + [logical[0]])


def test_row03_verify_weights_result_interpretation(monkeypatch):
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    schema = fixture.tensor_schema(cfg, "bf16")
    records = fixture.build_slot_records(cfg)
    logical = [name for name in sorted(schema) if not schema[name].is_scale]
    for result in (
        None,
        True,
        {"ok": True},
        {"verified": True},
        {"status": "ok"},
        {"errors": [], "missing": [], "extra": []},
        [],
    ):
        monkeypatch.setattr(
            fixture,
            "_arch_fp",
            SimpleNamespace(verify_weights=lambda records, names, _r=result: _r),
        )
        fixture.verify_weights_records(records, logical)
    for result in (
        False,
        {"ok": False},
        {"verified": False},
        {"valid": False},
        {"errors": ["missing weight"]},
        {"failures": ["bad"]},
        {"missing": ["layer.0.weight"]},
        {},
        {"unexpected": 123},
        ["non-empty"],
        "bad",
        123,
    ):
        monkeypatch.setattr(
            fixture,
            "_arch_fp",
            SimpleNamespace(verify_weights=lambda records, names, _r=result: _r),
        )
        with pytest.raises(fixture.FixtureError, match="verify_weights"):
            fixture.verify_weights_records(records, logical)


def test_seed_policy_determinism_and_shared_logical_source(tmp_path):
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    schema_bf16 = fixture.tensor_schema(cfg, "bf16")
    mxfp8_cfg = fixture.fixture_config(format="mxfp8", tiny=True)
    schema_mxfp8 = fixture.tensor_schema(mxfp8_cfg, "mxfp8")
    name = "model.language_model.layers.0.self_attn.q_a_proj.weight"
    digest = hashlib.sha256(f"{7}:{fixture.SCHEMA_VERSION}:{name}".encode("utf-8")).digest()
    assert fixture.tensor_seed(name, seed=7) == int.from_bytes(digest[:8], "little")
    x = fixture.generate_logical_fp32(name, schema_bf16[name], seed=7)
    x_again = fixture.generate_logical_fp32(name, schema_bf16[name], seed=7)
    assert fixture.tensors_bitwise_equal(x, x_again)
    x_other = fixture.generate_logical_fp32(name, schema_bf16[name], seed=8)
    assert not fixture.tensors_bitwise_equal(x, x_other)
    # Order independence: generating another tensor in between changes nothing.
    other = "lm_head.weight"
    _ = fixture.generate_logical_fp32(other, schema_bf16[other], seed=7)
    assert fixture.tensors_bitwise_equal(
        x, fixture.generate_logical_fp32(name, schema_bf16[name], seed=7)
    )
    # Same seed, two independent fixture writes are byte-identical.
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    fixture.write_fixture(root_a, cfg, "bf16", seed=7)
    fixture.write_fixture(root_b, cfg, "bf16", seed=7)
    report_a = json.loads((root_a / "fixture_build_report.json").read_text())
    report_b = json.loads((root_b / "fixture_build_report.json").read_text())
    assert report_a["payload_sha256"] == report_b["payload_sha256"]
    assert report_a["shards"] == report_b["shards"]
    # Different seed changes bytes.
    root_c = tmp_path / "c"
    fixture.write_fixture(root_c, cfg, "bf16", seed=8)
    report_c = json.loads((root_c / "fixture_build_report.json").read_text())
    assert report_c["payload_sha256"] != report_a["payload_sha256"]
    # BF16 and MXFP8 derive from the same logical FP32 source.
    with fixture.load_fixture(root_a) as archive:
        assert fixture.tensors_bitwise_equal(archive.tensor(name), x.to(torch.bfloat16))
    root_m = tmp_path / "m"
    fixture.write_fixture(root_m, mxfp8_cfg, "mxfp8", seed=7)
    expected_w, expected_s = fixture.quantize_mxfp8_rows(x)
    with fixture.load_fixture(root_m) as archive:
        assert fixture.tensors_bitwise_equal(archive.tensor(name), expected_w)
        assert fixture.tensors_bitwise_equal(
            archive.tensor(schema_mxfp8[name].scale_name), expected_s
        )
    # Design says format is not part of the tensor seed.
    assert fixture.tensor_seed(name, seed=7) == fixture.tensor_seed(name, seed=7)


def test_shard_split_does_not_change_tensor_values(tmp_path):
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    single = tmp_path / "single"
    split = tmp_path / "split"
    fixture.write_fixture(single, cfg, "bf16", seed=7)
    fixture.write_fixture(split, cfg, "bf16", seed=7, shard_target_bytes=300_000)
    single_report = json.loads((single / "fixture_build_report.json").read_text())
    split_report = json.loads((split / "fixture_build_report.json").read_text())
    assert len(split_report["shards"]) > 1
    assert single_report["payload_sha256"] == split_report["payload_sha256"]
    assert single_report["tensors"] == split_report["tensors"]
    assert single_report["payload_bytes"] == split_report["payload_bytes"]
    assert fixture.validate_fixture(split).report_verified is True
    with fixture.load_fixture(single) as a, fixture.load_fixture(split) as b:
        for name in a.keys():
            assert fixture.tensors_bitwise_equal(a.tensor(name), b.tensor(name))


def test_tiny_golden_hashes_file_matches():
    assert TINY_GOLDEN.is_file(), TINY_GOLDEN
    committed = json.loads(TINY_GOLDEN.read_text())
    assert committed["generator_version"] == "glm54-fixture-generator.v2"
    assert committed == fixture.tiny_golden_hashes()


def test_cli_validate_roundtrip_out_requires_roundtrip(tiny_fixtures, tmp_path):
    root = tiny_fixtures["bf16"].root
    rejected_out = tmp_path / "rejected_roundtrip_out"
    rejected = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "validate",
            str(root),
            "--roundtrip-out",
            str(rejected_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert rejected.returncode == 1
    assert rejected.stdout == ""
    assert "--roundtrip-out requires --roundtrip" in rejected.stderr
    assert not rejected_out.exists()

    accepted_out = tmp_path / "accepted_roundtrip_out"
    accepted = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "validate",
            str(root),
            "--roundtrip",
            "--roundtrip-out",
            str(accepted_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert accepted.returncode == 0, accepted.stderr
    validated = json.loads(accepted.stdout)
    assert validated["roundtrip"]["bitwise_equal"] is True
    assert (accepted_out / "fixture_manifest.json").is_file()


def test_cli_tiny_build_validate_roundtrip(tmp_path):
    out = tmp_path / "cli_tiny"
    build = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "build",
            "--tiny",
            "--formats",
            "both",
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert build.returncode == 0, build.stderr
    built = json.loads(build.stdout)
    assert len(built["built"]) == 2
    assert (out / "bf16" / "fixture_manifest.json").is_file()
    assert (out / "mxfp8" / "fixture_manifest.json").is_file()
    validate = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "validate",
            str(out),
            "--roundtrip",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert validate.returncode == 0, validate.stderr
    validated = json.loads(validate.stdout)
    assert len(validated["fixtures"]) == 2
    for item in validated["fixtures"]:
        assert item["validate"]["report_verified"] is True
        assert item["roundtrip"]["bitwise_equal"] is True
    budget = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "budget",
            "--format",
            "bf16",
            "--device-gb",
            "96",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert budget.returncode == 0, budget.stderr
    report = json.loads(budget.stdout)
    assert report["schema"] == "rlkernel.glm54_fixture_capacity.v1"
    assert report["verdict"] == "fits"


# ---------------------------------------------------------------------------
# Sliced source mode
# ---------------------------------------------------------------------------


def _make_full_source(tmp_path: Path, target_format: str) -> Path:
    target_cfg = fixture.fixture_config(tiny=True, format=target_format)
    target_schema = fixture.tensor_schema(target_cfg, target_format)
    plan = fixture.remap_plan(target_cfg)
    src_cfg = fixture.fixture_config(tiny=True, format="bf16")
    stc = src_cfg["text_config"]
    stc["loop_prelude_layers"] = 26
    stc["loop_layers"] = 28
    stc["loop_coda_layers"] = 24
    stc["num_hidden_layers"] = 78
    stc["n_routed_experts"] = 256
    full_layers = {
        0,
        1,
        2,
        6,
        10,
        14,
        18,
        22,
        26,
        30,
        34,
        38,
        42,
        46,
        50,
        54,
        58,
        62,
        66,
        70,
        74,
    }
    assert len(full_layers) == 21
    stc["indexer_types"] = ["full" if i in full_layers else "shared" for i in range(78)]
    stc["mlp_layer_types"] = ["dense" if i < 3 else "sparse" for i in range(78)]
    if target_format == "mxfp8":
        src_cfg["quantization_config"] = {"quant_method": "mxfp8"}
    else:
        src_cfg.pop("quantization_config", None)
    root = tmp_path / f"source_{target_format}"
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(src_cfg, indent=2, sort_keys=True) + "\n")

    hidden = int(target_cfg["text_config"]["hidden_size"])
    tensors: dict[str, torch.Tensor] = {}

    def rng_for(src_name: str) -> torch.Generator:
        digest = hashlib.sha256(f"source:{src_name}".encode()).digest()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int.from_bytes(digest[:8], "little"))
        return gen

    for fname in sorted(target_schema):
        spec = target_schema[fname]
        src_name = fixture.fixture_to_source_name(fname, plan, target_cfg)
        if spec.is_scale:
            continue
        if fname.endswith("mlp.gate.weight"):
            rows = torch.arange(256, dtype=torch.float32).reshape(256, 1).expand(256, hidden)
            tensors[src_name] = rows.to(torch.bfloat16).contiguous()
            if spec.scale_name is not None:
                sname = fixture.fixture_to_source_name(spec.scale_name, plan, target_cfg)
                tensors[sname] = torch.full(spec.shape[:1] + (1,), 127, dtype=torch.uint8)
            continue
        if fname.endswith("mlp.gate.e_score_correction_bias"):
            tensors[src_name] = torch.arange(256, dtype=torch.bfloat16)
            continue
        gen = rng_for(src_name)
        if target_format == "mxfp8" and spec.is_qweight:
            x = torch.randn(spec.shape, generator=gen, dtype=torch.float32) * 0.05
            weight, scales = fixture.quantize_mxfp8_rows(x)
            tensors[src_name] = weight
            sname = fixture.fixture_to_source_name(spec.scale_name, plan, target_cfg)
            tensors[sname] = scales
        else:
            tensors[src_name] = torch.randn(spec.shape, generator=gen, dtype=torch.float32).to(
                torch.bfloat16
            )
    shard_name = "model-00000-of-00001.safetensors"
    from safetensors.torch import save_file

    save_file(tensors, str(root / shard_name))
    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: shard_name for name in sorted(tensors)},
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )
    return root


def _fake_verify_source(root, release, *, format, names, repo=None):
    return {
        "repo": repo or "test/repo",
        "release": release or "test-release",
        "revision": "test-revision",
        "verified": True,
        "verified_files": list(names),
    }


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_sliced_fixture_copies_source_slices(tmp_path, monkeypatch, fmt):
    monkeypatch.setattr(fixture, "_verify_source_files", _fake_verify_source)
    source_root = _make_full_source(tmp_path, fmt)
    target_cfg = fixture.fixture_config(tiny=True, format=fmt)
    out = tmp_path / f"sliced_{fmt}"
    manifest = fixture.write_fixture(
        out, target_cfg, fmt, source=source_root, source_repo="test/repo"
    )
    manifest_dict = manifest.data
    assert manifest_dict["provenance"] == "sliced"
    assert manifest_dict["synthetic"] is False
    assert manifest_dict["seed"] is None
    source = manifest_dict["source"]
    assert source["verified"] is True
    assert source["repo"] == "test/repo"
    assert source["revision"] == "test-revision"
    expected_requested = [
        "config.json",
        "model-00000-of-00001.safetensors",
        "model.safetensors.index.json",
    ]
    assert source["requested_files"] == expected_requested
    assert set(source["verified_files"]) >= set(expected_requested)
    assert source["layer_map"] == manifest_dict["layer_map"]
    assert source["expert_map"] == manifest_dict["expert_map"]
    schema = fixture.tensor_schema(target_cfg, fmt)
    assert set(source["tensor_hashes"]) == set(schema)
    assert "sliced" in (out / "README.md").read_text().lower()
    report = fixture.validate_fixture(out)
    assert report.provenance == "sliced"
    assert report.report_verified is True
    # check_weights=False must not fail on sliced source hash comparisons.
    meta_report = fixture.validate_fixture(out, check_weights=False)
    assert meta_report.provenance == "sliced"
    assert meta_report.report_verified is False
    no_hash_report = fixture.validate_fixture(out, check_weights=False, require_hashes=False)
    assert no_hash_report.provenance == "sliced"
    assert no_hash_report.report_verified is False

    from safetensors.torch import load_file

    source_tensors = load_file(str(source_root / "model-00000-of-00001.safetensors"))
    plan = fixture.remap_plan(target_cfg)
    with fixture.load_fixture(out) as archive:
        # Every fixture entry must bitwise equal its source slice.
        for entry_name in schema:
            src_name = fixture.fixture_to_source_name(entry_name, plan, target_cfg)
            src_tensor = source_tensors[src_name]
            if entry_name.endswith("mlp.gate.weight"):
                expected = src_tensor[[0, 64, 128, 192]]
            elif entry_name.endswith("mlp.gate.e_score_correction_bias"):
                expected = src_tensor[[0, 64, 128, 192]]
            else:
                expected = src_tensor
            assert fixture.tensors_bitwise_equal(archive.tensor(entry_name), expected)
        # Layer mapping: fixture layer 7 comes from source layer 27.
        fname = "model.language_model.layers.7.self_attn.q_a_proj.weight"
        sname = "model.language_model.layers.27.self_attn.q_a_proj.weight"
        assert fixture.tensors_bitwise_equal(archive.tensor(fname), source_tensors[sname])
        if fmt == "mxfp8":
            fscale = fixture.fixture_to_source_name(
                schema[fname].scale_name, fixture.remap_plan(target_cfg), target_cfg
            )
            assert fixture.tensors_bitwise_equal(
                archive.tensor(schema[fname].scale_name), source_tensors[fscale]
            )
        # Expert mapping: fixture expert 2 -> source expert 128.
        f_expert = "model.language_model.layers.9.mlp.experts.2.gate_proj.weight"
        s_expert = "model.language_model.layers.29.mlp.experts.128.gate_proj.weight"
        assert fixture.tensors_bitwise_equal(archive.tensor(f_expert), source_tensors[s_expert])
        # Router rows/bias are sliced by expert_map [0, 64, 128, 192].
        router = "model.language_model.layers.3.mlp.gate.weight"
        src_router = source_tensors["model.language_model.layers.3.mlp.gate.weight"]
        expected_rows = src_router[[0, 64, 128, 192]]
        assert fixture.tensors_bitwise_equal(archive.tensor(router), expected_rows)
        bias = "model.language_model.layers.3.mlp.gate.e_score_correction_bias"
        src_bias = source_tensors[bias]
        assert fixture.tensors_bitwise_equal(archive.tensor(bias), src_bias[[0, 64, 128, 192]])
        # Coda layer 14 comes from source layer 58; shared layer 11 from 55.
        f_coda = "model.language_model.layers.14.self_attn.o_proj.weight"
        assert fixture.tensors_bitwise_equal(
            archive.tensor(f_coda),
            source_tensors["model.language_model.layers.58.self_attn.o_proj.weight"],
        )
        f_shared = "model.language_model.layers.11.mlp.shared_experts.up_proj.weight"
        assert fixture.tensors_bitwise_equal(
            archive.tensor(f_shared),
            source_tensors["model.language_model.layers.55.mlp.shared_experts.up_proj.weight"],
        )
        # Globals are copied unchanged.
        for gname in (
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "lm_head.weight",
        ):
            assert fixture.tensors_bitwise_equal(archive.tensor(gname), source_tensors[gname])


def test_sliced_unverified_and_role_mismatch_are_rejected(tmp_path, monkeypatch):
    source_root = _make_full_source(tmp_path, "bf16")
    target_cfg = fixture.fixture_config(tiny=True, format="bf16")
    # Without monkeypatch, row 01 checkpoint_identity is unavailable on this base.
    out_missing_dep = tmp_path / "sliced_no_dep"
    if not fixture.HAS_CHECKPOINT_IDENTITY:
        with pytest.raises(fixture.FixtureError, match="checkpoint_identity"):
            fixture.write_fixture(out_missing_dep, target_cfg, "bf16", source=source_root)
    # Explicitly unverified sliced output fails validation.
    out_unverified = tmp_path / "sliced_unverified"
    manifest = fixture.write_fixture(
        out_unverified, target_cfg, "bf16", source=source_root, source_verify=False
    )
    assert manifest.data["source"]["verified"] is False
    with pytest.raises(fixture.FixtureError, match="verified"):
        fixture.validate_fixture(out_unverified)
    # Source role mismatch (source layer 27 marked full vs fixture shared) is rejected.
    bad_source = tmp_path / "bad_source_roles"
    shutil.copytree(source_root, bad_source)
    cfg_path = bad_source / "config.json"
    src_cfg = json.loads(cfg_path.read_text())
    src_cfg["text_config"]["indexer_types"][27] = "full"
    cfg_path.write_text(json.dumps(src_cfg) + "\n")
    monkeypatch.setattr(fixture, "_verify_source_files", _fake_verify_source)
    with pytest.raises(fixture.FixtureError, match="indexer type"):
        fixture.write_fixture(tmp_path / "sliced_bad_roles", target_cfg, "bf16", source=bad_source)


def test_verify_files_result_interpretation_and_fake_row01(monkeypatch, tmp_path):
    names = [
        "config.json",
        "model-00000-of-00001.safetensors",
        "model.safetensors.index.json",
    ]
    for result in (
        None,
        True,
        list(names),
        {"verified": True, "files": names},
        {"status": "ok"},
        {"status": "passed"},
    ):
        files, failure = fixture._interpret_verify_files_result(result, names)
        assert failure is None
        assert files == names
    files, failure = fixture._interpret_verify_files_result({"verified": True}, names)
    assert failure is None and files == names
    files, failure = fixture._interpret_verify_files_result(
        {names[1]: {"verified": True, "sha256": "abc"}}, names
    )
    assert failure is None and files == [names[1]]
    for result in (
        False,
        {"verified": False},
        {"ok": False},
        {"status": "failed"},
        {"status": "bogus"},
        {"state": "unverified"},
        {"errors": ["bad hash"]},
        {"failures": ["bad"]},
        {"verified": True, "errors": ["bad"]},
        {names[1]: {"verified": False}},
        [{"file": names[1], "verified": False}],
        [],
        "",
        123,
    ):
        _, failure = fixture._interpret_verify_files_result(result, names)
        assert failure is not None, result

    source_root = _make_full_source(tmp_path, "bf16")
    target_cfg = fixture.fixture_config(tiny=True, format="bf16")
    for idx, result in enumerate(
        (False, {"verified": False}, {"ok": False}, {"errors": ["bad"]}, [])
    ):
        monkeypatch.setattr(
            fixture,
            "_ckpt_id",
            SimpleNamespace(verify_files=lambda *a, _r=result, **k: _r),
        )
        out = tmp_path / f"sliced_fail_{idx}"
        with pytest.raises(fixture.FixtureError, match="verify_files|verified"):
            fixture.write_fixture(out, target_cfg, "bf16", source=source_root)
        assert not (out / "fixture_manifest.json").exists()
    # A partially verified file list must be rejected.
    monkeypatch.setattr(
        fixture,
        "_ckpt_id",
        SimpleNamespace(
            verify_files=lambda root, release, names=(): {
                "verified": True,
                "files": list(names)[:-1],
            }
        ),
    )
    with pytest.raises(fixture.FixtureError, match="cover all requested"):
        fixture.write_fixture(
            tmp_path / "sliced_partial",
            target_cfg,
            "bf16",
            source=source_root,
            source_repo="test/repo",
        )
    monkeypatch.setattr(
        fixture,
        "_ckpt_id",
        SimpleNamespace(
            verify_files=lambda root, release, names=(): {
                "verified": True,
                "files": list(names),
            },
            RELEASES={"GLM-5.4-BF16": {"revision": "fake-rev"}},
        ),
    )
    out = tmp_path / "sliced_fake_ok"
    manifest = fixture.write_fixture(
        out, target_cfg, "bf16", source=source_root, source_repo="test/repo"
    )
    assert manifest.data["source"]["verified"] is True
    assert manifest.data["source"]["verified_files"] == names
    assert manifest.data["source"]["requested_files"] == names
    assert manifest.data["source"]["repo"] == "test/repo"
    assert manifest.data["source"]["revision"] == "fake-rev"
    assert manifest.data["source"]["release"] == "GLM-5.4-BF16"
    assert fixture.validate_fixture(out).report_verified is True
    bad_files = tmp_path / "sliced_bad_files"
    shutil.copytree(out, bad_files)
    _set_manifest(bad_files, lambda d: d["source"].__setitem__("verified_files", []))
    with pytest.raises(fixture.FixtureError, match="verified_files"):
        fixture.validate_fixture(bad_files)
    truncated = tmp_path / "sliced_truncated_files"
    shutil.copytree(out, truncated)
    _set_manifest(
        truncated,
        lambda d: d["source"].__setitem__("verified_files", d["source"]["verified_files"][:1]),
    )
    with pytest.raises(fixture.FixtureError, match="does not cover requested_files"):
        fixture.load_fixture(truncated)
    no_identity = tmp_path / "sliced_no_identity"
    shutil.copytree(out, no_identity)
    _set_manifest(no_identity, lambda d: d["source"].__setitem__("repo", ""))
    with pytest.raises(fixture.FixtureError, match="repo"):
        fixture.load_fixture(no_identity)


def test_load_fixture_rejects_incomplete_or_forged_manifest(tiny_fixtures, tmp_path):
    base = tiny_fixtures["bf16"].root

    def _mutated(name, mutate):
        root = _copy_fixture(base, tmp_path / name)
        _set_manifest(root, mutate)
        return root

    with pytest.raises(fixture.FixtureError, match="layout"):
        fixture.load_fixture(
            _mutated("bad_layout", lambda d: d.__setitem__("layout", [7, 4, 1, 4]))
        )
    with pytest.raises(fixture.FixtureError, match="seed_policy"):
        fixture.load_fixture(
            _mutated("bad_seed_policy", lambda d: d.__setitem__("seed_policy", "tampered"))
        )

    def sliced_no_source(d):
        d["provenance"] = "sliced"
        d["synthetic"] = False
        d["seed"] = None
        d["seed_policy"] = "not_applicable_sliced"

    with pytest.raises(fixture.FixtureError, match="source block"):
        fixture.load_fixture(_mutated("sliced_no_source", sliced_no_source))
    with pytest.raises(fixture.FixtureError, match="synthetic manifest must not contain"):
        fixture.load_fixture(
            _mutated("synthetic_with_source", lambda d: d.__setitem__("source", {}))
        )
    with pytest.raises(fixture.FixtureError, match="boolean"):
        fixture.load_fixture(
            _mutated("synthetic_string_flag", lambda d: d.__setitem__("synthetic", "false"))
        )
    with pytest.raises(fixture.FixtureError, match="layer_map"):
        fixture.load_fixture(
            _mutated("bad_layer_map_type", lambda d: d.__setitem__("layer_map", 5))
        )
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture(
            _mutated("bad_layout_validate", lambda d: d.__setitem__("layout", [7, 4, 1, 4]))
        )


@pytest.mark.skipif(
    os.environ.get("RLK_RUN_GLM54_FULL_FIXTURE") != "1",
    reason=(
        "slow: full 15-layer fixture plus round-trip needs >=100 GB free disk "
        "(original ~40.7 GB + round-trip copies ~40.7 GB = >=81.4 GB payload); "
        "set RLK_RUN_GLM54_FULL_FIXTURE=1"
    ),
)
def test_slow_full_15layer_fixture_generate_and_roundtrip(tmp_path):
    disk_reason = _full_fixture_disk_skip_reason(shutil.disk_usage(tmp_path).free)
    if disk_reason is not None:
        pytest.skip(disk_reason)
    for fmt in ("bf16", "mxfp8"):
        cfg = fixture.fixture_config(format=fmt)
        root = tmp_path / fmt
        manifest = fixture.write_fixture(root, cfg, fmt)
        assert manifest.data["tensor_counts"]["entries"] == (817 if fmt == "bf16" else 1525)
        assert manifest.payload_bytes == (25_632_663_940 if fmt == "bf16" else 15_063_054_724)
        fixture.validate_fixture(root)
        fixture.roundtrip_fixture(root, tmp_path / f"{fmt}_rt")


def test_cli_rejects_mixed_fixture_layouts(tmp_path):
    out = tmp_path / "mixed"
    single = subprocess.run(
        [sys.executable, str(CLI), "build", "--tiny", "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert single.returncode == 0, single.stderr
    both = subprocess.run(
        [sys.executable, str(CLI), "build", "--tiny", "--formats", "both", "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert both.returncode != 0
    assert "mixed fixture layout" in both.stderr
    assert not (out / "bf16").exists()
    assert not (out / "mxfp8").exists()
    # Reverse direction: both -> single is also rejected before writing.
    both_dir = tmp_path / "both"
    first = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "build",
            "--tiny",
            "--formats",
            "both",
            "--out",
            str(both_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert first.returncode == 0, first.stderr
    reverse = subprocess.run(
        [sys.executable, str(CLI), "build", "--tiny", "--out", str(both_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert reverse.returncode != 0
    assert "refusing to overwrite non-empty" in reverse.stderr
    # _format_roots refuses a directory with both a root manifest and subdirectories.
    from rl_engine.entrypoints.glm54_fixture import _format_roots

    hand_mixed = tmp_path / "hand_mixed"
    hand_mixed.mkdir()
    (hand_mixed / "fixture_manifest.json").write_text("{}\n")
    (hand_mixed / "bf16").mkdir()
    with pytest.raises(fixture.FixtureError, match="mixed fixture layout"):
        _format_roots(hand_mixed)
    mixed_validate = subprocess.run(
        [sys.executable, str(CLI), "validate", str(hand_mixed)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert mixed_validate.returncode != 0
    assert "mixed fixture layout" in mixed_validate.stderr


def test_cli_rejects_partial_both_fixture_layout(tmp_path):
    from rl_engine.entrypoints.glm54_fixture import _format_roots

    for present, missing in (("bf16", "mxfp8"), ("mxfp8", "bf16")):
        partial = tmp_path / f"partial_{present}"
        (partial / present).mkdir(parents=True)
        with pytest.raises(fixture.FixtureError, match="incomplete --formats both"):
            _format_roots(partial)
        assert not (partial / missing).exists()
        validated = subprocess.run(
            [sys.executable, str(CLI), "validate", str(partial)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert validated.returncode != 0
        assert "incomplete --formats both" in validated.stderr
        assert "Traceback" not in validated.stderr


def test_cli_rejects_both_formats_with_slice_source(tmp_path):
    source = _make_full_source(tmp_path, "bf16")
    out = tmp_path / "both_sliced"
    result = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "build",
            "--tiny",
            "--formats",
            "both",
            "--slice-source",
            str(source),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode != 0
    assert "--formats both" in result.stderr
    assert "--slice-source" in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()


def test_cli_rejects_non_directory_output_root(tmp_path):
    out = tmp_path / "out_is_file"
    out.write_text("not a directory\n")
    result = subprocess.run(
        [sys.executable, str(CLI), "build", "--tiny", "--formats", "both", "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0
    assert "not a directory" in result.stderr
    assert "Traceback" not in result.stderr
    assert out.is_file()


def test_cli_budget_rejects_scenario_all_with_measured_json(tmp_path):
    rejected = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "budget",
            "--scenario",
            "all",
            "--measured-json",
            json.dumps({"hbm_peak_gib": 50.0}),
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert rejected.returncode == 2
    assert rejected.stdout == ""
    assert "cannot be combined with --scenario all" in rejected.stderr


def test_full_fixture_disk_guard_accounts_for_two_copies():
    assert FULL_FIXTURE_TWO_COPY_BYTES == 2 * (25_632_663_940 + 15_063_054_724)
    assert FULL_FIXTURE_TWO_COPY_BYTES > 81 * 10**9
    assert FULL_FIXTURE_MIN_FREE_BYTES >= FULL_FIXTURE_TWO_COPY_BYTES
    assert _full_fixture_disk_skip_reason(0) is not None
    assert "100 GB" in (_full_fixture_disk_skip_reason(0) or "")
    assert _full_fixture_disk_skip_reason(FULL_FIXTURE_TWO_COPY_BYTES) is not None
    assert _full_fixture_disk_skip_reason(FULL_FIXTURE_MIN_FREE_BYTES) is None


def test_writer_releases_previous_unit_before_next_provider(tmp_path):
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    full_schema = fixture.tensor_schema(cfg, "bf16")
    names = [
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
    ]
    schema = {name: full_schema[name] for name in names}
    previous_refs: list[weakref.ReferenceType] = []

    def provider(name: str) -> list[tuple[str, torch.Tensor]]:
        if previous_refs:
            assert all(ref() is None for ref in previous_refs)
        spec = schema[name]
        tensor = torch.ones(spec.shape, dtype=spec.dtype)
        previous_refs[:] = [weakref.ref(tensor)]
        return [(name, tensor)]

    root = tmp_path / "release"
    root.mkdir()
    fixture._write_sharded_fixture(
        root,
        schema,
        provider,
        metadata={"rlk_fixture": "synthetic-v1"},
        shard_target_bytes=1,
    )
    assert all(ref() is None for ref in previous_refs)


def test_generate_normal_fp32_is_deterministic_and_chunk_invariant():
    shape = (37, 129)
    reference = fixture.generate_normal_fp32(shape, seed=12345)
    assert tuple(reference.shape) == shape
    assert reference.dtype == torch.float32
    assert bool(torch.isfinite(reference).all())
    for chunk_elements in (64, 997, 8_000_000):
        chunked = fixture.generate_normal_fp32(shape, seed=12345, chunk_elements=chunk_elements)
        assert fixture.tensors_bitwise_equal(reference, chunked)
    other = fixture.generate_normal_fp32(shape, seed=12346)
    assert not fixture.tensors_bitwise_equal(reference, other)
    with pytest.raises(fixture.FixtureError):
        fixture.generate_normal_fp32(shape, seed=12345, chunk_elements=0)
    with pytest.raises(fixture.FixtureError):
        fixture.generate_normal_fp32((4, -1), seed=12345)


_DISPATCH_PROBE = """
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import torch
from rl_engine.models.glm_loop import fixture

golden = fixture.tiny_golden_hashes()
sample = fixture.generate_normal_fp32((257, 129), seed=7)
chunked = fixture.generate_normal_fp32((257, 129), seed=7, chunk_elements=4099)
print(
    json.dumps(
        {
            "capability": str(torch.backends.cpu.get_cpu_capability()),
            "golden": golden,
            "sample_sha256": fixture.tensor_sha256(sample),
            "chunk_equal": torch.equal(sample, chunked),
        },
        sort_keys=True,
    )
)
"""


def _host_cpu_flags() -> set[str] | None:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    for line in cpuinfo.splitlines():
        if line.startswith("flags") and ":" in line:
            return set(line.split(":", 1)[1].split())
    return None


def test_tiny_fixture_generation_is_cpu_dispatch_independent():
    committed = json.loads(TINY_GOLDEN.read_text())
    flags = _host_cpu_flags()
    results: dict[str, dict] = {}
    for capability in ("default", "avx2", "avx512"):
        if capability != "default" and flags is not None:
            required = "avx2" if capability == "avx2" else "avx512f"
            if required not in flags:
                continue
        env = os.environ.copy()
        env["ATEN_CPU_CAPABILITY"] = capability
        env["RL_KERNEL_LOG_STREAM"] = "stderr"
        proc = subprocess.run(
            [sys.executable, "-c", _DISPATCH_PROBE],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            if capability == "default":
                raise AssertionError(f"ATEN_CPU_CAPABILITY=default probe failed: {proc.stderr}")
            continue
        result = json.loads(proc.stdout)
        expected_name = "DEFAULT" if capability == "default" else capability.upper()
        assert result["capability"] == expected_name, (capability, proc.stderr)
        results[capability] = result
    if flags is not None:
        if "avx2" in flags:
            assert "avx2" in results
        if "avx512f" in flags:
            assert "avx512" in results
    if len(results) < 2:
        pytest.skip("host exposes only one ATEN_CPU_CAPABILITY setting")
    baseline = results["default"]
    assert baseline["chunk_equal"] is True
    assert baseline["golden"] == committed
    assert baseline["golden"]["generator_version"] == "glm54-fixture-generator.v2"
    for capability, result in results.items():
        assert result["golden"] == baseline["golden"], capability
        assert result["sample_sha256"] == baseline["sample_sha256"], capability
        assert result["chunk_equal"] is True, capability


def test_generated_fixture_metadata_has_no_dispatch_lock(tiny_fixtures):
    for fmt in ("bf16", "mxfp8"):
        root = tiny_fixtures[fmt].root
        report = json.loads((root / "fixture_build_report.json").read_text())
        assert "generation_environment" not in report
        assert "environment constraint" not in (root / "README.md").read_text().lower()
