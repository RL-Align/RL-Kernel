# SPDX-License-Identifier: Apache-2.0
"""Guard the relocated Qwen3.6 checkpoint acceptance boundary."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.validation.fixtures import (
    DEFAULT_MANIFEST_PATH,
    DiagnosticTopologySpec,
    FixtureError,
    reject_if_diagnostic_fixture,
)
from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    expected_safetensors_dtype,
    expected_shapes,
    read_json,
    sha256_file,
    verify_header,
)
from tests.models.qwen3_5_moe import fixture
from tests.models.qwen3_5_moe._synthetic import build_synthetic_test_checkpoint


def test_acceptance_gate_is_exported_from_the_relocated_module() -> None:
    assert reject_if_diagnostic_fixture.__module__ == (
        "rl_engine.validation.fixtures.qwen3_6_checkpoint"
    )
    assert not hasattr(fixture, "reject_if_diagnostic_fixture")


def test_manifest_resolves_relative_to_the_relocated_module() -> None:
    assert DEFAULT_MANIFEST_PATH.is_file()


def test_rejects_directories_marked_as_diagnostic_fixtures(tmp_path: Path) -> None:
    (tmp_path / fixture.RECORD).write_text("{}")
    with pytest.raises(FixtureError, match="acceptance"):
        reject_if_diagnostic_fixture(tmp_path)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda identity: identity.pop("weight_snapshot"), "weight_snapshot.shards"),
        (lambda identity: identity.__setitem__("weight_snapshot", {}), "weight_snapshot.shards"),
        (
            lambda identity: identity["weight_snapshot"].pop("shards"),
            "weight_snapshot.shards",
        ),
        (
            lambda identity: identity["weight_snapshot"].__setitem__("shards", []),
            "weight_snapshot.shards",
        ),
        (
            lambda identity: identity["weight_snapshot"].pop("index_sha256"),
            "index_sha256",
        ),
    ],
    ids=[
        "missing-snapshot",
        "empty-snapshot",
        "missing-shards",
        "empty-shards",
        "missing-index-sha256",
    ],
)
def test_verify_weights_true_fails_closed_on_incomplete_snapshot(
    tmp_path: Path,
    mutator: Callable[[dict[str, Any]], Any],
    match: str,
) -> None:
    root, manifest_path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    manifest = read_json(manifest_path)
    mutator(manifest["model_identity"])
    broken_manifest = tmp_path / "broken_manifest.json"
    fixture.write_json(broken_manifest, manifest)

    with pytest.raises(FixtureError, match=match):
        reject_if_diagnostic_fixture(
            root, manifest_path=broken_manifest, required_layers=4, verify_weights=True
        )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda identity: identity.pop("weight_snapshot"),
        lambda identity: identity.__setitem__("weight_snapshot", {}),
        lambda identity: identity.__setitem__("weight_snapshot", {"pin_method": "partial"}),
        lambda identity: identity["weight_snapshot"].pop("index_sha256"),
        lambda identity: (
            identity["weight_snapshot"].pop("index_sha256"),
            identity["weight_snapshot"]["shards"][0].__setitem__("sha256", "0" * 64),
        ),
    ],
    ids=[
        "missing-snapshot",
        "empty-snapshot",
        "nonempty-without-index-or-shards",
        "nonempty-missing-index-sha256",
        "missing-index-sha256-and-mismatched-shard-sha256",
    ],
)
def test_verify_weights_false_skips_index_and_shard_digests(
    tmp_path: Path,
    mutator: Callable[[dict[str, Any]], Any],
) -> None:
    root, manifest_path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    manifest = read_json(manifest_path)
    first_shard = root / manifest["model_identity"]["weight_snapshot"]["shards"][0]["filename"]
    mutator(manifest["model_identity"])
    partial_manifest = tmp_path / "partial_manifest.json"
    fixture.write_json(partial_manifest, manifest)

    index_path = root / "model.safetensors.index.json"
    index_path.write_bytes(index_path.read_bytes() + b" ")
    shard_bytes = first_shard.read_bytes()
    first_shard.write_bytes(shard_bytes[:-1] + bytes([shard_bytes[-1] ^ 1]))

    reject_if_diagnostic_fixture(
        root, manifest_path=partial_manifest, required_layers=4, verify_weights=False
    )


@pytest.mark.parametrize(
    ("config_dtype", "safetensors_dtype"),
    [("bfloat16", "BF16"), ("float16", "F16"), ("float32", "F32")],
)
def test_expected_safetensors_dtype_maps_supported_dtypes(
    config_dtype: str, safetensors_dtype: str
) -> None:
    assert expected_safetensors_dtype({"text_config": {"dtype": config_dtype}}) == safetensors_dtype


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"text_config": None},
        {"text_config": {}},
        {"text_config": {"dtype": None}},
        {"text_config": {"dtype": 16}},
        {"text_config": {"dtype": "float8_e4m3fn"}},
    ],
    ids=[
        "missing-text-config",
        "non-object-text-config",
        "missing-dtype",
        "none-dtype",
        "non-string-dtype",
        "unsupported-dtype",
    ],
)
def test_expected_safetensors_dtype_fails_closed(config: dict[str, Any]) -> None:
    with pytest.raises(FixtureError):
        expected_safetensors_dtype(config)


@pytest.mark.parametrize("bad_dtype", ["bfloat16", None, 16])
def test_verify_header_rejects_invalid_expected_dtype(tmp_path: Path, bad_dtype: Any) -> None:
    weights = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(2, dtype=torch.bfloat16)}, weights, metadata={"format": "pt"})
    with pytest.raises(FixtureError, match="expected safetensors dtype"):
        verify_header(weights, {"weight": (2,)}, expected_dtype=bad_dtype)


def test_verify_header_honors_explicit_expected_dtype(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(2, dtype=torch.float16)}, weights, metadata={"format": "pt"})
    verify_header(weights, {"weight": (2,)}, expected_dtype="F16")
    with pytest.raises(FixtureError, match=r"tensor weight dtype F16; expected BF16"):
        verify_header(weights, {"weight": (2,)})


@pytest.mark.parametrize(
    ("wrong_dtype", "actual_label"),
    [(torch.float32, "F32"), (torch.float16, "F16")],
    ids=["float32-instead-of-bfloat16", "float16-instead-of-bfloat16"],
)
def test_rejects_checkpoint_with_matching_names_and_shapes_but_wrong_dtype(
    tmp_path: Path, wrong_dtype: torch.dtype, actual_label: str
) -> None:
    root, manifest_path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    config = read_json(root / "config.json")
    manifest = read_json(manifest_path)
    spec = DiagnosticTopologySpec.from_manifest(manifest_path)
    expected = expected_shapes(
        config,
        spec.layer_types,
        include_visual=True,
        mtp_layers=spec.config_fingerprint["mtp_num_hidden_layers"],
    )
    weight_map = read_json(root / "model.safetensors.index.json")["weight_map"]
    target_name = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
    shard_name = weight_map[target_name]
    shard_path = root / shard_name

    shard_tensors = load_file(shard_path)
    assert tuple(shard_tensors[target_name].shape) == expected[target_name]
    shard_tensors[target_name] = shard_tensors[target_name].to(wrong_dtype)
    save_file(shard_tensors, shard_path, metadata={"format": "pt"})

    for shard_entry in manifest["model_identity"]["weight_snapshot"]["shards"]:
        if shard_entry["filename"] == shard_name:
            shard_entry["sha256"] = sha256_file(shard_path)
            shard_entry["size_bytes"] = shard_path.stat().st_size
    fixture.write_json(manifest_path, manifest)

    shard_expected = {
        name: expected[name] for name, filename in weight_map.items() if filename == shard_name
    }
    expected_msg = (
        rf"(?s){re.escape(str(shard_path))}.*{re.escape(target_name)}"
        rf".*dtype {actual_label}; expected BF16"
    )
    with pytest.raises(FixtureError, match=expected_msg):
        verify_header(shard_path, shard_expected)
    with pytest.raises(FixtureError, match=expected_msg):
        verify_header(shard_path, shard_expected, expected_dtype=expected_safetensors_dtype(config))

    for verify_weights in (True, False):
        with pytest.raises(FixtureError, match=expected_msg):
            reject_if_diagnostic_fixture(
                root,
                manifest_path=manifest_path,
                required_layers=4,
                verify_weights=verify_weights,
            )
