# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Offline release checks with two tiny local shards."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.hy41_flash import release_identity as release

pytestmark = pytest.mark.unit

INDEX = "model.safetensors.index.json"
BF16 = "0db369642c550cab91645d0c4a6bc1739da2ac0c"
INT4 = "2e1120e7a523a05f1092f066e565e0b55c6e887b"
MIRROR = "8e12b6e426a4f7218dedde0b1669415dffda4445"


def test_official_inventories():
    bf16 = release._manifest("bf16")
    int4 = release._manifest("int4")
    assert bf16["revisions"] == {
        "tencent/Hy4.1-flash": BF16,
        "Tencent-Hunyuan/Hy4.1-flash": MIRROR,
    }
    assert int4["revisions"] == {"tencent/Hy4.1-flash-INT4": INT4}
    assert (bf16["tensor_count"], int4["tensor_count"]) == (1968, 2213)
    # Guard all published pins independently of JSON formatting.
    for manifest, expected in (
        (bf16, "3ca10c415c56baecd002b4304660d42f1c944152de70564aec2f2bb1698030a6"),
        (int4, "a93040fc2267fb3b9b358b921418c81d24d7c8f373d7be541b4d2899f2686664"),
    ):
        assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == expected
        assert (
            sum(x["tensor_count"] for x in manifest["shards"].values()) == manifest["tensor_count"]
        )
        assert set(manifest["sidecars"]) == {
            INDEX,
            "LICENSE",
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        }
        assert set(manifest["shards"]) == {
            f"model-{i:05d}-of-00132.safetensors" for i in range(1, 133)
        }
        for shard in manifest["shards"].values():
            assert shard["size"] > 0 and len(bytes.fromhex(shard["sha256"])) == 32
    assert bf16["sidecars"][INDEX] != int4["sidecars"][INDEX]


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    weights = {"embed.weight": "a.safetensors", "head.weight": "b.safetensors"}
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": weights}))
    (tmp_path / "tokenizer.json").write_text("{}")
    manifest = release._manifest("bf16")
    manifest["tensor_count"] = len(weights)
    manifest["sidecars"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()
    }
    manifest["shards"] = {}
    for i, (name, filename) in enumerate(weights.items()):
        path = tmp_path / filename
        # The last byte of the first shard lies beyond the first hash chunk.
        tensor = torch.zeros((1 << 20) + 1, dtype=torch.uint8) if i == 0 else torch.tensor([i])
        save_file({name: tensor}, str(path))
        data = path.read_bytes()
        manifest["shards"][filename] = {
            "size": len(data),
            "tensor_count": 1,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    # Keep the real variant selection and revision checks. Only the pins are synthetic.
    pins = tmp_path / "pins"
    pins.mkdir()
    for variant in ("bf16", "int4"):
        manifest["revisions"] = release._manifest(variant)["revisions"]
        config = json.dumps({"variant": variant}).encode()
        manifest["sidecars"]["config.json"] = hashlib.sha256(config).hexdigest()
        (pins / f"{variant}.json").write_text(json.dumps(manifest))
    (tmp_path / "config.json").write_text(json.dumps({"variant": "bf16"}))
    monkeypatch.setattr(release, "__file__", str(pins / "release_identity.py"))
    return tmp_path


def validate(path, mode="metadata", revision=BF16):
    return release.validate_release(
        path,
        variant="bf16",
        repository="tencent/Hy4.1-flash",
        revision=revision,
        verification=mode,
    )


@pytest.mark.parametrize(
    "variant, repository, revision",
    [
        ("bf16", "Tencent-Hunyuan/Hy4.1-flash", MIRROR),
        ("int4", "tencent/Hy4.1-flash-INT4", INT4),
    ],
)
def test_release_selection_and_mixed_metadata(snapshot, variant, repository, revision):
    def check():
        return release.validate_release(
            snapshot,
            variant=variant,
            repository=repository,
            revision=revision,
            verification="metadata",
        )

    config = snapshot / "config.json"
    config.write_text(json.dumps({"variant": variant}))
    assert check() == release.ReleaseIdentity(variant, repository, revision, 2, 2, 0)
    other = "int4" if variant == "bf16" else "bf16"
    config.write_text(json.dumps({"variant": other}))
    with pytest.raises(ValueError, match="SHA-256 mismatch: config.json"):
        check()


@pytest.mark.parametrize(
    "variant, mode, error",
    [
        ("unknown", "metadata", "unknown Hy4.1-flash variant"),
        ("bf16", "quick", "unknown verification mode"),
    ],
)
def test_invalid_options_rejected_before_reading_files(tmp_path, variant, mode, error):
    with pytest.raises(ValueError, match=error):
        release.validate_release(
            tmp_path,
            variant=variant,
            repository="tencent/Hy4.1-flash",
            revision=BF16,
            verification=mode,
        )


def test_metadata_does_not_require_or_attest_payloads(snapshot):
    assert validate(snapshot, "full").verified_shards == 2
    (snapshot / "b.safetensors").unlink()
    result = validate(snapshot)
    assert (result.tensor_count, result.shard_count, result.verified_shards) == (2, 2, 0)
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        validate(snapshot, "full")


@pytest.mark.parametrize("revision", [INT4, MIRROR, "main"])
def test_wrong_revision(tmp_path, revision):
    with pytest.raises(ValueError, match="revision"):
        validate(tmp_path, revision=revision)


def test_sidecar_required_and_pinned(snapshot):
    path = snapshot / "tokenizer.json"
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="SHA-256 mismatch: tokenizer"):
        validate(snapshot)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        validate(snapshot)


@pytest.mark.parametrize(
    "mapping, error",
    [
        ('"x":"a.safetensors","x":"b.safetensors"', "duplicate checkpoint index key"),
        ('"x":"a.safetensors"', "tensor count"),
        ('"x":"a.safetensors","y":"c.safetensors"', "shard inventory"),
        ('"embed.weight":"b.safetensors","head.weight":"a.safetensors"', "SHA-256"),
    ],
)
def test_bad_index(snapshot, mapping, error):
    (snapshot / INDEX).write_text('{"weight_map":{' + mapping + "}}")
    with pytest.raises(ValueError, match=error):
        validate(snapshot)


def test_full_verification_detects_same_size_corruption_and_truncation(snapshot):
    path = snapshot / "a.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256 mismatch: a.safetensors"):
        validate(snapshot, "full")
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="shard size mismatch"):
        validate(snapshot, "full")


def test_missing_last_shard_fails_before_streaming_first(snapshot):
    (snapshot / "b.safetensors").unlink()
    first = snapshot / "a.safetensors"
    first.write_bytes(bytes(first.stat().st_size))
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        validate(snapshot, "full")


def test_cross_variant_repository_rejected_before_reading_files(tmp_path):
    with pytest.raises(ValueError, match="repository"):
        release.validate_release(
            tmp_path,
            variant="bf16",
            repository="tencent/Hy4.1-flash-INT4",
            revision=INT4,
            verification="metadata",
        )
