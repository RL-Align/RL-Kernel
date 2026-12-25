# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

import pytest

from rl_engine.models.wan import checkpoint_identity as identity

from .helpers import (
    PROFILES,
    load_real_headers,
    real_bundle,
    real_file_bytes,
    recorded_header_bytes,
    write_tiny_snapshot,
)

MANIFEST_DIGEST = {
    "wan2.1-t2v-1.3b": "769031e9f4b79fef525dca1cb991fde68fc5249086834b773aba6efe7b779536",
    "wan2.2-ti2v-5b": "f234e309e7a9a20e81af1db1fe57abe798f0774f19339395230f7e5eedc89a57",
}
PINS = {
    "wan2.1-t2v-1.3b": {
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
        "license": "Apache-2.0",
        "readme_sha": "816554be63d52aceaf640948c87ae0888887846ee2d2cdcc48231b3322089e37",
        "readme_size": 18116,
        "bf16_sha256": "5378bdf176edc9be483c81c3a2c1ee4d6d8872a6cb0e81e5644a6a3f318e453f",
        "files": 20,
        "shards": 2,
        "aux_shards": 6,
        "transformer_counts": [91, 734],
    },
    "wan2.2-ti2v-5b": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "revision": "b8fff7315c768468a5333511427288870b2e9635",
        "license": "Apache-2.0",
        "readme_sha": "b7120bb210ab14defe6cabd7ac4bf568d0f5fde42f88ea4ac3cfec9516dc2c0c",
        "readme_size": 17633,
        "bf16_sha256": "5add398b4d74b25c85c0fa5a1ca7d7eab7983410e461ea245d0bf08c545725d0",
        "files": 21,
        "shards": 5,
        "aux_shards": 4,
        "transformer_counts": [6, 198, 207, 207, 207],
    },
}
SCHEMA_SHA = {
    "wan2.1-t2v-1.3b": "213a77f24624fe8b0ec60f8b8e724e048c0c21fdb534daf5ebe842a12458fbc5",
    "wan2.2-ti2v-5b": "3196de2776606305ba7c5e95ef2bb69f6d1a41a814556818e744bbca8a07d411",
}


def manifest_digest(profile: dict) -> str:
    rows = [
        [path, pin["size_bytes"], pin["sha256"]] for path, pin in sorted(profile["files"].items())
    ]
    return identity.sha256_hex(json.dumps(rows, separators=(",", ":")).encode())


def transformer_headers(headers: dict) -> dict:
    return {path: header for path, header in headers.items() if path.startswith("transformer/")}


def header_blob(entries, *, metadata=None, gap=False):
    header = {"__metadata__": metadata if metadata is not None else {"format": "pt"}}
    offset = 0
    for name, dtype, shape in entries:
        size = 1
        for dim in shape:
            size *= dim
        size *= {"F32": 4, "BF16": 2, "F16": 2, "F64": 8}[dtype]
        if gap:
            offset += 4
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw, 8 + len(raw) + offset


def test_real_pins_and_original_files():
    for cid in PROFILES:
        expected = PINS[cid]
        profile = identity.load_checkpoint_profile(cid)
        assert profile["hf_repo"] == expected["repo"]
        assert profile["revision"] == expected["revision"]
        assert profile["license"] == expected["license"]
        assert profile["bf16_sha256"] == expected["bf16_sha256"]
        assert profile["license_source"] == {
            "path": "README.md",
            "size_bytes": expected["readme_size"],
            "sha256": expected["readme_sha"],
        }
        assert len(profile["files"]) == expected["files"]
        assert manifest_digest(profile) == MANIFEST_DIGEST[cid]
        root = Path(__file__).resolve().parents[2] / "data" / "wan" / "files" / cid
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            data = path.read_bytes()
            assert profile["files"][rel]["size_bytes"] == len(data)
            assert profile["files"][rel]["sha256"] == identity.sha256_hex(data)
        readme = real_file_bytes(cid, "README.md")
        assert b"license: apache-2.0" in readme.split(b"---", 2)[1]


def test_recorded_headers_and_auxiliary_layouts():
    for cid in PROFILES:
        profile = identity.load_checkpoint_profile(cid)
        headers = load_real_headers(cid)
        assert len(headers) == (8 if cid == "wan2.1-t2v-1.3b" else 9)
        transformer = transformer_headers(headers)
        aux = {path: header for path, header in headers.items() if path not in transformer}
        expected = PINS[cid]
        assert (
            sorted(len(header.tensors) for header in transformer.values())
            == expected["transformer_counts"]
        )
        assert len(transformer) == expected["shards"]
        assert len(aux) == expected["aux_shards"]
        for path, header in headers.items():
            identity.verify_header_pin(profile, path, header)
        aux_path = sorted(aux)[0]
        raw = recorded_header_bytes(cid, aux_path)
        parsed = json.loads(raw[8:].decode())
        key = next(name for name in parsed if name != "__metadata__")
        replacement = key[:-1] + ("Z" if key[-1] != "Z" else "Y")
        tampered = raw.replace(f'"{key}"'.encode(), f'"{replacement}"'.encode(), 1)
        pin = profile["files"][aux_path]
        header = identity.read_safetensors_header(
            tampered, label=aux_path, expected_file_size=pin["size_bytes"]
        )
        with pytest.raises(identity.CheckpointIdentityError):
            identity.verify_header_pin(profile, aux_path, header)


def test_tiny_snapshot_accepts_original_bytes_and_rejects_file_changes(tmp_path, monkeypatch):
    tiny = write_tiny_snapshot(tmp_path)
    monkeypatch.setattr(identity, "MANIFEST_PATH", tiny["manifest"])
    root = tiny["root"]
    identity.verify_snapshot(root, "tiny")

    readme = root / "README.md"
    original_readme = readme.read_bytes()
    readme.write_bytes(original_readme[:-1])
    with pytest.raises(identity.CheckpointIdentityError, match=r"README\.md.*size"):
        identity.verify_snapshot(root, "tiny")
    readme.write_bytes(original_readme)

    config = root / "transformer" / "config.json"
    original_config = config.read_bytes()
    flipped = bytearray(original_config)
    flipped[0] ^= 0x01
    config.write_bytes(bytes(flipped))
    with pytest.raises(identity.CheckpointIdentityError, match=r"transformer/config\.json.*sha256"):
        identity.verify_snapshot(root, "tiny")
    config.write_bytes(original_config)

    document = copy.deepcopy(tiny["document"])
    changed = (
        json.dumps({**json.loads(original_config), "ffn_dim": 3}, indent=2, sort_keys=True).encode()
        + b"\n"
    )
    config.write_bytes(changed)
    pin = document["checkpoints"]["tiny"]["files"]["transformer/config.json"]
    pin["size_bytes"] = len(changed)
    pin["sha256"] = identity.sha256_hex(changed)
    tiny["manifest"].write_text(json.dumps(document))
    with pytest.raises(identity.CheckpointIdentityError, match="config"):
        identity.verify_snapshot(root, "tiny")


@pytest.mark.parametrize("cid", PROFILES)
def test_schema_and_transformer_shards(cid):
    bundle = real_bundle(cid)
    profile, config = bundle["profile"], bundle["config"]
    index, headers = bundle["index"], bundle["headers"]
    schema = identity.expected_transformer_schema(config)
    assert len(schema) == 825
    assert {spec.dtype for spec in schema.values()} == {"F32"}
    assert identity.tensor_layout_sha256(schema) == SCHEMA_SHA[cid]
    identity.verify_config_and_weights(profile, config, index, transformer_headers(headers))
    combined = {}
    for path, header in transformer_headers(headers).items():
        shard_name = Path(path).name
        assigned = {name for name, shard in index["weight_map"].items() if shard == shard_name}
        assert set(header.tensors) == assigned
        combined.update(header.tensors)
    assert combined == schema


def test_schema_and_shard_rejections():
    cid = PROFILES[0]
    bundle = real_bundle(cid)
    profile, config = bundle["profile"], bundle["config"]
    index, headers = bundle["index"], transformer_headers(bundle["headers"])
    first = sorted(index["weight_map"])[0]
    first_shard = index["weight_map"][first]
    other_shard = sorted(set(index["weight_map"].values()) - {first_shard})[0]

    missing = copy.deepcopy(index)
    del missing["weight_map"][first]
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, missing, headers)

    extra = copy.deepcopy(index)
    extra["weight_map"]["extra.weight"] = first_shard
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, extra, headers)

    wrong_shard = copy.deepcopy(index)
    wrong_shard["weight_map"][first] = other_shard
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, wrong_shard, headers)

    bad_total = copy.deepcopy(index)
    bad_total["metadata"]["total_size"] += 4
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, bad_total, headers)

    bad_name = copy.deepcopy(index)
    bad_name["weight_map"][first] = "../escape"
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, bad_name, headers)

    shard_path = f"transformer/{first_shard}"
    original_header = headers[shard_path]
    name = sorted(original_header.tensors)[0]
    spec = original_header.tensors[name]
    for mutated_spec in (spec._replace(shape=(999,)), spec._replace(dtype="F16")):
        bad_headers = dict(headers)
        bad_headers[shard_path] = original_header._replace(
            tensors={**original_header.tensors, name: mutated_spec}
        )
        with pytest.raises(identity.CheckpointIdentityError):
            identity.verify_config_and_weights(profile, config, index, bad_headers)

    removed_headers = dict(headers)
    removed_headers[shard_path] = original_header._replace(
        tensors={k: v for k, v in original_header.tensors.items() if k != name}
    )
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, index, removed_headers)

    other_path = next(path for path in headers if path != shard_path)
    duplicate_headers = dict(headers)
    duplicate_headers[other_path] = headers[other_path]._replace(
        tensors={**headers[other_path].tensors, name: spec}
    )
    with pytest.raises(identity.CheckpointIdentityError):
        identity.verify_config_and_weights(profile, config, index, duplicate_headers)


def test_header_parser_rejections(tmp_path):
    blob, total = header_blob([("a", "F32", [2]), ("b", "BF16", [1])])
    header = identity.read_safetensors_header(blob, label="test", expected_file_size=total)
    assert header.tensors["a"].shape == (2,)
    assert header.header_sha256 == identity.sha256_hex(blob)

    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(blob[:-1], label="test", expected_file_size=total)
    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(blob[:7], label="test")

    bad_json = (
        b'{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[1],'
        b'"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    bad_blob = struct.pack("<Q", len(bad_json)) + bad_json
    with pytest.raises(identity.CheckpointIdentityError, match="duplicate"):
        identity.read_safetensors_header(bad_blob, expected_file_size=8 + len(bad_json) + 4)

    gap_blob, gap_total = header_blob([("a", "F32", [1]), ("b", "F32", [1])], gap=True)
    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(gap_blob, expected_file_size=gap_total)

    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(b"\x00" * 8, expected_file_size=8)

    path = tmp_path / "part.safetensors"
    path.write_bytes(blob + b"\x00" * (total - len(blob)))
    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(path, expected_file_size=total + 1)
    path.write_bytes(blob[:-1])
    with pytest.raises(identity.CheckpointIdentityError):
        identity.read_safetensors_header(path)
    path.write_bytes(blob + b"\x00" * (total - len(blob)))
    header = identity.read_safetensors_header(path, expected_file_size=total)
    assert set(header.tensors) == {"a", "b"}


@pytest.mark.parametrize("cid", PROFILES)
def test_mixed_configs_and_weights_reject(cid):
    other_cid = PROFILES[1] if cid == PROFILES[0] else PROFILES[0]
    target = real_bundle(cid)
    other = real_bundle(other_cid)
    t_headers = transformer_headers(target["headers"])
    o_headers = transformer_headers(other["headers"])
    identity.verify_config_and_weights(
        target["profile"], target["config"], target["index"], t_headers
    )
    with pytest.raises(identity.CheckpointIdentityError, match="config"):
        identity.verify_config_and_weights(
            target["profile"], other["config"], target["index"], t_headers
        )
    for config, index, headers in (
        (target["config"], other["index"], t_headers),
        (target["config"], target["index"], o_headers),
        (target["config"], other["index"], o_headers),
        (other["config"], other["index"], o_headers),
    ):
        with pytest.raises(identity.CheckpointIdentityError):
            identity.verify_config_and_weights(target["profile"], config, index, headers)
