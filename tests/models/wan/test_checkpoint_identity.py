# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import json
import re
import struct
from dataclasses import replace

import pytest

from rl_engine.models.wan import (
    CheckpointIdentityError,
    HeaderInfo,
    TensorSpec,
    expected_transformer_schema,
    load_checkpoint_profile,
    read_safetensors_header,
    validate_safetensors_header,
    verify_config_and_weights,
    verify_config_binding,
    verify_index_and_headers,
)
from rl_engine.models.wan import checkpoint_identity as identity
from rl_engine.models.wan import fixtures as wan_fixtures

from .helpers import (
    load_real_headers,
    real_file_bytes,
    real_json,
    recorded_header_bytes,
)

verify_aux_shard = identity.verify_aux_shard
verify_pipeline_config = identity.verify_pipeline_config
verify_scheduler_config = identity.verify_scheduler_config
verify_text_encoder_config = identity.verify_text_encoder_config
verify_transformer_config = identity.verify_transformer_config
verify_vae_config = identity.verify_vae_config
canonical_json_bytes = identity.canonical_json_bytes

TENSOR_SCHEMA_SHA = {
    "wan2.1-t2v-1.3b": "213a77f24624fe8b0ec60f8b8e724e048c0c21fdb534daf5ebe842a12458fbc5",
    "wan2.2-ti2v-5b": "3196de2776606305ba7c5e95ef2bb69f6d1a41a814556818e744bbca8a07d411",
}
CONFIG_FILES = {
    "pipeline": "model_index.json",
    "transformer": "transformer/config.json",
    "vae": "vae/config.json",
    "scheduler": "scheduler/scheduler_config.json",
    "text_encoder": "text_encoder/config.json",
}


def manifest_mutate(tmp_path, monkeypatch, mutator, *, cid="wan2.1-t2v-1.3b"):
    document = json.loads(identity.MANIFEST_PATH.read_text())
    mutator(document["checkpoints"][cid], document)
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(document, sort_keys=True))
    monkeypatch.setattr(identity, "MANIFEST_PATH", path)


def header_blob(header, *, data_size: int = 0, raw_header: bytes | None = None):
    header_bytes = raw_header if raw_header is not None else json.dumps(header).encode("utf-8")
    raw = struct.pack("<Q", len(header_bytes)) + header_bytes
    return raw, 8 + len(header_bytes) + data_size


def valid_header(entries, *, metadata=None):
    if metadata is None:
        metadata = {"format": "pt"}
    header = {"__metadata__": metadata}
    offset = 0
    dtype_bytes = {"F32": 4, "BF16": 2, "F16": 2, "F64": 8}
    for name, dtype, shape in entries:
        size = 1
        for dim in shape:
            size *= dim
        size *= dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw, file_size = header_blob(header, data_size=offset)
    return raw, file_size, header


def test_manifest_pins_and_schema():
    expected_payload = {
        "wan2.1-t2v-1.3b": (5675987200, 2837993600, 20, 2, 5),
        "wan2.2-ti2v-5b": (19999150848, 9999575424, 21, 5, 3),
    }
    expected_versions = {
        "wan2.1-t2v-1.3b": (
            "0.33.0.dev0",
            "0.33.0.dev0",
            "0.33.0.dev0",
            "0.33.0.dev0",
            "4.48.0.dev0",
        ),
        "wan2.2-ti2v-5b": (
            "0.35.0.dev0",
            "0.35.0.dev0",
            "0.35.0.dev0",
            "0.35.0.dev0",
            "4.48.0.dev0",
        ),
    }
    for cid, (payload, bf16_payload, file_count, t_shards, te_shards) in expected_payload.items():
        profile = load_checkpoint_profile(cid)
        assert profile.checkpoint_id == cid
        assert profile.revision == identity._PROFILE_SPEC[cid]["revision"]
        assert profile.license == "Apache-2.0"
        assert len(profile.files) == file_count
        assert profile.config_fingerprint["transformer"]["derived"]["inner_dim"] == (
            1536 if cid == "wan2.1-t2v-1.3b" else 3072
        )
        assert len(profile.transformer_tensors) == 825
        assert len(profile.config_fingerprint["pipeline"]["raw_fields"]) == 10
        assert len(profile.config_fingerprint["transformer"]["raw_fields"]) == 18
        assert len(profile.config_fingerprint["vae"]["raw_fields"]) == (
            11 if cid == "wan2.1-t2v-1.3b" else 19
        )
        assert len(profile.config_fingerprint["scheduler"]["raw_fields"]) == (
            26 if cid == "wan2.1-t2v-1.3b" else 28
        )
        assert len(profile.config_fingerprint["text_encoder"]["raw_fields"]) == 30
        assert profile.transformer_tensors["patch_embedding.weight"].shape == (
            (1536, 16, 1, 2, 2) if cid == "wan2.1-t2v-1.3b" else (3072, 48, 1, 2, 2)
        )
        blocks = {
            int(name.split(".")[1])
            for name in profile.transformer_tensors
            if name.startswith("blocks.")
        }
        assert blocks == set(range(30))
        assert (
            identity._tensor_payload_bytes(profile.transformer_tensors) == payload
        )
        assert profile.precision_map["precision_map_id"] == identity.PRECISION_MAP_ID
        assert profile.precision_map["source_dtype"] == "F32"
        assert profile.precision_map["target_dtype"] == "BF16"
        assert profile.precision_map["rounding"] == "round-to-nearest-even"
        assert profile.precision_map["tensor_count"] == 825
        assert profile.precision_map["bf16_payload_bytes"] == bf16_payload
        assert profile.precision_map["bf16_digest_spec"] == identity.BF16_DIGEST_SPEC
        digest = profile.precision_map["bf16_tensor_digest"]
        if digest is not None:
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert profile.files["README.md"].role == "license_evidence"
        manifest_components = json.loads(identity.MANIFEST_PATH.read_text())["checkpoints"][cid][
            "components"
        ]
        assert "README.md" in manifest_components["root"]
        roles = [pinned.role for pinned in profile.files.values()]
        assert roles.count("transformer_weight") == t_shards
        assert roles.count("text_encoder_weight") == te_shards
        assert roles.count("vae_weight") == 1
        assert roles.count("tokenizer_file") == 4
        safetensors_files = [
            pinned for pinned in profile.files.values() if pinned.path.endswith(".safetensors")
        ]
        assert len(safetensors_files) == t_shards + te_shards + 1
        for pinned in safetensors_files:
            assert pinned.header_bytes is not None
            assert pinned.header_sha256 is not None
            assert pinned.tensor_count is not None
            assert pinned.tensor_layout_sha256 is not None
            assert pinned.dtypes in (("F32",), ("BF16",))
        for source in (pinned.sha256_source for pinned in profile.files.values()):
            assert source in {"hf_lfs_oid", "computed_at_revision"}
        assert profile.files["README.md"].sha256_source == "computed_at_revision"
        assert profile.files["README.md"].size_bytes == (
            18116 if cid == "wan2.1-t2v-1.3b" else 17633
        )
        # Every config file matches the manifest raw_fields view.
        verify_pipeline_config(profile, real_json(cid, "model_index.json"))
        verify_transformer_config(profile, real_json(cid, "transformer/config.json"))
        verify_vae_config(profile, real_json(cid, "vae/config.json"))
        verify_scheduler_config(profile, real_json(cid, "scheduler/scheduler_config.json"))
        verify_text_encoder_config(profile, real_json(cid, "text_encoder/config.json"))
        assert set(CONFIG_FILES) == set(profile.config_fingerprint)
        versions = expected_versions[cid]
        assert (
            profile.config_fingerprint["pipeline"]["raw_fields"]["_diffusers_version"]
            == versions[0]
        )
        assert (
            profile.config_fingerprint["transformer"]["raw_fields"]["_diffusers_version"]
            == versions[1]
        )
        assert profile.config_fingerprint["vae"]["raw_fields"]["_diffusers_version"] == versions[2]
        assert (
            profile.config_fingerprint["scheduler"]["raw_fields"]["_diffusers_version"]
            == versions[3]
        )
        assert profile.config_fingerprint["text_encoder"]["raw_fields"]["transformers_version"] == (
            versions[4]
        )
        assert profile.config_fingerprint["vae"]["raw_fields"]["latents_mean"] == {
            "type": "float_list",
            "length": 16 if cid == "wan2.1-t2v-1.3b" else 48,
        }
        manifest_doc = json.loads(identity.MANIFEST_PATH.read_text())
        raw_profile = manifest_doc["checkpoints"][cid]
        assert raw_profile["license_source"] == {
            "path": "README.md",
            "size_bytes": profile.files["README.md"].size_bytes,
            "sha256": profile.files["README.md"].sha256,
        }
        assert raw_profile["transformer"]["tensor_schema_sha256"] == TENSOR_SCHEMA_SHA[cid]
        assert raw_profile["transformer"]["tensor_count"] == 825
        assert raw_profile["transformer"]["source_dtype"] == "F32"
        assert raw_profile["transformer"]["shards"] == sorted(
            path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
        )
        assert raw_profile["precision_map"]["bf16_tensor_digest"] == digest
        assert raw_profile["files"]["README.md"]["role"] == "license_evidence"


def test_canonical_json_bytes_golden():
    value = {"b": 1, "a": [True, None, 2.5]}
    assert canonical_json_bytes(value) == b'{"a":[true,null,2.5],"b":1}'
    assert (
        identity.sha256_hex(canonical_json_bytes(value))
        == "00c4677607348d87d91284bd53d4fdd5977f3b61b1a02650363e162d7cc5873d"
    )
    with pytest.raises(CheckpointIdentityError):
        canonical_json_bytes({"x": float("nan")})


def test_manifest_json_hardening_and_unknown_keys(tmp_path, monkeypatch):
    good = json.loads(identity.MANIFEST_PATH.read_text())
    raw_text = identity.MANIFEST_PATH.read_text()
    # Duplicate key in JSON text is rejected.
    duplicate = raw_text.replace(
        '  "schema_version": "wan-checkpoint-identity-v1"',
        '  "schema_version": "wan-checkpoint-identity-v1",\n'
        '  "schema_version": "wan-checkpoint-identity-v1"',
        1,
    )
    assert duplicate != raw_text
    path = tmp_path / "dup.json"
    path.write_text(duplicate)
    monkeypatch.setattr(identity, "MANIFEST_PATH", path)
    with pytest.raises(CheckpointIdentityError, match="duplicate JSON key"):
        load_checkpoint_profile("wan2.1-t2v-1.3b")

    for bad_text, match in (
        (raw_text.replace("5675987200", "NaN", 1), "non-finite"),
        (raw_text.replace("5675987200", "Infinity", 1), "non-finite"),
        (json.dumps({**good, "extra": 1}), "unexpected keys"),
        (json.dumps({**good, "schema_version": "other"}), "schema_version"),
    ):
        path = tmp_path / "bad.json"
        path.write_text(bad_text)
        monkeypatch.setattr(identity, "MANIFEST_PATH", path)
        with pytest.raises(CheckpointIdentityError, match=match):
            load_checkpoint_profile("wan2.1-t2v-1.3b")
    path.write_text(json.dumps(good))
    monkeypatch.setattr(identity, "MANIFEST_PATH", path)
    with pytest.raises(CheckpointIdentityError, match="unknown Wan checkpoint profile"):
        load_checkpoint_profile("unknown")


def test_manifest_tamper_counterexamples(tmp_path, monkeypatch):
    cases = []

    def add(mutator, match, cid="wan2.1-t2v-1.3b"):
        cases.append((mutator, match, cid))

    add(
        lambda p, d: p["precision_map"].__setitem__("bf16_payload_bytes", 1),
        "bf16_payload_bytes",
    )
    add(
        lambda p, d: p["license_source"].__setitem__("sha256", "0" * 64),
        "license_source.sha256",
    )
    def rename_file(profile, old, new):
        profile["files"][new] = profile["files"].pop(old)

    add(
        lambda p, d: rename_file(p, "tokenizer/special_tokens_map.json", "../escape.json"),
        "invalid segment",
    )
    add(
        lambda p, d: rename_file(p, "tokenizer/special_tokens_map.json", "extra/unknown.bin"),
        "not covered by components",
    )
    add(
        lambda p, d: p["precision_map"].__setitem__("precision_map_id", "other"),
        "precision_map_id",
    )
    add(
        lambda p, d: p["precision_map"].__setitem__("rounding", "truncate"),
        "rounding",
    )
    add(
        lambda p, d: p["precision_map"].__setitem__("bf16_digest_spec", "other-spec"),
        "bf16_digest_spec",
    )
    add(
        lambda p, d: p["files"][
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
        ].pop("header_sha256"),
        "missing keys",
    )
    add(
        lambda p, d: p["files"]["README.md"].__setitem__("sha256_source", "guess"),
        "sha256_source",
    )
    add(
        lambda p, d: p["transformer"]["tensors"]["patch_embedding.weight"].__setitem__(
            1, [1536, 17, 1, 2, 2]
        ),
        "shape mismatch",
    )
    add(
        lambda p, d: p["transformer"].__setitem__("tensor_schema_sha256", "0" * 64),
        "tensor_schema_sha256",
    )
    add(
        lambda p, d: p["config_fingerprint"]["transformer"]["raw_fields"].__setitem__(
            "unexpected", 1
        ),
        "unexpected keys",
    )
    add(
        lambda p, d: p["config_fingerprint"]["transformer"]["derived"].__setitem__(
            "inner_dim", 1
        ),
        "inner_dim",
    )
    add(
        lambda p, d: p["config_fingerprint"]["vae"]["derived"].__setitem__(
            "latent_spatial_stride", 16
        ),
        "vae.derived",
    )

    def replace_key(mapping, old, new, value=None):
        mapping[new] = mapping.pop(old) if value is None else value

    add(
        lambda p, d: replace_key(
            p["config_fingerprint"]["vae"]["raw_fields"], "dropout", "bogus", 0.0
        ),
        "unexpected keys",
    )
    add(
        lambda p, d: p["config_fingerprint"]["vae"]["raw_fields"].pop("dropout"),
        "missing keys",
    )
    add(
        lambda p, d: p["config_fingerprint"]["vae"]["raw_fields"].pop("_class_name"),
        "missing keys",
    )
    add(
        lambda p, d: replace_key(
            p["config_fingerprint"]["scheduler"]["raw_fields"],
            "solver_p",
            "bogus",
            None,
        ),
        "unexpected keys",
    )
    add(
        lambda p, d: p["config_fingerprint"]["scheduler"]["raw_fields"].pop("flow_shift"),
        "missing keys",
    )
    add(
        lambda p, d: p["config_fingerprint"]["pipeline"]["raw_fields"].__setitem__(
            "expand_timesteps", "true"
        ),
        "expand_timesteps must be bool",
        cid="wan2.1-t2v-1.3b",
    )
    for mutator, match, cid in cases:
        manifest_mutate(tmp_path, monkeypatch, mutator, cid=cid)
        with pytest.raises(CheckpointIdentityError) as excinfo:
            load_checkpoint_profile(cid)
        assert match in str(excinfo.value), (match, str(excinfo.value))
        monkeypatch.undo()


def test_safetensors_header_reader_edge_cases(tmp_path):
    raw, file_size, header = valid_header([("a", "F32", (2, 3))])
    info = read_safetensors_header(raw, label="valid", expected_file_size=file_size)
    assert info.header_bytes == len(raw) - 8
    assert info.header_sha256 == identity.sha256_hex(raw)
    assert info.tensors["a"] == TensorSpec("F32", (2, 3))
    assert info.file_size == file_size

    # Path-based read works and enforces expected size.
    path = tmp_path / "shard.safetensors"
    path.write_bytes(raw + b"\x00" * 24)
    from_path = read_safetensors_header(
        path, label="path", expected_file_size=file_size
    )
    assert from_path.tensors == info.tensors
    with pytest.raises(CheckpointIdentityError, match="file size mismatch"):
        read_safetensors_header(path, label="path", expected_file_size=file_size + 1)
    with pytest.raises(CheckpointIdentityError, match="too short"):
        read_safetensors_header(b"\x00" * 7, label="short")

    # header_len=0 and oversized header length.
    with pytest.raises(CheckpointIdentityError, match="invalid safetensors header length"):
        read_safetensors_header(struct.pack("<Q", 0), label="zero", expected_file_size=16)
    with pytest.raises(CheckpointIdentityError, match="invalid safetensors header length"):
        read_safetensors_header(
            struct.pack("<Q", identity.MAX_HEADER_BYTES + 1),
            label="huge",
            expected_file_size=identity.MAX_HEADER_BYTES + 100,
        )
    # Header does not fit in file size.
    with pytest.raises(CheckpointIdentityError, match="does not fit"):
        read_safetensors_header(raw, label="fit", expected_file_size=len(raw) - 1)
    # Truncated header bytes.
    with pytest.raises(CheckpointIdentityError, match="truncated header"):
        read_safetensors_header(raw[:-1], label="trunc", expected_file_size=file_size)

    bad_payloads = [
        (b"\xff\xfe", "invalid UTF-8"),
        (b"{not json", "invalid JSON"),
        (b"[]", "must be an object"),
    ]
    for header_bytes, match in bad_payloads:
        blob, size = header_blob(None, raw_header=header_bytes)
        with pytest.raises(CheckpointIdentityError, match=match):
            read_safetensors_header(blob, label="bad", expected_file_size=size)

    # Duplicate JSON key and non-finite JSON constant.
    duplicate = (
        b'{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[1],'
        b'"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    blob, size = header_blob(None, raw_header=duplicate, data_size=4)
    with pytest.raises(CheckpointIdentityError, match="duplicate JSON key"):
        read_safetensors_header(blob, label="dup", expected_file_size=size)
    nan_json = (
        b'{"__metadata__":{"format":"pt"},"a":{"dtype":"F32",'
        b'"shape":[NaN],"data_offsets":[0,4]}}'
    )
    blob, size = header_blob(None, raw_header=nan_json, data_size=4)
    with pytest.raises(CheckpointIdentityError, match="non-finite"):
        read_safetensors_header(blob, label="nan", expected_file_size=size)

    metadata_cases = [
        ({}, "missing __metadata__"),
        ({"__metadata__": {"format": "pt", "extra": 1}}, "__metadata__"),
        ({"__metadata__": {"format": "np"}}, "__metadata__"),
        ({"__metadata__": ["pt"]}, "__metadata__"),
    ]
    base_header = {
        "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }
    for metadata, match in metadata_cases:
        blob, size = header_blob({**metadata, **base_header}, data_size=4)
        with pytest.raises(CheckpointIdentityError, match=match):
            read_safetensors_header(blob, label="meta", expected_file_size=size)

    entry_cases = [
        ({"dtype": "F32", "shape": [1]}, "missing keys"),
        (
            {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": 1},
            "unexpected keys",
        ),
        ({"dtype": "BAD", "shape": [1], "data_offsets": [0, 4]}, "unknown dtype"),
        ({"dtype": "F32", "shape": "1", "data_offsets": [0, 4]}, "shape must be a list"),
        ({"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}, "invalid dim"),
        ({"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}, "invalid dim"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [0]}, "data_offsets"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [0, True]}, "must be ints"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [0, 3]}, "!= expected 4"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [0, 5]}, "exceeds data size"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [-1, 3]}, "invalid data_offsets"),
        ({"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}, "invalid data_offsets"),
    ]
    for entry, match in entry_cases:
        blob, size = header_blob({"__metadata__": {"format": "pt"}, "a": entry}, data_size=4)
        with pytest.raises(CheckpointIdentityError, match=match):
            read_safetensors_header(blob, label="entry", expected_file_size=size)

    # Offset layout: gap, overlap, missing tail.
    gap_header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
    }
    blob, size = header_blob(gap_header, data_size=12)
    with pytest.raises(CheckpointIdentityError, match="not contiguous"):
        read_safetensors_header(blob, label="gap", expected_file_size=size)
    overlap_header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }
    blob, size = header_blob(overlap_header, data_size=12)
    with pytest.raises(CheckpointIdentityError, match="not contiguous"):
        read_safetensors_header(blob, label="overlap", expected_file_size=size)
    tail_header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }
    blob, size = header_blob(tail_header, data_size=8)
    with pytest.raises(CheckpointIdentityError, match="file size implies data size 8"):
        read_safetensors_header(blob, label="tail", expected_file_size=size)


def test_real_header_recordings_and_tamper_detection():
    totals = {
        "wan2.1-t2v-1.3b": {"shards": 8, "header_sum": 135552},
        "wan2.2-ti2v-5b": {"shards": 9, "header_sum": 137384},
    }
    for cid, expected in totals.items():
        profile = load_checkpoint_profile(cid)
        headers = load_real_headers(cid)
        assert len(headers) == expected["shards"]
        assert sum(header.header_bytes for header in headers.values()) == expected["header_sum"]
        for path, header in headers.items():
            pin = profile.files[path]
            assert header.header_bytes == pin.header_bytes
            assert header.header_sha256 == pin.header_sha256
            assert len(header.tensors) == pin.tensor_count
            assert header.file_size == pin.size_bytes
            assert identity.tensor_layout_sha256(header.tensors) == pin.tensor_layout_sha256
            assert tuple(sorted({spec.dtype for spec in header.tensors.values()})) == pin.dtypes
        transformer = {k: v for k, v in headers.items() if k.startswith("transformer/")}
        combined = {}
        for header in transformer.values():
            combined.update(header.tensors)
        assert combined == dict(profile.transformer_tensors)
        # Mutating even raw serialization changes header_sha256 and is rejected.
        aux_path = next(
            path
            for path, pinned in profile.files.items()
            if pinned.role == "vae_weight"
        )
        raw = recorded_header_bytes(cid, aux_path)
        header_bytes = raw[8:]
        header_obj = json.loads(header_bytes.decode("utf-8"))
        tensor_key = next(key for key in header_obj if key != "__metadata__")
        replacement = tensor_key[:-1] + ("Z" if tensor_key[-1] != "Z" else "Y")
        assert replacement not in header_obj
        old_token = ('"' + tensor_key + '"').encode("utf-8")
        new_token = ('"' + replacement + '"').encode("utf-8")
        assert len(old_token) == len(new_token)
        assert old_token in header_bytes
        tampered_header = header_bytes.replace(old_token, new_token, 1)
        assert len(tampered_header) == len(header_bytes)
        tampered_raw = raw[:8] + tampered_header
        tampered = read_safetensors_header(
            tampered_raw,
            label=aux_path,
            expected_file_size=profile.files[aux_path].size_bytes,
        )
        assert tampered.header_sha256 != profile.files[aux_path].header_sha256
        with pytest.raises(CheckpointIdentityError, match="header_sha256 mismatch"):
            verify_aux_shard(profile, aux_path, tampered)


def test_tensor_schema_rejects_mutations():
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    config = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    headers = {
        k: v for k, v in load_real_headers("wan2.2-ti2v-5b").items() if k.startswith("transformer/")
    }
    index = real_json(
        "wan2.2-ti2v-5b",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    )
    verify_index_and_headers(
        profile, transformer_config=config, weight_headers=headers, index=index
    )

    first_shard = sorted(headers)[0]
    original = headers[first_shard]

    def mutated(tensors, **fields):
        return HeaderInfo(
            shard_path=original.shard_path,
            header_bytes=fields.get("header_bytes", original.header_bytes),
            header_sha256=fields.get("header_sha256", original.header_sha256),
            tensors=tensors,
            file_size=fields.get("file_size", original.file_size),
        )

    # Shape mutation.
    changed = dict(original.tensors)
    name = "patch_embedding.weight"
    changed[name] = TensorSpec("F32", (3072, 47, 1, 2, 2))
    bad = dict(headers)
    bad[first_shard] = mutated(changed)
    with pytest.raises(CheckpointIdentityError, match="patch_embedding.weight"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    # Dtype mutation.
    changed = dict(original.tensors)
    changed[name] = TensorSpec("BF16", original.tensors[name].shape)
    bad = dict(headers)
    bad[first_shard] = mutated(changed)
    with pytest.raises(CheckpointIdentityError, match="different shape|dtype|schema|layout|tensor"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    # Extra key.
    changed = dict(original.tensors)
    changed["extra.weight"] = TensorSpec("F32", (1,))
    bad = dict(headers)
    bad[first_shard] = mutated(changed)
    with pytest.raises(CheckpointIdentityError, match="extra.weight"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    # Missing key.
    changed = dict(original.tensors)
    del changed[name]
    bad = dict(headers)
    bad[first_shard] = mutated(changed)
    with pytest.raises(CheckpointIdentityError, match="missing tensor"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    # Shard assignment mismatch via index weight_map.
    bad_index = copy.deepcopy(index)
    other_shard = sorted(headers)[1]
    bad_index["weight_map"][name] = other_shard.split("/", 1)[1]
    with pytest.raises(CheckpointIdentityError, match="shard key set mismatch"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=headers, index=bad_index
        )
    # Header pin tampering (fields changed while tensors equal).
    bad = dict(headers)
    bad[first_shard] = mutated(original.tensors, header_sha256="0" * 64)
    with pytest.raises(CheckpointIdentityError, match="header_sha256 mismatch"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    bad[first_shard] = mutated(original.tensors, header_bytes=original.header_bytes + 1)
    with pytest.raises(CheckpointIdentityError, match="header_bytes mismatch"):
        verify_index_and_headers(
            profile, transformer_config=config, weight_headers=bad, index=None
        )
    # Direct validator pins.
    with pytest.raises(CheckpointIdentityError, match="tensor_layout_sha256 mismatch"):
        validate_safetensors_header(
            original,
            layout_sha256="0" * 64,
            allowed_dtypes={"F32"},
            shard_path=first_shard,
            file_size=original.file_size,
        )
    with pytest.raises(CheckpointIdentityError, match="dtypes mismatch"):
        validate_safetensors_header(
            original,
            layout_sha256=None,
            allowed_dtypes={"BF16"},
            shard_path=first_shard,
            file_size=original.file_size,
        )
    with pytest.raises(CheckpointIdentityError, match="shard key set mismatch"):
        validate_safetensors_header(
            original,
            layout_sha256=None,
            allowed_dtypes={"F32"},
            shard_path=first_shard,
            file_size=original.file_size,
            expected_shard_keys={"not-the-shard"},
        )

    # Aux header pins and layout mutations.
    aux_path = next(
        path for path, pinned in profile.files.items() if pinned.role == "vae_weight"
    )
    aux_header = load_real_headers("wan2.2-ti2v-5b")[aux_path]
    aux_bad = HeaderInfo(
        shard_path=aux_header.shard_path,
        header_bytes=aux_header.header_bytes + 1,
        header_sha256=aux_header.header_sha256,
        tensors=aux_header.tensors,
        file_size=aux_header.file_size,
    )
    with pytest.raises(CheckpointIdentityError, match="header_bytes mismatch"):
        verify_aux_shard(profile, aux_path, aux_bad)
    aux_bad = HeaderInfo(
        shard_path=aux_header.shard_path,
        header_bytes=aux_header.header_bytes,
        header_sha256="0" * 64,
        tensors=aux_header.tensors,
        file_size=aux_header.file_size,
    )
    with pytest.raises(CheckpointIdentityError, match="header_sha256 mismatch"):
        verify_aux_shard(profile, aux_path, aux_bad)
    aux_tensors = dict(aux_header.tensors)
    aux_key = next(iter(aux_tensors))
    aux_tensors[aux_key] = TensorSpec("F32", (999,))
    aux_bad = HeaderInfo(
        shard_path=aux_header.shard_path,
        header_bytes=aux_header.header_bytes,
        header_sha256=aux_header.header_sha256,
        tensors=aux_tensors,
        file_size=aux_header.file_size,
    )
    with pytest.raises(CheckpointIdentityError, match="tensor_layout_sha256 mismatch"):
        verify_aux_shard(profile, aux_path, aux_bad)
    aux_tensors = dict(aux_header.tensors)
    aux_tensors.pop(aux_key)
    aux_bad = HeaderInfo(
        shard_path=aux_header.shard_path,
        header_bytes=aux_header.header_bytes,
        header_sha256=aux_header.header_sha256,
        tensors=aux_tensors,
        file_size=aux_header.file_size,
    )
    with pytest.raises(CheckpointIdentityError, match="tensor_count mismatch"):
        verify_aux_shard(profile, aux_path, aux_bad)


def test_index_mismatch_precedes_header_payload():
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    config_5 = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    index_13 = real_json(
        "wan2.1-t2v-1.3b", "transformer/diffusion_pytorch_model.safetensors.index.json"
    )
    headers_13 = {
        k: v
        for k, v in load_real_headers("wan2.1-t2v-1.3b").items()
        if k.startswith("transformer/")
    }
    with pytest.raises(CheckpointIdentityError) as excinfo:
        verify_index_and_headers(
            profile, transformer_config=config_5, weight_headers=headers_13, index=index_13
        )
    message = str(excinfo.value)
    assert "transformer index" in message
    assert "patch_embedding.weight" not in message

    # Valid 5B basenames but a wrong total_size isolates the total_size check.
    index_5 = real_json(
        "wan2.2-ti2v-5b", "transformer/diffusion_pytorch_model.safetensors.index.json"
    )
    headers_5 = {
        k: v
        for k, v in load_real_headers("wan2.2-ti2v-5b").items()
        if k.startswith("transformer/")
    }
    bad_total = copy.deepcopy(index_5)
    bad_total["metadata"]["total_size"] = 123
    with pytest.raises(CheckpointIdentityError, match="total_size mismatch"):
        verify_index_and_headers(
            profile, transformer_config=config_5, weight_headers=headers_5, index=bad_total
        )

    # Index structural rejections.
    for mutator, match in (
        (lambda idx: idx["weight_map"].pop(next(iter(idx["weight_map"]))), "missing keys"),
        (
            lambda idx: idx["weight_map"].__setitem__("extra.tensor", "x.safetensors"),
            "unexpected keys",
        ),
        (
            lambda idx: idx["weight_map"].__setitem__(
                next(iter(idx["weight_map"])), "/abs.safetensors"
            ),
            "invalid shard basename",
        ),
        (
            lambda idx: idx["weight_map"].__setitem__(
                next(iter(idx["weight_map"])), "../escape.safetensors"
            ),
            "invalid shard basename",
        ),
        (
            lambda idx: idx["weight_map"].__setitem__(
                next(iter(idx["weight_map"])), "not-a-shard.safetensors"
            ),
            "not a pinned transformer shard",
        ),
        (
            lambda idx: idx.__setitem__(
                "weight_map",
                {key: sorted(set(index_5["weight_map"].values()))[0] for key in idx["weight_map"]},
            ),
            "has no assigned tensors",
        ),
        (lambda idx: idx["metadata"].__setitem__("extra", 1), "unexpected keys"),
        (lambda idx: idx.__setitem__("extra", 1), "unexpected keys"),
    ):
        bad = copy.deepcopy(index_5)
        mutator(bad)
        with pytest.raises(CheckpointIdentityError, match=match):
            verify_index_and_headers(
                profile, transformer_config=config_5, weight_headers=headers_5, index=bad
            )


def test_rejects_5b_config_with_13b_weights_and_reverse():
    profile_5 = load_checkpoint_profile("wan2.2-ti2v-5b")
    profile_13 = load_checkpoint_profile("wan2.1-t2v-1.3b")
    config_5 = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    config_13 = real_json("wan2.1-t2v-1.3b", "transformer/config.json")
    headers_5 = {
        k: v
        for k, v in load_real_headers("wan2.2-ti2v-5b").items()
        if k.startswith("transformer/")
    }
    headers_13 = {
        k: v
        for k, v in load_real_headers("wan2.1-t2v-1.3b").items()
        if k.startswith("transformer/")
    }
    assert len(headers_13) == 2 and len(headers_5) == 5
    assert sum(len(h.tensors) for h in headers_13.values()) == 825
    assert sum(len(h.tensors) for h in headers_5.values()) == 825
    loader_calls: list[str] = []

    def guarded_load(fn):
        fn()
        loader_calls.append("loaded")

    with pytest.raises(CheckpointIdentityError) as excinfo:
        guarded_load(
            lambda: verify_config_and_weights(
                profile_5, transformer_config=config_5, weight_headers=headers_13
            )
        )
    message = str(excinfo.value)
    assert "patch_embedding.weight" in message
    assert "[3072, 48, 1, 2, 2]" in message
    assert "[1536, 16, 1, 2, 2]" in message
    assert loader_calls == []

    with pytest.raises(CheckpointIdentityError) as excinfo:
        guarded_load(
            lambda: verify_config_and_weights(
                profile_13, transformer_config=config_13, weight_headers=headers_5
            )
        )
    message = str(excinfo.value)
    assert "patch_embedding.weight" in message
    assert "[1536, 16, 1, 2, 2]" in message
    assert "[3072, 48, 1, 2, 2]" in message
    assert loader_calls == []


def test_config_binding_and_license_validation():
    profile = load_checkpoint_profile("wan2.1-t2v-1.3b")
    model_index = real_json("wan2.1-t2v-1.3b", "model_index.json")
    transformer = real_json("wan2.1-t2v-1.3b", "transformer/config.json")
    vae = real_json("wan2.1-t2v-1.3b", "vae/config.json")
    verify_config_binding(
        profile, transformer_config=transformer, model_index=model_index, vae_config=vae
    )

    bad = copy.deepcopy(model_index)
    bad["tokenizer"] = ["transformers", "OtherTokenizer"]
    with pytest.raises(CheckpointIdentityError):
        verify_config_binding(
            profile, transformer_config=transformer, model_index=bad, vae_config=vae
        )
    bad = copy.deepcopy(model_index)
    bad["expand_timesteps"] = True
    with pytest.raises(CheckpointIdentityError, match="expand_timesteps"):
        verify_config_binding(
            profile, transformer_config=transformer, model_index=bad, vae_config=vae
        )
    bad = copy.deepcopy(model_index)
    bad["boundary_ratio"] = 0.5
    with pytest.raises(CheckpointIdentityError, match="boundary_ratio"):
        verify_config_binding(
            profile, transformer_config=transformer, model_index=bad, vae_config=vae
        )
    bad = copy.deepcopy(model_index)
    bad["transformer_2"] = ["diffusers", "WanTransformer3DModel"]
    with pytest.raises(CheckpointIdentityError, match="transformer_2"):
        verify_config_binding(
            profile, transformer_config=transformer, model_index=bad, vae_config=vae
        )
    bad = copy.deepcopy(model_index)
    bad["unknown"] = 1
    with pytest.raises(CheckpointIdentityError, match="unexpected keys"):
        verify_config_binding(
            profile, transformer_config=transformer, model_index=bad, vae_config=vae
        )
    bad = copy.deepcopy(transformer)
    bad["num_attention_heads"] = 24
    with pytest.raises(CheckpointIdentityError, match="num_attention_heads"):
        verify_config_binding(profile, transformer_config=bad, model_index=model_index)
    bad = copy.deepcopy(transformer)
    bad["image_dim"] = 1024
    with pytest.raises(CheckpointIdentityError, match="image_dim"):
        verify_transformer_config(profile, bad)
    bad = copy.deepcopy(transformer)
    bad["added_kv_proj_dim"] = 1024
    with pytest.raises(CheckpointIdentityError, match="added_kv_proj_dim"):
        verify_transformer_config(profile, bad)
    bad = copy.deepcopy(transformer)
    bad["patch_size"] = [1, 2, 4]
    with pytest.raises(CheckpointIdentityError, match="patch_size"):
        verify_transformer_config(profile, bad)
    bad = copy.deepcopy(vae)
    bad["z_dim"] = 48
    with pytest.raises(CheckpointIdentityError, match="z_dim"):
        verify_vae_config(profile, bad)
    bad = copy.deepcopy(vae)
    bad["latents_mean"] = bad["latents_mean"][:-1]
    with pytest.raises(CheckpointIdentityError, match="length"):
        verify_vae_config(profile, bad)
    scheduler = real_json("wan2.1-t2v-1.3b", "scheduler/scheduler_config.json")
    verify_scheduler_config(profile, scheduler)
    assert scheduler["flow_shift"] == 3.0
    loaded_fixtures = wan_fixtures.load_phase_a_fixtures()
    assert loaded_fixtures.fixtures["wan13-short"].sampler["shift"] == 5.0
    bad = copy.deepcopy(scheduler)
    bad["flow_shift"] = 5.0
    with pytest.raises(CheckpointIdentityError, match="flow_shift"):
        verify_scheduler_config(profile, bad)
    text_encoder = real_json("wan2.1-t2v-1.3b", "text_encoder/config.json")
    verify_text_encoder_config(profile, text_encoder)
    bad = copy.deepcopy(text_encoder)
    bad["torch_dtype"] = "bfloat16"
    with pytest.raises(CheckpointIdentityError, match="torch_dtype"):
        verify_text_encoder_config(profile, bad)
    bad = copy.deepcopy(text_encoder)
    bad["architectures"] = ["T5EncoderModel"]
    with pytest.raises(CheckpointIdentityError, match="architectures"):
        verify_text_encoder_config(profile, bad)
    bad = copy.deepcopy(text_encoder)
    bad["extra"] = 1
    with pytest.raises(CheckpointIdentityError, match="unexpected keys"):
        verify_text_encoder_config(profile, bad)

    # License frontmatter evidence.
    readme = real_file_bytes("wan2.1-t2v-1.3b", "README.md")
    identity.verify_license_document(profile, readme)
    for content, match in (
        (b"# no frontmatter\n", "frontmatter"),
        (
            readme.replace(b"license: apache-2.0", b"license: mit", 1),
            "license mismatch",
        ),
        (readme.replace(b"license: apache-2.0\n", b"", 1), "missing license"),
    ):
        readme_pin = profile.files["README.md"]
        changed = replace(
            readme_pin,
            size_bytes=len(content),
            sha256=identity.sha256_hex(content),
        )
        files = dict(profile.files)
        files["README.md"] = changed
        temp_profile = replace(profile, files=files)
        with pytest.raises(CheckpointIdentityError, match=match):
            identity.verify_license_document(temp_profile, content)


def test_expected_transformer_schema_cross_attn_norm_false_changes_schema():
    config = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    true_schema = expected_transformer_schema(config)
    assert len(true_schema) == 825
    assert "blocks.0.norm2.weight" in true_schema
    false_config = copy.deepcopy(config)
    false_config["cross_attn_norm"] = False
    false_schema = expected_transformer_schema(false_config)
    assert len(false_schema) == 825 - 30 * 2
    assert "blocks.0.norm2.weight" not in false_schema
    assert not any(".norm2." in key for key in false_schema)
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    with pytest.raises(CheckpointIdentityError, match="cross_attn_norm"):
        verify_transformer_config(profile, false_config)


def test_verify_index_order_precedes_bad_config_schema():
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    config = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    bad_config = copy.deepcopy(config)
    bad_config["patch_size"] = [1, 2, 4]
    index_13 = real_json(
        "wan2.1-t2v-1.3b", "transformer/diffusion_pytorch_model.safetensors.index.json"
    )
    headers_5 = {
        k: v
        for k, v in load_real_headers("wan2.2-ti2v-5b").items()
        if k.startswith("transformer/")
    }
    with pytest.raises(CheckpointIdentityError, match="transformer index"):
        verify_index_and_headers(
            profile,
            transformer_config=bad_config,
            weight_headers=headers_5,
            index=index_13,
        )


def test_manifest_self_check_tensor_schema_matches_config_derivation():
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    raw = profile.config_fingerprint["transformer"]["raw_fields"]
    derived = expected_transformer_schema(
        raw, model_index=profile.config_fingerprint["pipeline"]["raw_fields"]
    )
    assert derived == dict(profile.transformer_tensors)
    assert len(derived) == 825
