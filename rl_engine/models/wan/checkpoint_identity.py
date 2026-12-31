# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan checkpoint identity, schema and header verification (RFC #1352 row 01)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import namedtuple
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).with_name("checkpoint.json")
SCHEMA_VERSION = "wan-checkpoint-identity-v1"
MAX_HEADER_BYTES = 64 * 1024 * 1024
CONFIG_PATH = "transformer/config.json"
INDEX_PATH = "transformer/diffusion_pytorch_model.safetensors.index.json"
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
TensorSpec = namedtuple("TensorSpec", "dtype shape")
HeaderInfo = namedtuple("HeaderInfo", "header_bytes header_sha256 tensors file_size")


class CheckpointIdentityError(ValueError):
    """Raised when a Wan checkpoint/fixture contract is invalid or mismatched."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointIdentityError(message)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_json(data: bytes, label: str) -> Any:
    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(pairs) != len({key for key, _ in pairs}):
            raise ValueError(f"{label}: duplicate JSON key")
        return dict(pairs)

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=hook)
    except (UnicodeDecodeError, ValueError) as exc:
        raise CheckpointIdentityError(f"{label}: invalid JSON: {exc}") from exc


def load_checkpoint_profile(checkpoint_id: str) -> dict[str, Any]:
    try:
        document = _parse_json(MANIFEST_PATH.read_bytes(), "checkpoint manifest")
    except OSError as exc:
        raise CheckpointIdentityError(f"cannot read {MANIFEST_PATH}: {exc}") from exc
    profiles = document.get("checkpoints") if isinstance(document, dict) else {}
    _require(
        isinstance(profiles, dict)
        and checkpoint_id in profiles
        and document.get("schema_version") == SCHEMA_VERSION,
        f"unknown Wan checkpoint profile {checkpoint_id!r}",
    )
    return {**profiles[checkpoint_id], "checkpoint_id": checkpoint_id}


def expected_transformer_schema(config: Mapping[str, Any]) -> dict[str, TensorSpec]:
    """Return the tensors that the released transformer files of ``config`` hold.

    ``vace_layers`` counts only by its length here: other positions give the same tensors.
    ``verify_config_and_weights`` rejects them, because it compares the config with the pin.
    """
    hidden = config["num_attention_heads"] * config["attention_head_dim"]
    schema: dict[str, TensorSpec] = {}

    def add(name: str, *shape: int) -> None:
        # The released VACE files store the control branch in BF16 and all other tensors in FP32.
        dtype = "BF16" if name.startswith("vace_") else "F32"
        schema[name] = TensorSpec(dtype, tuple(shape))

    def pair(name: str, out_dim: int, *in_dims: int) -> None:
        add(name + ".weight", out_dim, *in_dims)
        add(name + ".bias", out_dim)

    patch = config["patch_size"]
    add("patch_embedding.weight", hidden, config["in_channels"], *patch)
    add("patch_embedding.bias", hidden)
    pair("condition_embedder.time_embedder.linear_1", hidden, config["freq_dim"])
    pair("condition_embedder.time_embedder.linear_2", hidden, hidden)
    pair("condition_embedder.time_proj", 6 * hidden, hidden)
    pair("condition_embedder.text_embedder.linear_1", hidden, config["text_dim"])
    pair("condition_embedder.text_embedder.linear_2", hidden, hidden)
    control = [f"vace_blocks.{i}" for i in range(len(config.get("vace_layers", ())))]
    if control:
        pair("vace_patch_embedding", hidden, config["vace_in_channels"], *patch)
        pair("vace_blocks.0.proj_in", hidden, hidden)
    for p in control:
        pair(f"{p}.proj_out", hidden, hidden)
    for p in [f"blocks.{i}" for i in range(config["num_layers"])] + control:
        for attn in ("attn1", "attn2"):
            for proj in ("to_q", "to_k", "to_v"):
                pair(f"{p}.{attn}.{proj}", hidden, hidden)
            pair(f"{p}.{attn}.to_out.0", hidden, hidden)
            add(f"{p}.{attn}.norm_q.weight", hidden)
            add(f"{p}.{attn}.norm_k.weight", hidden)
        pair(f"{p}.ffn.net.0.proj", config["ffn_dim"], hidden)
        pair(f"{p}.ffn.net.2", hidden, config["ffn_dim"])
        if config["cross_attn_norm"]:
            pair(f"{p}.norm2", hidden)
        add(f"{p}.scale_shift_table", 1, 6, hidden)
    add("proj_out.weight", config["out_channels"] * math.prod(patch), hidden)
    add("proj_out.bias", config["out_channels"] * math.prod(patch))
    add("scale_shift_table", 1, 2, hidden)
    return schema


def tensor_layout_sha256(tensors: Mapping[str, TensorSpec]) -> str:
    layout = {name: [spec.dtype, list(spec.shape)] for name, spec in tensors.items()}
    return sha256_hex(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())


def _parse_header(prefix: bytes, raw: bytes, label: str, file_size: int) -> HeaderInfo:
    n = len(raw)
    _require(0 < n <= MAX_HEADER_BYTES and 8 + n <= file_size, f"{label}: bad header length")
    header = _parse_json(raw, label)
    _require(isinstance(header, dict), f"{label}: header must be an object")
    data_size, tensors, spans = file_size - 8 - n, {}, []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        ok = isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"}
        _require(ok, f"{label}: bad tensor entry {name!r}")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        _require(dtype in _DTYPE_BYTES, f"{label}: {name!r} dtype {dtype!r}")
        shape_ok = isinstance(shape, list) and all(type(d) is int and d >= 0 for d in shape)
        _require(shape_ok, f"{label}: {name!r} shape")
        off_ok = (
            isinstance(offsets, list) and len(offsets) == 2 and all(type(v) is int for v in offsets)
        )
        _require(off_ok, f"{label}: {name!r} offsets")
        begin, end = offsets
        expected = (math.prod(shape) if shape else 1) * _DTYPE_BYTES[dtype]
        _require(
            begin >= 0 and begin <= end <= data_size and end - begin == expected,
            f"{label}: {name!r} offsets",
        )
        tensors[name] = TensorSpec(dtype, tuple(shape))
        spans.append((begin, end, name))
    cursor = 0
    for begin, end, name in sorted(spans):
        _require(begin == cursor, f"{label}: {name!r} starts at {begin}, not {cursor}")
        cursor = end
    _require(cursor == data_size, f"{label}: data ends at {cursor}, expected {data_size}")
    return HeaderInfo(n, sha256_hex(prefix + raw), tensors, file_size)


def read_safetensors_header(
    source: Any, *, label: str = "safetensors", expected_file_size: int | None = None
) -> HeaderInfo:
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        try:
            file_size = path.stat().st_size
            with path.open("rb") as handle:
                blob = handle.read(8)
                _require(len(blob) == 8, f"{label}: truncated prefix")
                n = struct.unpack("<Q", blob)[0]
                _require(0 < n <= MAX_HEADER_BYTES and 8 + n <= file_size, f"{label}: bad length")
                blob += handle.read(n)
        except OSError as exc:
            raise CheckpointIdentityError(f"{label}: cannot read {path}: {exc}") from exc
        same = expected_file_size is None or file_size == expected_file_size
        _require(same, f"{path}: size {file_size} != pin")
        _require(len(blob) == 8 + n, f"{label}: truncated header")
    else:
        blob = bytes(source)
        _require(len(blob) >= 8, f"{label}: truncated prefix")
        n = struct.unpack("<Q", blob[:8])[0]
        ok = 0 < n <= MAX_HEADER_BYTES and len(blob) >= 8 + n
        _require(ok, f"{label}: bad or truncated header {n}")
        file_size = len(blob) if expected_file_size is None else expected_file_size
    return _parse_header(blob[:8], blob[8 : 8 + n], label, file_size)


def verify_header_pin(profile: dict[str, Any], path: str, header: HeaderInfo) -> None:
    pin = profile["files"].get(path)
    _require(pin is not None and "header_bytes" in pin, f"{path}: missing header pin")
    want = (pin["size_bytes"], pin["header_bytes"], pin["header_sha256"], pin["tensor_count"])
    got = (header.file_size, header.header_bytes, header.header_sha256, len(header.tensors))
    _require(want == got, f"{path}: header pin mismatch: {want} != {got}")
    dtypes = tuple(sorted({spec.dtype for spec in header.tensors.values()}))
    _require(dtypes == tuple(sorted(set(pin["dtypes"]))), f"{path}: dtypes {dtypes}")
    layout = tensor_layout_sha256(header.tensors)
    _require(layout == pin["tensor_layout_sha256"], f"{path}: layout {layout}")


def _check_keys(expected: Any, actual: Any, label: str) -> None:
    missing = sorted(set(expected) - set(actual))
    _require(not missing, f"{label}: missing {missing[:1]}")
    extra = sorted(set(actual) - set(expected))
    _require(not extra, f"{label}: unexpected {extra[:1]}")


def _validate_index(
    profile: dict[str, Any], expected: Mapping[str, TensorSpec], index: Any
) -> dict[str, set[str]]:
    label = f"{profile['checkpoint_id']} index"
    _require(isinstance(index, dict) and set(index) == {"metadata", "weight_map"}, f"{label} keys")
    metadata, weight_map = index["metadata"], index["weight_map"]
    total = sum(
        (math.prod(s.shape) if s.shape else 1) * _DTYPE_BYTES[s.dtype] for s in expected.values()
    )
    _require(
        isinstance(metadata, dict) and metadata.get("total_size") == total, f"{label} total_size"
    )
    _require(isinstance(weight_map, dict), f"{label} weight_map")
    _check_keys(expected, weight_map, f"{label} weight_map")
    shards = sorted(
        p for p in profile["files"] if p.startswith("transformer/") and p.endswith(".safetensors")
    )
    _require(bool(shards), f"{label}: no pinned shards")
    by_name = {Path(path).name: path for path in shards}
    assignment: dict[str, set[str]] = {path: set() for path in shards}
    for name, shard in weight_map.items():
        _require(isinstance(shard, str) and shard in by_name, f"{label}[{name!r}] shard {shard!r}")
        assignment[by_name[shard]].add(name)
    return assignment


def verify_config_and_weights(
    profile: dict[str, Any],
    config: Mapping[str, Any],
    index: Mapping[str, Any],
    headers: Mapping[str, HeaderInfo],
) -> None:
    """Bind the actual config, then verify the index, shards and full schema."""

    pinned = profile["config"]
    _require(isinstance(config, Mapping), "config must be a mapping")
    same = json.dumps(pinned, sort_keys=True) == json.dumps(config, sort_keys=True)
    _require(same, f"{profile['checkpoint_id']} transformer config differs")
    expected = expected_transformer_schema(config)
    assignment = _validate_index(profile, expected, index)
    _require(isinstance(headers, Mapping), "headers must be a mapping")
    shards = sorted(assignment)
    _check_keys(shards, headers, f"{profile['checkpoint_id']} headers")
    combined: dict[str, TensorSpec] = {}
    for path in shards:
        header = headers[path]
        _require(isinstance(header, HeaderInfo), f"{path}: expected HeaderInfo")
        verify_header_pin(profile, path, header)
        _check_keys(assignment[path], header.tensors, f"{path} keys")
        combined.update(header.tensors)
    _require(expected == combined, f"{profile['checkpoint_id']} transformer schema differs")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(root: Path | str, checkpoint_id: str) -> dict[str, Any]:
    """Verify every pinned file, transformer schema/headers and auxiliary headers."""

    profile = load_checkpoint_profile(checkpoint_id)
    root = Path(root)
    _require(root.is_dir(), f"{root}: snapshot root is not a directory")
    for path in sorted(profile["files"]):
        pin = profile["files"][path]
        full = root / path
        _require(full.is_file(), f"{path}: missing or not a file")
        size = full.stat().st_size
        _require(size == pin["size_bytes"], f"{path}: size {size}, pinned {pin['size_bytes']}")
        digest = _sha256_file(full)
        _require(digest == pin["sha256"], f"{path}: sha256 {digest}, pinned {pin['sha256']}")
    config = _parse_json((root / CONFIG_PATH).read_bytes(), CONFIG_PATH)
    index = _parse_json((root / INDEX_PATH).read_bytes(), INDEX_PATH)
    headers: dict[str, HeaderInfo] = {}
    for path in sorted(profile["files"]):
        if not path.endswith(".safetensors"):
            continue
        pin = profile["files"][path]
        header = read_safetensors_header(
            root / path, label=path, expected_file_size=pin["size_bytes"]
        )
        if path.startswith("transformer/"):
            headers[path] = header
        else:
            verify_header_pin(profile, path, header)
    verify_config_and_weights(profile, config, index, headers)
    return profile
