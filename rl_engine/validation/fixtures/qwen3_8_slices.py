# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Layer-sliced Qwen3.8-27B fixtures cut from the pinned checkpoint (RFC #954 row 07).

``l4`` keeps decoder layers 0-3 (3 GDN + 1 gated attention) and ``l8`` layers 0-7 (two full
groups). Both keep the embedding, the final norm and the untied LM head, with every tensor at
its full shape and stored dtype. Only the layer count changes; vision and MTP are left out.

Weights are never committed. ``tests/models/qwen3_5/fixture_slices.json`` records the source
shard, dtype, shape and SHA-256 of every tensor, and ``materialize`` rebuilds a fixture from a
local checkpoint, failing on any byte that differs.

A fixture is never full-model evidence.

    python -m rl_engine.validation.fixtures.qwen3_8_slices build-manifest \\
        --checkpoint-dir "$QWEN38_CHECKPOINT_DIR" --out tests/models/qwen3_5/fixture_slices.json
    python -m rl_engine.validation.fixtures.qwen3_8_slices materialize \\
        --checkpoint-dir "$QWEN38_CHECKPOINT_DIR" --fixture l4 --out-dir "$FIXTURE_DIR"
    python -m rl_engine.validation.fixtures.qwen3_8_slices verify --fixture-dir "$FIXTURE_DIR"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from rl_engine.models.qwen3_8.arch_fingerprint import load_release_config
from rl_engine.models.qwen3_8.checkpoint_identity import default_model_dir, load_checkpoint_manifest

SCHEMA = "qwen3_8_27b.fixture_slices.v1"
FIXTURE_LAYERS = {"l4": 4, "l8": 8}
TEXT_PREFIX = "model.language_model."
GLOBAL_TENSORS = (
    f"{TEXT_PREFIX}embed_tokens.weight",
    f"{TEXT_PREFIX}norm.weight",
    "lm_head.weight",
)
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
RECORD_FILE = "fixture.json"
INDEX_FILE = "model.safetensors.index.json"
NOT_FULL_MODEL = (
    "Layer-sliced fixture. It never counts as full-model evidence for any RFC #954 row."
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SLICE_MANIFEST = _REPO_ROOT / "tests" / "models" / "qwen3_5" / "fixture_slices.json"

_LAYER_RE = re.compile(rf"{re.escape(TEXT_PREFIX)}layers\.(\d+)\.")
_DTYPE_BYTES = {"BF16": 2, "F32": 4}
_CHUNK_BYTES = 8 * 1024 * 1024


class FixtureError(RuntimeError):
    """Raised when a fixture cannot be shown to be the recorded slice."""


def layer_indices(fixture: str) -> range:
    if fixture not in FIXTURE_LAYERS:
        raise FixtureError(f"unknown fixture {fixture!r}; expected one of {list(FIXTURE_LAYERS)}")
    return range(FIXTURE_LAYERS[fixture])


def slice_tensor_names(fixture: str, weight_keys: Iterable[str] | None = None) -> list[str]:
    """Sorted checkpoint tensor names of ``fixture``; ``weight_keys`` defaults to row 01/02's."""

    layers = layer_indices(fixture)
    if weight_keys is None:
        keys_path = default_model_dir() / "weight_keys.json"
        weight_keys = json.loads(keys_path.read_text(encoding="utf-8"))
    selected = []
    seen_layers = set()
    for name in weight_keys:
        match = _LAYER_RE.match(name)
        if match and int(match.group(1)) in layers:
            seen_layers.add(int(match.group(1)))
            selected.append(name)
        elif name in GLOBAL_TENSORS:
            selected.append(name)
    missing = [name for name in GLOBAL_TENSORS if name not in selected]
    if missing or seen_layers != set(layers):
        raise FixtureError(
            f"{fixture}: checkpoint keys lack {missing or sorted(set(layers) - seen_layers)}"
        )
    return sorted(selected)


def sliced_config(fixture: str, release_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The pinned ``config.json`` with only the layer count and ``layer_types`` cut."""

    count = len(layer_indices(fixture))
    config = json.loads(
        json.dumps(load_release_config() if release_config is None else release_config)
    )
    text = config["text_config"]
    text["num_hidden_layers"] = count
    text["layer_types"] = text["layer_types"][:count]
    config["rlk_fixture"] = {"name": fixture, "full_model_evidence": False}
    return config


def _read_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise FixtureError(f"{path.name}: not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > path.stat().st_size - 8:
            raise FixtureError(f"{path.name}: truncated safetensors header")
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def _tensor_chunks(handle: BinaryIO, start: int, size: int, name: str) -> Iterator[bytes]:
    handle.seek(start)
    remaining = size
    while remaining:
        chunk = handle.read(min(_CHUNK_BYTES, remaining))
        if not chunk:
            raise FixtureError(f"{name}: file ends before the tensor does")
        remaining -= len(chunk)
        yield chunk


def _locate(path: Path, header: Mapping[str, Any], data_start: int, name: str) -> tuple[int, int]:
    """Byte offset and size of ``name``, checked against its own dtype and shape."""

    if name not in header:
        raise FixtureError(f"{path.name}: tensor {name} is missing")
    entry = header[name]
    begin, end = entry["data_offsets"]
    if entry["dtype"] not in _DTYPE_BYTES:
        raise FixtureError(f"{name}: unexpected dtype {entry['dtype']}")
    if end - begin != math.prod(entry["shape"]) * _DTYPE_BYTES[entry["dtype"]]:
        raise FixtureError(f"{name}: offsets do not match dtype and shape")
    return data_start + begin, end - begin


def hash_tensors(checkpoint_dir: str | Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """dtype, shape, size, source shard and SHA-256 of the raw bytes of each tensor."""

    root = Path(checkpoint_dir)
    weight_map = json.loads((root / INDEX_FILE).read_text(encoding="utf-8"))["weight_map"]
    unknown = sorted(set(names) - set(weight_map))
    if unknown:
        raise FixtureError(f"weight index lacks {unknown[:3]}")
    records: dict[str, dict[str, Any]] = {}
    for shard in sorted({weight_map[name] for name in names}):
        path = root / shard
        header, data_start = _read_header(path)
        with path.open("rb") as handle:
            for name in sorted(name for name in names if weight_map[name] == shard):
                start, size = _locate(path, header, data_start, name)
                digest = hashlib.sha256()
                for chunk in _tensor_chunks(handle, start, size, name):
                    digest.update(chunk)
                records[name] = {
                    "dtype": header[name]["dtype"],
                    "shape": header[name]["shape"],
                    "size_bytes": size,
                    "sha256": digest.hexdigest(),
                    "source_shard": shard,
                }
    return dict(sorted(records.items()))


def content_hash(tensors: Mapping[str, Mapping[str, Any]], names: Iterable[str]) -> str:
    """One digest over a fixture's (name, dtype, shape, tensor SHA-256) records."""

    blob = "".join(
        f"{name}\t{tensors[name]['dtype']}\t{tensors[name]['shape']}\t{tensors[name]['sha256']}\n"
        for name in sorted(names)
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def assemble_manifest(
    tensors: Mapping[str, Mapping[str, Any]],
    *,
    identity: Mapping[str, Any],
    layer_types: Sequence[str],
    weight_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    fixtures = {}
    for fixture in FIXTURE_LAYERS:
        names = slice_tensor_names(fixture, weight_keys)
        fixtures[fixture] = {
            "layer_indices": list(layer_indices(fixture)),
            "layer_types": list(layer_types[: FIXTURE_LAYERS[fixture]]),
            "tensor_count": len(names),
            "size_bytes": sum(tensors[name]["size_bytes"] for name in names),
            "content_sha256": content_hash(tensors, names),
        }
    return {
        "schema": SCHEMA,
        "full_model_evidence": False,
        "note": NOT_FULL_MODEL,
        **identity,
        "fixtures": fixtures,
        "tensors": {name: dict(record) for name, record in tensors.items()},
    }


def build_manifest(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Hash the slice tensors after the row 01 manifest accepts the shards that hold them."""

    checkpoint = load_checkpoint_manifest()
    names = slice_tensor_names(max(FIXTURE_LAYERS, key=FIXTURE_LAYERS.__getitem__))
    root = Path(checkpoint_dir)
    weight_map = json.loads((root / INDEX_FILE).read_text(encoding="utf-8"))["weight_map"]
    shards = sorted({weight_map[name] for name in names})
    checkpoint.verify(root, verify_shards=shards)
    identity = {
        "model_id": checkpoint.model_id,
        "revision": checkpoint.revision,
        "license": checkpoint.license,
        "weight_snapshot_content_hash": checkpoint.weight_snapshot_content_hash,
    }
    return assemble_manifest(
        hash_tensors(root, names),
        identity=identity,
        layer_types=load_release_config()["text_config"]["layer_types"],
    )


def load_slice_manifest(path: str | Path | None = None) -> dict[str, Any]:
    source = Path(path) if path is not None else DEFAULT_SLICE_MANIFEST
    if not source.is_file():
        raise FixtureError(f"slice manifest not found: {source}")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("full_model_evidence") is not False:
        raise FixtureError(f"{source.name}: not a {SCHEMA} manifest")
    return manifest


def _fixture_names(manifest: Mapping[str, Any], fixture: str) -> list[str]:
    """Tensor names of ``fixture`` in ``manifest``, checked against its content hash."""

    layers = layer_indices(fixture)
    tensors = manifest["tensors"]
    names = sorted(
        name
        for name in tensors
        if name in GLOBAL_TENSORS
        or ((match := _LAYER_RE.match(name)) is not None and int(match.group(1)) in layers)
    )
    record = manifest["fixtures"][fixture]
    if not names:
        raise FixtureError(f"{fixture}: the slice has no tensor")
    if len(names) != record["tensor_count"] or content_hash(tensors, names) != (
        record["content_sha256"]
    ):
        raise FixtureError(f"{fixture}: manifest tensor records do not match its content hash")
    return names


def materialize(
    checkpoint_dir: str | Path,
    out_dir: str | Path,
    fixture: str,
    manifest: Mapping[str, Any] | None = None,
    release_config: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``fixture`` to ``out_dir``, hashing every tensor as it is copied."""

    manifest = manifest if manifest is not None else load_slice_manifest()
    names = _fixture_names(manifest, fixture)
    tensors = manifest["tensors"]
    source = Path(checkpoint_dir)
    target = Path(out_dir)
    weights = target / WEIGHTS_FILE
    for existing in (weights, target / CONFIG_FILE, target / RECORD_FILE):
        if existing.exists():
            raise FixtureError(f"refusing to overwrite {existing}")
    target.mkdir(parents=True, exist_ok=True)

    header: dict[str, Any] = {}
    offset = 0
    for name in names:
        record = tensors[name]
        end = offset + record["size_bytes"]
        header[name] = {
            "dtype": record["dtype"],
            "shape": record["shape"],
            "data_offsets": [offset, end],
        }
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)

    partial = target / f"{WEIGHTS_FILE}.partial"
    shard_headers: dict[str, tuple[dict[str, Any], int]] = {}
    try:
        with partial.open("wb") as out:
            out.write(struct.pack("<Q", len(encoded)))
            out.write(encoded)
            for name in names:
                record = tensors[name]
                path = source / record["source_shard"]
                if record["source_shard"] not in shard_headers:
                    shard_headers[record["source_shard"]] = _read_header(path)
                shard_header, data_start = shard_headers[record["source_shard"]]
                start, size = _locate(path, shard_header, data_start, name)
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in _tensor_chunks(handle, start, size, name):
                        digest.update(chunk)
                        out.write(chunk)
                if size != record["size_bytes"] or digest.hexdigest() != record["sha256"]:
                    raise FixtureError(f"{name}: source bytes differ from the slice manifest")
        os.replace(partial, weights)
    finally:
        partial.unlink(missing_ok=True)

    try:
        (target / CONFIG_FILE).write_text(
            json.dumps(sliced_config(fixture, release_config), indent=2) + "\n", encoding="utf-8"
        )
        record = {
            "schema": SCHEMA,
            "fixture": fixture,
            "full_model_evidence": False,
            "note": NOT_FULL_MODEL,
            "revision": manifest["revision"],
            "content_sha256": manifest["fixtures"][fixture]["content_sha256"],
        }
        (target / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        # a half-written fixture would be refused by the overwrite guard on the next run
        for created in (weights, target / CONFIG_FILE, target / RECORD_FILE):
            created.unlink(missing_ok=True)
        raise
    return target


def verify_fixture(
    fixture_dir: str | Path,
    manifest: Mapping[str, Any] | None = None,
    release_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-hash a materialized fixture against the committed manifest and pinned config."""

    manifest = manifest if manifest is not None else load_slice_manifest()
    root = Path(fixture_dir)
    record = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
    fixture = record["fixture"]
    names = _fixture_names(manifest, fixture)
    pinned = (manifest["revision"], manifest["fixtures"][fixture]["content_sha256"])
    if (record.get("revision"), record.get("content_sha256")) != pinned:
        raise FixtureError(f"{fixture}: {RECORD_FILE} disagrees with the slice manifest")
    path = root / WEIGHTS_FILE
    header, data_start = _read_header(path)
    if sorted(header) != names:
        raise FixtureError(f"{fixture}: tensor set differs from the slice manifest")
    with path.open("rb") as handle:
        for name in names:
            expected = manifest["tensors"][name]
            start, size = _locate(path, header, data_start, name)
            digest = hashlib.sha256()
            for chunk in _tensor_chunks(handle, start, size, name):
                digest.update(chunk)
            actual = (header[name]["dtype"], header[name]["shape"], digest.hexdigest())
            if actual != (expected["dtype"], expected["shape"], expected["sha256"]):
                raise FixtureError(f"{name}: fixture tensor differs from the slice manifest")
    config = json.loads((root / CONFIG_FILE).read_text(encoding="utf-8"))
    if config["text_config"]["layer_types"] != manifest["fixtures"][fixture]["layer_types"]:
        raise FixtureError(f"{fixture}: config.json layer_types differ from the slice manifest")
    if config != sliced_config(fixture, release_config):
        raise FixtureError(f"{fixture}: config.json is not the sliced pinned config")
    return {
        "ok": True,
        "fixture": fixture,
        "tensors_verified": len(names),
        "content_sha256": manifest["fixtures"][fixture]["content_sha256"],
        "full_model_evidence": False,
    }


def text_tensor_name(checkpoint_name: str) -> str:
    """Name of a slice tensor in transformers' text-only ``Qwen3_5ForCausalLM``."""

    if checkpoint_name.startswith(TEXT_PREFIX):
        return "model." + checkpoint_name[len(TEXT_PREFIX) :]
    return checkpoint_name


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-manifest", help="hash the slice tensors of a checkpoint")
    build.add_argument("--checkpoint-dir", required=True)
    build.add_argument("--out", required=True)
    make = commands.add_parser("materialize", help="write one fixture directory")
    make.add_argument("--checkpoint-dir", required=True)
    make.add_argument("--fixture", required=True, choices=sorted(FIXTURE_LAYERS))
    make.add_argument("--out-dir", required=True)
    check = commands.add_parser("verify", help="re-hash a fixture directory")
    check.add_argument("--fixture-dir", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "build-manifest":
        manifest = build_manifest(args.checkpoint_dir)
        Path(args.out).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        result: dict[str, Any] = {"ok": True, "fixtures": manifest["fixtures"]}
    elif args.command == "materialize":
        materialize(args.checkpoint_dir, args.out_dir, args.fixture)
        result = verify_fixture(args.out_dir)
    else:
        result = verify_fixture(args.fixture_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
