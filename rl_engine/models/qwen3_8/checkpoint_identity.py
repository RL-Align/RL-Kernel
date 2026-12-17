# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Qwen3.8-27B checkpoint identity and fail-closed verification.

The manifest under ``configs/models/qwen3_8_27b`` pins the HuggingFace revision,
every non-weight artifact, and all 18 safetensors shards. This module never
loads a weight tensor; it verifies sizes and SHA-256 digests, and binds the
safetensors index to the manifest's shard set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rl_engine.config.workload import weight_snapshot_hash

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SHORT_REVISION = "37561816"
EXPECTED_WEIGHT_SNAPSHOT_CONTENT_HASH = (
    "4948fb6009cd7295e9ab7cfff8746698867a5eaea1089b3632d495f0f4847fc4"
)
SCHEMA = "qwen3_8_27b.checkpoint_identity.v1"
MANIFEST_FILENAME = "checkpoint_manifest.json"
MODEL_DIR_ENV = "RLK_QWEN38_MODEL_DIR"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MODEL_DIR = _REPO_ROOT / "configs" / "models" / "qwen3_8_27b"
_HASH_CHUNK_BYTES = 8 * 1024 * 1024

PACKAGED_ARTIFACTS = (
    "checkpoint_manifest.json",
    "arch_fingerprint.json",
    "release_config.json",
    "weight_keys.json",
)

REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
)


class CheckpointIdentityError(RuntimeError):
    """Raised when the checkpoint or its manifest cannot be trusted."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_digest(value: str, *, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise CheckpointIdentityError(f"{field}: expected a 64-hex SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise CheckpointIdentityError(f"{field}: expected a 64-hex SHA-256 digest") from exc
    return value.lower()


def _validate_int(value: object, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointIdentityError(f"{field}: expected an integer")
    if value < minimum:
        raise CheckpointIdentityError(f"{field}: must be >= {minimum}")
    return value


def _validate_relative_path(value: str, *, field: str) -> str:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise CheckpointIdentityError(f"{field}: expected a relative path without '..'")
    return value


def _is_json_object_file(path: Path) -> bool:
    try:
        return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def _verify_artifact_mirror(repo_dir: Path, package_dir: Path) -> None:
    for name in PACKAGED_ARTIFACTS:
        repo_path = repo_dir / name
        package_path = package_dir / name
        if repo_path.is_symlink():
            if repo_path.resolve() != package_path.resolve():
                raise CheckpointIdentityError(
                    f"artifact symlink drift: {repo_path} -> {repo_path.resolve()}"
                )
            continue
        if not repo_path.is_file():
            raise CheckpointIdentityError(f"artifact mirror missing: {repo_path}")
        if repo_path.read_bytes() != package_path.read_bytes():
            raise CheckpointIdentityError(
                f"artifact mirror drift: {repo_path} differs from {package_path}"
            )


def default_model_dir() -> Path:
    override = os.environ.get(MODEL_DIR_ENV)
    if override:
        return Path(override)
    package_dir = Path(__file__).resolve().parent
    repo_manifest = _DEFAULT_MODEL_DIR / MANIFEST_FILENAME
    if repo_manifest.is_file() and _is_json_object_file(repo_manifest):
        _verify_artifact_mirror(_DEFAULT_MODEL_DIR, package_dir)
        return _DEFAULT_MODEL_DIR
    # Installed wheels carry the pinned artifacts inside the package. A checkout
    # without symlink support materializes the configs/ links as text files;
    # those fail the JSON check above and fall through here.
    return package_dir


def default_manifest_path() -> Path:
    return default_model_dir() / MANIFEST_FILENAME


@dataclass(frozen=True)
class FileRecord:
    path: str
    size_bytes: int
    sha256: str

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, field: str) -> FileRecord:
        try:
            path = _validate_relative_path(str(raw["path"]), field=f"{field}.path")
            size = _validate_int(raw.get("size_bytes"), field=f"{field}.size_bytes")
            digest = _validate_digest(str(raw["sha256"]), field=f"{field}.sha256")
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointIdentityError(f"{field}: malformed file record") from exc
        return cls(path=path, size_bytes=size, sha256=digest)

    def verify(self, root: Path) -> None:
        path = root / self.path
        if not path.is_file():
            raise CheckpointIdentityError(f"missing required file: {self.path}")
        size = path.stat().st_size
        if size != self.size_bytes:
            raise CheckpointIdentityError(f"{self.path}: size {size} != pinned {self.size_bytes}")
        digest = sha256_file(path)
        if digest != self.sha256:
            raise CheckpointIdentityError(f"{self.path}: sha256 {digest} != pinned {self.sha256}")


@dataclass(frozen=True)
class ShardRecord:
    filename: str
    size_bytes: int
    sha256: str

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, field: str) -> ShardRecord:
        try:
            filename = _validate_relative_path(str(raw["filename"]), field=f"{field}.filename")
            size = _validate_int(raw.get("size_bytes"), field=f"{field}.size_bytes", minimum=1)
            digest = _validate_digest(str(raw["sha256"]), field=f"{field}.sha256")
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointIdentityError(f"{field}: malformed shard record") from exc
        return cls(filename=filename, size_bytes=size, sha256=digest)

    def verify(self, root: Path) -> None:
        path = root / self.filename
        if not path.is_file():
            raise CheckpointIdentityError(f"missing weight shard: {self.filename}")
        size = path.stat().st_size
        if size != self.size_bytes:
            raise CheckpointIdentityError(
                f"{self.filename}: size {size} != pinned {self.size_bytes}"
            )
        digest = sha256_file(path)
        if digest != self.sha256:
            raise CheckpointIdentityError(
                f"{self.filename}: sha256 {digest} != pinned {self.sha256}"
            )


@dataclass(frozen=True)
class WeightIndexRecord:
    path: str
    size_bytes: int
    sha256: str
    tensor_count: int
    total_size_bytes: int
    shard_count: int

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> WeightIndexRecord:
        try:
            path = _validate_relative_path(str(raw["path"]), field="weight_index.path")
            size = _validate_int(raw.get("size_bytes"), field="weight_index.size_bytes", minimum=1)
            digest = _validate_digest(str(raw["sha256"]), field="weight_index.sha256")
            tensor_count = _validate_int(
                raw.get("tensor_count"), field="weight_index.tensor_count", minimum=1
            )
            total_size = _validate_int(
                raw.get("total_size_bytes"),
                field="weight_index.total_size_bytes",
                minimum=1,
            )
            shard_count = _validate_int(
                raw.get("shard_count"), field="weight_index.shard_count", minimum=1
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointIdentityError("weight_index: malformed record") from exc
        return cls(
            path=path,
            size_bytes=size,
            sha256=digest,
            tensor_count=tensor_count,
            total_size_bytes=total_size,
            shard_count=shard_count,
        )


@dataclass(frozen=True)
class CheckpointManifest:
    """Validated view of the committed Qwen3.8-27B identity manifest."""

    raw: Mapping[str, Any]
    path: Path

    @property
    def model_id(self) -> str:
        return str(self.raw["model_id"])

    @property
    def revision(self) -> str:
        return str(self.raw["revision"])

    @property
    def license(self) -> str:
        return str(self.raw["license"])

    @property
    def files(self) -> tuple[FileRecord, ...]:
        return tuple(
            FileRecord.from_mapping(item, field=f"files[{index}]")
            for index, item in enumerate(self.raw["files"])
        )

    @property
    def weight_index(self) -> WeightIndexRecord:
        return WeightIndexRecord.from_mapping(self.raw["weight_index"])

    @property
    def shards(self) -> tuple[ShardRecord, ...]:
        return tuple(
            ShardRecord.from_mapping(item, field=f"shards[{index}]")
            for index, item in enumerate(self.raw["shards"])
        )

    @property
    def weight_snapshot_content_hash(self) -> str:
        records = [
            {
                "filename": shard.filename,
                "sha256": shard.sha256,
                "size_bytes": shard.size_bytes,
            }
            for shard in self.shards
        ]
        return weight_snapshot_hash(records)

    @classmethod
    def load(cls, path: str | Path | None = None) -> CheckpointManifest:
        manifest_path = Path(path) if path is not None else default_manifest_path()
        if not manifest_path.is_file():
            raise CheckpointIdentityError(f"manifest not found: {manifest_path}")
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointIdentityError(f"cannot read manifest: {manifest_path}") from exc
        if not isinstance(raw, dict):
            raise CheckpointIdentityError("manifest root must be a JSON object")
        _validate_manifest(raw)
        return cls(raw=raw, path=manifest_path)

    def verify(
        self,
        checkpoint_dir: str | Path,
        *,
        verify_files: bool = True,
        verify_shards: str | Sequence[str] | None = "all",
    ) -> dict[str, Any]:
        """Fail closed on any identity mismatch.

        Every shard's existence and size is always checked. ``verify_shards``
        defaults to ``'all'``; ``'none'`` is an explicit opt-out of the
        streaming SHA-256 pass, and a sequence hashes only the named shards.
        """

        root = Path(checkpoint_dir)
        if not root.is_dir():
            raise CheckpointIdentityError(f"checkpoint directory not found: {root}")

        checked_files = 0
        index = self.weight_index
        FileRecord(
            path=index.path,
            size_bytes=index.size_bytes,
            sha256=index.sha256,
        ).verify(root)
        checked_files += 1
        if verify_files:
            for record in self.files:
                record.verify(root)
                checked_files += 1

        index_path = root / index.path
        try:
            index_raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointIdentityError(f"cannot read weight index: {index.path}") from exc
        weight_map = index_raw.get("weight_map") if isinstance(index_raw, dict) else None
        if not isinstance(weight_map, dict):
            raise CheckpointIdentityError("weight index has no weight_map object")
        if len(weight_map) != index.tensor_count:
            raise CheckpointIdentityError(
                f"weight index tensor count {len(weight_map)} != pinned {index.tensor_count}"
            )
        declared = {str(value) for value in weight_map.values()}
        pinned = {shard.filename for shard in self.shards}
        if declared != pinned:
            missing = sorted(pinned - declared)
            extra = sorted(declared - pinned)
            raise CheckpointIdentityError(
                f"weight index shard set mismatch: missing={missing[:3]} extra={extra[:3]}"
            )
        metadata = index_raw.get("metadata")
        if not isinstance(metadata, dict):
            raise CheckpointIdentityError("weight index has no metadata object")
        try:
            total_size = int(metadata.get("total_size", -1))
        except (TypeError, ValueError) as exc:
            raise CheckpointIdentityError("weight index total_size is not an integer") from exc
        if total_size != index.total_size_bytes:
            raise CheckpointIdentityError(
                "weight index total_size does not match the pinned manifest"
            )
        if index.shard_count != len(self.shards):
            raise CheckpointIdentityError(
                f"weight index shard count {index.shard_count} != pinned {len(self.shards)}"
            )

        for shard in self.shards:
            path = root / shard.filename
            if not path.is_file():
                raise CheckpointIdentityError(f"missing weight shard: {shard.filename}")
            size = path.stat().st_size
            if size != shard.size_bytes:
                raise CheckpointIdentityError(
                    f"{shard.filename}: size {size} != pinned {shard.size_bytes}"
                )

        selected = _select_shards(verify_shards, self.shards)
        for shard in selected:
            shard.verify(root)

        return {
            "ok": True,
            "full_integrity": verify_files and len(selected) == len(self.shards),
            "model_id": self.model_id,
            "revision": self.revision,
            "files_verified": checked_files,
            "shards_present": len(self.shards),
            "shards_verified": len(selected),
            "tensor_count": len(weight_map),
            "weight_snapshot_content_hash": self.weight_snapshot_content_hash,
        }


def _select_shards(
    selection: str | Sequence[str] | None, shards: Sequence[ShardRecord]
) -> tuple[ShardRecord, ...]:
    if selection is None:
        return tuple(shards)
    if selection == "none":
        return ()
    if selection == "all":
        return tuple(shards)
    if isinstance(selection, str):
        names = [name.strip() for name in selection.split(",") if name.strip()]
    else:
        names = [str(name) for name in selection]
    names = list(dict.fromkeys(names))
    by_name = {shard.filename: shard for shard in shards}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise CheckpointIdentityError(f"unknown shard selection: {unknown}")
    if not names:
        raise CheckpointIdentityError("empty shard selection")
    return tuple(by_name[name] for name in names)


def _validate_manifest(raw: Mapping[str, Any]) -> None:
    if raw.get("schema") != SCHEMA:
        raise CheckpointIdentityError(f"manifest schema must be {SCHEMA!r}")
    if raw.get("model_id") != MODEL_ID:
        raise CheckpointIdentityError(f"manifest model_id must be {MODEL_ID!r}")
    if raw.get("revision") != REVISION:
        raise CheckpointIdentityError(f"manifest revision must be {REVISION!r}")
    if raw.get("license") != "apache-2.0":
        raise CheckpointIdentityError("manifest license must be 'apache-2.0'")
    if raw.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise CheckpointIdentityError("manifest architectures do not match Qwen3.8-27B")

    files = raw.get("files")
    if not isinstance(files, list) or not files:
        raise CheckpointIdentityError("manifest files must be a non-empty list")
    file_paths = [str(item.get("path", "")) for item in files if isinstance(item, dict)]
    if len(file_paths) != len(files) or len(set(file_paths)) != len(file_paths):
        raise CheckpointIdentityError("manifest files must be unique objects with paths")
    missing_files = sorted(set(REQUIRED_FILES) - set(file_paths))
    if missing_files:
        raise CheckpointIdentityError(f"manifest files missing required artifacts: {missing_files}")

    shards = raw.get("shards")
    if not isinstance(shards, list) or len(shards) != 18:
        raise CheckpointIdentityError("manifest must pin exactly 18 weight shards")
    names = [str(item.get("filename", "")) for item in shards if isinstance(item, dict)]
    if len(names) != len(shards) or len(set(names)) != len(names):
        raise CheckpointIdentityError("manifest shard filenames must be unique")

    index = raw.get("weight_index")
    if not isinstance(index, dict):
        raise CheckpointIdentityError("manifest weight_index must be an object")
    shard_count = _validate_int(
        index.get("shard_count"), field="manifest weight_index.shard_count", minimum=1
    )
    if shard_count != len(shards):
        raise CheckpointIdentityError("manifest weight_index.shard_count must equal 18")

    manifest = CheckpointManifest(raw=raw, path=Path("<memory>"))
    # Parse every record now so a malformed digest/size/type fails at load,
    # not only when verify() happens to read that record.
    parsed_shards = manifest.shards
    parsed_index = manifest.weight_index
    parsed_files = manifest.files
    if len(parsed_files) != len(file_paths):
        raise CheckpointIdentityError("manifest file records are malformed")
    if parsed_index.shard_count != len(parsed_shards):
        raise CheckpointIdentityError("manifest weight_index.shard_count must equal 18")

    declared_hash = _validate_digest(
        str(raw.get("weight_snapshot_content_hash", "")),
        field="weight_snapshot_content_hash",
    )
    if declared_hash != EXPECTED_WEIGHT_SNAPSHOT_CONTENT_HASH:
        raise CheckpointIdentityError(
            "weight_snapshot_content_hash does not match the pinned checkpoint"
        )
    computed = manifest.weight_snapshot_content_hash
    if declared_hash != computed:
        raise CheckpointIdentityError(
            "weight_snapshot_content_hash does not match the pinned shard records"
        )


def load_checkpoint_manifest(path: str | Path | None = None) -> CheckpointManifest:
    return CheckpointManifest.load(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a Qwen3.8-27B checkpoint identity")
    parser.add_argument("--checkpoint-dir", required=True, help="checkpoint directory to verify")
    parser.add_argument(
        "--manifest",
        default=None,
        help="manifest path (default: configs/models/qwen3_8_27b/checkpoint_manifest.json)",
    )
    parser.add_argument(
        "--verify-shards",
        default="all",
        help="'all' (default), 'none' (explicit existence/size only), or a comma-separated list",
    )
    parser.add_argument(
        "--skip-files",
        action="store_true",
        help="skip non-index artifact hashing; the index bytes are always verified",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = load_checkpoint_manifest(args.manifest)
    result = manifest.verify(
        args.checkpoint_dir,
        verify_files=not args.skip_files,
        verify_shards=args.verify_shards,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "OK {model_id}@{revision}: {files_verified} files, "
            "{shards_present} shards present, {shards_verified} hashed, "
            "{tensor_count} tensors".format(**result)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
