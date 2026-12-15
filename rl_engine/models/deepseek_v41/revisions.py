# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Multi-revision checkpoint identity and fail-closed SHA-256 registry for DeepSeek-V4.1-Flash.

Pins the three official DeepSeek-V4.1-Flash releases (``0909``, ``1017``, ``1214``) so both
CUDA (``rl_engine/models/deepseek_v41``) and ROCm (``#911`` ``contract_rocm.py``) share one
single source of truth for model IDs, HuggingFace / ModelScope revisions, file SHA-256 digests,
Engram shard provenance, and vision block shard layout.

Every verification helper is fail-closed: an unknown revision, missing required file, or
SHA-256 / layout mismatch raises ``ValueError``. Pure Python; no GPU required.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_REVISION_TAG",
    "OFFICIAL_CONFIG_SHA256",
    "OFFICIAL_TOKENIZER_SHA256",
    "REVISIONS",
    "Dsv41RevisionSpec",
    "check_config_bytes",
    "detect_revision_from_index_sha256",
    "get_revision",
    "revision_provenance_table",
    "sha256_bytes",
    "sha256_file",
    "verify_checkpoint_identity",
]

OFFICIAL_CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
OFFICIAL_TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
DEFAULT_REVISION_TAG = "1214"

_INDEX_SHA256_0909_1017 = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"
_INDEX_SHA256_1214 = "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e"

_TOTAL_SIZE_BYTES = 510_286_023_000
_NUM_SHARDS = 48
_NUM_TENSORS = 96_085
_ENGRAM_L1_SHARD = "model-00047-of-00048.safetensors"
_ENGRAM_L14_SHARD = "model-00048-of-00048.safetensors"
_ENGRAM_L1_BYTES = 101_535_150_936
_ENGRAM_L14_BYTES = 101_537_926_640


@dataclass(frozen=True)
class Dsv41RevisionSpec:
    """Pinned identity and artifact provenance for one official DeepSeek-V4.1-Flash release."""

    tag: str
    release_date: str
    hf_repo_id: str
    hf_revision: str
    modelscope_repo_id: str
    modelscope_revision: str
    config_sha256: str
    config_bytes: int
    tokenizer_sha256: str
    tokenizer_bytes: int
    index_sha256: str
    index_bytes: int
    num_shards: int
    num_tensors: int
    total_size_bytes: int
    vision_blocks_layout: str  # "single_shard_00001" | "multishard_00003_00034"
    prompt_contract: str  # "tokenizer_encode" | "prompt_boundary_v1"
    shard_sha256: dict[str, str] = field(default_factory=dict)
    shard_sizes: dict[str, int] = field(default_factory=dict)
    extra_file_sha256: dict[str, str] = field(default_factory=dict)

    @property
    def short_revision(self) -> str:
        return self.hf_revision[:8]

    @property
    def engram_shards(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "size_bytes": self.shard_sizes[name],
                "sha256": self.shard_sha256[name],
            }
            for name in (_ENGRAM_L1_SHARD, _ENGRAM_L14_SHARD)
            if name in self.shard_sha256
        }

    def expected_vision_block_shard(self, block_idx: int) -> str:
        """Expected safetensors shard filename for ``vision.blocks.{block_idx}.*``."""
        if not 0 <= block_idx < 32:
            raise ValueError(f"vision block index out of range [0, 31]: {block_idx}")
        if self.vision_blocks_layout == "single_shard_00001":
            return "model-00001-of-00048.safetensors"
        if self.vision_blocks_layout == "multishard_00003_00034":
            return f"model-{block_idx + 3:05d}-of-00048.safetensors"
        raise ValueError(f"unknown vision_blocks_layout: {self.vision_blocks_layout!r}")


REVISIONS: dict[str, Dsv41RevisionSpec] = {
    "0909": Dsv41RevisionSpec(
        tag="0909",
        release_date="2026-09-09",
        hf_repo_id="deepseek-ai/DeepSeek-V4.1-Flash",
        hf_revision="314113f8a7dadb388215396ba5fbee2c610a04d6",
        modelscope_repo_id="deepseek-ai/DeepSeek-V4.1-Flash",
        modelscope_revision="master",
        config_sha256=OFFICIAL_CONFIG_SHA256,
        config_bytes=3311,
        tokenizer_sha256=OFFICIAL_TOKENIZER_SHA256,
        tokenizer_bytes=6_367_257,
        index_sha256=_INDEX_SHA256_0909_1017,
        index_bytes=7_470_294,
        num_shards=_NUM_SHARDS,
        num_tensors=_NUM_TENSORS,
        total_size_bytes=_TOTAL_SIZE_BYTES,
        vision_blocks_layout="single_shard_00001",
        prompt_contract="tokenizer_encode",
        shard_sha256={
            "model-00001-of-00048.safetensors": (
                "886aebdafa08cc27bbae2165ed35bdfe0de9370bf88c1411283c155c6ae4ff89"
            ),
            _ENGRAM_L1_SHARD: ("824db4881320407ac340736d14dcee5ecd748c27d0f5836b8127ecc2e3781b0f"),
            _ENGRAM_L14_SHARD: ("976330f4954338e1ad8b508c32aa912032c7ad908959fd53c8307650fe4520ed"),
        },
        shard_sizes={
            "model-00001-of-00048.safetensors": 970_533_624,
            _ENGRAM_L1_SHARD: _ENGRAM_L1_BYTES,
            _ENGRAM_L14_SHARD: _ENGRAM_L14_BYTES,
        },
    ),
    "1017": Dsv41RevisionSpec(
        tag="1017",
        release_date="2026-10-17",
        hf_repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        hf_revision="08c8657f02291e11b6f6b63e0e16014f8e748518",
        modelscope_repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        modelscope_revision="master",
        config_sha256=OFFICIAL_CONFIG_SHA256,
        config_bytes=3311,
        tokenizer_sha256=OFFICIAL_TOKENIZER_SHA256,
        tokenizer_bytes=6_367_257,
        index_sha256=_INDEX_SHA256_0909_1017,
        index_bytes=7_470_294,
        num_shards=_NUM_SHARDS,
        num_tensors=_NUM_TENSORS,
        total_size_bytes=_TOTAL_SIZE_BYTES,
        vision_blocks_layout="single_shard_00001",
        prompt_contract="tokenizer_encode",
        shard_sha256={
            "model-00001-of-00048.safetensors": (
                "13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec"
            ),
            _ENGRAM_L1_SHARD: ("76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5"),
            _ENGRAM_L14_SHARD: ("9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd"),
        },
        shard_sizes={
            "model-00001-of-00048.safetensors": 970_533_624,
            _ENGRAM_L1_SHARD: _ENGRAM_L1_BYTES,
            _ENGRAM_L14_SHARD: _ENGRAM_L14_BYTES,
        },
    ),
    "1214": Dsv41RevisionSpec(
        tag="1214",
        release_date="2026-12-14",
        hf_repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        hf_revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
        modelscope_repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        modelscope_revision="master",
        config_sha256=OFFICIAL_CONFIG_SHA256,
        config_bytes=3311,
        tokenizer_sha256=OFFICIAL_TOKENIZER_SHA256,
        tokenizer_bytes=6_367_257,
        index_sha256=_INDEX_SHA256_1214,
        index_bytes=7_470_294,
        num_shards=_NUM_SHARDS,
        num_tensors=_NUM_TENSORS,
        total_size_bytes=_TOTAL_SIZE_BYTES,
        vision_blocks_layout="multishard_00003_00034",
        prompt_contract="prompt_boundary_v1",
        shard_sha256={
            "model-00001-of-00048.safetensors": (
                "17a6baca72a616b1de7f0764b0a28795d8478f4e87542b98a3255916963afab5"
            ),
            _ENGRAM_L1_SHARD: ("d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf"),
            _ENGRAM_L14_SHARD: ("56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead"),
        },
        shard_sizes={
            "model-00001-of-00048.safetensors": 148_030_088,
            _ENGRAM_L1_SHARD: _ENGRAM_L1_BYTES,
            _ENGRAM_L14_SHARD: _ENGRAM_L14_BYTES,
        },
        extra_file_sha256={
            "tokenizer_config.json": (
                "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"
            ),
            "chat_template.jinja": (
                "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
            ),
            "encoding/encoding.py": (
                "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"
            ),
            "inference/generate.py": (
                "6ebc1484a2d5506255d1111687b7f1c27a3ff8434319d074be4dc1ece3088a80"
            ),
            "inference/image_processor.py": (
                "a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6"
            ),
            "inference/vision.py": (
                "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c"
            ),
        },
    ),
}


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 digest of raw bytes (no newline normalization)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Streaming hex SHA-256 of a file (safe for 101 GB Engram shards)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def get_revision(tag_or_rev: str = DEFAULT_REVISION_TAG) -> Dsv41RevisionSpec:
    """Resolve a pinned revision by tag (``0909``/``1017``/``1214``), HF SHA (>= 8 hex chars),
    or HF/ModelScope repo id. Fails closed with ``ValueError`` on unknown or ambiguous values."""
    key = str(tag_or_rev).strip()
    if not key:
        raise ValueError("empty DeepSeek-V4.1 revision identifier")
    if key in REVISIONS:
        return REVISIONS[key]
    matches = []
    low = key.lower()
    for spec in REVISIONS.values():
        if key in (spec.hf_repo_id, spec.modelscope_repo_id):
            matches.append(spec)
        elif len(low) >= 8 and spec.hf_revision.startswith(low):
            matches.append(spec)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        tags = ", ".join(m.tag for m in matches)
        raise ValueError(f"ambiguous DeepSeek-V4.1 revision {tag_or_rev!r} (matches: {tags})")
    known = ", ".join(sorted(REVISIONS))
    raise ValueError(f"unknown DeepSeek-V4.1 revision {tag_or_rev!r}; supported tags: {known}")


def detect_revision_from_index_sha256(digest: str) -> tuple[str, ...]:
    """Return the official revision tags matching a ``model.safetensors.index.json`` SHA-256."""
    low = digest.strip().lower()
    tags = tuple(tag for tag, spec in REVISIONS.items() if spec.index_sha256 == low)
    if not tags:
        raise ValueError(
            f"unrecognized model.safetensors.index.json sha256 {digest!r}; "
            f"expected {_INDEX_SHA256_0909_1017} (0909/1017) or {_INDEX_SHA256_1214} (1214)"
        )
    return tags


def check_config_bytes(data: bytes, revision: str | None = None) -> Dsv41RevisionSpec | None:
    """Fail closed unless ``data`` matches the official ``config.json`` LF bytes.

    Compatible with ``#911`` ``contract_rocm.check_config_bytes(data)`` when ``revision=None``.
    """
    spec = get_revision(revision) if revision is not None else None
    want = spec.config_sha256 if spec is not None else OFFICIAL_CONFIG_SHA256
    digest = sha256_bytes(data)
    if digest != want:
        label = f"{spec.hf_repo_id} @ {spec.hf_revision}" if spec is not None else "0909/1017/1214"
        raise ValueError(f"config.json sha256 {digest} != official {want} ({label})")
    return spec


def _verify_index_structure(index_path: pathlib.Path, spec: Dsv41RevisionSpec) -> dict[str, Any]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    wm = data.get("weight_map")
    meta = data.get("metadata") or {}
    if not isinstance(wm, dict):
        raise ValueError(f"{index_path}: missing weight_map")
    total_size = int(meta.get("total_size", -1))
    if total_size != spec.total_size_bytes:
        raise ValueError(
            f"index total_size {total_size} != pinned {spec.total_size_bytes} ({spec.tag})"
        )
    if len(wm) != spec.num_tensors:
        raise ValueError(f"index tensor count {len(wm)} != pinned {spec.num_tensors} ({spec.tag})")
    shards_seen = set(wm.values())
    if len(shards_seen) != spec.num_shards:
        raise ValueError(
            f"index shard count {len(shards_seen)} != pinned {spec.num_shards} ({spec.tag})"
        )
    vision_shards: set[str] = set()
    for block_idx in range(32):
        probe = f"vision.blocks.{block_idx}.norm1.weight"
        got = wm.get(probe)
        want = spec.expected_vision_block_shard(block_idx)
        if got != want:
            raise ValueError(
                f"index layout mismatch for {probe}: got {got!r}, expected {want!r} ({spec.tag})"
            )
        vision_shards.add(got)
    for engram_key, want_shard in (
        ("layers.1.engram.embed.weight", _ENGRAM_L1_SHARD),
        ("layers.14.engram.embed.weight", _ENGRAM_L14_SHARD),
    ):
        if wm.get(engram_key) != want_shard:
            raise ValueError(
                f"index engram shard mismatch for {engram_key}: "
                f"got {wm.get(engram_key)!r}, expected {want_shard!r}"
            )
    return {
        "total_size_bytes": total_size,
        "num_tensors": len(wm),
        "num_shards": len(shards_seen),
        "vision_block_shards": sorted(vision_shards),
    }


def verify_checkpoint_identity(
    checkpoint_dir: str | pathlib.Path,
    revision: str = DEFAULT_REVISION_TAG,
    *,
    require_tokenizer: bool = True,
    require_index: bool = True,
    verify_shards: bool = False,
    verify_extra_files: bool = False,
) -> dict[str, Any]:
    """Fail-closed SHA-256 and provenance verification of a DeepSeek-V4.1 checkpoint directory.

    Always verifies ``config.json`` against the pinned revision. Verifies ``tokenizer.json``
    when ``require_tokenizer=True``, ``model.safetensors.index.json`` (SHA-256 + tensor count +
    vision block shard layout + Engram shard mapping) when ``require_index=True``, pinned key
    shards (``model-00001`` and Engram shards ``model-00047``/``model-00048``) when
    ``verify_shards=True``, and ``1214`` prompt/vision helper files when
    ``verify_extra_files=True``.
    """
    root = pathlib.Path(checkpoint_dir)
    if not root.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {root}")
    spec = get_revision(revision)

    verified_files: dict[str, dict[str, Any]] = {}
    checks: list[dict[str, Any]] = []

    def _check_file(rel: str, want_sha: str, want_bytes: int | None = None) -> pathlib.Path:
        p = root / rel
        if not p.is_file():
            raise ValueError(f"missing required checkpoint file {rel!r} in {root} ({spec.tag})")
        size = p.stat().st_size
        if want_bytes is not None and size != want_bytes:
            raise ValueError(
                f"{rel}: size {size} B != pinned {want_bytes} B ({spec.hf_repo_id}@{spec.tag})"
            )
        got_sha = sha256_file(p)
        if got_sha != want_sha:
            raise ValueError(
                f"{rel}: sha256 {got_sha} != pinned {want_sha} ({spec.hf_repo_id}@{spec.tag})"
            )
        verified_files[rel] = {"size_bytes": size, "sha256": got_sha}
        checks.append({"artifact": rel, "status": "pass", "sha256": got_sha, "size_bytes": size})
        return p

    _check_file("config.json", spec.config_sha256, spec.config_bytes)
    if require_tokenizer:
        _check_file("tokenizer.json", spec.tokenizer_sha256, spec.tokenizer_bytes)

    index_info: dict[str, Any] | None = None
    if require_index:
        idx_path = _check_file("model.safetensors.index.json", spec.index_sha256, spec.index_bytes)
        index_info = _verify_index_structure(idx_path, spec)
        checks.append(
            {
                "artifact": "index_structure",
                "status": "pass",
                "vision_blocks_layout": spec.vision_blocks_layout,
                "num_tensors": index_info["num_tensors"],
            }
        )

    if verify_shards:
        for shard_name, want_sha in spec.shard_sha256.items():
            _check_file(shard_name, want_sha, spec.shard_sizes.get(shard_name))

    if verify_extra_files:
        for rel, want_sha in spec.extra_file_sha256.items():
            _check_file(rel, want_sha)

    return {
        "revision_tag": spec.tag,
        "release_date": spec.release_date,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "modelscope_repo_id": spec.modelscope_repo_id,
        "modelscope_revision": spec.modelscope_revision,
        "vision_blocks_layout": spec.vision_blocks_layout,
        "prompt_contract": spec.prompt_contract,
        "engram_shards": spec.engram_shards,
        "index_structure": index_info,
        "verified_files": verified_files,
        "checks": checks,
    }


def revision_provenance_table() -> list[dict[str, Any]]:
    """Structured multi-revision summary for docs, tests, and validation charts."""
    rows = []
    for tag in ("0909", "1017", "1214"):
        s = REVISIONS[tag]
        rows.append(
            {
                "tag": s.tag,
                "release_date": s.release_date,
                "hf_repo_id": s.hf_repo_id,
                "hf_revision": s.hf_revision,
                "modelscope_repo_id": s.modelscope_repo_id,
                "modelscope_revision": s.modelscope_revision,
                "config_sha256": s.config_sha256,
                "tokenizer_sha256": s.tokenizer_sha256,
                "index_sha256": s.index_sha256,
                "model_00001_bytes": s.shard_sizes["model-00001-of-00048.safetensors"],
                "model_00001_sha256": s.shard_sha256["model-00001-of-00048.safetensors"],
                "engram_l1_sha256": s.shard_sha256[_ENGRAM_L1_SHARD],
                "engram_l14_sha256": s.shard_sha256[_ENGRAM_L14_SHARD],
                "vision_blocks_layout": s.vision_blocks_layout,
                "prompt_contract": s.prompt_contract,
                "num_shards": s.num_shards,
                "num_tensors": s.num_tensors,
                "total_size_bytes": s.total_size_bytes,
            }
        )
    return rows
