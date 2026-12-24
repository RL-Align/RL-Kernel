# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Muse Glimmer checkpoint loader checks.

Verifies a local Muse-Glimmer-30B (default) or Muse-Glimmer-1.5-30B snapshot against its
pinned fingerprint before either runtime loads it, and rejects runtime bindings that strict
mode does not support. Every check fails closed with :class:`MuseGlimmerWorkloadError`.
Nothing here imports torch.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rl_engine.models.muse_glimmer.workload import (
    DEFAULT_VARIANT,
    FULL_ATTENTION,
    OFFICIAL_PROJECTION_GROUPING,
    MuseGlimmerManifest,
    MuseGlimmerVariant,
    MuseGlimmerWorkloadError,
    detect_variant,
    expected_layer_types,
    get_variant,
    load_manifest,
    text_weight_schema,
    validate_text_config,
)

_TEXT_PREFIXES = ("model.language_model.", "lm_head.")
_HASH_CHUNK = 64 << 20

# Model classes that implement Muse Glimmer natively. Anything else, including the
# Transformers fallback classes in vLLM and SGLang, is rejected.
NATIVE_MODEL_CLASSES = frozenset(
    {
        "MuseGlimmerForConditionalGeneration",
        "MuseGlimmerForCausalLM",
    }
)


@dataclass(frozen=True)
class CheckpointReport:
    """What :func:`verify_checkpoint` checked, for provenance records."""

    path: str
    revision: str
    config_sha256: str
    index_sha256: str
    text_tensor_count: int
    headers_checked: tuple[str, ...]
    shards_hashed: tuple[str, ...]
    variant: str = ""
    workload_id: str = ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


_MAX_HEADER_BYTES = (
    100 << 20
)  # far above any real header; a corrupt length prefix must not allocate


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read only the JSON header of a safetensors file (fails closed on a damaged header)."""
    with Path(path).open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise MuseGlimmerWorkloadError(f"{path}: not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > _MAX_HEADER_BYTES:
            raise MuseGlimmerWorkloadError(f"{path}: safetensors header length {length} is invalid")
        blob = fh.read(length)
    if len(blob) != length:
        raise MuseGlimmerWorkloadError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(blob)
    except ValueError as exc:
        raise MuseGlimmerWorkloadError(f"{path}: invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise MuseGlimmerWorkloadError(f"{path}: safetensors header must be a JSON object")
    header.pop("__metadata__", None)
    return header


def verify_config(config: Mapping[str, Any], manifest: MuseGlimmerManifest) -> None:
    """Check a parsed config.json against the manifest; every text_config key must match."""
    architectures = list(config.get("architectures") or [])
    expected_arch = manifest.model_identity["architecture"]
    if architectures != [expected_arch]:
        raise MuseGlimmerWorkloadError(
            f"config architectures={architectures!r}, expected [{expected_arch!r}]"
        )
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise MuseGlimmerWorkloadError("config.json has no text_config")
    validate_text_config(text, manifest.variant)
    pinned = manifest.text_config
    drift = sorted(k for k in set(text) | set(pinned) if text.get(k) != pinned.get(k))
    if drift:
        raise MuseGlimmerWorkloadError(
            f"text_config differs from the pinned config at keys {drift}"
        )


def verify_weight_map(weight_map: Mapping[str, str], manifest: MuseGlimmerManifest) -> None:
    """Check the index weight map: exact text tensor set, no fused projections, pinned shards."""
    text_keys = {k for k in weight_map if k.startswith(_TEXT_PREFIXES)}
    fused = sorted(
        k
        for k in text_keys
        if any(f".{name}." in k for name in OFFICIAL_PROJECTION_GROUPING["fail_closed"])
    )
    if fused:
        raise MuseGlimmerWorkloadError(
            f"fused projection tensors {fused[:4]} are not the pinned Q/K/V/gate grouping"
        )
    schema = text_weight_schema(manifest.text_config)
    missing = sorted(set(schema) - text_keys)
    extra = sorted(text_keys - set(schema))
    if missing or extra:
        raise MuseGlimmerWorkloadError(
            f"text tensors differ from the pinned schema: missing={missing[:4]} extra={extra[:4]}"
        )
    pinned_shards = {s["filename"] for s in manifest.model_identity["weight_snapshot"]["shards"]}
    unknown = sorted(set(weight_map.values()) - pinned_shards)
    if unknown:
        raise MuseGlimmerWorkloadError(f"weight map references unpinned shards {unknown}")


def verify_tensor_headers(
    headers: Mapping[str, Mapping[str, Any]], manifest: MuseGlimmerManifest
) -> None:
    """Check dtype and shape of every text tensor found in the given safetensors headers."""
    schema = text_weight_schema(manifest.text_config)
    dtype = manifest.model_identity["weight_snapshot"]["text_tensor_dtype"]
    for name, info in headers.items():
        if name not in schema:
            continue
        if info.get("dtype") != dtype or tuple(info.get("shape", ())) != schema[name]:
            raise MuseGlimmerWorkloadError(
                f"{name}: {info.get('dtype')} {tuple(info.get('shape', ()))} != pinned "
                f"{dtype} {schema[name]}"
            )


def verify_checkpoint(
    path: str | Path,
    manifest: MuseGlimmerManifest | None = None,
    *,
    variant: MuseGlimmerVariant | str | None = None,
    require_pinned_bytes: bool = True,
    verify_shard_sha256: bool = False,
) -> CheckpointReport:
    """Verify a local checkpoint directory against the fingerprint.

    ``require_pinned_bytes`` also compares config.json and the index file byte-for-byte
    (SHA-256) and every shard's size with the pinned revision, so a truncated shard with an
    intact header fails closed without hashing. ``verify_shard_sha256`` hashes every shard
    (about 60 GB); without it, shard identity rests on the pinned index, headers and sizes.
    ``variant`` ("1.0", "1.5", or "auto" to identify the snapshot by its config.json) selects
    the registered manifest; without it or ``manifest`` the 1.0 pin applies.
    """
    if variant == "auto":
        variant = detect_variant(path)
    if manifest is None:
        m = load_manifest(variant=variant) if variant is not None else load_manifest()
    elif variant is not None and manifest.variant.name != get_variant(variant).name:
        raise MuseGlimmerWorkloadError(
            f"manifest pins {manifest.variant.display_name}, not the requested "
            f"{get_variant(variant).display_name}"
        )
    else:
        m = manifest
    root = Path(path)
    snapshot = m.model_identity["weight_snapshot"]

    config_path = root / "config.json"
    index_path = root / snapshot["index_file"]
    for required in (config_path, index_path):
        if not required.is_file():
            raise MuseGlimmerWorkloadError(f"checkpoint is missing {required.name}")
    config_sha = _sha256_file(config_path)
    index_sha = _sha256_file(index_path)
    if require_pinned_bytes:
        if config_sha != m.model_identity["config_sha256"]:
            raise MuseGlimmerWorkloadError(
                f"config.json sha256 {config_sha} is not the pinned revision "
                f"{m.model_identity['revision']}"
            )
        if index_sha != snapshot["index_sha256"]:
            raise MuseGlimmerWorkloadError(
                f"{index_path.name} sha256 {index_sha} is not the pinned revision "
                f"{m.model_identity['revision']}"
            )

    verify_config(json.loads(config_path.read_text(encoding="utf-8")), m)
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weight_map, Mapping):
        raise MuseGlimmerWorkloadError(f"{index_path.name} has no weight_map")
    verify_weight_map(weight_map, m)

    headers: dict[str, Mapping[str, Any]] = {}
    checked: list[str] = []
    hashed: list[str] = []
    for shard in snapshot["shards"]:
        shard_path = root / shard["filename"]
        if not shard_path.is_file():
            raise MuseGlimmerWorkloadError(f"checkpoint is missing shard {shard['filename']}")
        headers.update(read_safetensors_header(shard_path))
        checked.append(shard["filename"])
        if require_pinned_bytes and shard_path.stat().st_size != int(shard["size_bytes"]):
            raise MuseGlimmerWorkloadError(f"{shard['filename']}: size differs from the pin")
        if verify_shard_sha256:
            if _sha256_file(shard_path) != shard["sha256"]:
                raise MuseGlimmerWorkloadError(f"{shard['filename']}: sha256 differs from the pin")
            hashed.append(shard["filename"])
    missing = sorted(set(text_weight_schema(m.text_config)) - set(headers))
    if missing:
        raise MuseGlimmerWorkloadError(f"shard headers are missing text tensors {missing[:4]}")
    verify_tensor_headers(headers, m)

    return CheckpointReport(
        path=str(root),
        revision=str(m.model_identity["revision"]),
        config_sha256=config_sha,
        index_sha256=index_sha,
        text_tensor_count=len(text_weight_schema(m.text_config)),
        headers_checked=tuple(checked),
        shards_hashed=tuple(hashed),
        variant=m.variant.name,
        workload_id=m.workload_id,
    )


def verify_prompt_identity(
    path: str | Path, variant: MuseGlimmerVariant | str = DEFAULT_VARIANT
) -> str:
    """Match the snapshot's chat template and tokenizer files to one accepted HF revision.

    Returns that revision. Trainer and rollout must report the same one, and the trainer must
    consume the rollout's sampled token IDs rather than re-render the transcript.
    """
    root = Path(path)
    v = get_variant(variant)
    digests = {}
    for name in sorted({name for files in v.prompt_identities.values() for name in files}):
        if not (root / name).is_file():
            raise MuseGlimmerWorkloadError(f"checkpoint is missing {name}")
        digests[name] = _sha256_file(root / name)
    for revision, expected in v.prompt_identities.items():
        if digests == dict(expected):
            return revision
    raise MuseGlimmerWorkloadError(
        f"chat template / tokenizer files match no accepted {v.display_name} revision "
        f"{sorted(v.prompt_identities)}: {digests}"
    )


def check_runtime_binding(
    *,
    model_class: str,
    attention_projection_grouping: Sequence[Sequence[str]],
    mlp_projection_grouping: Sequence[Sequence[str]],
    speculative_decoding: bool,
) -> None:
    """Fail closed on a runtime binding strict mode does not support."""
    if model_class not in NATIVE_MODEL_CLASSES:
        raise MuseGlimmerWorkloadError(
            f"model class {model_class!r} is not a native Muse Glimmer class; "
            "Transformers-fallback classes are not strict"
        )
    for name, groups in (
        ("attention", attention_projection_grouping),
        ("mlp", mlp_projection_grouping),
    ):
        grouping = [list(group) for group in groups]
        if grouping != OFFICIAL_PROJECTION_GROUPING[name]:
            raise MuseGlimmerWorkloadError(
                f"{name} projection grouping {grouping!r} is not the pinned "
                f"{OFFICIAL_PROJECTION_GROUPING[name]!r}"
            )
    if speculative_decoding:
        raise MuseGlimmerWorkloadError(
            "speculative decoding is not supported in strict mode (RFC #501)"
        )


# --- weight sources: pinned snapshot, layer cut, toy fixture ---------------------------

PROVENANCE_FILE = "muse_glimmer_provenance.json"
INDEX_FILE = "model.safetensors.index.json"
LAYER_CUT = "layer_cut"
TOY_FIXTURE = "toy_fixture"
TOY_NOTE = "toy fixture, not Muse Glimmer weights"
# A layer cut or toy fixture differs from the pinned text_config only at these keys.
_LAYER_KEYS = ("num_hidden_layers", "layer_types", "layer_rope_theta")
_TOY_KEYS = _LAYER_KEYS + (
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
)


def layer_cut_note(layers: int) -> str:
    return f"layer cut {layers}, not for closeout"


@dataclass(frozen=True)
class WeightSource:
    """A verified checkpoint directory and what may be loaded from it.

    ``kind`` is ``"pinned"`` (the registered snapshot), ``"layer_cut"`` (its first layers,
    written by ``tools/weights/muse_glimmer_layer_cut.py``) or ``"toy_fixture"`` (written by
    ``tools/weights/make_museglimmer_toy_checkpoint.py``). Only a full pinned load may close
    out a result. ``tensor_sha256`` holds the recorded digest of every tensor's bytes for the
    two derived kinds; the loader re-hashes each tensor it reads against it.
    """

    path: str
    kind: str
    variant: str
    text_config: Mapping[str, Any]
    weight_map: Mapping[str, str]
    layers: int
    note: str
    tensor_sha256: Mapping[str, str] | None = None
    report: CheckpointReport | None = None


def truncated_text_config(text: Mapping[str, Any], layers: int) -> dict[str, Any]:
    """``text`` restricted to its first ``layers`` decoder layers."""
    total = int(text["num_hidden_layers"])
    if not isinstance(layers, int) or not 1 <= layers <= total:
        raise MuseGlimmerWorkloadError(f"layers must be in [1, {total}], got {layers!r}")
    cut = dict(text)
    cut["num_hidden_layers"] = layers
    cut["layer_types"] = list(text["layer_types"])[:layers]
    cut["layer_rope_theta"] = list(text["layer_rope_theta"])[:layers]
    return cut


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MuseGlimmerWorkloadError(f"checkpoint is missing {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise MuseGlimmerWorkloadError(f"{path.name} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise MuseGlimmerWorkloadError(f"{path.name} must be a JSON object")
    return value


def _check_derived_tensors(
    root: Path, text: Mapping[str, Any], provenance: Mapping[str, Any], dtype: str
) -> tuple[dict[str, str], dict[str, str]]:
    weight_map = _read_json(root / INDEX_FILE).get("weight_map")
    if not isinstance(weight_map, dict):
        raise MuseGlimmerWorkloadError(f"{INDEX_FILE} has no weight_map")
    names = list(weight_map)
    if any(set(OFFICIAL_PROJECTION_GROUPING["fail_closed"]) & set(n.split(".")) for n in names):
        raise MuseGlimmerWorkloadError("fused projection tensors are not the pinned grouping")
    schema = text_weight_schema(text)
    if set(names) != set(schema):
        missing, extra = sorted(set(schema) - set(names)), sorted(set(names) - set(schema))
        raise MuseGlimmerWorkloadError(
            f"tensors differ from the schema: missing={missing[:4]} extra={extra[:4]}"
        )
    digests = provenance.get("tensor_sha256")
    if not isinstance(digests, dict) or set(digests) != set(schema):
        raise MuseGlimmerWorkloadError("provenance must record one sha256 per tensor")
    headers: dict[str, Mapping[str, Any]] = {}
    for shard in sorted(set(weight_map.values())):
        if Path(shard).name != shard or not (root / shard).is_file():
            raise MuseGlimmerWorkloadError(f"checkpoint is missing shard {shard}")
        headers.update(read_safetensors_header(root / shard))
    for name, shape in schema.items():
        info = headers.get(name)
        if info is None or info.get("dtype") != dtype or tuple(info.get("shape", ())) != shape:
            raise MuseGlimmerWorkloadError(f"{name}: header does not match {dtype} {shape}")
    return dict(weight_map), {k: str(v) for k, v in digests.items()}


def open_weight_source(
    path: str | Path,
    variant: MuseGlimmerVariant | str,
    *,
    fixture: bool = False,
    verify_shard_sha256: bool = False,
) -> WeightSource:
    """Verify a checkpoint directory for ``variant``; every mismatch fails closed.

    A directory without ``muse_glimmer_provenance.json`` must be the pinned snapshot
    (:func:`verify_checkpoint`). A layer cut must name the same variant and pinned source
    revision, record every pinned shard as hashed when it was cut, and its config must be the
    pinned config truncated to its layers. A toy fixture is refused unless ``fixture`` is set;
    its config may change only the dimensions.
    """
    root = Path(path)
    v = get_variant(variant)
    manifest = load_manifest(variant=v)
    pinned = manifest.text_config
    dtype = manifest.model_identity["weight_snapshot"]["text_tensor_dtype"]
    if not (root / PROVENANCE_FILE).exists():
        report = verify_checkpoint(
            root, manifest, variant=v, verify_shard_sha256=verify_shard_sha256
        )
        index = _read_json(root / manifest.model_identity["weight_snapshot"]["index_file"])
        weight_map = {
            k: str(f) for k, f in index["weight_map"].items() if k.startswith(_TEXT_PREFIXES)
        }
        return WeightSource(
            path=str(root),
            kind="pinned",
            variant=v.name,
            text_config=pinned,
            weight_map=weight_map,
            layers=int(pinned["num_hidden_layers"]),
            note=f"pinned {v.model_id}@{report.revision}",
            report=report,
        )
    provenance = _read_json(root / PROVENANCE_FILE)
    config = _read_json(root / "config.json")
    if config.get("architectures") != [manifest.model_identity["architecture"]]:
        raise MuseGlimmerWorkloadError("config architectures differ from the pinned model")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise MuseGlimmerWorkloadError("config.json has no text_config")
    if provenance.get("variant") != v.name:
        raise MuseGlimmerWorkloadError(
            f"weights were made for variant {provenance.get('variant')!r}, not {v.name!r}"
        )
    kind = provenance.get("kind")
    layers = text.get("num_hidden_layers")
    if not isinstance(layers, int) or layers < 1:
        raise MuseGlimmerWorkloadError("num_hidden_layers must be a positive integer")
    if kind == LAYER_CUT:
        source = provenance.get("source")
        if not isinstance(source, dict) or (
            source.get("revision"),
            source.get("config_sha256"),
        ) != (manifest.model_identity["revision"], manifest.model_identity["config_sha256"]):
            raise MuseGlimmerWorkloadError("layer cut does not come from the pinned snapshot")
        pinned_shards = [
            s["filename"] for s in manifest.model_identity["weight_snapshot"]["shards"]
        ]
        if sorted(source.get("shards_hashed") or []) != sorted(pinned_shards):
            raise MuseGlimmerWorkloadError(
                "layer cut was made without hashing every pinned shard; re-cut it with "
                "tools/weights/muse_glimmer_layer_cut.py"
            )
        if provenance.get("layers") != layers or layers >= int(pinned["num_hidden_layers"]):
            raise MuseGlimmerWorkloadError("layer cut layer count is inconsistent")
        expected = truncated_text_config(pinned, layers)
        drift = sorted(k for k in set(text) | set(expected) if text.get(k) != expected.get(k))
        if drift:
            raise MuseGlimmerWorkloadError(f"layer cut text_config drifts at keys {drift}")
        note = layer_cut_note(layers)
    elif kind == TOY_FIXTURE:
        if not fixture:
            raise MuseGlimmerWorkloadError("toy fixture weights need an explicit fixture=True")
        drift = sorted(
            k
            for k in set(text) | set(pinned)
            if k not in _TOY_KEYS and text.get(k) != pinned.get(k)
        )
        if drift:
            raise MuseGlimmerWorkloadError(f"toy text_config drifts from the pin at keys {drift}")
        types = expected_layer_types(layers)
        theta = float(pinned["rope_parameters"]["rope_theta"])
        if text.get("layer_types") != types or text.get("layer_rope_theta") != [
            0 if t == FULL_ATTENTION else theta for t in types
        ]:
            raise MuseGlimmerWorkloadError("toy layer schedule differs from the pinned pattern")
        note = TOY_NOTE
    else:
        raise MuseGlimmerWorkloadError(f"unknown weight provenance kind {kind!r}")
    weight_map, digests = _check_derived_tensors(root, text, provenance, dtype)
    return WeightSource(
        path=str(root),
        kind=str(kind),
        variant=v.name,
        text_config=text,
        weight_map=weight_map,
        layers=layers,
        note=note,
        tensor_sha256=digests,
    )


__all__ = [
    "CheckpointReport",
    "INDEX_FILE",
    "LAYER_CUT",
    "NATIVE_MODEL_CLASSES",
    "PROVENANCE_FILE",
    "TOY_FIXTURE",
    "TOY_NOTE",
    "WeightSource",
    "check_runtime_binding",
    "layer_cut_note",
    "open_weight_source",
    "truncated_text_config",
    "read_safetensors_header",
    "verify_checkpoint",
    "verify_config",
    "verify_prompt_identity",
    "verify_tensor_headers",
    "verify_weight_map",
]
