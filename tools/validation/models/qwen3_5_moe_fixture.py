# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reduced-layer Qwen3.6 checkpoint used by the SGLang rollout evidence (RFC #642 Task 46).

RFC #642 Task 8 owns the hybrid four-layer diagnostic fixture (three GDN layers and one
full-attention layer, proposed under ``tests/models/qwen3_5_moe/``). Until it lands, ``build``
slices the pinned checkpoint itself. The rest of the evidence only goes through ``load`` and
``describe``, which read the checkpoint directory and its ``fixture.json`` record, so swapping
in Task 8's fixture changes ``build`` and ``SOURCE`` and nothing else.

A fixture is a checkpoint directory SGLang can load (``config.json``, ``model.safetensors``,
tokenizer and preprocessor files) plus ``fixture.json``: where the weights came from, which
tensors were kept, how the config was changed and the sha256 of the weights. Passing a fixture
never stands in for full 40-layer checkpoint acceptance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# Who built the fixture; Task 8's builder will set its own value.
SOURCE = "rfc642-task46-slice"
RECORD = "fixture.json"
# The RFC's diagnostic topology: three GDN layers, then one full-attention layer.
DIAGNOSTIC_LAYER_TYPES = ("linear_attention",) * 3 + ("full_attention",)
_EXTRA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


class FixtureError(RuntimeError):
    """The checkpoint directory does not match its ``fixture.json`` record."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def keep_tensor(name: str, layers: int) -> bool:
    """Whether a tensor of the full checkpoint belongs to the first ``layers`` decoder layers."""
    if name.startswith("mtp."):
        return False
    if name.startswith("model.visual."):
        return True  # SGLang builds the vision tower for this architecture; text never runs it
    if name in ("lm_head.weight",):
        return True
    prefix = "model.language_model."
    if not name.startswith(prefix):
        return False
    rest = name[len(prefix) :]
    if rest.startswith("layers."):
        return int(rest.split(".")[1]) < layers
    return rest.startswith(("embed_tokens.", "norm."))


def build(shards: Path, out: Path, manifest: Path, layers: int = 4) -> dict[str, Any]:
    """Slice the first ``layers`` decoder layers of the pinned checkpoint into ``out``.

    Every source shard is checked against the model manifest first; every kept tensor is copied
    unchanged; MTP tensors are dropped and the config is cut to match. Returns the record also
    written to ``out/fixture.json``.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    manifest_data = json.loads(manifest.read_text())
    pinned = manifest_data["model_identity"]
    snapshot = pinned["weight_snapshot"]
    index_path = shards / snapshot["index_file"]
    if sha256_file(index_path) != snapshot["index_sha256"]:
        raise FixtureError(f"{index_path}: index sha256 differs from the manifest")
    weight_map = json.loads(index_path.read_text())["weight_map"]
    wanted = sorted(name for name in weight_map if keep_tensor(name, layers))
    files = sorted({weight_map[name] for name in wanted})
    expected = {s["filename"]: s["sha256"] for s in snapshot["shards"]}
    source = {}
    for name in files:
        sha = sha256_file(shards / name)
        if sha != expected.get(name):
            raise FixtureError(f"{name}: sha256 {sha} differs from the manifest")
        source[name] = sha
    tensors = {}
    for name in files:
        with safe_open(str(shards / name), framework="pt") as handle:
            for key in wanted:
                if weight_map[key] == name:
                    tensors[key] = handle.get_tensor(key)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((shards / "config.json").read_text())
    text = config["text_config"]
    text["num_hidden_layers"] = layers
    text["layer_types"] = text["layer_types"][:layers]
    text["mtp_num_hidden_layers"] = 0
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for extra in _EXTRA_FILES:
        if (shards / extra).is_file():
            (out / extra).write_bytes((shards / extra).read_bytes())
    record = {
        "fixture": f"qwen3_6_35b_a3b_first{layers}_layers",
        "source": SOURCE,
        "model_id": pinned["model_id"],
        "revision": pinned["revision"],
        "manifest_id": manifest_data["manifest_id"],
        "layers": layers,
        "layer_types": text["layer_types"],
        "source_shards": source,
        "tensors": len(tensors),
        "tensor_names_sha256": hashlib.sha256("\n".join(wanted).encode()).hexdigest(),
        "model_safetensors_sha256": sha256_file(out / "model.safetensors"),
        "config_changes": {
            "text_config.num_hidden_layers": layers,
            "text_config.layer_types": f"first {layers}",
            "text_config.mtp_num_hidden_layers": 0,
        },
        "dropped": "MTP tensors (vision tower kept, unused by text requests)",
    }
    (out / RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return record


def load(model_dir: Path, *, verify_weights: bool = False) -> dict[str, Any]:
    """Check a fixture directory against its record and return what a run should report.

    Raises ``FixtureError`` when ``fixture.json`` is missing, when ``config.json`` does not have
    the recorded layer count, layer types and no MTP layer, or (``verify_weights``) when the
    weights' sha256 differs from the record.
    """
    record_path = model_dir / RECORD
    if not record_path.is_file():
        raise FixtureError(f"{model_dir}: no {RECORD}; not a recorded fixture")
    record = json.loads(record_path.read_text())
    text = json.loads((model_dir / "config.json").read_text()).get("text_config", {})
    problems = []
    if text.get("num_hidden_layers") != record["layers"]:
        problems.append(
            f"num_hidden_layers {text.get('num_hidden_layers')} != recorded {record['layers']}"
        )
    if list(text.get("layer_types") or []) != list(record["layer_types"]):
        problems.append(f"layer_types {text.get('layer_types')} != recorded")
    if text.get("mtp_num_hidden_layers", 0) != 0:
        problems.append(f"mtp_num_hidden_layers {text.get('mtp_num_hidden_layers')} != 0")
    weights_sha256 = None
    if verify_weights:
        weights_sha256 = sha256_file(model_dir / "model.safetensors")
        if weights_sha256 != record["model_safetensors_sha256"]:
            problems.append(
                f"model.safetensors sha256 {weights_sha256} != recorded "
                f"{record['model_safetensors_sha256']}"
            )
    if problems:
        raise FixtureError(f"{model_dir}: does not match its {RECORD}: " + "; ".join(problems))
    return {
        "fixture": record["fixture"],
        # Records written before the field existed all came from this tool's slice.
        "source": record.get("source", SOURCE),
        "model_id": record["model_id"],
        "revision": record["revision"],
        "manifest_id": record["manifest_id"],
        "layers": record["layers"],
        "layer_types": list(record["layer_types"]),
        "diagnostic_topology": tuple(record["layer_types"]) == DIAGNOSTIC_LAYER_TYPES,
        "tensors": record["tensors"],
        "tensor_names_sha256": record["tensor_names_sha256"],
        "model_safetensors_sha256": record["model_safetensors_sha256"],
        "weights_verified": verify_weights,
    }


def describe(model_dir: Path, *, verify_weights: bool = False) -> dict[str, Any] | None:
    """``load`` for a recorded fixture; ``None`` for a checkpoint without ``fixture.json``.

    A directory that has a record but does not match it still raises ``FixtureError``.
    """
    if not (model_dir / RECORD).is_file():
        return None
    return load(model_dir, verify_weights=verify_weights)
