# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Cut a verified Muse Glimmer checkpoint to its first N decoder layers.

The source must pass the strict loader for its variant (the pinned snapshot, or a toy
fixture with ``--fixture``). A pinned source is verified with every shard's SHA-256 (about
60 GB read once), so the cut's source identity rests on bytes; the loader refuses a cut that
does not record every pinned shard as hashed. The output keeps the embedding, final norm and
LM head, the pinned config with ``num_hidden_layers``/``layer_types``/``layer_rope_theta``
truncated, and ``muse_glimmer_provenance.json`` recording the source identity and every
tensor's SHA-256. Loads of the cut are labelled ``layer cut N, not for closeout``::

    python tools/weights/muse_glimmer_layer_cut.py SRC OUT --layers 4 --variant 1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.muse_glimmer.loader import (
    INDEX_FILE,
    LAYER_CUT,
    PROVENANCE_FILE,
    TOY_FIXTURE,
    TOY_NOTE,
    layer_cut_note,
    open_weight_source,
    truncated_text_config,
)
from rl_engine.models.muse_glimmer.workload import VARIANTS, text_weight_schema

SHARD_BYTES = 4 << 30


def tensor_sha256(t: torch.Tensor) -> str:
    raw: Any = t.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def write_derived_checkpoint(
    out: str | Path,
    config: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    provenance: Mapping[str, Any],
    *,
    shard_bytes: int = SHARD_BYTES,
) -> Path:
    """Write ``config.json``, safetensors shards, the index and the provenance record."""
    from safetensors.torch import save_file

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    groups: list[dict[str, torch.Tensor]] = [{}]
    size = 0
    for name in sorted(tensors):
        t = tensors[name].detach().contiguous()
        if groups[-1] and size + t.nbytes > shard_bytes:
            groups.append({})
            size = 0
        groups[-1][name] = t
        size += t.nbytes
    weight_map = {}
    for i, group in enumerate(groups):
        filename = f"model-{i + 1:05d}-of-{len(groups):05d}.safetensors"
        save_file(group, str(root / filename), metadata={"format": "pt"})
        weight_map.update({name: filename for name in group})
    record = dict(provenance)
    record["tensor_sha256"] = {name: tensor_sha256(t) for name, t in tensors.items()}
    (root / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    (root / INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (root / PROVENANCE_FILE).write_text(json.dumps(record, indent=2, sort_keys=True))
    return root


def cut_checkpoint(
    source: str | Path,
    out: str | Path,
    *,
    layers: int,
    variant: str,
    fixture: bool = False,
    shard_bytes: int = SHARD_BYTES,
) -> Path:
    """Write the first ``layers`` layers of a verified ``source`` to ``out``."""
    from safetensors import safe_open

    src = open_weight_source(source, variant, fixture=fixture, verify_shard_sha256=True)
    if src.kind not in ("pinned", TOY_FIXTURE):
        raise ValueError(f"cut a pinned snapshot or a toy fixture, not a {src.kind}")
    if layers >= src.layers:
        raise ValueError(f"a cut must keep fewer than the source's {src.layers} layers")
    text = truncated_text_config(src.text_config, layers)
    config = json.loads((Path(src.path) / "config.json").read_text(encoding="utf-8"))
    config["text_config"] = text
    tensors = {}
    handles: dict[str, Any] = {}
    for name in text_weight_schema(text):
        shard = src.weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(Path(src.path) / shard), framework="pt", device="cpu")
        t = handles[shard].get_tensor(name)
        if src.tensor_sha256 is not None and tensor_sha256(t) != src.tensor_sha256[name]:
            raise ValueError(f"{name}: source bytes differ from the recorded sha256")
        tensors[name] = t
    report = src.report
    provenance = {
        "kind": LAYER_CUT if src.kind == "pinned" else TOY_FIXTURE,
        "variant": src.variant,
        "layers": layers,
        "note": layer_cut_note(layers) if src.kind == "pinned" else TOY_NOTE,
        "source": {
            "path": src.path,
            "kind": src.kind,
            "revision": None if report is None else report.revision,
            "config_sha256": None if report is None else report.config_sha256,
            "index_sha256": None if report is None else report.index_sha256,
            "shards_hashed": [] if report is None else list(report.shards_hashed),
        },
    }
    return write_derived_checkpoint(out, config, tensors, provenance, shard_bytes=shard_bytes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--fixture", action="store_true", help="source is a toy fixture")
    args = parser.parse_args(argv)
    root = cut_checkpoint(
        args.source,
        args.out,
        layers=args.layers,
        variant=args.variant,
        fixture=args.fixture,
    )
    print(f"wrote {root}: {layer_cut_note(args.layers)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
