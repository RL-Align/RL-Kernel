# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 rows 53-55: loadable reduced Kimi-K3.1 checkpoints for real Miles runs.

The full ``moonshotai/Kimi-K3.1`` checkpoint (1.56 TB, item 03) is not available here; Miles'
own K3.1 4-layer CI expects a local 64-expert MXFP4 export of it. This tool builds the closest
loadable stand-in from public data:

* source: Miles' public K3 prune ``Pinaster/Kimi-K3-4layer-64experts`` (real K3 weights, the
  first dense layer plus three MoE layers, the first 64 of 896 routed experts in native MXFP4,
  tokenizer and processor files);
* config: the pinned Kimi-K3.1 release config (``rl_engine.models.kimi_k31.config``) truncated to
  ``--layers`` decoder layers and 64 experts. Against the K3 prune the release config differs only
  by ``dsa_config``, the architecture name and the layer / expert / position counts;
* DSA indexer: K3 has none. Every DSA layer gets deterministic synthetic indexer weights
  (``wq_b``, ``wk``, ``weights_proj`` uniform in +-1/sqrt(fan_in), ``k_norm`` weight 1 / bias 0,
  seeded from ``--seed`` and the tensor name);
* ``--layers 13``: layers 5-13 replicate source layers (DSA layers 4, 8, 12 copy source layer 4,
  the MLA one; the other MoE layers alternate source layers 2 and 3), so the fixture has the
  13-layer K3.1 pattern (DSA at 4/8/12, crossing the 12-layer AttnRes block boundary).

The output is a *fixture*: it is not Kimi-K3.1 and no quality claim follows from it. Each output
directory carries ``FIXTURE.json`` (source revision, per-file SHA-256, layer map, synthesized
tensor names, seed); its ``fixture_sha256`` is the digest the comparison manifests record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

SOURCE_REPO = "Pinaster/Kimi-K3-4layer-64experts"
ROOT = "language_model.model"
LAYER_RE = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)$")
COPY_SUFFIXES = (".json", ".py", ".model", ".txt", ".jinja")


def layer_map(layers: int, dsa_layers_1based: list[int], source_layers: int = 4) -> dict[int, int]:
    """Destination layer (0-based) -> source layer (0-based) of the K3 prune."""
    if layers <= source_layers:
        return {i: i for i in range(layers)}
    out: dict[int, int] = {}
    toggle = 0
    for i in range(layers):
        if i < source_layers:
            out[i] = i
        elif i + 1 in dsa_layers_1based:
            out[i] = 3  # the MLA (+DSA) MoE layer
        else:
            out[i] = 1 + toggle  # KDA MoE layers 2 / 3 (1-based)
            toggle ^= 1
    return out


def fixture_config(release: dict[str, Any], layers: int, experts: int) -> dict[str, Any]:
    cfg = json.loads(json.dumps(release))
    text = cfg["text_config"]
    text["num_hidden_layers"] = layers
    text["num_experts"] = experts
    dsa = text["dsa_config"]
    dsa["dsa_layers"] = [i for i in dsa["dsa_layers"] if i <= layers]
    lin = text["linear_attn_config"]
    lin["full_attn_layers"] = [i for i in lin["full_attn_layers"] if i <= layers]
    lin["kda_layers"] = [i for i in lin["kda_layers"] if i <= layers]
    return cfg


def _uniform(shape: tuple[int, ...], name: str, seed: int, bound: float, dtype: Any) -> Any:
    import torch

    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    g = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return ((torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * bound).to(dtype)


def indexer_tensors(text: dict[str, Any], layer0: int, seed: int) -> dict[str, Any]:
    import torch

    dsa = text["dsa_config"]
    heads, dim = dsa["index_num_heads"], dsa["index_head_dim"]
    hidden, q_lora = text["hidden_size"], text["q_lora_rank"]
    pre = f"{ROOT}.layers.{layer0}.self_attn.indexer"
    shapes = {
        f"{pre}.wq_b.weight": (heads * dim, q_lora),
        f"{pre}.wk.weight": (dim, hidden),
        f"{pre}.weights_proj.weight": (heads, hidden),
    }
    out = {
        n: _uniform(s, n, seed, 1.0 / math.sqrt(s[1]), torch.bfloat16) for n, s in shapes.items()
    }
    out[f"{pre}.k_norm.weight"] = torch.ones(dim, dtype=torch.float32)
    out[f"{pre}.k_norm.bias"] = torch.zeros(dim, dtype=torch.float32)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def build(source: Path, out: Path, layers: int, seed: int, source_revision: str) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from rl_engine.models.kimi_k31.config import load_release_config_dict

    src_cfg = json.loads((source / "config.json").read_text())
    experts = int(src_cfg["text_config"]["num_experts"])
    cfg = fixture_config(load_release_config_dict(), layers, experts)
    text = cfg["text_config"]
    dsa_layers = text["dsa_config"]["dsa_layers"]
    mapping = layer_map(layers, dsa_layers)

    out.mkdir(parents=True, exist_ok=False)
    for path in sorted(source.iterdir()):
        if (
            path.is_file()
            and path.suffix in COPY_SUFFIXES
            and path.name
            not in (
                "config.json",
                "model.safetensors.index.json",
            )
        ):
            shutil.copy2(path, out / path.name)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, fname in index.items():
        by_file[fname].append(name)
    by_dst: dict[int, list[tuple[str, str]]] = defaultdict(
        list
    )  # dst layer -> (src name, dst name)
    globals_: list[str] = []
    for name in index:
        m = LAYER_RE.match(name)
        if m is None:
            globals_.append(name)
            continue
        src_layer, rest = int(m.group(1)), m.group(2)
        for dst, src in mapping.items():
            if src == src_layer:
                by_dst[dst].append((name, f"{ROOT}.layers.{dst}.{rest}"))

    weight_map: dict[str, str] = {}
    handles: dict[str, Any] = {}

    def tensor(name: str) -> Any:
        fname = index[name]
        if fname not in handles:
            handles[fname] = safe_open(str(source / fname), framework="pt")
        return handles[fname].get_tensor(name)

    def write(fname: str, tensors: dict[str, Any]) -> None:
        save_file(
            {k: v.contiguous() for k, v in tensors.items()},
            str(out / fname),
            metadata={"format": "pt"},
        )
        weight_map.update({k: fname for k in tensors})

    write("model-globals.safetensors", {n: tensor(n) for n in sorted(globals_)})
    synthesized: list[str] = []
    for dst in range(layers):
        tensors = {dst_name: tensor(src_name) for src_name, dst_name in sorted(by_dst[dst])}
        if dst + 1 in dsa_layers:
            idx = indexer_tensors(text, dst, seed)
            synthesized += sorted(idx)
            tensors.update(idx)
        write(f"model-layer-{dst:03d}.safetensors", tensors)
        handles.clear()
    total = sum((out / f).stat().st_size for f in set(weight_map.values()))
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
            indent=2,
        )
        + "\n"
    )
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    fixture_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {
        "schema": "kimi-k31.fixture-checkpoint.v1",
        "fixture": f"Kimi-K3.1-{layers}layer-{experts}experts-fixture",
        "layers": layers,
        "experts": experts,
        "dsa_layers_1based": dsa_layers,
        "source_repo": SOURCE_REPO,
        "source_revision": source_revision,
        "config_source": "rl_engine.models.kimi_k31.config.load_release_config_dict (truncated)",
        "layer_map_dst_to_src": {str(k): v for k, v in mapping.items()},
        "synthesized_tensors": synthesized,
        "seed": seed,
        "files_sha256": files,
        "fixture_sha256": fixture_digest,
        "note": "fixture only: real K3 prune weights, K3.1 config, synthetic DSA indexer weights",
    }
    (out / "FIXTURE.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    del torch
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", type=Path, required=True, help="local snapshot of the K3 prune")
    p.add_argument("--source-revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=int, choices=(4, 13), required=True)
    p.add_argument("--seed", type=int, default=20261207)
    args = p.parse_args()
    manifest = build(args.source, args.out, args.layers, args.seed, args.source_revision)
    print(
        json.dumps(
            {k: manifest[k] for k in ("fixture", "fixture_sha256", "synthesized_tensors")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
