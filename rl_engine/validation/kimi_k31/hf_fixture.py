# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: a reduced Kimi-K3.1-Pro HF checkpoint with synthetic weights.

Writes a checkpoint that both Miles' raw-bridge Megatron loader and SGLang read as they read
the release: the release ``config.json`` cut to the first ``L`` layers (the same prefix
slice row 07 / #970 and row 40 use), every tensor name, dtype and shape of those layers as
the release's safetensors headers list them (``data/k31_tensor_template.json``, 896 routed
experts per MoE layer), the compressed-tensors ``mxfp4-pack-quantized`` routed experts packed
by Miles' own ``miles.utils.mxfp4.quantize_mxfp4``, and the release tokenizer files.

The weights are synthetic and deterministic: each tensor draws from a generator seeded by
SHA-256 of ``(seed, name)``. Norm weights are 1 and norm biases 0 (SGLang's dummy init leaves
every logprob at ``-log(vocab)``, see row 40), linear weights ``N(0, 1/fan_in)``, the
embedding ``N(0, 1)``. ``manifest.json`` records the SHA-256 of every tensor, so two
generations of the same fixture can be compared without reading the shards.

This is a fixture: no number produced on it says anything about the released model.

Usage (in the Miles image, one GPU)::

    python -m rl_engine.validation.kimi_k31.hf_fixture --layers 4 \\
        --tokenizer-dir <dir with tiktoken.model, tokenization_kimi.py, ...> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

TEMPLATE_PATH = Path(__file__).with_name("data") / "k31_tensor_template.json"
SCHEMA = "kimi-k31.hf-fixture.v1"
DEFAULT_SEED = 20261207
TOKENIZER_FILES = (
    "tiktoken.model",
    "tokenization_kimi.py",
    "encoding_k3.py",
    "tokenizer_config.json",
    "configuration_kimi_k3.py",
    "generation_config.json",
    "kimi_k3_processor.py",
    "kimi_k3_vision_processing.py",
    "media_utils.py",
    "preprocessor_config.json",
)
MXFP4_GROUP = 32
_DTYPES = {"BF16": "bfloat16", "F32": "float32", "U8": "uint8"}


def load_template() -> dict[str, Any]:
    return json.loads(TEMPLATE_PATH.read_text())


def fixture_config(layers: int) -> dict[str, Any]:
    """The release config cut to the first ``layers`` layers; quantization kept as released."""
    from rl_engine.models.kimi_k31.config import load_release_config_dict

    cfg = load_release_config_dict()
    text = cfg["text_config"]
    text["num_hidden_layers"] = layers
    dsa = text["dsa_config"]
    dsa["dsa_layers"] = [i for i in dsa["dsa_layers"] if i <= layers]
    lin = text["linear_attn_config"]
    lin["full_attn_layers"] = [i for i in lin["full_attn_layers"] if i <= layers]
    lin["kda_layers"] = [i for i in lin["kda_layers"] if i <= layers]
    return cfg


def layer_role(cfg: dict[str, Any], layer_idx: int) -> str:
    text = cfg["text_config"]
    attn = "dsa" if layer_idx + 1 in text["dsa_config"]["dsa_layers"] else "kda"
    mlp = "dense" if layer_idx < text["first_k_dense_replace"] else "moe"
    return f"{attn}_{mlp}"


def iter_tensor_specs(
    cfg: dict[str, Any], template: dict[str, Any] | None = None
) -> Iterator[tuple[str, str, list[int]]]:
    """``(name, dtype, shape)`` of every tensor of the reduced checkpoint, in file order."""
    template = template or load_template()
    experts = cfg["text_config"]["num_experts"]
    for name, meta in sorted(template["global"].items()):
        yield name, meta["dtype"], list(meta["shape"])
    for i in range(cfg["text_config"]["num_hidden_layers"]):
        role = template["roles"][layer_role(cfg, i)]
        for suffix, meta in sorted(role.items()):
            names = [suffix.format(e=e) for e in range(experts)] if "{e}" in suffix else [suffix]
            for s in names:
                yield f"language_model.model.layers.{i}.{s}", meta["dtype"], list(meta["shape"])
    for name, meta in sorted(template["vision"].items()):
        yield name, meta["dtype"], list(meta["shape"])


def shard_of(name: str) -> str:
    m = re.match(r"language_model\.model\.layers\.(\d+)\.", name)
    if m:
        return f"layer-{int(m.group(1)):03d}"
    if name.startswith(("vision_tower", "mm_projector")):
        return "vision"
    return "global"


def tensor_seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") >> 1


def init_kind(name: str, dtype: str) -> str:
    """How a tensor is initialised (pure function of its name; unit-tested)."""
    if dtype == "U8":
        return "mxfp4_packed" if name.endswith(".weight_packed") else "mxfp4_scale"
    leaf = name.rsplit(".", 2)
    if name.endswith("norm.bias") or name.endswith(".bias"):
        return "zeros"
    if re.search(r"(norm|layernorm|_norm)\.weight$", name) or name.endswith("o_norm.weight"):
        return "ones"
    if name.endswith(".A_log") or name.endswith(".dt_bias"):
        return "uniform_half"
    if name.endswith("e_score_correction_bias"):
        return "uniform_bias"
    if "conv1d" in leaf[-2]:
        return "conv"
    if name.endswith("embed_tokens.weight"):
        return "embedding"
    return "fan_in"


def _draw(name: str, dtype: str, shape: list[int], seed: int, device: str):
    import torch

    gen = torch.Generator(device=device).manual_seed(tensor_seed(seed, name))
    kind = init_kind(name, dtype)
    tdtype = getattr(torch, _DTYPES[dtype])
    if kind == "ones":
        return torch.ones(shape, dtype=tdtype, device=device)
    if kind == "zeros":
        return torch.zeros(shape, dtype=tdtype, device=device)
    if kind in ("uniform_half", "uniform_bias"):
        half = 0.5 if kind == "uniform_half" else 0.01
        x = torch.rand(shape, generator=gen, device=device, dtype=torch.float32)
        return ((x * 2 - 1) * half).to(tdtype)
    if kind == "conv":
        return (torch.randn(shape, generator=gen, device=device) * 0.5).to(tdtype)
    if kind == "embedding":
        return torch.randn(shape, generator=gen, device=device).to(tdtype)
    fan_in = shape[-1] if len(shape) > 1 else 1
    std = 1.0 / math.sqrt(fan_in) if len(shape) > 1 and shape[0] > 1 else 0.02
    return (torch.randn(shape, generator=gen, device=device) * std).to(tdtype)


def _draw_expert(packed_name: str, packed_shape: list[int], seed: int, device: str):
    """One routed-expert projection: BF16 ``N(0, 1/fan_in)``, packed by Miles' MXFP4 encoder."""
    import torch
    from miles.utils.mxfp4 import quantize_mxfp4

    out_f, in_f = packed_shape[0], packed_shape[1] * 2
    base = packed_name.removesuffix(".weight_packed") + ".weight"
    gen = torch.Generator(device=device).manual_seed(tensor_seed(seed, base))
    w = torch.randn((out_f, in_f), generator=gen, device=device) / math.sqrt(in_f)
    packed, scale = quantize_mxfp4(w.to(torch.bfloat16), group_size=MXFP4_GROUP)
    return packed, scale


def _sha(t) -> str:
    return hashlib.sha256(
        t.contiguous().view(-1).view(__import__("torch").uint8).cpu().numpy()
    ).hexdigest()


def generate(layers: int, out: Path, tokenizer_dir: Path | None, seed: int, device: str) -> dict:
    import torch
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    cfg = fixture_config(layers)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if tokenizer_dir is not None:
        for f in TOKENIZER_FILES:
            if (tokenizer_dir / f).is_file():
                shutil.copy2(tokenizer_dir / f, out / f)
    if not (out / "generation_config.json").exists():
        (out / "generation_config.json").write_text(
            json.dumps({"bos_token_id": cfg["bos_token_id"], "eos_token_id": cfg["eos_token_id"]})
        )

    specs: dict[str, list[tuple[str, str, list[int]]]] = {}
    for name, dtype, shape in iter_tensor_specs(cfg):
        specs.setdefault(shard_of(name), []).append((name, dtype, shape))
    weight_map: dict[str, str] = {}
    digests: dict[str, str] = {}
    total = 0
    t0 = time.time()
    order = sorted(specs)
    for k, shard in enumerate(order):
        fname = f"model-{k + 1:05d}-of-{len(order):05d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        pending_scale: dict[str, torch.Tensor] = {}
        for name, dtype, shape in specs[shard]:
            if name in pending_scale:
                t = pending_scale.pop(name)
            elif name.endswith(".weight_packed"):
                packed, scale = _draw_expert(name, shape, seed, device)
                scale_name = name.removesuffix("_packed") + "_scale"
                pending_scale[scale_name] = scale
                t = packed
            elif name.endswith(".weight_scale"):
                packed, scale = _draw_expert(
                    name.removesuffix("_scale") + "_packed",
                    [shape[0], shape[1] * MXFP4_GROUP // 2],
                    seed,
                    device,
                )
                t = scale
            else:
                t = _draw(name, dtype, shape, seed, device)
            if list(t.shape) != shape or str(t.dtype) != f"torch.{_DTYPES[dtype]}":
                raise RuntimeError(f"{name}: got {tuple(t.shape)} {t.dtype}, want {shape} {dtype}")
            digests[name] = _sha(t)
            tensors[name] = t.cpu()
            weight_map[name] = fname
            total += t.numel() * t.element_size()
        if pending_scale:
            raise RuntimeError(f"unpaired MXFP4 scales: {sorted(pending_scale)[:3]}")
        save_file(tensors, str(out / fname), metadata={"format": "pt"})
        del tensors
        print(
            json.dumps({"shard": fname, "role": shard, "s": round(time.time() - t0, 1)}), flush=True
        )
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1) + "\n"
    )
    keyset = hashlib.sha256("\n".join(sorted(weight_map)).encode()).hexdigest()
    weights = hashlib.sha256(
        "".join(f"{n}:{digests[n]}\n" for n in sorted(digests)).encode()
    ).hexdigest()
    manifest = {
        "schema": SCHEMA,
        "layers": layers,
        "seed": seed,
        "num_tensors": len(weight_map),
        "total_bytes": total,
        "keyset_sha256": keyset,
        "weights_sha256": weights,
        "roles": [layer_role(cfg, i) for i in range(layers)],
        "tensor_sha256": digests,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    (out / "fixture_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {k: v for k, v in manifest.items() if k != "tensor_sha256"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    print(json.dumps(generate(a.layers, a.out, a.tokenizer_dir, a.seed, a.device), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
