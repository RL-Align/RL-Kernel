# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Write a tiny random Muse Glimmer checkpoint for CPU and single-GPU tests.

Real tensor names, the 3 sliding + 1 full layer schedule and every pinned non-dimension
config value of the chosen variant; only the widths, head counts, vocabulary and layer count
shrink. The strict loader accepts it only with ``fixture=True`` and labels it ``toy fixture,
not Muse Glimmer weights``. The strict F3/F4 kernels need 32 query and 2 KV heads, so GPU
tests use ``--heads 32``; the reference backend accepts any GQA grouping::

    python tools/weights/make_museglimmer_toy_checkpoint.py OUT --variant 1.5 --layers 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from rl_engine.models.muse_glimmer.loader import TOY_FIXTURE, TOY_NOTE
from rl_engine.models.muse_glimmer.workload import (
    FULL_ATTENTION,
    VARIANTS,
    expected_layer_types,
    load_manifest,
    text_weight_schema,
)
from tools.weights.muse_glimmer_layer_cut import write_derived_checkpoint


def toy_text_config(
    variant: str,
    *,
    layers: int = 8,
    hidden: int = 128,
    intermediate: int = 256,
    heads: int = 4,
    kv_heads: int = 2,
    vocab: int = 512,
) -> dict:
    manifest = load_manifest(variant=variant)
    text = dict(manifest.text_config)
    types = expected_layer_types(layers)
    theta = float(text["rope_parameters"]["rope_theta"])
    text.update(
        num_hidden_layers=layers,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        vocab_size=vocab,
        layer_types=types,
        layer_rope_theta=[0 if t == FULL_ATTENTION else theta for t in types],
    )
    return text


def toy_tensors(text: dict, *, seed: int = 0) -> dict[str, torch.Tensor]:
    """``N(0, 1/in)`` projections, small decoder-norm offsets (``1 + w``), a final-norm gain
    near 1 and an LM head wide enough for a spread of log-probabilities."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, shape in text_weight_schema(text).items():
        t = torch.randn(shape, generator=g)
        if name.endswith("language_model.norm.weight"):
            t = 1.0 + 0.1 * t
        elif len(shape) == 1:
            t = 0.1 * t
        elif name == "lm_head.weight":
            t = t * 8.0 * shape[1] ** -0.5
        elif not name.endswith("embed_tokens.weight"):
            t = t * shape[1] ** -0.5
        tensors[name] = t.bfloat16()
    return tensors


def make_toy_checkpoint(out: str | Path, *, variant: str = "1.0", seed: int = 0, **dims) -> Path:
    manifest = load_manifest(variant=variant)
    text = toy_text_config(variant, **dims)
    config = {
        "architectures": [manifest.model_identity["architecture"]],
        "model_type": manifest.model_identity["model_type"],
        "text_config": text,
    }
    provenance = {
        "kind": TOY_FIXTURE,
        "variant": manifest.variant.name,
        "layers": text["num_hidden_layers"],
        "note": TOY_NOTE,
        "seed": seed,
    }
    return write_derived_checkpoint(out, config, toy_tensors(text, seed=seed), provenance)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--variant", default="1.0", choices=sorted(VARIANTS))
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    root = make_toy_checkpoint(
        args.out,
        variant=args.variant,
        seed=args.seed,
        layers=args.layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        heads=args.heads,
        kv_heads=args.kv_heads,
        vocab=args.vocab,
    )
    print(f"wrote {root}: {TOY_NOTE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
