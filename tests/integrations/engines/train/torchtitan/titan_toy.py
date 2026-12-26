# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Toy-checkpoint helpers for the strict TorchTitan Muse package tests (CPU, reference backend)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchtitan")

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.standalone import (  # noqa: E402
    HF_LORA_TARGETS,
    build_model,
)
from tools.weights.make_museglimmer_toy_checkpoint import make_toy_checkpoint  # noqa: E402

DIMS = dict(layers=4, hidden=128, intermediate=256, heads=4, kv_heads=2, vocab=512)


def toy_root(tmp_path_factory, name="toy"):
    root = tmp_path_factory.mktemp(name)
    make_toy_checkpoint(root, **DIMS)
    return root


def titan(root, *, lora=None, targets=HF_LORA_TARGETS, seq_len=1024):
    return build_model(root, device="cpu", seq_len=seq_len, lora=lora, targets=targets, fixture=True)


def packed(lens, vocab, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (sum(lens),), generator=g)
    pos = torch.cat([torch.arange(n) for n in lens])
    return ids, pos
