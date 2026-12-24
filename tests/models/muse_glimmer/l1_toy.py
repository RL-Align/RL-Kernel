# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared toy-checkpoint helpers for the L1 model tests."""

from __future__ import annotations

import torch

from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights
from tools.weights.make_museglimmer_toy_checkpoint import make_toy_checkpoint


def toy_model(
    root, *, backend="reference", device="cpu", rope_length=8192, logprob_backend=None, **dims
):
    make_toy_checkpoint(root, **dims)
    variant = dims.get("variant", "1.0")
    weights = MuseWeights.from_checkpoint(root, variant, fixture=True, device=device)
    return MuseModel(
        weights, backend=backend, rope_length=rope_length, logprob_backend=logprob_backend
    )


def tokens(n, vocab, seed):
    return torch.randint(0, vocab, (n,), generator=torch.Generator().manual_seed(seed))


def run_chunks(model, pool, seq_ids, ids, chunks):
    """Feed ``chunks`` (a list of {seq_id: q_len} steps); return each sequence's hidden rows."""
    out = {s: [] for s in seq_ids}
    for step in chunks:
        names = list(step)
        starts = [pool.length(s) for s in names]
        layout, kv = pool.prepare(names, [step[s] for s in names])
        dev = layout.positions.device
        feed = torch.cat([ids[s][a : a + step[s]] for s, a in zip(names, starts)]).to(dev)
        hidden = model.forward_paged(feed, layout, kv)
        offsets = layout.cu_seqlens.tolist()
        for i, s in enumerate(names):
            out[s].append(hidden[offsets[i] : offsets[i + 1]])
    return {s: torch.cat(rows) for s, rows in out.items()}
