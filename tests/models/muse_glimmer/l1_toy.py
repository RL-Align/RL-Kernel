# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared toy-checkpoint helpers for the L1 model tests."""

from __future__ import annotations

import torch

from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights
from rl_engine.models.muse_glimmer.paged import MuseStepKV
from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION, SLIDING_ATTENTION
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


def vllm_style_groups(layer_types, sliding_groups=3):
    """vLLM's hybrid grouping: one full group, sliding layers split ``sliding[j::3]``."""
    groups, j = [], 0
    for kind in layer_types:
        if kind == FULL_ATTENTION:
            groups.append("full")
        else:
            groups.append(f"sliding{j % sliding_groups}")
            j += 1
    return tuple(groups)


def regroup_step(step, groups, perms):
    """The pool's per-kind step as per-group tables over each group's own page placement."""
    tables, slots, origin = {}, {}, {}
    for group in set(groups):
        kind = step.layer_types[groups.index(group)]
        perm = perms[group].to(step.tables[kind].device)
        tables[group] = perm[step.tables[kind].long()].int()
        s = step.slots[kind]
        slots[group] = perm[s // 16] * 16 + s % 16
        if kind == SLIDING_ATTENTION:
            origin[group] = step.kv_origin[kind]
    return MuseStepKV(
        step.layer_types, step.k_caches, step.v_caches, tables, slots, origin, layer_groups=groups
    )
