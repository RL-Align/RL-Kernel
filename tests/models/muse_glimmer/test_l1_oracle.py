# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The L1 model against an independent FP64 forward (``l1_oracle``) written from each variant's
frozen semantics: composition errors that train and rollout would share (a swapped norm,
gate/up, residual, eps, head multiplier or RoPE layer) fail here, not in the bitwise tests.

The toy weights make every such error visible: decoder-norm gains far from 1, embedding rows
whose mean square is near ``rms_norm_eps``, and tiny o and down projections, whose post norms
then see mean squares near ``post_norm_eps``. The bounds sit above the BF16 rounding of the
reference backend (measured mean row error about 1 to 2 % per layer, 5 % end to end).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.muse_glimmer.model import (
    TP1,
    MuseConfig,
    MuseModel,
    MuseWeights,
    decoder_layer,
    embed,
)
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.models.muse_glimmer.workload import VARIANTS, load_manifest
from tests.models.muse_glimmer.l1_oracle import PREFIX, MuseOracle
from tools.weights.make_museglimmer_toy_checkpoint import toy_tensors, toy_text_config

LAYERS = 4
VOCAB = 512
TINY = torch.arange(0, VOCAB, 8)  # embedding rows scaled to mean square ~1e-10
LENS = [2300, 257, 1]  # one sequence past the 2048 window


def _toy_state(variant):
    text = toy_text_config(variant, layers=LAYERS, vocab=VOCAB)
    state = toy_tensors(text, seed=7)
    g = torch.Generator().manual_seed(11)
    for name, t in state.items():
        if name.endswith("layernorm.weight"):
            state[name] = (0.5 * torch.randn(t.shape, generator=g)).bfloat16()
    emb = state[PREFIX + "embed_tokens.weight"].float()
    emb[TINY] *= 1e-5
    state[PREFIX + "embed_tokens.weight"] = emb.bfloat16()
    for name in (
        "layers.1.self_attn.o_proj.weight",
        "layers.2.mlp.down_proj.weight",
        "layers.3.mlp.down_proj.weight",  # the last layer's unfused post norm
    ):
        state[PREFIX + name] = (state[PREFIX + name].float() * 1e-4).bfloat16()
    return text, state


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def case(request):
    variant = request.param
    text, state = _toy_state(variant)
    weights = MuseWeights.from_getter(state, MuseConfig.from_text_config(text, variant))
    model = MuseModel(weights, backend="reference", rope_length=4096)
    oracle = MuseOracle(state, text, load_manifest(variant=variant).raw["frozen_semantics"])
    ids = torch.randint(0, VOCAB, (sum(LENS),), generator=torch.Generator().manual_seed(3))
    ids[::5] = TINY[torch.arange(0, ids.numel(), 5) % TINY.numel()]
    return model, oracle, ids


def _rel(got, want):
    """Mean and max over rows of the relative L2 error."""
    err = (got.double() - want).norm(dim=-1) / want.norm(dim=-1)
    return float(err.mean()), float(err.max())


def test_each_layer_matches_the_oracle(case):
    """Teacher forced: layer i of the oracle starts from the model's own layer i input."""
    model, oracle, ids = case
    layout = MuseStepLayout.from_lens(LENS)
    tiny = torch.isin(ids, TINY)
    with torch.no_grad():
        x = embed(model.weights, ids)
        mean, worst = _rel(x.residual, oracle.embed(ids))
        assert mean < 4e-3 and worst < 1e-2, ("embedding", mean, worst)
        for i, w_i in enumerate(model.weights.layers):
            y = decoder_layer(w_i, x, layout, TP1, kernels=model.kernels)
            want = oracle.layer(i, x.residual, LENS)
            mean, worst = _rel(y.residual, want)
            tiny_mean, _ = _rel(y.residual[tiny], want[tiny])
            assert mean < 0.04 and worst < 0.15 and tiny_mean < 0.04, (i, mean, worst, tiny_mean)
            x = y


def test_hidden_and_logprob_match_the_oracle(case):
    model, oracle, ids = case
    layout = MuseStepLayout.from_lens(LENS)
    targets = torch.roll(ids, -1)
    with torch.no_grad():
        hidden = model.forward_train(ids, layout)
        got = model.selected_logprob(hidden, targets).double()
    want = oracle.hidden(ids, LENS)
    mean, worst = _rel(hidden, want)
    assert mean < 0.1 and worst < 0.3, (mean, worst)
    err = (got - oracle.selected_logprob(want, targets)).abs()
    assert float(err.mean()) < 0.12 and float(err.max()) < 1.0, (err.mean(), err.max())
