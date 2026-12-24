# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Real-weight L1 checks for the H100 box: set MUSE_GLIMMER_30B_PATH and/or
MUSE_GLIMMER_1_5_30B_PATH to the pinned snapshots (SM90 for the CUDA LM head).

A layer cut of the real checkpoint runs train == chunked prefill == decode bitwise on the
strict CUDA kernels; the layer-cut tool round-trips and is labelled not for closeout."""

from __future__ import annotations

import json
import os

import pytest
import torch

from rl_engine.models.muse_glimmer.loader import PROVENANCE_FILE
from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from tests.models.muse_glimmer.l1_toy import run_chunks, tokens

SNAPSHOTS = {"1.0": "MUSE_GLIMMER_30B_PATH", "1.5": "MUSE_GLIMMER_1_5_30B_PATH"}
LAYERS = 4


def _snapshot(variant):
    path = os.environ.get(SNAPSHOTS[variant])
    if not path:
        pytest.skip(f"set {SNAPSHOTS[variant]} to the pinned snapshot")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires an SM90 GPU")
    return path


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_real_layer_cut_train_equals_paged(variant):
    path = _snapshot(variant)
    weights = MuseWeights.from_checkpoint(path, variant, layers=LAYERS, device="cuda")
    assert weights.provenance["note"] == f"layer cut {LAYERS}, not for closeout"
    assert not weights.closeout_eligible
    model = MuseModel(weights, backend="cuda")
    n = 4700
    ids = tokens(n, weights.config.vocab, seed=1)
    with torch.no_grad():
        layout = MuseStepLayout.from_lens([n], device="cuda")
        train = model.forward_train(ids.cuda(), layout)
        want = model.selected_logprob(train[:-1], ids[1:].cuda())
    pool = model.new_kv_pool({"sliding_attention": 400, "full_attention": 400})
    pool.add("a")
    chunks = [512, 1000, 600, 455, 1, 1, 1, 30, 2100]
    got = run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
    assert torch.equal(got, train)
    assert torch.equal(model.selected_logprob(got[:-1], ids[1:].cuda()), want)


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_layer_cut_tool_round_trip(variant, tmp_path):
    from tools.weights.muse_glimmer_layer_cut import cut_checkpoint

    path = _snapshot(variant)
    cut = cut_checkpoint(path, tmp_path / "cut", layers=LAYERS, variant=variant)
    record = json.loads((cut / PROVENANCE_FILE).read_text())
    assert record["kind"] == "layer_cut" and record["note"] == "layer cut 4, not for closeout"
    a = MuseWeights.from_checkpoint(cut, variant)
    b = MuseWeights.from_checkpoint(path, variant, layers=LAYERS)
    assert a.provenance["note"] == b.provenance["note"]
    assert torch.equal(a.lm_head, b.lm_head)
    assert all(torch.equal(x.o_proj, y.o_proj) for x, y in zip(a.layers, b.layers))
