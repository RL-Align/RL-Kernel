# SPDX-License-Identifier: Apache-2.0
"""CPU readback tests with live parameters, independent replicas and two EP blocks."""

from hashlib import sha256

import pytest
import torch
from torch import nn

from rl_engine.models.qwen4 import checkpoint as ck
from rl_engine.models.qwen4.readback import (
    capture_actor_rank,
    capture_rollout_tp1,
    merge_actor_ranks,
)

REVISION = ck.REVISIONS["huggingface"]
LAYERS = "model.language_model.layers."
EXPERT = LAYERS + "0.mlp.experts."
EMBED = LAYERS + "1.ple.ple_embedding."
TABLE = EMBED + "ngram_embedding.shard_0.weight"
BUFFER = EMBED + "layer_multipliers"


def _register(model, name, value):
    *path, leaf = name.split(".")
    for part in path:
        if not hasattr(model, part):
            model.add_module(part, nn.Module())
        model = getattr(model, part)
    if isinstance(value, nn.Parameter):
        model.register_parameter(leaf, value)
    else:
        model.register_buffer(leaf, value)


@pytest.fixture
def actor(monkeypatch):
    monkeypatch.setattr(ck, "OFFICIAL_FINGERPRINT", dict(ck.OFFICIAL_FINGERPRINT, num_experts=4))
    monkeypatch.setattr(ck, "_ROWS", 3)
    monkeypatch.setattr(ck, "_PADDED_ROWS", 4)
    monkeypatch.setattr(ck, "_WIDTH", 2)
    model = nn.Module()
    table = torch.arange(8).reshape(4, 2).bfloat16()
    _register(model, TABLE, nn.Parameter(table, requires_grad=False))
    _register(model, BUFFER, torch.arange(3))
    model.register_buffer("scratch", torch.zeros(2), persistent=False)
    return model


@pytest.fixture
def reports(actor):
    reports = []
    for rank, block in enumerate(torch.arange(48).reshape(4, 4, 3).bfloat16().chunk(2)):
        _register(actor, EXPERT + "gate_up_proj", nn.Parameter(block))
        reports.append(capture_actor_rank(actor, revision=REVISION, ep_rank=rank, ep_size=2))
    return reports


def merge(reports):
    return merge_actor_ranks(reports, revision=REVISION, ep_size=2)


def test_merge_experts_and_live_replicas(reports):
    actual = merge(reversed(reports))
    assert actual == merge(reports)
    assert actual["role"] == "actor" and actual["revision"] == REVISION
    tensors = actual["tensors"]
    assert len(tensors) == 10 and "scratch" not in tensors
    assert tensors[TABLE]["shape"] == [3, 2]
    assert tensors[BUFFER]["dtype"] == "torch.int64"
    for expert, matrix in enumerate(torch.arange(48).reshape(4, 4, 3).bfloat16()):
        for proj, rows in (("gate", matrix[:2]), ("up", matrix[2:])):
            digest = sha256(rows.view(torch.uint8).numpy().tobytes()).hexdigest()
            assert tensors[f"{EXPERT}{expert}.{proj}_proj.weight"]["sha256"] == digest


def test_require_one_report_per_ep_rank(reports):
    with pytest.raises(ValueError, match="duplicate rank"):
        merge([reports[0], reports[0]])
    with pytest.raises(ValueError, match="missing actor EP ranks"):
        merge(reports[1:])
    with pytest.raises(ValueError, match="does not own"):
        merge([dict(reports[1], ep_rank=0), dict(reports[0], ep_rank=1)])
    with pytest.raises(ValueError, match="source or revision"):
        merge([reports[0], dict(reports[1], revision="stale")])


def test_missing_or_stale_replica(actor, reports):
    actor.get_parameter(TABLE).view(torch.int16)[2, 1] ^= 1
    stale = capture_actor_rank(actor, revision=REVISION, ep_rank=1, ep_size=2)
    with pytest.raises(ValueError, match="divergent replica .*shard_0"):
        merge([reports[0], stale])
    del reports[1]["tensors"][BUFFER]
    with pytest.raises(ValueError, match="missing or divergent replica .*layer_multipliers"):
        merge(reports)


def test_actor_requires_freeze_and_rank_local_experts(actor):
    actor.get_parameter(TABLE).requires_grad_(True)
    with pytest.raises(ValueError, match="trainable"):
        capture_actor_rank(actor, revision=REVISION, ep_rank=0, ep_size=2)
    actor.get_parameter(TABLE).requires_grad_(False)
    _register(actor, EXPERT + "gate_up_proj", nn.Parameter(torch.ones(4, 4, 3).bfloat16()))
    with pytest.raises(ValueError, match="expected 2 local experts"):
        capture_actor_rank(actor, revision=REVISION, ep_rank=0, ep_size=2)


def test_rollout_reads_destination_after_copy():
    model = nn.Module()
    source = torch.arange(32).bfloat16()
    target = nn.Parameter(source.clone(), requires_grad=False)
    name = "language_model.model.layers.0.linear_attn.A_log"
    _register(model, name, target)
    key = BUFFER.replace("model.language_model.", "language_model.model.")
    _register(model, key, torch.arange(3))
    with pytest.raises(ValueError, match="Triton"):
        capture_rollout_tp1(model, revision=REVISION, moe_backend="auto")

    def read():
        return capture_rollout_tp1(model, revision=REVISION, moe_backend="triton")["tensors"]

    before = read()
    source.zero_()
    assert BUFFER in before and read() == before
    target.view(torch.int16)[0] ^= 1
    assert read() != before
    _register(model, name, nn.Parameter(target.float(), requires_grad=False))
    with pytest.raises(ValueError, match="A_log .*bfloat16.*float32"):
        read()
