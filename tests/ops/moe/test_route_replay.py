# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import struct
from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import RouteRecord, record_routes, route, route_hash
from rl_engine.reference.packing.pack import NativePackOp

QWEN4 = MoERoutingContract(256, 8)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


def _logits(tokens, experts=256, *, seed=0, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    return (3 * torch.randn(tokens, experts, generator=gen)).to(device)


def _record(ids):
    tokens = ids.shape[0]
    return RouteRecord(0, ids, torch.tensor([0, tokens]), torch.tensor([7]), torch.arange(tokens))


def _replay(x, record, **overrides):
    layout = dict(
        seq_ids=record.seq_ids,
        cu_seqlens=record.cu_seqlens,
        token_positions=record.token_positions,
    )
    return route(x, QWEN4, record, **(layout | overrides))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(3))
def test_replaying_own_routes_preserves_weight_and_gradient_bits(device, seed):
    x = _logits(257, seed=seed, device=device).requires_grad_()
    d = _logits(257, 8, seed=seed + 100, device=device)
    weights, ids = route(x, QWEN4)
    (grad,) = torch.autograd.grad(weights, x, d)

    record = _record(ids)
    replay_w, replay_ids = _replay(x, record)
    (replay_grad,) = torch.autograd.grad(replay_w, x, d)
    assert torch.equal(replay_ids, ids)
    assert torch.equal(replay_w.view(torch.int32), weights.view(torch.int32))
    assert torch.equal(replay_grad.view(torch.int32), grad.view(torch.int32))

    perm = [3, 1, 7, 0, 5, 2, 6, 4]
    perm_w, _ = _replay(x, replace(record, ids=ids[:, perm]))
    (perm_grad,) = torch.autograd.grad(perm_w, x, d[:, perm])
    assert torch.equal(perm_grad.view(torch.int32), grad.view(torch.int32))


def test_replay_uses_trainer_logits_and_eschews_native_selection():
    x = _logits(9, seed=3).requires_grad_()
    own_ids = route(x, QWEN4)[1]
    recorded = (own_ids + 1) % QWEN4.num_experts
    weights, ids = _replay(x, _record(recorded))
    assert torch.equal(ids, recorded)
    upstream = _logits(9, 8, seed=4)
    (grad,) = torch.autograd.grad(weights, x, upstream)
    x64 = x.detach().double().requires_grad_()
    expected = x64.gather(1, recorded.long()).softmax(dim=1)
    (expected_grad,) = torch.autograd.grad(expected, x64, upstream.double())
    torch.testing.assert_close(weights.double(), expected, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(grad.double(), expected_grad, rtol=1e-5, atol=2e-7)


def test_replay_rejects_underflow_in_all_selected_probabilities():
    x = torch.full((1, 256), -200.0)
    x[0, 0] = 0.0
    record = _record(torch.arange(1, 9, dtype=torch.int32)[None, :])
    assert route(x, QWEN4)[0].isfinite().all()
    with pytest.raises(ValueError, match="probabilities sum to zero"):
        _replay(x, record)


def test_replay_accepts_different_physical_padding_for_the_same_tokens():
    logical = _logits(4, seed=20)
    _, ids = route(logical, QWEN4)
    dense_ids = torch.full((2, 3, 8), -1, dtype=torch.int32)
    dense_ids[:, 1:] = ids.reshape(2, 2, 8)
    seq_ids = torch.tensor([23, 12])
    rollout_pos = torch.tensor([[-1, 0, 2], [-1, 3, 4]])
    record = record_routes(
        dense_ids, rollout_pos >= 0, seq_ids, 7, QWEN4, token_positions=rollout_pos
    )

    dense_x = torch.zeros(2, 3, 256)
    dense_x[:, :2] = logical.reshape(2, 2, 256)
    trainer_pos = torch.tensor([[0, 2, -1], [3, 4, -1]])
    trainer_mask = trainer_pos >= 0
    packed, cu = NativePackOp()(dense_x, trainer_mask)
    weights, replay_ids = route(
        packed,
        QWEN4,
        record,
        seq_ids=seq_ids,
        cu_seqlens=cu,
        token_positions=trainer_pos[trainer_mask],
    )
    assert torch.equal(replay_ids, ids)
    assert torch.equal(weights.view(torch.int32), route(logical, QWEN4)[0].view(torch.int32))


@pytest.mark.parametrize(
    "override, field",
    [
        ({"seq_ids": torch.tensor([12, 23])}, "seq_ids"),
        ({"cu_seqlens": torch.tensor([0, 1, 4])}, "cu_seqlens"),
        ({"token_positions": torch.tensor([0, 2, 0, 1])}, "token_positions"),
        ({"token_positions": None}, "token_positions"),
        ({"token_positions": torch.tensor([0, 1, 0, 1], dtype=torch.int32)}, "token_positions"),
    ],
)
def test_replay_rejects_same_size_but_wrong_layout(override, field):
    x = _logits(4)
    ids = route(x, QWEN4)[1]
    record = RouteRecord(
        0,
        ids,
        torch.tensor([0, 2, 4]),
        torch.tensor([23, 12]),
        ids.new_tensor([0, 1, 0, 1], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match=field):
        _replay(x, record, **override)


@pytest.mark.parametrize("batch,width", [(0, 3), (2, 0), (2, 3)])
def test_records_and_replays_empty_packing(batch, width):
    dense_ids = torch.full((batch, width, 8), -1, dtype=torch.int32)
    mask = torch.zeros(batch, width, dtype=torch.bool)
    pos = torch.full((batch, width), -1, dtype=torch.int64)
    record = record_routes(dense_ids, mask, torch.arange(batch), 0, QWEN4, token_positions=pos)
    logits = torch.empty(0, 256, requires_grad=True)
    weights, ids = _replay(logits, record)
    assert weights.shape == ids.shape == (0, 8)
    assert torch.autograd.grad(weights.sum(), logits)[0].shape == (0, 256)


def test_record_rejects_non_increasing_positions_and_invalid_active_ids():
    ids = torch.arange(8, dtype=torch.int32).expand(1, 2, 8).clone()
    mask = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="must increase"):
        record_routes(
            ids, mask, torch.tensor([0]), 0, QWEN4, token_positions=torch.tensor([[1, 1]])
        )
    ids[0, 1, 0] = -1
    with pytest.raises(ValueError, match="ids must lie"):
        record_routes(
            ids, mask, torch.tensor([0]), 0, QWEN4, token_positions=torch.tensor([[0, 1]])
        )


def test_route_hash_frames_variable_length_fields():
    record = RouteRecord(
        3,
        torch.tensor([[3, 1], [2, 0]], dtype=torch.int32),
        torch.tensor([0, 2]),
        torch.tensor([7]),
        torch.tensor([5, 7]),
    )
    header = b"moe-route-v1|layer=3|E=4|k=2|B=1|T=2|"
    payload = struct.pack("<5q4i", 7, 0, 2, 5, 7, 1, 3, 0, 2)
    expected = hashlib.sha256(header + payload).hexdigest()
    assert route_hash(record, MoERoutingContract(4, 2)) == expected


def test_route_hash_compares_expert_sets_and_token_identity():
    ids = route(_logits(12), QWEN4)[1]
    record = _record(ids)
    digest = route_hash(record, QWEN4)
    assert route_hash(replace(record, ids=ids.flip(1)), QWEN4) == digest
    for changed in (
        replace(record, ids=(ids + 1) % QWEN4.num_experts),
        replace(record, layer=4),
        replace(record, cu_seqlens=torch.tensor([0, 5, 12]), seq_ids=torch.tensor([0, 1])),
        replace(record, seq_ids=torch.tensor([9])),
        replace(record, token_positions=record.token_positions + 1),
    ):
        assert route_hash(changed, QWEN4) != digest
