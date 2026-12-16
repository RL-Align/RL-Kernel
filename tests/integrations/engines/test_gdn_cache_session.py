# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.gdn_state import CacheIdentity
from rl_engine.integrations.engines.rollout.vllm.gdn_cache import EagerGDNCacheAdapter
from rl_engine.integrations.engines.rollout.vllm.gdn_session import GDNCacheSession
from rl_engine.reference.linear_attn.state_lifecycle import GDNStateLifecycle

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    ),
]


def make_session(device, layout, dtype):
    contract = GDNContract(1, 2, 3, 2, scale=3**-0.5)
    identity = CacheIdentity(0, "weights-v1", "text/tp1")
    r = torch.full((4, 2, 2, 3), -7, dtype=dtype, device=device)
    shape = (4, 3, 10) if layout == "SD" else (4, 10, 3)
    c = torch.full(shape, -9, dtype=torch.bfloat16, device=device)
    adapter = EagerGDNCacheAdapter(r, c, contract=contract, conv_layout=layout)
    return GDNCacheSession(adapter, identity), GDNStateLifecycle(
        contract, identity, slots=4, state_dtype=dtype
    )


def assert_snapshot(actual, expected):
    assert actual.identity == expected.identity
    assert actual.contract == expected.contract
    assert actual.tokens == expected.tokens
    for a, b in (
        (actual.recurrent, expected.recurrent),
        (actual.convolution, expected.convolution),
    ):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.cpu().contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_session_matches_reference_through_fork_release_and_reuse(device, layout, dtype):
    session, oracle = make_session(device, layout, dtype)
    live, golden = session.acquire("first", 1), oracle.acquire("first", 1)
    assert_snapshot(session.read(live), oracle.read(golden))
    r = torch.arange(12).reshape(2, 2, 3).to(dtype)
    c = torch.arange(30).reshape(10, 3).bfloat16()
    for pool, lease, target in ((session, live, device), (oracle, golden, "cpu")):
        pool.advance(
            lease, start=0, tokens=(1, 2), recurrent=r.to(target), convolution=c.to(target)
        )
    snapshot, expected = session.read(live), oracle.read(golden)
    assert_snapshot(snapshot, expected)
    fork, golden_fork = session.acquire("fork", 3), oracle.acquire("fork", 3)
    session.restore(fork, snapshot, prefix=(1, 2))
    oracle.restore(golden_fork, expected, prefix=(1, 2))
    session.release(live)
    oracle.release(golden)
    reused, golden_reused = session.acquire("first", 1), oracle.acquire("first", 1)
    assert_snapshot(session.read(reused), oracle.read(golden_reused))
    assert_snapshot(session.read(fork), oracle.read(golden_fork))
    with pytest.raises(ValueError, match="stale"):
        session.read(live)
    snapshot.recurrent.zero_()
    snapshot.convolution.zero_()
    assert_snapshot(session.read(fork), oracle.read(golden_fork))
    assert bool((session.adapter.recurrent[0] == -7).all())
    assert bool((session.adapter.convolution[0] == -9).all())


@pytest.mark.parametrize("device", DEVICES)
def test_identity_transition_rejects_old_snapshot_and_requires_quiescence(device):
    session, _ = make_session(device, "SD", torch.float32)
    old = session.acquire("old", 1)
    snapshot = session.read(old)
    next_identity = replace(session.identity, weight_version="weights-v2")
    with pytest.raises(ValueError, match="active"):
        session.change_identity(next_identity)
    session.release(old)
    session.change_identity(next_identity)
    fresh = session.acquire("fresh", 1)
    with pytest.raises(ValueError, match="identity"):
        session.restore(fresh, snapshot, prefix=())
    assert not bool(session.read(fresh).recurrent.any())
    assert not bool(session.read(fresh).convolution.any())
    with pytest.raises(ValueError, match="stale"):
        session.release(old)


@pytest.mark.parametrize("device", DEVICES)
def test_validation_errors_preserve_state_and_tokens(device):
    session, _ = make_session(device, "DS", torch.bfloat16)
    lease = session.acquire("first", 1)
    before = session.read(lease)
    for request, slot in (("other", 1), ("first", 2), ("null", 0)):
        with pytest.raises(ValueError):
            session.acquire(request, slot)
    with pytest.raises(ValueError):
        session.advance(
            lease,
            start=0,
            tokens=(1,),
            recurrent=before.recurrent + 1,
            convolution=before.convolution.float(),
        )
    with pytest.raises(ValueError, match="prefix length"):
        session.advance(
            lease, start=1, tokens=(1,), recurrent=before.recurrent, convolution=before.convolution
        )
    with pytest.raises(ValueError, match="prefix"):
        session.restore(lease, before, prefix=(1,))
    other, _ = make_session(device, "DS", torch.bfloat16)
    other.acquire("first", 1)
    with pytest.raises(ValueError, match="foreign"):
        other.read(lease)
    after = session.read(lease)
    expected = replace(
        before, recurrent=before.recurrent.cpu(), convolution=before.convolution.cpu()
    )
    assert_snapshot(after, expected)
