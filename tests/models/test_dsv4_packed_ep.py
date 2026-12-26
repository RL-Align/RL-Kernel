# SPDX-License-Identifier: Apache-2.0
"""Replay every equal split on CPU, including padding, without requiring a process group."""

import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan
from rl_engine.models.deepseek_v4 import moe


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("width,rank", [(32, 0), (128, 3), (4096, 16)])
@pytest.mark.parametrize("case", ["mixed", "hot", "empty"])
def test_static_dispatch(monkeypatch, world, width, rank, case):
    monkeypatch.setattr(moe.dist, "get_world_size", lambda group: world)
    gen = torch.Generator().manual_seed(1106)
    inputs = []
    capacity = 0 if case == "empty" else 12
    for source in range(world):
        n = 0 if not capacity or source % 3 == 1 else 2
        ids = torch.randint(32, (n, 6), generator=gen)
        if case == "hot":
            ids.zero_()
        plan = build_plan(ids, 32)

        def raw(cols, n=n):
            return torch.randint(256, (n * 6, cols), dtype=torch.uint8, generator=gen)

        rows = moe._Rows(
            raw(width), raw(width // 32), raw(4).view(torch.float32).flatten(), plan.expert_offsets
        )
        inputs.append((rows, plan, raw(rank * 2).view(torch.bfloat16) if rank else None))

    def run(packed):
        sends = [[] for _ in range(world)]

        def simulate(src, record):
            count = 0

            def exchange(out, t, group):
                nonlocal count
                if record:
                    sends[src].append(t.clone())
                    out.zero_()
                else:
                    for sender in range(world):
                        piece = (
                            sends[sender][count].view(world, -1)[src] if t.numel() else t.flatten()
                        )
                        out.view(-1)[sender * piece.numel() : (sender + 1) * piece.numel()].copy_(
                            piece
                        )
                count += 1

            monkeypatch.setattr(moe.dist, "all_to_all_single", exchange)
            rows, plan, h = inputs[src]
            got, ex = moe.ep_dispatch_static(
                rows, plan, None, capacity, packed=packed, u1=h if packed else None
            )
            u = ex.u1_local if packed or not rank else moe.ep_send(h, ex, None)
            assert count == (1 if packed else 4 + bool(rank))
            return [got.codes, got.scales, got.p_s, got.offsets, ex.local_perm, ex.slot] + (
                [u] if rank else []
            )

        for src in range(world):
            simulate(src, True)
        return [simulate(src, False) for src in range(world)]

    for ref, actual in zip(run(False), run(True), strict=True):
        for a, b in zip(ref, actual, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype and b.is_contiguous()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_overflow(monkeypatch):
    monkeypatch.setattr(moe.dist, "get_world_size", lambda group: 2)
    plan = build_plan(torch.zeros(1, 6, dtype=torch.long), 8)
    with pytest.raises(ValueError, match="exceed"):
        moe.ep_dispatch_static(
            moe._Rows(torch.empty(6, 32), None, None, None), plan, None, 5, packed=True
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_inline_gather(monkeypatch, device):
    if device == "cuda":
        pytest.importorskip("triton")
    monkeypatch.setattr(moe.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(moe.dist, "all_to_all_single", lambda dst, src, group: dst.copy_(src))
    ids = torch.tensor([[7, 6, 5, 4, 3, 2], [1, 0, 5, 4, 6, 3]], device=device)
    plan = build_plan(ids, 8)
    rows = moe._Rows(
        torch.zeros(12, 32, dtype=torch.uint8, device=device),
        torch.zeros(12, 1, dtype=torch.uint8, device=device),
        torch.ones(12, device=device),
        plan.expert_offsets,
    )
    h = torch.arange(6, dtype=torch.bfloat16, device=device).view(2, 3)
    _, ex = moe.ep_dispatch_static(rows, plan, None, 14, packed=True, u1=h, token=plan.token)
    assert torch.equal(ex.u1_local[:12], h.index_select(0, plan.token))
    assert not ex.u1_local[12:].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("capacity", [6, 12, 24, 48, 96, 192, 384])
def test_decode_metadata(capacity):
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.packed_ep import decode_permutation, decode_slots

    gen = torch.Generator().manual_seed(1106)
    for step in range(35):
        # Include repeated boundaries, zero active ranks, hot experts and all peers full.
        counts = torch.zeros(8, 32, dtype=torch.int32)
        expected_slots = []
        arrivals = []
        for peer in range(8):
            n = (
                (0, capacity if peer == 7 else 0, capacity)[step]
                if step < 3
                else (step * 53 + peer * 23) % (capacity + 1)
            )
            ids = [31] * n if step < 3 else sorted(torch.randint(32, (n,), generator=gen).tolist())
            counts[peer] = torch.bincount(torch.tensor(ids, dtype=torch.long), minlength=32)
            expected_slots.extend(range(peer * capacity, peer * capacity + n))
            arrivals.extend(ids + [32] * (capacity - n))

        offsets = torch.nn.functional.pad(counts.flatten().cumsum(0, dtype=torch.int32), (1, 0))
        got = decode_slots(offsets.cuda(), len(expected_slots), capacity)
        assert got.tolist() == expected_slots
        header = torch.empty(
            8, ((32 + capacity * 1065 + 3) // 4) * 4, dtype=torch.int32, device="cuda"
        )[:, :32]
        header.copy_(counts)
        ends, perm = decode_permutation(header, capacity)
        assert ends.tolist() == [0, *counts.sum(0).cumsum(0).tolist()]
        assert perm.tolist() == sorted(range(8 * capacity), key=arrivals.__getitem__)


@pytest.mark.parametrize("rank", [None, 16, 32])
def test_packed_layout_locked(rank):
    from types import SimpleNamespace as Obj

    from rl_engine.models.deepseek_v4.moe import validate_packed_adapters

    def adapter(r):
        return None if r is None else Obj(fc1=Obj(rank=r))

    blocks = [Obj(ep_packed=True, ep_fc1_rank=r) for r in (16, rank)]
    valid = [({}, adapter(r)) for r in (16, rank)]
    validate_packed_adapters(blocks, valid)
    with pytest.raises(ValueError, match="layer count"):
        validate_packed_adapters(blocks, valid[:1])
    for other in (None, 16, 32):
        if other != rank:
            with pytest.raises(ValueError, match="FC1"):
                validate_packed_adapters(blocks, [valid[0], ({}, adapter(other))])
    validate_packed_adapters([Obj(ep_packed=False)], [({}, None)])
