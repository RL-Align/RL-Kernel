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


@pytest.fixture
def cpu_packed_ep(monkeypatch):
    """Load the Python kernel bodies privately without requiring a Triton installation."""
    import importlib.util
    import sys
    from types import SimpleNamespace

    spec = importlib.util.find_spec("rl_engine.backends.shared.triton.packed_ep")
    module = importlib.util.module_from_spec(spec)
    tl = SimpleNamespace(constexpr=int, int64=torch.int64)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "triton", SimpleNamespace(jit=lambda fn: fn, language=tl))
        patch.setitem(sys.modules, "triton.language", tl)
        spec.loader.exec_module(module)
    return module


def test_zero_capacity(cpu_packed_ep):
    # No kernel can launch here, including on a rank with no rows to send.
    ep = cpu_packed_ep
    counts = torch.zeros(8, 32, dtype=torch.int32)
    offsets, perm = ep.decode_permutation(counts, 0)
    assert offsets.dtype == counts.dtype and offsets.tolist() == [0] * 33
    assert perm.dtype == torch.int64 and perm.shape == (0,)
    slots = ep.decode_slots(counts.new_zeros(257), 0, 0)
    assert slots.dtype == torch.int64 and slots.shape == (0,)
    packet = torch.zeros(8, 128, dtype=torch.uint8)
    fields = (packet.new_empty(1, 32), packet.new_empty(1, 1), torch.ones(1))
    ep.transfer(tuple(t[:0] for t in fields), slots, packet, 0, 128, pack=True)
    with pytest.raises(ValueError, match="capacity"):
        ep.decode_slots(counts.new_zeros(257), 1, 0)
    with pytest.raises(ValueError, match="capacity"):
        ep.transfer(fields, torch.tensor([0]), packet, 0, 128, pack=True)


def test_int32_slot_wide_packet_offset(cpu_packed_ep):
    # Evaluate one program's address arithmetic with torch scalars instead of allocating GiBs.
    ep = cpu_packed_ep
    capacity = 1 << 20
    stride = 128 + capacity * (1024 + 32 + 4)
    ep.tl.program_id = lambda axis: torch.tensor(0)
    ep.tl.load = lambda ptr: torch.tensor(3 * capacity + 1, dtype=torch.int32)
    addresses = []
    ep._copy_field = lambda src, dst, *args: addresses.append(dst.item())
    ep._transfer(0, 0, 0, 0, 0, 0, 0, capacity, stride, 128, 1024, 0, True, False, 1024, 1)
    base = 3 * stride + 128 + 1060
    assert addresses == [base, base + 1024, base + 1056]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_noncurrent_device():
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.packed_ep import (
        decode_permutation,
        decode_slots,
        transfer,
    )

    with torch.cuda.device(0):
        counts = torch.zeros(8, 32, dtype=torch.int32, device="cuda:1")
        counts[0, 0] = counts[7, 31] = 1
        offsets = torch.nn.functional.pad(counts.flatten().cumsum(0, dtype=torch.int32), (1, 0))
        slots = decode_slots(offsets, 2, 1)
        assert torch.cuda.current_device() == 0 and slots.tolist() == [0, 7]
        ends, perm = decode_permutation(counts, 1)
        assert torch.cuda.current_device() == 0 and ends.tolist() == [0] + [1] * 31 + [2]
        assert perm.tolist() == [0, 7, 1, 2, 3, 4, 5, 6]

        packet = torch.zeros(8, 176, dtype=torch.uint8, device=counts.device)
        fields = (
            torch.arange(64, dtype=torch.uint8, device=counts.device).view(2, 32),
            packet.new_tensor([[1], [2]]),
            torch.tensor([0.25, 0.75], dtype=torch.float32, device=counts.device),
        )
        transfer(fields, slots.int(), packet, 1, 128, pack=True)
        assert torch.cuda.current_device() == 0
        out = tuple(torch.empty_like(t) for t in fields)
        transfer(out, slots, packet, 1, 128, pack=False)
        assert torch.cuda.current_device() == 0
        for actual, expected in zip(out, fields, strict=True):
            assert torch.equal(actual, expected)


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
