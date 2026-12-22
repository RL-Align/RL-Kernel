# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GDN CP handoff against unsplit causal convolution and GDN, including backward."""

from __future__ import annotations

import os
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.distributed.algorithms.canonical_cp import packed_gather_indices
from rl_engine.distributed.algorithms.gdn_cp import (
    GDNChunk,
    GDNChunkResult,
    GDNState,
    _plan_sequence,
    run_gdn_cp,
)
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, gated_delta_rule_sequence


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    actual_bytes = actual.contiguous().view(torch.uint8)
    expected_bytes = expected.contiguous().view(torch.uint8)
    assert torch.equal(actual_bytes, expected_bytes)


def _reference_chunk(a, b, weight, a_log, dt_bias):
    """Use width-4 decode updates followed by the Task 20 sequence reference."""
    contract = GDNContract(1, 2, 8, 6, scale=8**-0.5)

    def run(chunk, qkv, state):
        # The legacy conv skips slot zero, the sequence reference accepts slot zero.
        conv = torch.cat((torch.zeros_like(state.conv), state.conv))
        rows = []
        for token in qkv:
            row, conv = CausalConv1dUpdateOp()(token[None], conv, weight, torch.tensor([1]))
            rows.append(row)
        output, recurrent = gated_delta_rule_sequence(
            torch.cat(rows),
            a[chunk.rows],
            b[chunk.rows],
            a_log,
            dt_bias,
            state.recurrent,
            torch.tensor([0]),
            torch.tensor([0, len(rows)]),
            contract=contract,
        )
        return GDNChunkResult(output, GDNState(conv[1:], recurrent))

    return run


def _compare_reference(group, layout, dtype):
    """Each rank reconstructs an independent oracle, then computes only its own rows."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    lengths = (8, 0, 3, 7, 1)
    tokens = sum(lengths)
    channels = 2 * 8 + 2 * 6
    generator = torch.Generator().manual_seed(41)

    def rand(*shape, storage=dtype):
        return (torch.randn(shape, generator=generator) * 0.2).to(storage)

    qkv = rand(tokens, channels).requires_grad_()
    a = rand(tokens, 2).requires_grad_()
    b = rand(tokens, 2).requires_grad_()
    weight = rand(channels, 4)
    a_log = rand(2, storage=torch.float32)
    dt_bias = rand(2, storage=torch.float32)
    initial = GDNState(
        rand(len(lengths), channels, 3).requires_grad_(),
        rand(len(lengths), 2, 6, 8, storage=torch.float32).requires_grad_(),
    )
    dy = rand(tokens, 2, 6)
    dc = rand(*initial.conv.shape)
    dh = rand(*initial.recurrent.shape, storage=torch.float32)

    # Direct, unsplit calls. An empty sequence passes its full state through unchanged.
    oracle = _reference_chunk(a, b, weight, a_log, dt_bias)
    full_outputs = []
    full_states = []
    offset = 0
    for seq, length in enumerate(lengths):
        state = initial.select(seq)
        if length:
            chunk = GDNChunk(seq, 0, offset, offset + length)
            result = oracle(chunk, qkv[chunk.rows], state)
            full_outputs.append(result.output)
            state = result.state
        full_states.append(state)
        offset += length
    full = torch.cat(full_outputs)
    final_conv = torch.cat([state.conv for state in full_states])
    final_recurrent = torch.cat([state.recurrent for state in full_states])
    torch.autograd.backward([full, final_conv, final_recurrent], [dy, dc, dh])

    # Use Megatron's existing gather mapping as an independent placement oracle.
    if layout == "zigzag":
        rows = sum(2 * ((n + 2 * world - 1) // (2 * world)) for n in lengths)
        order = packed_gather_indices(lengths, rows, world)
    else:
        widths = [(n + world - 1) // world for n in lengths]
        rows = sum(widths)
        order = []
        for seq, length in enumerate(lengths):
            for pos in range(length):
                owner, within = divmod(pos, widths[seq])
                order.append(owner * rows + sum(widths[:seq]) + within)
    positions = torch.tensor(order)
    owned = positions // rows == rank
    local_rows = positions[owned] % rows

    def local(value, *, pad=0.0):
        shard = value.new_full((rows, *value.shape[1:]), pad)
        shard[local_rows] = value.detach()[owned]
        return shard

    local_qkv = local(qkv, pad=torch.nan).requires_grad_()
    local_a = local(a, pad=torch.nan).requires_grad_()
    local_b = local(b, pad=torch.nan).requires_grad_()
    local_initial = GDNState(
        initial.conv.detach().clone().requires_grad_(),
        initial.recurrent.detach().clone().requires_grad_(),
    )
    if rank:
        # Non-owners provide shape/dtype only and must never consume stale values.
        with torch.no_grad():
            local_initial.conv.fill_(torch.nan)
            local_initial.recurrent.fill_(torch.nan)
    actual = run_gdn_cp(
        local_qkv,
        local_initial,
        sequence_lengths=lengths,
        run_chunk=_reference_chunk(local_a, local_b, weight, a_log, dt_bias),
        cp_group=group,
        layout=layout,
    )
    _same_bits(actual.output, local(full))
    outputs = [actual.output]
    gradients = [local(dy, pad=1.0)]
    offset = 0
    for seq, length in enumerate(lengths):
        offset += length
        owner = order[offset - 1] // rows if length else 0
        assert (seq in actual.final_states) == (owner == rank)
        if owner == rank:
            state = actual.final_states[seq]
            _same_bits(state.conv, full_states[seq].conv)
            _same_bits(state.recurrent, full_states[seq].recurrent)
            outputs.extend([state.conv, state.recurrent])
            gradients.extend([dc[seq : seq + 1], dh[seq : seq + 1]])
    torch.autograd.backward(outputs, gradients)
    for shard, source in ((local_qkv, qkv), (local_a, a), (local_b, b)):
        _same_bits(shard.grad, local(source.grad))
    if rank == 0:
        _same_bits(local_initial.conv.grad, initial.conv.grad)
        _same_bits(local_initial.recurrent.grad, initial.recurrent.grad)
    else:
        assert local_initial.conv.grad is None and local_initial.recurrent.grad is None


def _transport_only(group, device):
    """One scalar feature per token. Only the last token has nonzero loss."""
    rank = dist.get_rank(group)
    x = torch.tensor([[1.0 + rank]], device=device, requires_grad=True)
    initial = GDNState(
        torch.zeros(1, 1, 3, device=device, dtype=torch.bfloat16),
        torch.zeros(1, 1, 1, 1, device=device),
    )

    def step(chunk, qkv, state):
        memory = state.recurrent + qkv.reshape(1, 1, 1, 1)
        return GDNChunkResult(memory[0], GDNState(state.conv, memory))

    result = run_gdn_cp(
        x, initial, sequence_lengths=(2,), run_chunk=step, cp_group=group, layout="contiguous"
    )
    _same_bits(result.output, x.new_full((1, 1, 1), 1.0 if rank == 0 else 3.0))
    result.output.backward(torch.full_like(result.output, float(rank)))
    _same_bits(x.grad, torch.ones_like(x))


def _skipped_ranks(group):
    """Only rank 0 receives a token. The other ranks see two poisoned padding rows."""
    rank = dist.get_rank(group)
    x = torch.full((2, 1), torch.nan)
    if rank == 0:
        x[0] = 1
    x.requires_grad_()
    initial = GDNState(torch.zeros(1, 1, 3), torch.zeros(1, 1, 1, 1))

    def step(chunk, qkv, state):
        assert rank == 0 and qkv.shape == (1, 1)
        return GDNChunkResult(qkv.unsqueeze(-1), state)

    result = run_gdn_cp(x, initial, sequence_lengths=(1,), run_chunk=step, cp_group=group)
    result.output.backward(torch.ones_like(result.output))
    expected = torch.tensor([[float(rank == 0)], [0.0]])
    _same_bits(result.output, expected.unsqueeze(-1))
    _same_bits(x.grad, expected)


def _inference(group, device):
    """Non-contiguous BF16 history and a negative zero must survive both hops."""
    rank = dist.get_rank(group)
    conv = torch.arange(6, device=device, dtype=torch.bfloat16).reshape(1, 3, 2).transpose(1, 2)
    conv[0, 1, 1] = -0.0
    memory = torch.full((1, 1, 1, 1), -0.0, device=device, dtype=torch.bfloat16)
    initial = GDNState(conv, memory) if rank == 0 else GDNState(conv + 1, memory + 1)

    def step(chunk, qkv, state):
        _same_bits(state.conv, conv)
        _same_bits(state.recurrent, memory)
        return GDNChunkResult(qkv[:, :1, None], state)

    with torch.no_grad():
        x = torch.ones(4, 2, device=device, requires_grad=True)
        result = run_gdn_cp(x, initial, sequence_lengths=(8,), run_chunk=step, cp_group=group)
    assert not result.output.requires_grad
    assert bool(result.final_states) == (rank == 0)


def _worker(rank, world, init_method, backend):
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend, init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=45)
    )
    try:
        if backend == "nccl":
            _transport_only(dist.group.WORLD, torch.device("cuda", rank))
            _inference(dist.group.WORLD, torch.device("cuda", rank))
        else:
            _compare_reference(dist.group.WORLD, "zigzag", torch.float32)
            _skipped_ranks(dist.group.WORLD)
            # CP peers 0 and 1 map to global ranks 0 and 2. Rank 1 is unrelated.
            group = dist.new_group([0, 2], timeout=timedelta(seconds=45))
            if rank in (0, 2):
                for layout in ("contiguous", "zigzag"):
                    for dtype in (torch.float32, torch.bfloat16):
                        _compare_reference(group, layout, dtype)
                _transport_only(group, torch.device("cpu"))
                _inference(group, torch.device("cpu"))
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_gdn_cp_gloo(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    mp.spawn(_worker, args=(3, (tmp_path / "init").as_uri(), "gloo"), nprocs=3)


@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="requires two GPUs"
)
def test_gdn_cp_nccl(tmp_path):
    mp.spawn(_worker, args=(2, (tmp_path / "init").as_uri(), "nccl"), nprocs=2)


def _unexpected_chunk(*args):
    raise AssertionError("empty sequences and invalid inputs must not reach the local op")


@pytest.mark.parametrize("world", [1, 2, 3, 4, 8])
def test_zigzag_matches_packed_megatron_token_order(world):
    lengths = tuple(range(4 * world + 2))
    offset = 0
    chunks = []
    for sequence, length in enumerate(lengths):
        plan = _plan_sequence(sequence, length, offset, world, "zigzag")
        for previous, current in zip(plan.chunks, plan.chunks[1:], strict=False):
            assert previous.rank != current.rank
        chunks.extend(plan.chunks)
        offset = plan.local_end
    actual = [
        chunk.rank * offset + row for chunk in chunks for row in range(chunk.start, chunk.end)
    ]
    assert actual == packed_gather_indices(lengths, offset, world)


@pytest.mark.parametrize("lengths", [(), (0,), (0, 0)])
def test_empty_sequences_are_an_identity_with_independent_storage(lengths):
    x = torch.empty(0, 2, requires_grad=True)
    conv = torch.randn(len(lengths), 2, 3, requires_grad=True)
    recurrent = torch.randn(len(lengths), 1, 2, 3, requires_grad=True)
    result = run_gdn_cp(
        x, GDNState(conv, recurrent), sequence_lengths=lengths, run_chunk=_unexpected_chunk
    )
    assert result.output.shape == (0, 1, 2)
    result.output.backward(torch.empty_like(result.output))
    assert x.grad is not None and x.grad.shape == x.shape
    assert len(result.final_states) == len(lengths)
    for seq, state in result.final_states.items():
        _same_bits(state.conv, conv[seq : seq + 1])
        _same_bits(state.recurrent, recurrent[seq : seq + 1])
        assert state.conv.data_ptr() != conv[seq].data_ptr()
        assert state.recurrent.data_ptr() != recurrent[seq].data_ptr()
        state.conv.sum().backward()
        state.recurrent.sum().backward()
    if lengths:
        _same_bits(conv.grad, torch.ones_like(conv))
        _same_bits(recurrent.grad, torch.ones_like(recurrent))


def test_single_rank_packing_needs_no_process_group():
    x = torch.arange(6.0).reshape(3, 2).requires_grad_()
    state = GDNState(torch.zeros(3, 2, 3), torch.zeros(3, 1, 2, 1))
    visits = []

    def step(chunk, qkv, initial):
        visits.append(chunk)
        return GDNChunkResult(qkv[:, None], initial)

    result = run_gdn_cp(x, state, sequence_lengths=(1, 0, 2), run_chunk=step)
    assert visits == [GDNChunk(0, 0, 0, 1), GDNChunk(2, 0, 1, 3)]
    _same_bits(result.output, x[:, None])
    result.output.sum().backward()
    _same_bits(x.grad, torch.ones_like(x))


@pytest.mark.parametrize(
    "change, error",
    [
        ({"layout": "unknown"}, "unknown"),
        ({"sequence_lengths": (-1,)}, "nonnegative"),
        ({"sequence_lengths": (True,)}, "nonnegative"),
        ({"sequence_lengths": (2,)}, "expected 2 local rows"),
        ({"mixed_qkv": torch.zeros(1, 2, dtype=torch.int32)}, "int32"),
        ({"conv": torch.ones(1, 3, 3)}, "conv"),
        ({"recurrent": torch.ones(1, 1, 2, 3, dtype=torch.float16)}, "recurrent"),
        ({"recurrent": torch.ones(1, 1, 2, 3, device="meta")}, "device"),
    ],
)
def test_invalid_inputs(change, error):
    state = GDNState(
        change.get("conv", torch.zeros(1, 2, 3)),
        change.get("recurrent", torch.zeros(1, 1, 2, 3)),
    )
    with pytest.raises(ValueError, match=error):
        run_gdn_cp(
            change.get("mixed_qkv", torch.zeros(1, 2)),
            state,
            sequence_lengths=change.get("sequence_lengths", (1,)),
            run_chunk=_unexpected_chunk,
            layout=change.get("layout", "contiguous"),
        )


@pytest.mark.parametrize("field", ["output", "conv", "recurrent"])
def test_chunk_must_preserve_wire_format(field):
    state = GDNState(torch.zeros(1, 2, 3), torch.zeros(1, 1, 2, 3))

    def bad_chunk(chunk, qkv, initial):
        output = qkv[:, None]
        conv = initial.conv
        recurrent = initial.recurrent
        if field == "output":
            output = output.double()
        elif field == "conv":
            conv = conv[:, :, :1]
        else:
            recurrent = recurrent.transpose(-1, -2)
        return GDNChunkResult(output, GDNState(conv, recurrent))

    with pytest.raises(ValueError, match=f"expected {field}"):
        run_gdn_cp(torch.ones(1, 2), state, sequence_lengths=(1,), run_chunk=bad_chunk)


def _torchrun_pair(backend: str) -> None:
    """Check one pair across hosts with torchrun, independent of local device count."""
    if backend not in ("gloo", "nccl") or os.environ.get("WORLD_SIZE") != "2":
        raise ValueError("use torchrun with two processes and specify gloo or nccl")
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(backend, timeout=timedelta(minutes=2))
    try:
        group = dist.group.WORLD
        _transport_only(group, device)
        _inference(group, device)
        if backend == "gloo":
            for layout in ("contiguous", "zigzag"):
                _compare_reference(group, layout, torch.bfloat16)
        print(f"GDN CP handoff passed on {backend} rank {dist.get_rank()} ({device})")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _torchrun_pair(sys.argv[1])
