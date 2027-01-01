# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Parameter gradients that sum over sequence-sharded rows (CPU/Gloo, no CUDA operators)."""

from __future__ import annotations

import socket
from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.sequence_parallel import (
    SequenceParallelLayout,
    SequenceShard,
    sequence_sharded,
)
from rl_engine.ops.autograd.canonical_backward import active_session, canonical_backward_session
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, row_local_linear_dw_fp32
from rl_engine.validation.common.bitwise import tensor_bytes_equal


class _Linear(torch.autograd.Function):
    """Row-by-row linear whose parameter gradients go through the canonical session."""

    @staticmethod
    def forward(ctx, x, weight, bias, keys, name):
        ctx.save_for_backward(x, weight)
        ctx.session, ctx.name = active_session(), name
        ctx.slots = [ctx.session.register(name + part, keys) for part in (".weight", ".bias")]
        return torch.stack([torch.mv(weight.float(), r) + bias.float() for r in x.float()]).to(
            x.dtype
        )

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = torch.stack([torch.mv(weight.float().t(), g) for g in grad.float()]).to(x.dtype)
        dw = ctx.session.submit_linear(
            ctx.name + ".weight",
            ctx.slots[0],
            x,
            grad,
            lambda rows, grads: row_local_linear_dw_fp32(grads, rows).to(x.dtype),
        )
        # FP32 rows next to the BF16 rows above: one message may mix dtypes.
        db = ctx.session.submit_rows(
            ctx.name + ".bias",
            ctx.slots[1],
            grad.float(),
            lambda rows: reduce_rows_fp32(rows).to(x.dtype),
        )
        return dx, dw, db, None, None


def _modulate(x, modulation):
    scale, shift, gate = modulation[:, None].chunk(3, -1)
    return x * (1 + scale) + shift, gate


def _gate_residual(residual, y, gate):
    return residual + gate * y


def _inputs(batch, length, dtype):
    generator = torch.Generator().manual_seed(386)

    def rand(*shape):
        # Widely spread magnitudes make any other summation order visible.
        values = torch.randn(shape, generator=generator)
        return (values * 10 ** (3 * torch.rand(shape, generator=generator))).to(dtype)

    image = {"image": rand(batch, length, 5), "grad": rand(batch, length, 3)}
    shared = {
        "weight": rand(3, 5),
        "bias": rand(3),
        "modulation": rand(batch, 9),
        "text": rand(4, 5),
        "text_weight": rand(3, 5),
        "text_bias": rand(3),
        "text_grad": rand(4, 3),
    }
    return image, shared


def _run(image, shared, keys, shard=None, mark=True):
    """Linear, modulation and gate on image rows, and a linear on replicated text rows.

    Without a shard, this is the plain single-process reference.
    """
    image = {name: value.clone() for name, value in image.items()}
    leaves = {
        name: value.clone().requires_grad_()
        for name, value in (image | shared).items()
        if not name.endswith("grad")
    }
    batch, tokens = image["image"].shape[:2]

    def per_sample(op, rows, shared):
        if shard is None:
            return op(*rows, *shared)
        return sequence_sharded(op, rows, shared, shard=shard)

    text_keys = torch.stack((torch.zeros(4, dtype=torch.int64), torch.arange(4)), 1)
    with canonical_backward_session() as session:
        arguments = (leaves["image"].flatten(0, 1), leaves["weight"], leaves["bias"], keys, "img")
        with session.sequence_shard(shard) if shard and mark else nullcontext():
            hidden = _Linear.apply(*arguments)
        hidden = hidden.view(batch, tokens, 3)
        y, gate = per_sample(_modulate, (hidden,), (leaves["modulation"],))
        out = per_sample(_gate_residual, (hidden, y), (gate,))
        text = _Linear.apply(
            leaves["text"], leaves["text_weight"], leaves["text_bias"], text_keys, "txt"
        )
        torch.autograd.backward((out, text), (image["grad"], shared["text_grad"]))
    session.validate_complete()
    return {"out": out.detach(), "text_out": text.detach()} | {
        name: leaf.grad for name, leaf in leaves.items()
    }


def _check(batch, length, dtype, group=None):
    image, shared = _inputs(batch, length, dtype)
    layout = SequenceParallelLayout.from_group(length, group)
    own = slice(layout.start, layout.start + layout.local_length)
    global_keys = torch.cartesian_prod(torch.arange(batch), torch.arange(length))
    expected = _run(image, shared, global_keys)
    for name in ("out", "image"):
        expected[name] = expected[name][:, own]
    shard = SequenceShard(layout, group)
    local = {name: value[:, own] for name, value in image.items()}
    keys = shard.logical_keys(batch, "cpu")
    actual = _run(local, shared, keys, shard)
    for name, value in expected.items():
        assert tensor_bytes_equal(actual[name].contiguous(), value.contiguous()), (name, length)
    return local, shared, keys, shard, expected


def _worker(rank, world, port):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        for dtype in (torch.bfloat16, torch.float32):
            # 7 and 13 leave a shorter last shard.
            for batch, length in ((1, 4), (1, 7), (2, 13), (2, 64)):
                local, shared, keys, shard, expected = _check(batch, length, dtype)
        # The checks above must be able to fail. The controls use the last case, in FP32: the
        # BF16 output cast can hide a different order. Per-rank sums added in rank order:
        unmarked = _run(local, shared, keys, shard, mark=False)
        parts = [torch.empty(3, 5) for _ in range(world)]
        dist.all_gather(parts, unmarked["weight"].float())
        assert not tensor_bytes_equal(sum(parts).to(dtype), expected["weight"])
        # Keys that restart at zero on every rank:
        local_keys = torch.stack((keys[:, 0], keys[:, 1] - shard.layout.start), 1)
        wrong = _run(local, shared, local_keys, shard)
        assert not tensor_bytes_equal(wrong["weight"], expected["weight"])
        if world == 4:
            # Subgroup ranks differ from global ranks.
            groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
            _check(2, 13, torch.bfloat16, groups[rank % 2])
        with pytest.raises(ValueError, match="at least one token"):
            SequenceShard(SequenceParallelLayout.from_group(1))
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize("world", [2, 4])
def test_sharded_parameter_gradients(world):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    mp.spawn(_worker, args=(world, port), nprocs=world, join=True)


def test_session_rejects_rows_of_another_shape_and_nesting():
    shard = SequenceShard(SequenceParallelLayout(4))
    with canonical_backward_session() as session:
        with session.sequence_shard(shard):
            with pytest.raises(ValueError, match="multiple of the local token count"):
                session.register("text", torch.zeros((6, 2), dtype=torch.int64))
            with pytest.raises(RuntimeError, match="nested"):
                with session.sequence_shard(shard):
                    pass
        session.register("text", torch.zeros((6, 2), dtype=torch.int64))
