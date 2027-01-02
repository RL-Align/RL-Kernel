# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared parts of the multi-GPU H3 tests: rank worlds, attention inputs and block 0 on a grid."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.validation.distributed.h3_ws2 import run_world
from rl_engine.validation.models import h3_tp

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def world(ranks, target, *, deterministic_collective=False, **kwargs):
    """``target`` on plain NCCL ranks: no fixed-tree collective, so any world size (3, 5, ...)
    works. ``deterministic_collective=True`` gives the target the fixed-tree collective."""

    return run_world(
        ranks,
        target,
        {"dummy": torch.zeros(1)},
        deterministic_collective=deterministic_collective,
        **kwargs,
    )


def strict_extension():
    """Skip unless the strict H3 attention extension is built."""
    from rl_engine.backends.cuda.attention import h3_full_attention as fa

    try:
        fa._extension()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def qkvg(length, heads, seed=7):
    """BF16 Q, K, V and an upstream gradient of one sample."""
    gen = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn(1, length, heads, 128, generator=gen).bfloat16().cuda() for _ in range(4)
    )


def compare_with_unsharded(local, sharded, *, length, heads):
    """In one rank: ``sharded(q, k, v, shard, group)`` against ``local(q, k, v)`` on all rows,
    forward and dQ / dK / dV."""
    import torch.distributed as dist

    shard = par.SeqShard(length, dist.get_world_size(), dist.get_rank())
    q, k, v, grad = qkvg(length, heads)
    leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
    want = local(*leaves)
    want.backward(grad)
    mine = [t.clone().requires_grad_(True) for t in par.coshard(shard, q, k, v, dim=1)]
    got = sharded(*mine, shard, dist.group.WORLD)
    got.backward(*par.coshard(shard, grad, dim=1))
    result = {"rank": torch.tensor(dist.get_rank())}
    for name, a, b in zip(
        ("out", "dq", "dk", "dv"),
        [got.detach(), *(t.grad for t in mine)],
        [want.detach(), *(t.grad for t in leaves)],
        strict=True,
    ):
        result[f"equal_{name}"] = torch.tensor(int(torch.equal(a, *par.coshard(shard, b, dim=1))))
    return result


def check_equal_to_unsharded(ranks):
    """Every rank's output and dQ / dK / dV equal the unsharded ones."""
    for r in ranks:
        for name in ("out", "dq", "dk", "dv"):
            assert int(r[f"equal_{name}"]) == 1, f"rank {int(r['rank'])}: {name} differs"


def assemble(ranks, key="out"):
    """Join the ranks' row spans into the full tensor; ranks holding a span must agree."""
    pieces: dict[tuple[int, int], torch.Tensor] = {}
    for r in ranks:
        span = tuple(int(v) for v in r["rows"])
        if span in pieces:
            assert torch.equal(pieces[span], r[key]), f"ranks disagree on rows {span}"
        pieces[span] = r[key]
    return torch.cat([pieces[s] for s in sorted(pieces)], dim=1)


def check_block_on_grid(
    tp,
    cp,
    weights,
    *,
    sp=False,
    attention="interim",
    cp_mode="ulysses",
    lora_gemm="ieee",
    deterministic_collective=False,
    **case,
):
    """Block 0 on TP / CP / SP equals the single-GPU block bitwise: output and input gradient.

    Returns the ranks' results and the reference for the caller's own checks.
    """
    ranks = world(
        tp * cp,
        h3_tp.block_target,
        deterministic_collective=deterministic_collective,
        tp=tp,
        cp=cp,
        sp=sp,
        attention=attention,
        cp_mode=cp_mode,
        lora_gemm=lora_gemm,
        backward=True,
        **case,
    )
    canonical = h3_tp.Grid(1, 1, 0, 0, attention=attention, lora_gemm=lora_gemm)
    ref = h3_tp.block_case(weights, canonical, backward=True, **case)
    assert torch.equal(assemble(ranks).cpu(), ref["out"].cpu()), "forward differs"
    assert torch.equal(assemble(ranks, "dx").cpu(), ref["dx"].cpu()), "input gradient differs"
    return ranks, ref
