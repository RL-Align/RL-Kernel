# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Nemotron-3-Nano MoE layer TP invariance (RFC #434 ``tp_invariance``, CUDA).

The full MoE layer (replicated router, 128 routed experts with top-6 dispatch, shared
expert, fixed-order combine) must give bitwise-equal outputs and gradients at TP in
{2, 4, 8} versus TP1: hidden-state gradient, router-weight gradient, and every expert's
sharded weight gradient. Weights are sliced from one seeded full tensor, so TP1 is the
oracle. Routing and combine are the torch references in ``moe_tp``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import traceback
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton
from rl_engine.distributed import create_deterministic_collective
from rl_engine.distributed.algorithms.moe_tp import moe_layer_tp
from rl_engine.distributed.algorithms.tp_linear import check_tp_aligned

_WORLD = 8
_TP_SIZES = (1, 2, 4, 8)
_TOKENS = (1, 5, 32, 130)
_HIDDEN = 2688
_EXPERTS = 128
_TOP_K = 6
_INTER = 1856  # routed expert intermediate
_SHARED_INTER = 3712
_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        _EXTERNAL_WORLD_SIZE != 1,
        reason="this test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason="requires eight CUDA GPUs"),
]


def _randn(shape, seed: int, device, scale: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(*shape, generator=gen, device=device) * scale).to(dtype)


def _shard(size: int, tp: int, rank: int) -> slice:
    width = check_tp_aligned(size, tp)
    return slice(rank * width, (rank + 1) * width)


def _eq(name: str, actual: torch.Tensor | None, expected: torch.Tensor | None) -> None:
    if actual is None or expected is None:
        assert actual is None and expected is None, f"{name}: one gradient is missing"
        return
    assert actual.shape == expected.shape, f"{name}: shape {actual.shape} vs {expected.shape}"
    # Raw bits, not torch.equal: that treats -0.0 and +0.0 as equal.
    assert actual.dtype == expected.dtype, f"{name}: dtype {actual.dtype} vs {expected.dtype}"
    bits = {2: torch.int16, 4: torch.int32}[actual.element_size()]
    changed = actual.contiguous().view(bits) != expected.contiguous().view(bits)
    if changed.any():
        diff = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: not bitwise equal, {int(changed.sum())}/{diff.numel()} differ, "
            f"max abs {float(diff.max()):.3e}"
        )


class _Weights:
    """The full seeded weights; every TP degree slices these."""

    def __init__(self, device) -> None:
        self.up = [_randn((_HIDDEN, _INTER), 100 + e, device, 0.05) for e in range(_EXPERTS)]
        self.down = [_randn((_INTER, _HIDDEN), 1000 + e, device, 0.05) for e in range(_EXPERTS)]
        self.shared_up = _randn((_HIDDEN, _SHARED_INTER), 7, device, 0.05)
        self.shared_down = _randn((_SHARED_INTER, _HIDDEN), 8, device, 0.05)
        self.router = _randn((_EXPERTS, _HIDDEN), 9, device, 0.02, torch.float32)
        self.bias = _randn((_EXPERTS,), 10, device, 0.01, torch.float32)


def _run(w: _Weights, t: int, tp: int, rank: int, collective, device, autocast: bool = False):
    """One forward + backward at TP ``tp``; returns the output and every gradient."""

    x = _randn((t, _HIDDEN), 20 + t, device).requires_grad_()
    dy = _randn((t, _HIDDEN), 30 + t, device)
    si, so = _shard(_INTER, tp, rank), _shard(_SHARED_INTER, tp, rank)

    def leaf(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().contiguous().clone().requires_grad_()

    up = [leaf(u[:, si]) for u in w.up]
    down = [leaf(d[si]) for d in w.down]
    shared_up, shared_down = leaf(w.shared_up[:, so]), leaf(w.shared_down[so])
    router = w.router.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = moe_layer_tp(
            x,
            router,
            w.bias,
            up,
            down,
            shared_up,
            shared_down,
            deterministic_gemm_triton,
            collective,
            top_k=_TOP_K,
        )
    out.backward(dy)
    return {
        "out": out.detach(),
        "dx": x.grad,
        "router": router.grad,
        "shared_up": shared_up.grad,
        "shared_down": shared_down.grad,
        "up": [p.grad for p in up],
        "down": [p.grad for p in down],
    }


def _compare(tag: str, got: dict, ref: dict, tp: int, rank: int) -> None:
    si, so = _shard(_INTER, tp, rank), _shard(_SHARED_INTER, tp, rank)
    _eq(f"{tag} out", got["out"], ref["out"])
    _eq(f"{tag} dx", got["dx"], ref["dx"])
    _eq(f"{tag} d_router", got["router"], ref["router"])
    _eq(f"{tag} d_shared_up", got["shared_up"], ref["shared_up"][:, so])
    _eq(f"{tag} d_shared_down", got["shared_down"], ref["shared_down"][so])
    for e in range(_EXPERTS):
        ref_up = None if ref["up"][e] is None else ref["up"][e][:, si]
        ref_down = None if ref["down"][e] is None else ref["down"][e][si]
        _eq(f"{tag} d_up[{e}]", got["up"][e], ref_up)
        _eq(f"{tag} d_down[{e}]", got["down"][e], ref_down)


def _worker(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=_WORLD,
        timeout=timedelta(minutes=45),
    )
    try:
        weights = _Weights(device)
        oracle = {t: _run(weights, t, 1, 0, None, device) for t in _TOKENS}
        for t, ref in oracle.items():
            # _eq accepts None == None for idle experts, so the oracle must have active ones.
            for key in ("up", "down"):
                active = sum(g is not None and bool(g.any()) for g in ref[key])
                assert active >= _TOP_K, f"T={t}: only {active} experts have a {key} gradient"
        groups = {tp: dist.new_group(ranks=list(range(tp))) for tp in _TP_SIZES}
        for tp, group in groups.items():
            if rank >= tp:
                dist.barrier()
                continue
            ctx = (
                create_deterministic_collective(
                    group=group, device=device, max_size_bytes=64 * 1024 * 1024
                )
                if tp > 1
                else contextlib.nullcontext()
            )
            with ctx as collective:
                coll = collective if tp > 1 else None
                for t in _TOKENS:
                    t0 = time.time()
                    got = _run(weights, t, tp, rank, coll, device)
                    _compare(f"moe T={t} tp={tp}", got, oracle[t], tp, rank)
                    # BF16 autocast must not change a bit: the router runs with autocast off,
                    # and the strict GEMMs and FP32 combine are not autocast ops.
                    got = _run(weights, t, tp, rank, coll, device, autocast=True)
                    _compare(f"moe autocast T={t} tp={tp}", got, oracle[t], tp, rank)
                    if rank == 0:
                        print(
                            f"[tp_invariance] moe tp={tp} T={t} OK {time.time() - t0:.1f}s",
                            flush=True,
                        )
            dist.barrier()
    except BaseException:
        # Exit without destroy_process_group, which can block while peers sit in a collective.
        # mp.spawn sees the exit code and terminates the peers, so they do not wait for the timeout.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        dist.destroy_process_group()


def test_nemotron_moe_layer_tp_invariant_cuda(tmp_path) -> None:
    # A file rendezvous has no port to lose to another process before the workers bind it.
    init_method = (tmp_path / "process_group").as_uri()
    mp.spawn(_worker, args=(init_method,), nprocs=_WORLD, join=True)
