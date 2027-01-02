# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Nemotron-3-Nano NoPE GQA attention TP invariance (RFC #434 ``tp_invariance``, CUDA).

The attention (column-parallel query heads, KV heads owned at TP2 and replicated at TP4/8,
row-parallel ``o_proj``) must give bitwise-equal outputs and gradients at TP in {2, 4, 8}
versus TP1: hidden-state gradient and every sharded weight gradient, including the
replicated KV projection on every holder. Prefill followed by token-by-token decode must
give the TP1 outputs and the TP1 KV-cache slices. Weights are sliced from one seeded full
tensor, so TP1 is the oracle.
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
from rl_engine.distributed.algorithms.attention_tp import (
    AttentionShape,
    attention_tp,
    shard_attention_weights,
)

_WORLD = 8
_TP_SIZES = (1, 2, 4, 8)
_CASES = ((1, 1), (1, 5), (2, 33), (1, 130))  # (batch, length)
_PREFILL, _DECODE = 37, 3
_SHAPE = AttentionShape()
_D = _SHAPE.head_dim
_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        _EXTERNAL_WORLD_SIZE != 1,
        reason="this test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason="requires eight CUDA GPUs"),
]


def _randn(shape, seed: int, device, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(*shape, generator=gen, device=device) * scale).to(torch.bfloat16)


def _eq(name: str, actual: torch.Tensor | None, expected: torch.Tensor | None) -> None:
    assert actual is not None and expected is not None, f"{name}: a gradient is missing"
    assert actual.shape == expected.shape, f"{name}: shape {actual.shape} vs {expected.shape}"
    # Raw bits, not torch.equal: that treats -0.0 and +0.0 as equal.
    assert actual.dtype == expected.dtype, f"{name}: dtype {actual.dtype} vs {expected.dtype}"
    changed = actual.contiguous().view(torch.int16) != expected.contiguous().view(torch.int16)
    if changed.any():
        diff = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: not bitwise equal, {int(changed.sum())}/{diff.numel()} differ, "
            f"max abs {float(diff.max()):.3e}"
        )


def _full_weights(device) -> dict[str, torch.Tensor]:
    s = _SHAPE
    return {
        "q_proj": _randn((s.hidden, s.q_heads * _D), 1, device, 0.02),
        "k_proj": _randn((s.hidden, s.kv_heads * _D), 2, device, 0.02),
        "v_proj": _randn((s.hidden, s.kv_heads * _D), 3, device, 0.02),
        "o_proj": _randn((s.q_heads * _D, s.hidden), 4, device, 0.02),
    }


def _slices(tp: int, rank: int) -> tuple[slice, slice, slice]:
    """Rank's query columns, head-major KV columns, and KV-cache heads."""

    nq, nkv = _SHAPE.q_heads_local(tp), _SHAPE.kv_heads_local(tp)
    first = _SHAPE.first_kv_head(tp, rank)
    q = slice(rank * nq * _D, (rank + 1) * nq * _D)
    return q, slice(first * 2 * _D, (first + nkv) * 2 * _D), slice(first, first + nkv)


def _train(full, bsz: int, length: int, tp: int, rank: int, collective, device, autocast=False):
    """Forward + backward; returns the output and every gradient."""

    x = _randn((bsz, length, _SHAPE.hidden), 20 + length, device).requires_grad_()
    dy = _randn((bsz, length, _SHAPE.hidden), 30 + length, device)
    w = {
        k: v.clone().requires_grad_()
        for k, v in shard_attention_weights(full, _SHAPE, tp, rank).items()
    }
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        # No rank=: it comes from collective.rank (the rollout below passes it explicitly).
        out = attention_tp(x, w, _SHAPE, deterministic_gemm_triton, collective)
    out.backward(dy)
    return {"out": out.detach(), "dx": x.grad, **{k: p.grad for k, p in w.items()}}


@torch.no_grad()
def _rollout(full, tp: int, rank: int, collective, device):
    """Prefill, then token-by-token decode with the KV cache."""

    w = shard_attention_weights(full, _SHAPE, tp, rank)
    x = _randn((2, _PREFILL + _DECODE, _SHAPE.hidden), 40, device)

    def step(xs, cache=None):
        return attention_tp(
            xs,
            w,
            _SHAPE,
            deterministic_gemm_triton,
            collective,
            rank=rank,
            kv_cache=cache,
            return_cache=True,
        )

    out, cache = step(x[:, :_PREFILL])
    outs = [out]
    for t in range(_PREFILL, _PREFILL + _DECODE):
        out, cache = step(x[:, t : t + 1], cache)
        outs.append(out)
    return {"out": torch.cat(outs, 1), "cache": cache}


def _compare_train(tag: str, got: dict, ref: dict, tp: int, rank: int) -> None:
    q, kv, _ = _slices(tp, rank)
    _eq(f"{tag} out", got["out"], ref["out"])
    _eq(f"{tag} dx", got["dx"], ref["dx"])
    _eq(f"{tag} d_q_proj", got["q_proj"], ref["q_proj"][:, q])
    _eq(f"{tag} d_kv_proj", got["kv_proj"], ref["kv_proj"][:, kv])
    _eq(f"{tag} d_o_proj", got["o_proj"], ref["o_proj"][q])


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
        full = _full_weights(device)
        oracle = {c: _train(full, *c, 1, 0, None, device) for c in _CASES}
        oracle_rollout = _rollout(full, 1, 0, None, device)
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
                for case in _CASES:
                    t0 = time.time()
                    tag = f"attention B={case[0]} S={case[1]} tp={tp}"
                    got = _train(full, *case, tp, rank, coll, device)
                    _compare_train(tag, got, oracle[case], tp, rank)
                    got = _train(full, *case, tp, rank, coll, device, autocast=True)
                    _compare_train(f"{tag} autocast", got, oracle[case], tp, rank)
                    if rank == 0:
                        print(f"[tp_invariance] {tag} OK {time.time() - t0:.1f}s", flush=True)
                got = _rollout(full, tp, rank, coll, device)
                tag = f"attention rollout tp={tp}"
                _eq(f"{tag} out", got["out"], oracle_rollout["out"])
                _eq(
                    f"{tag} cache",
                    got["cache"],
                    oracle_rollout["cache"][:, :, _slices(tp, rank)[2]],
                )
                if rank == 0:
                    print(f"[tp_invariance] {tag} OK", flush=True)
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


def test_nemotron_nope_attention_tp_invariant_cuda(tmp_path) -> None:
    # A file rendezvous has no port to lose to another process before the workers bind it.
    init_method = (tmp_path / "process_group").as_uri()
    mp.spawn(_worker, args=(init_method,), nprocs=_WORLD, join=True)
