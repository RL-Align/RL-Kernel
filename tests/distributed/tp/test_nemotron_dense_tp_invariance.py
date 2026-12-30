# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Nemotron-3-Nano dense-layer TP invariance (RFC #434 ``tp_invariance``, CUDA).

Every dense projection and the vocab-parallel LM head must give bitwise-equal
forward outputs and gradients at TP in {2, 4, 8} versus TP1. Weights are sliced
from one seeded full tensor, so TP1 is the oracle for every TP degree.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import traceback
import zlib
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight
from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton
from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.distributed import create_deterministic_collective
from rl_engine.distributed.algorithms.tp_linear import (
    check_tp_aligned,
    column_parallel_linear,
    row_parallel_linear,
    vocab_parallel_embedding,
)
from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

_WORLD = 8
_TP_SIZES = (1, 2, 4, 8)
_TOKENS = (1, 5, 32, 130)
_HIDDEN = 2688
_VOCAB = 131072
_NUM_VOCAB_TILES = 64
# RL_NEMOTRON_TP_GEMM=triton (default, any CUDA GPU) or det_gemm (SM90 strict kernel).
_GEMM_NAME = os.environ.get("RL_NEMOTRON_TP_GEMM", "triton")
_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

# (name, K, N) for row-parallel (K sharded) and column-parallel (N sharded).
_ROW = (
    ("mamba_out_proj", 4096, 2688),
    ("attn_o_proj", 4096, 2688),
    ("shared_expert_down", 3712, 2688),
    ("routed_expert_down", 1856, 2688),
)
_COL = (
    ("attn_q_proj", 2688, 4096),
    ("mamba_in_proj_even", 2688, 10304),
    ("routed_expert_up", 2688, 1856),
    ("shared_expert_up", 2688, 3712),
)

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        _EXTERNAL_WORLD_SIZE != 1,
        reason="this test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason="requires eight CUDA GPUs"),
]


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _GEMM_NAME == "triton":
        return deterministic_gemm_triton(a, b)
    if _GEMM_NAME == "det_gemm":
        from rl_engine.backends.cuda.gemm import deterministic_gemm

        return deterministic_gemm(a, b)
    raise ValueError(f"unknown RL_NEMOTRON_TP_GEMM={_GEMM_NAME!r}")


def _randn(shape, seed: int, device, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=torch.bfloat16)


def _eq(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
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


def _shard(size: int, tp: int, rank: int) -> slice:
    width = check_tp_aligned(size, tp)
    return slice(rank * width, (rank + 1) * width)


def _row_case(name, k, n, t, tp, rank, collective, device):
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    x = _randn((t, k), seed, device).requires_grad_()
    w = _randn((k, n), seed + 1, device, 0.05).requires_grad_()
    dy = _randn((t, n), seed + 2, device)
    y_ref = _gemm(x, w)
    y_ref.backward(dy)
    dx_ref, dw_ref = x.grad.clone(), w.grad.clone()

    sl = _shard(k, tp, rank)
    xr = x.detach()[:, sl].contiguous().requires_grad_()
    wr = w.detach()[sl].contiguous().requires_grad_()
    y = row_parallel_linear(xr, wr, _gemm, collective)
    y.backward(dy)
    tag = f"{name} T={t} tp={tp}"
    _eq(f"{tag} fwd", y.detach(), y_ref.detach())
    _eq(f"{tag} dx", xr.grad, dx_ref[:, sl])
    _eq(f"{tag} dW", wr.grad, dw_ref[sl])


def _col_case(name, k, n, t, tp, rank, collective, device):
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    x = _randn((t, k), seed, device).requires_grad_()
    w = _randn((k, n), seed + 1, device, 0.05).requires_grad_()
    dy = _randn((t, n), seed + 2, device)
    y_ref = _gemm(x, w)
    y_ref.backward(dy)
    dx_ref, dw_ref = x.grad.clone(), w.grad.clone()

    sl = _shard(n, tp, rank)
    xr = x.detach().clone().requires_grad_()
    wr = w.detach()[:, sl].contiguous().requires_grad_()
    y = column_parallel_linear(xr, wr, _gemm, collective)
    y.backward(dy[:, sl].contiguous())
    tag = f"{name} T={t} tp={tp}"
    _eq(f"{tag} fwd", y.detach(), y_ref.detach()[:, sl])
    _eq(f"{tag} dx", xr.grad, dx_ref)
    _eq(f"{tag} dW", wr.grad, dw_ref[:, sl])


def _mlp_chain_case(t, tp, rank, collective, device):
    """Shared-expert style up -> relu^2 -> down: column then row, fwd + bwd."""

    inter = 3712
    x = _randn((t, _HIDDEN), 11 + t, device).requires_grad_()
    w_up = _randn((_HIDDEN, inter), 12, device, 0.05).requires_grad_()
    w_dn = _randn((inter, _HIDDEN), 13, device, 0.05).requires_grad_()
    dy = _randn((t, _HIDDEN), 14 + t, device)

    def run(xin, up, dn, coll):
        h = column_parallel_linear(xin, up, _gemm, coll)
        a = torch.relu(h) ** 2
        return row_parallel_linear(a, dn, _gemm, coll)

    y_ref = run(x, w_up, w_dn, None)
    y_ref.backward(dy)
    refs = (x.grad.clone(), w_up.grad.clone(), w_dn.grad.clone())

    sl = _shard(inter, tp, rank)
    xr = x.detach().clone().requires_grad_()
    up = w_up.detach()[:, sl].contiguous().requires_grad_()
    dn = w_dn.detach()[sl].contiguous().requires_grad_()
    y = run(xr, up, dn, collective)
    y.backward(dy)
    tag = f"mlp_chain T={t} tp={tp}"
    _eq(f"{tag} fwd", y.detach(), y_ref.detach())
    _eq(f"{tag} dx", xr.grad, refs[0])
    _eq(f"{tag} dW_up", up.grad, refs[1][:, sl])
    _eq(f"{tag} dW_dn", dn.grad, refs[2][sl])


def _embedding_case(t, tp, rank, collective, device):
    """Vocab-row-sharded embedding: lookup and deterministic weight gradient."""

    gen = torch.Generator().manual_seed(31 + t)
    width = _VOCAB // tp
    ids = torch.randint(0, _VOCAB, (t,), generator=gen)
    # repeated ids and ids on every shard edge exercise the per-row token fold
    ids[: min(t, 4)] = torch.tensor([0, _VOCAB - 1, width - 1, width % _VOCAB][: min(t, 4)])
    if t > 8:
        ids[4:8] = ids[0]
    ids = ids.to(device)
    weight = _randn((_VOCAB, _HIDDEN), 32, device, 0.05)
    weight[[0, _VOCAB - 1], ::3] = -0.0  # the sign must survive the all-reduce
    dy = _randn((t, _HIDDEN), 33 + t, device)

    ref = weight.index_select(0, ids)
    ref_grad = _deterministic_embedding_grad_weight(
        ids, dy.float(), weight_shape=tuple(weight.shape), weight_dtype=weight.dtype
    )

    sl = _shard(_VOCAB, tp, rank)
    shard = weight[sl].contiguous().requires_grad_()
    out = vocab_parallel_embedding(ids, shard, sl.start, collective)
    out.backward(dy)
    tag = f"embedding T={t} tp={tp}"
    _eq(f"{tag} fwd", out.detach(), ref)
    _eq(f"{tag} dW", shard.grad, ref_grad[sl])


def _contract(t, tp, rank, device):
    width = _VOCAB // tp
    bounds = tuple((r * width, (r + 1) * width) for r in range(tp))
    return LogprobContract(
        role="train",
        dtype="fp32",
        mask=MaskSpec(num_tokens=t, active_mask=(True,) * t),
        sharding=ShardingSpec(
            tp_rank=rank,
            tp_world_size=tp,
            vocab_shard_bounds=bounds,
            real_vocab_size=_VOCAB,
            padded_vocab_size=_VOCAB,
        ),
        reduction=ReductionSpec(),
    )


def _lm_head_case(t, tp, rank, group, collective, device):
    """Vocab-parallel LM head: BF16 GEMM shard -> fp32 -> selected-token logprob."""

    h = _randn((t, _HIDDEN), 21 + t, device).requires_grad_()
    w = _randn((_HIDDEN, _VOCAB), 22, device, 0.05)
    gen = torch.Generator().manual_seed(23 + t)
    targets = torch.randint(0, _VOCAB, (t,), generator=gen).to(device)
    weights = torch.linspace(0.5, 1.5, t, device=device)
    op = VocabParallelLogprobOp()

    logits = _gemm(h, w).float()
    logp_ref, lse_ref = op(
        logits, targets, contract=_contract(t, 1, 0, device), num_vocab_tiles=_NUM_VOCAB_TILES
    )
    (logp_ref * weights).sum().backward()
    dh_ref = h.grad.clone()

    sl = _shard(_VOCAB, tp, rank)
    hr = h.detach().clone().requires_grad_()
    local = column_parallel_linear(hr, w[:, sl].contiguous(), _gemm, collective)
    logp, lse = op(
        local.float(),
        targets,
        contract=_contract(t, tp, rank, device),
        tp_group=group if tp > 1 else None,
        num_vocab_tiles=_NUM_VOCAB_TILES,
    )
    (logp * weights).sum().backward()
    tag = f"lm_head T={t} tp={tp}"
    _eq(f"{tag} logp", logp.detach(), logp_ref.detach())
    _eq(f"{tag} lse", lse.detach(), lse_ref.detach())
    _eq(f"{tag} dh", hr.grad, dh_ref)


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
                    for name, k, n in _ROW:
                        _row_case(name, k, n, t, tp, rank, coll, device)
                    for name, k, n in _COL:
                        _col_case(name, k, n, t, tp, rank, coll, device)
                    _mlp_chain_case(t, tp, rank, coll, device)
                    _embedding_case(t, tp, rank, coll, device)
                    t1 = time.time()
                    _lm_head_case(t, tp, rank, group, coll, device)
                    if rank == 0:
                        print(
                            f"[tp_invariance] tp={tp} T={t} dense OK {t1 - t0:.1f}s, "
                            f"lm_head OK {time.time() - t1:.1f}s",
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


def test_nemotron_dense_layers_tp_invariant_cuda(tmp_path, request) -> None:
    if _GEMM_NAME == "det_gemm" and torch.cuda.get_device_capability()[0] == 9:
        reason = "det_gemm on SM90 is not TP-split invariant; see the H100 results in PR #1163"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=False))
    # A file rendezvous has no port to lose to another process before the workers bind it.
    init_method = (tmp_path / "process_group").as_uri()
    mp.spawn(_worker, args=(init_method,), nprocs=_WORLD, join=True)
