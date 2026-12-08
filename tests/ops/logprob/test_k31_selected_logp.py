# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU tests (SM90): Kimi-K3.1 selected-token logp, ``k31-selected-logp-v1`` (RFC #924 item 26).

Real K3.1 LM-head shape ([163840, 7168] BF16), synthetic values.
"""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.contracts.operators.selected_logp import (
    SelectedLogpContractError,
    kimi_k31_selected_logp_contract,
)
from tests.contracts.operators.test_selected_logp_contract import K31_CONFIG


def _sm90() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return False
    return _EXT_AVAILABLE and hasattr(_C, "fused_linear_logp_sm90_split_partials")


pytestmark = pytest.mark.skipif(not _sm90(), reason="needs SM90 and the compiled SM90 kernels")

V, D = 163840, 7168
N = 160


@pytest.fixture(scope="module")
def setup():
    from rl_engine.backends.extension import _C
    from rl_engine.ops.logprob.k31_selected_logp import k31_selected_logp
    from rl_engine.reference.logprob import k31_selected_logp as golden

    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(V, D, device="cuda", generator=g) * 0.02).bfloat16()
    h = torch.randn(N, D, device="cuda", generator=g).bfloat16()
    t = torch.randint(0, V, (N,), device="cuda", generator=g)
    contract = kimi_k31_selected_logp_contract(K31_CONFIG)
    return dict(C=_C, op=k31_selected_logp, golden=golden, w=w, h=h, t=t, contract=contract)


def _run(s, h, t, **kw):
    return s["op"](h, s["w"], t, contract=s["contract"], **kw)


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


TEMPS = [None, 0.7]


@pytest.mark.parametrize("temperature", TEMPS)
def test_tp1_equals_existing_strict_entry(setup, temperature):
    from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

    s = setup
    temp = None if temperature is None else torch.full((N,), temperature, device="cuda")
    ref = sm90_deterministic_linear_logp(s["h"], s["w"], s["t"], temperature=temp)
    assert _same(_run(s, s["h"], s["t"], temperature=temperature), ref)


@pytest.mark.parametrize("temperature", TEMPS)
def test_kernel_matches_golden(setup, temperature):
    s = setup
    C, golden = s["C"], s["golden"]
    n = 48
    h, t = s["h"][:n].contiguous(), s["t"][:n].contiguous()
    temp = None if temperature is None else torch.full((n,), temperature, device="cuda")
    m, sm, zt, z = C.fused_linear_logp_sm90_split_partials(h, s["w"], t, 0, 64, temp, -1, True)
    gm, gs, gz = golden.split_partials(z, t, n_split=64, temperature=temp)
    assert torch.equal(m, gm) and torch.equal(zt, gz)
    assert torch.equal(sm, gs)
    logp, lse = C.fused_linear_logp_sm90_combine(m, sm, zt)
    assert _same((logp, lse), golden.combine(m, sm, zt))
    assert _same((logp, lse), golden.selected_logp(z, t, temperature=temp))


@pytest.mark.parametrize("tp", [2, 4, 8, 16, 64])
@pytest.mark.parametrize("temperature", TEMPS)
def test_vocab_parallel_is_bitwise_tp_invariant(setup, tp, temperature):
    """Each rank's partials of its whole splits, gathered in rank order, fold to the TP1 bytes."""
    s = setup
    C = s["C"]
    temp = None if temperature is None else torch.full((N,), temperature, device="cuda")
    ref = C.fused_linear_logp_sm90_combine(
        *C.fused_linear_logp_sm90_split_partials(s["h"], s["w"], s["t"], 0, 64, temp, -1, False)
    )
    width, per_rank = V // tp, 64 // tp
    parts = [
        C.fused_linear_logp_sm90_split_partials(
            s["h"],
            s["w"][r * width : (r + 1) * width].contiguous(),
            s["t"],
            r * width,
            per_rank,
            temp,
            -1,
            False,
        )
        for r in range(tp)
    ]
    merged = [torch.cat([p[i] for p in parts], 0) for i in range(3)]
    assert _same(C.fused_linear_logp_sm90_combine(*merged), ref)


def test_existing_tp_paths_are_not_tp_invariant(setup):
    """Characterization (not part of this profile's contract): the existing fused TP entry's
    per-rank (zt, lse) merge regroups the sums, so it differs from TP 1. If a change to that
    path ever makes it byte-equal, update this test and the contract doc's finding."""
    s = setup
    C = s["C"]
    from rl_engine.backends.cuda.logprob.ordered_merge import ordered_logp_merge

    ref = _run(s, s["h"], s["t"])[0]
    w = V // 4
    zts, lses = [], []
    for r in range(4):
        zt, lse = C.fused_linear_logp_sm90_global_target(
            s["h"], s["w"][r * w : (r + 1) * w].contiguous(), s["t"], None, r * w, None, -1
        )
        zts.append(zt)
        lses.append(lse)
    merged = ordered_logp_merge(torch.stack(lses).contiguous(), torch.stack(zts).contiguous())[0]
    assert not torch.equal(merged, ref)


@pytest.mark.parametrize("rows", [(0, 1), (0, 7), (3, 4), (129, 160), (17, 150)])
def test_forward_rows_are_batch_invariant(setup, rows):
    s = setup
    a, b = rows
    full = _run(s, s["h"], s["t"], temperature=0.9)
    part = _run(s, s["h"][a:b], s["t"][a:b], temperature=0.9)
    assert torch.equal(part[0], full[0][a:b]) and torch.equal(part[1], full[1][a:b])


def test_forward_accuracy_vs_fp64(setup):
    s = setup
    logp, lse = _run(s, s["h"][:64], s["t"][:64])
    z = torch.cat(
        [s["h"][:64].double() @ s["w"][v : v + 16384].double().T for v in range(0, V, 16384)], 1
    )
    ref_lse = torch.logsumexp(z, -1)
    ref = z.gather(1, s["t"][:64, None]).squeeze(1) - ref_lse
    assert (logp.double() - ref).abs().max() < 2e-4
    assert (lse.double() - ref_lse).abs().max() < 2e-4


def test_ignore_index_rows(setup):
    s = setup
    t = s["t"][:32].clone()
    t[[1, 5, 30]] = -100
    h = s["h"][:32].clone().requires_grad_(True)
    logp, _ = _run(s, h, t)
    assert torch.equal(logp[[1, 5, 30]], torch.zeros(3, device="cuda"))
    keep = [i for i in range(32) if i not in (1, 5, 30)]
    assert torch.equal(logp[keep], _run(s, s["h"][:32][keep], s["t"][:32][keep])[0])
    logp.sum().backward()
    assert not h.grad[[1, 5, 30]].any()


def _grad(s, h, t, **kw):
    h = h.clone().requires_grad_(True)
    logp, _ = _run(s, h, t, **kw)
    (logp * torch.linspace(0.5, 1.5, h.shape[0], device="cuda")).sum().backward()
    return h.grad


def test_backward_rows_are_batch_invariant(setup):
    s = setup
    full = _grad(s, s["h"], s["t"], temperature=0.8)
    w = torch.linspace(0.5, 1.5, N, device="cuda")
    for a, b in ((0, 1), (0, 7), (100, 160)):
        h = s["h"][a:b].clone().requires_grad_(True)
        logp, _ = _run(s, h, s["t"][a:b], temperature=0.8)
        (logp * w[a:b]).sum().backward()
        assert torch.equal(h.grad, full[a:b])


def test_backward_is_deterministic_and_flag_independent(setup):
    s = setup
    m = torch.backends.cuda.matmul
    ref = _grad(s, s["h"], s["t"])
    assert torch.equal(_grad(s, s["h"], s["t"]), ref)
    saved = (m.allow_bf16_reduced_precision_reduction, torch.get_float32_matmul_precision())
    try:
        m.allow_bf16_reduced_precision_reduction = True
        torch.set_float32_matmul_precision("medium")
        assert torch.equal(_grad(s, s["h"], s["t"]), ref)
    finally:
        m.allow_bf16_reduced_precision_reduction = saved[0]
        torch.set_float32_matmul_precision(saved[1])


def _fp64_dhidden(h, w, t, weights, temperature=1.0, chunk=16384):
    """FP64 dL/dhidden of sum(weights * logp), vocab-chunked (never a full FP64 head)."""
    h64 = h.double()
    z = torch.cat([h64 @ w[v : v + chunk].double().T for v in range(0, V, chunk)], 1)
    z = z / temperature
    p = torch.softmax(z, -1)
    dz = -p * weights[:, None]
    dz[torch.arange(len(t)), t] += weights
    dz = dz / temperature
    return sum(dz[:, v : v + chunk] @ w[v : v + chunk].double() for v in range(0, V, chunk))


def test_backward_accuracy_vs_fp64(setup):
    s = setup
    n = 16
    got = _grad(s, s["h"][:n], s["t"][:n], temperature=0.7)
    weights = torch.linspace(0.5, 1.5, n, device="cuda", dtype=torch.float64)
    ref = _fp64_dhidden(s["h"][:n], s["w"], s["t"][:n], weights, temperature=0.7)
    err = (got.double() - ref).abs().max() / ref.abs().max()
    # Measured 2.9e-3: BF16 dz and BF16 output, each rounded once. A wrong 1/T or a dropped
    # chunk is off by tens of percent.
    assert err < 1e-2


def test_weight_gradient_only_when_requested(setup):
    s = setup
    n = 8
    t = s["t"][:n]
    # Frozen head (the LoRA case): no weight gradient.
    h = s["h"][:n].clone().requires_grad_(True)
    _run(s, h, t)[0].sum().backward()
    assert s["w"].grad is None
    # Trainable head: dW on request, dh unchanged, dW rows checked against FP64.
    h = s["h"][:n].clone().requires_grad_(True)
    w = s["w"].clone().requires_grad_(True)
    s["op"](h, w, t, contract=s["contract"])[0].sum().backward()
    assert w.grad is not None and w.grad.shape == (V, D) and w.grad.dtype == torch.bfloat16
    assert torch.equal(h.grad, _grad_unit(s, n))
    h64 = s["h"][:n].double()
    z = torch.cat([h64 @ s["w"][v : v + 16384].double().T for v in range(0, V, 16384)], 1)
    p = torch.softmax(z, -1)
    cols = torch.cat([t, torch.arange(0, V, 4099, device="cuda")]).unique()
    dz = -p[:, cols]
    hit = cols[None, :] == t[:, None]
    dz[hit] += 1.0
    ref = dz.T @ h64  # dL/dW[cols] of sum(logp)
    err = (w.grad[cols].double() - ref).abs().max() / ref.abs().max()
    assert err < 1e-2


def _grad_unit(s, n):
    h = s["h"][:n].clone().requires_grad_(True)
    _run(s, h, s["t"][:n])[0].sum().backward()
    return h.grad


def test_shared_strict_backward_skips_frozen_head_and_ignores_tf32(setup):
    """Fixes in the shared ``sm90_deterministic_linear_logp`` backward."""
    from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

    s = setup
    m = torch.backends.cuda.matmul

    def grad(tf32: bool):
        saved = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        try:
            h = s["h"][:33].clone().requires_grad_(True)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            sm90_deterministic_linear_logp(h, s["w"], s["t"][:33])[0].sum().backward()
            peak = torch.cuda.max_memory_allocated() - base
        finally:
            torch.set_float32_matmul_precision(saved)
        return h.grad, peak

    g0, peak = grad(False)
    g1, _ = grad(True)
    assert torch.equal(g0, g1)
    # FP32 weight copy (4.7 GB) + logits; no [V, D] FP32 weight gradient on top.
    assert peak < 7.5 * 2**30
    del m


def test_fails_closed(setup):
    s = setup
    c = s["contract"]
    with pytest.raises(SelectedLogpContractError):
        s["op"](s["h"][:4], s["w"][:-64], s["t"][:4], contract=c)
    with pytest.raises(SelectedLogpContractError):
        s["op"](s["h"][:4].float(), s["w"], s["t"][:4], contract=c)
    bad = s["t"][:4].clone()
    bad[0] = V
    with pytest.raises(SelectedLogpContractError):
        s["op"](s["h"][:4], s["w"], bad, contract=c)
    with pytest.raises(SelectedLogpContractError):
        s["op"](s["h"][:4], s["w"], s["t"][:4], contract=c, temperature=0.0)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_tp2_distributed_matches_tp1():
    import torch.multiprocessing as mp

    import socket

    with socket.socket() as sock:  # a free port, not a fixed one
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_tp2_worker, args=(port,), nprocs=2, join=True)


def _tp2_worker(rank: int, port: int):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    from rl_engine.ops.logprob.k31_selected_logp import k31_selected_logp

    contract = kimi_k31_selected_logp_contract(K31_CONFIG)
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(V, D, device="cuda", generator=g) * 0.02).bfloat16()
    h = torch.randn(32, D, device="cuda", generator=g).bfloat16()
    t = torch.randint(0, V, (32,), device="cuda", generator=g)
    ref = k31_selected_logp(h, w, t, contract=contract)
    lo, hi = contract.shard_bounds(2, rank)
    got = k31_selected_logp(
        h, w[lo:hi].contiguous(), t, contract=contract, tp_group=dist.group.WORLD
    )
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    dist.destroy_process_group()
