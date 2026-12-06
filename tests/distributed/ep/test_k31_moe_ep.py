# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU tests for Kimi-K3.1 expert parallelism (RFC #924 item 32).

Single GPU: the reference expert kernels are row-local and the synthesized expert slices are
shard invariant, so the EP = 1 layer gives the same bytes for any token split. Two or more
GPUs: a real NCCL EP group (EP = 2 or 4, reduced FFN) must match the EP = 1 layer byte for byte
(forward, selected logp, input gradient, selected ids) and record the EP = 1 routing exactly.
The full matrix (EP 4/8/16, real FFN) is ``scripts/check_k31_moe_ep.py``.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.kimi_k31 import moe_ep as M


def _has_ext() -> bool:
    try:
        from rl_engine import _C
    except ImportError:
        return False
    return all(
        hasattr(_C, s)
        for s in (
            "k31_grouped_expert_lora_down",
            "k31_moe_combine",
            "k31_router_topk",
            "k31_gate_gemm",
            "situ_glu_fwd",
            "k31_fixture_synth_mxfp4",
            "k31_ep_token_ownership_map",
        )
    )


pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(torch.version.hip is not None, reason="CUDA only"),
    pytest.mark.skipif(not _has_ext(), reason="rl_engine._C lacks the K3.1 kernels"),
]

FFN, VOCAB = 128, 4096
CFG = M.K31EPFixtureConfig(ffn=FFN, vocab=VOCAB)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
    )


def test_grouped_rows_matmul_is_row_local():
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(300, 512, generator=g, device=dev).bfloat16()
    w = (torch.randn(5, 64, 512, generator=g, device=dev) / 20).bfloat16()
    ids = torch.randint(0, 5, (300,), generator=g, device=dev, dtype=torch.int32)
    full = M.grouped_rows_matmul(x, w, ids)
    perm = torch.randperm(300, generator=g, device=dev)
    part = M.grouped_rows_matmul(x[perm[:17]], w, ids[perm[:17]])
    assert _same(part, full[perm[:17]])
    assert _same(M.grouped_rows_matmul(x[perm], w, ids[perm]), full[perm])
    ref = torch.einsum("mk,mnk->mn", x.float(), w.float()[ids.long()])
    assert torch.allclose(full.float(), ref, atol=2e-2, rtol=2e-2)


def test_expert_synthesis_is_shard_invariant():
    dev = torch.device("cuda")
    full = M.synth_expert_weights(range(0, 12), 2 * FFN, M.K31_LATENT, 7, dev)
    part = M.synth_expert_weights(range(5, 9), 2 * FFN, M.K31_LATENT, 7, dev)
    assert _same(part, full[5:9])
    std = full.float().std().item()
    assert 0.25 / M.K31_LATENT**0.5 < std < 4.0 / M.K31_LATENT**0.5


@pytest.fixture(scope="module")
def ep1():
    dev = torch.device("cuda")
    return M.K31LatentMoEEP(CFG, M.K31ExpertOwnership.contiguous(1), 0, None, device=dev)


def test_ep1_layer_is_token_split_invariant(ep1):
    x, t, d = ep1.make_tokens(0, 40)
    whole = ep1.forward(x, t, token_base=0, dout=d)
    assert torch.isfinite(whole.out.float()).all() and torch.isfinite(whole.dx).all()
    assert (whole.logp < 0).all() and whole.logp.std() > 0.1
    parts = [(0, 13), (13, 13), (13, 40)]
    outs = []
    for lo, hi in parts:
        xx, tt, dd = ep1.make_tokens(lo, hi - lo)
        assert _same(xx, x[lo:hi])
        outs.append(ep1.forward(xx, tt, token_base=lo, dout=dd))
    for key in ("out", "logp", "dx", "ids16"):
        assert _same(torch.cat([getattr(o, key) for o in outs]), getattr(whole, key)), key
    rep = M.validate_ep_traces([whole.trace], whole.ids16.cpu(), ep1.own)
    assert rep["pass"], rep


def test_ep1_replay_and_controls(ep1):
    x, t, d = ep1.make_tokens(100, 24)
    a = ep1.forward(x, t, token_base=100, dout=d, diag=True)
    r = ep1.forward(x, t, token_base=100, dout=d, replay_ids=a.ids16)
    for key in ("out", "logp", "dx", "ids16"):
        assert _same(getattr(r, key), getattr(a, key)), key
    bad = a.ids16.clone()
    bad[3, 15] = next(e for e in range(896) if e not in set(bad[3].tolist()))
    rb = ep1.forward(x, t, token_base=100, replay_ids=bad)
    diff = (rb.logp != a.logp).nonzero().flatten().tolist()
    assert diff == [3]
    with pytest.raises(M.K31EPError) as err:
        dup = a.ids16.clone()
        dup[0, 1] = dup[0, 0]
        ep1.forward(x, t, token_base=100, replay_ids=dup)
    assert err.value.code == "replay_duplicate_expert"
    for order in M.CONTROL_COMBINE_ORDERS:
        c = ep1.forward(x, t, token_base=100, combine_order=order, diag=True)
        # The combine output is cast to BF16, which hides most FP32 reorderings on a small
        # batch; the FP32 sum itself changes.
        assert not _same(c.lat_fp32, a.lat_fp32), order
        assert not M.validate_ep_traces([c.trace], a.ids16.cpu(), ep1.own)["pass"]
    with pytest.raises(M.K31EPError):
        ep1.forward(x, t, token_base=100, combine_order="reverse")


def test_ep1_empty_tokens(ep1):
    x, t, d = ep1.make_tokens(0, 0)
    r = ep1.forward(x, t, token_base=0, dout=d)
    assert r.out.shape == (0, M.K31_HIDDEN) and r.logp.shape == (0,) and r.dx.shape[0] == 0


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _has_sm90_moe() -> bool:
    try:
        from rl_engine import _C
    except ImportError:
        return False
    return hasattr(_C, "sm90_moe_fc1_swiglu_quant_forward") and hasattr(_C, "sm90_moe_bwd_dx")


@pytest.mark.skipif(_is_sm90(), reason="checks the fail-closed path off SM90")
def test_sm90mx_experts_fail_closed_off_sm90():
    with pytest.raises(M.K31EPError) as err:
        M.K31Sm90MxExperts([0, 1], latent=M.K31_LATENT, ffn=256, seed=0, device="cuda")
    assert err.value.code == "sm90_required"


@pytest.mark.skipif(not _is_sm90() or not _has_sm90_moe(), reason="needs KERNEL_ALIGN_MOE_SM90=1")
def test_sm90mx_ep1_layer_is_token_split_invariant():
    dev = torch.device("cuda")
    cfg = M.K31EPFixtureConfig(ffn=256, vocab=VOCAB)
    m = M.K31LatentMoEEP(
        cfg, M.K31ExpertOwnership.contiguous(1), 0, None, device=dev, expert_backend="sm90mx"
    )
    x, t, d = m.make_tokens(0, 48)
    whole = m.forward(x, t, token_base=0, dout=d)
    assert torch.isfinite(whole.dx).all()
    outs = [
        m.forward(
            *m.make_tokens(lo, hi - lo)[:2], token_base=lo, dout=m.make_tokens(lo, hi - lo)[2]
        )
        for lo, hi in ((0, 5), (5, 48))
    ]
    for key in ("out", "logp", "dx", "ids16"):
        assert _same(torch.cat([getattr(o, key) for o in outs]), getattr(whole, key)), key


# --------------------------------------------------------------------------- multi-GPU


_WORLD = 4 if torch.cuda.device_count() >= 4 else 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, world: int, port: int, queue) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=10),
    )
    try:
        own = M.K31ExpertOwnership.contiguous(world)
        M.check_group_ownership(own)
        model = M.K31LatentMoEEP(CFG, own, rank, None, device=dev)
        counts = [7, 0, 30, 1][:world] if world == 4 else [9, 25]
        base, n = sum(counts[:rank]), counts[rank]
        x, t, d = model.make_tokens(base, n)
        res = model.forward(x, t, token_base=base, dout=d)
        rep = model.forward(x, t, token_base=base, dout=d, replay_ids=res.ids16)
        parts: list | None = [None] * world if rank == 0 else None
        payload = {k: getattr(res, k).cpu() for k in ("out", "logp", "dx", "ids16")}
        payload["trace"] = res.trace
        payload["replay_equal"] = all(
            _same(getattr(rep, k), getattr(res, k)) for k in ("out", "logp", "dx")
        )
        dist.gather_object(payload, parts, dst=0)
        # A rank declaring another EP size makes every rank fail before any dispatch.
        code = None
        try:
            M.check_group_ownership(M.K31ExpertOwnership.contiguous(1) if rank == 1 else own)
        except M.K31EPError as exc:
            code = exc.code
        codes: list = [None] * world
        dist.all_gather_object(codes, code)
        if rank == 0:
            assert parts is not None
            ref = M.K31LatentMoEEP(
                CFG,
                M.K31ExpertOwnership.contiguous(1),
                0,
                None,
                device=dev,
                replicated=model.replicated,
            )
            xg, tg, dg = ref.make_tokens(0, sum(counts))
            r1 = ref.forward(xg, tg, token_base=0, dout=dg)
            out: dict[str, object] = {
                k: _same(torch.cat([p[k] for p in parts]), getattr(r1, k).cpu())
                for k in ("out", "logp", "dx", "ids16")
            }
            out["trace"] = M.validate_ep_traces([p["trace"] for p in parts], r1.ids16.cpu(), own)[
                "pass"
            ]
            out["replay"] = all(p["replay_equal"] for p in parts)
            out["codes"] = codes
            queue.put(out)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawns its own ranks")
def test_nccl_ep_matches_ep1():
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_worker, args=(_WORLD, _free_port(), queue), nprocs=_WORLD, join=True)
    res = queue.get(timeout=60)
    assert res["codes"] == ["ep_world_mismatch"] * _WORLD
    assert res == {
        **res,
        "out": True,
        "logp": True,
        "dx": True,
        "ids16": True,
        "trace": True,
        "replay": True,
    }
