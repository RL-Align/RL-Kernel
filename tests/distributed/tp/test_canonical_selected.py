# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent dense checks and every-rank comparisons for packed log probabilities."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.canonical_tp import CanonicalTP, TPShard
from rl_engine.reference.logprob.canonical_selected import linear_selected_logp, selected_logp


def _single():
    return CanonicalTP((TPShard(0, 16),), real_size=11, tile_size=4)


def _inputs(dtype):
    rng = torch.Generator().manual_seed(18)
    x = (torch.randn(7, 5, generator=rng) * 0.5).to(dtype)
    w = (torch.randn(16, 5, generator=rng) * 0.5).to(dtype)
    ids = torch.tensor([0, 7, -100, 8, 10, 9999, 7], dtype=torch.int32)
    mask = torch.tensor([True, True, False, True, True, False, True])
    dy = torch.randn(7, generator=rng)
    x[~mask] = torch.nan
    w[11:] = torch.nan
    dy[~mask] = torch.nan
    return x, w, ids, mask, dy


@pytest.mark.parametrize("size", [1, 3, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("project", [False, True])
def test_against_dense_fp64(size, dtype, project):
    x, w, ids, mask, dy = _inputs(dtype)
    target = ids[mask].long()
    if project:
        inputs = [x.requires_grad_(), w.requires_grad_()]
        out = linear_selected_logp(x, w, ids, tp=_single(), active_mask=mask, chunk_size=size)
        oracle = [x.detach().double().requires_grad_(), w.detach().double().requires_grad_()]
        score = oracle[0][mask] @ oracle[1][:11].t()
    else:
        logits = (x.float() @ w.float().t()).to(dtype).requires_grad_()
        inputs = [logits]
        out = selected_logp(logits, ids, tp=_single(), active_mask=mask, chunk_size=size)
        oracle = [logits.detach().double().requires_grad_()]
        score = oracle[0][mask, :11]
    ref = score.log_softmax(-1).gather(1, target[:, None]).squeeze(1)
    ref.backward(dy[mask].double())
    out.backward(dy)
    assert out.dtype == torch.float32
    assert not out[~mask].count_nonzero()
    torch.testing.assert_close(out[mask], ref.float(), atol=1e-6, rtol=1e-6)
    assert not inputs[0].grad[~mask].count_nonzero()
    if project:
        assert not w.grad[11:].count_nonzero()
    else:
        assert not logits.grad[:, 11:].count_nonzero()
    for value, expected in zip(inputs, oracle, strict=True):
        assert torch.isfinite(value.grad).all()
        torch.testing.assert_close(value.grad, expected.grad.to(dtype))


def _bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _compare_group(plan, dtype):
    x, w, ids, mask, dy = _inputs(dtype)
    shard = slice(plan.local.start, plan.local.end)
    logits = (x.float() @ w.float().t()).to(dtype).requires_grad_()
    local = logits.detach()[:, shard].requires_grad_()
    expected = selected_logp(logits, ids, tp=_single(), active_mask=mask, chunk_size=3)
    result = selected_logp(local, ids, tp=plan, active_mask=mask, chunk_size=3)
    expected.backward(dy)
    result.backward(dy)
    _bits(result, expected)
    _bits(local.grad, logits.grad[:, shard])

    local_x = x.clone().requires_grad_()
    local_w = w[shard].clone().requires_grad_()
    expected = linear_selected_logp(
        x.requires_grad_(), w.requires_grad_(), ids, tp=_single(), active_mask=mask, chunk_size=3
    )
    result = linear_selected_logp(local_x, local_w, ids, tp=plan, active_mask=mask, chunk_size=3)
    expected.backward(dy)
    result.backward(dy)
    _bits(result, expected)
    _bits(local_x.grad, x.grad)
    _bits(local_w.grad, w.grad[shard])


def _worker(rank, path):
    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        # Rank zero owns the last targets, or only padding in the second layout.
        for split in (8, 12):
            plan = CanonicalTP(
                (TPShard(split, 16), TPShard(0, split)), 11, 4, group=dist.group.WORLD
            )
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                _compare_group(plan, dtype)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_every_rank_matches_single(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


def test_large_common_shift_and_masked_nan():
    logits = torch.full((2, 16), 1e20, requires_grad=True)
    result = selected_logp(
        logits, torch.tensor([10, -1]), tp=_single(), active_mask=torch.tensor([True, False])
    )
    _bits(result, torch.tensor([-torch.tensor(11.0).log(), 0.0]))
    result.backward(torch.tensor([1.0, torch.nan]))
    assert not logits.grad[1].count_nonzero()


@pytest.mark.parametrize("count", [0, 3])
def test_no_active_rows(count):
    x = torch.full((count, 5), torch.nan, requires_grad=True)
    w = torch.ones(16, 5, requires_grad=True)
    ids = torch.full((count,), -100)
    out = linear_selected_logp(x, w, ids, tp=_single(), active_mask=torch.zeros_like(ids).bool())
    assert out.shape == (count,)
    out.sum().backward()
    for value in (out, x.grad, w.grad):
        assert not value.count_nonzero()


def test_frozen_hidden_and_saved_tensor_sizes():
    x, w, ids, mask, dy = _inputs(torch.float32)
    shapes = []

    def pack(value):
        shapes.append(value.shape)
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        out = linear_selected_logp(
            x, w.requires_grad_(), ids, tp=_single(), active_mask=mask, chunk_size=3
        )
    out.backward(dy)
    assert torch.isfinite(w.grad).all()
    assert all(len(s) <= 1 or s in (x.shape, w.shape) for s in shapes)


def test_reject_invalid_targets_and_geometry():
    x, w, ids, mask, _ = _inputs(torch.float32)
    with pytest.raises(RuntimeError, match="active targets"):
        linear_selected_logp(x, w, ids, tp=_single())
    with pytest.raises(ValueError, match="chunk_size"):
        selected_logp(x, ids, tp=_single(), chunk_size=0)
    with pytest.raises(ValueError, match="local logits"):
        selected_logp(x, ids, tp=_single())
    with pytest.raises(ValueError, match="weight"):
        linear_selected_logp(x, w[:-1], ids, tp=_single())
    with pytest.raises(ValueError, match="active_mask"):
        linear_selected_logp(x, w, ids, tp=_single(), active_mask=mask.long())


def test_autocast_and_frozen_weight():
    x, w, ids, mask, dy = _inputs(torch.float32)
    x.requires_grad_()
    expected = linear_selected_logp(x, w, ids, tp=_single(), active_mask=mask, chunk_size=2)
    expected.backward(dy)
    grad = x.grad
    x.grad = None
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = linear_selected_logp(x, w, ids, tp=_single(), active_mask=mask, chunk_size=2)
    actual.backward(dy)
    _bits(actual, expected)
    _bits(x.grad, grad)
    assert w.grad is None
