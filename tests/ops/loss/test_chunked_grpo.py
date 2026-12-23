# SPDX-License-Identifier: Apache-2.0
import os
import weakref

import pytest
import torch
import torch.distributed as dist

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp
from rl_engine.runtime.registry import kernel_registry
from rl_engine.validation.reports.training_step import TrainingStep

DEVICE = os.environ.get("RLK_LOSS_DEVICE", "cpu")
if DEVICE == "npu":
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", 0)))


@pytest.mark.parametrize("kind", ["sampled", "full"])
@pytest.mark.parametrize("seq", [True, False])
def test_statistics(kind, seq):
    torch.manual_seed(17)
    x, w, b = [
        torch.randn(*s, device=DEVICE, requires_grad=True) for s in [(2, 3, 4), (19, 4), (19,)]
    ]
    z = torch.nn.functional.linear(x, w, b)
    ref = torch.randn_like(z, requires_grad=True)
    old = torch.full((2, 3), -3.0, device=DEVICE, requires_grad=True)
    a = torch.tensor([-0.7, 0.8], device=DEVICE, requires_grad=True)
    ids = torch.tensor([[0, 2, -100], [7, 3, 16]], device=DEVICE)
    mask = ids >= 0
    keep = torch.ones_like(z, dtype=torch.bool)
    keep[..., 1] = False
    keep[..., 17:] = False

    def oracle(t):
        return (t.cpu().double() / 1.3).masked_fill(~keep.cpu(), -torch.inf).log_softmax(-1)

    lp = oracle(z)
    other = oracle(ref.detach())
    p = lp.exp()
    h = -(p * lp.masked_fill(~keep.cpu(), 0)).sum(-1)
    gap = (other - lp).masked_fill(~keep.cpu(), 0)

    def select(v):
        return v.gather(-1, ids.cpu().clamp_min(0)[..., None]).squeeze(-1)

    d = select(gap)
    k = d.exp() - d - 1 if kind == "sampled" else -(p * gap).sum(-1)
    ratio = (select(lp) - old.detach().cpu()).exp()
    adv = a.detach().cpu()[:, None]
    policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)

    def mean(t):
        return (
            torch.stack([r[m].mean() for r, m in zip(t, mask.cpu(), strict=True)]).mean()
            if seq
            else t[mask.cpu()].mean()
        )

    gold = mean(policy) + 0.2 * mean(k) - 0.03 * mean(h)
    grads = torch.autograd.grad(gold, (x, w, b), retain_graph=True)
    op = kernel_registry.get_op("chunked_grpo", DEVICE)
    for chunk in (1, 4, 9):
        r = op(
            z,
            ids,
            old,
            a,
            mask,
            ref_logits=ref,
            real_vocab=17,
            vocab_mask=keep,
            temperature=1.3,
            chunk_rows=chunk,
            entropy_coef=0.03,
            beta=0.2,
            sequence_mean=seq,
            kl_kind=kind,
        )
        assert r.backend.startswith("ascend" if DEVICE == "npu" else "pytorch")
        torch.testing.assert_close(r.loss.cpu(), gold.float().cpu())
        actual = torch.autograd.grad(
            r.loss, (x, w, b, ref, old, a), retain_graph=True, allow_unused=True
        )
        assert actual[3:] == (None, None, None)
        for g, e in zip(actual[:3], grads, strict=True):
            torch.testing.assert_close(g.cpu(), e.cpu())
        if chunk == 1:
            first = r.logp.detach().cpu()
        else:
            assert torch.equal(first.view(torch.int32), r.logp.detach().cpu().view(torch.int32))


@pytest.mark.parametrize("length", [0, 7])
def test_ignored(length):
    op = kernel_registry.get_op("chunked_grpo", DEVICE)
    z = torch.full((2, length, 17), float("nan"), device=DEVICE, requires_grad=True)
    ids = torch.full((2, length), -100, device=DEVICE)
    r = op(
        z,
        ids,
        ids.float(),
        torch.ones(2, device=DEVICE),
        ids >= 0,
        ref_logits=z,
        entropy_grad=False,
    )
    assert not r.entropy.requires_grad and r.loss.item() == 0
    r.loss.backward()
    assert not z.grad.any()


def test_native_and_rejection():
    op = kernel_registry.get_op("chunked_grpo", DEVICE)
    z = torch.randn(2, 7, 257, device=DEVICE, requires_grad=True)
    ref = torch.randn_like(z)
    ids = torch.arange(14, device=DEVICE).reshape(2, 7)
    old = torch.full_like(ids, -5.0, dtype=torch.float32)
    adv = torch.tensor([-1.0, 1.0], device=DEVICE)
    mask = ids > 1
    native = NativeGRPOLossOp().apply(z, ref, ids, old, adv, mask, beta=0.1)
    r = op(z, ids, old, adv, mask, ref_logits=ref, beta=0.1, chunk_rows=3)
    for x, y in zip(native, r[:3], strict=True):
        torch.testing.assert_close(x, y)
    torch.testing.assert_close(
        torch.autograd.grad(native[0], z)[0], torch.autograd.grad(r.loss, z)[0]
    )
    with pytest.raises(ValueError, match="vocabulary"):
        op(z, ids, old, adv, mask, ref_logits=ref, vocab_mask=torch.zeros_like(z, dtype=torch.bool))
    with pytest.raises(ValueError, match="full KL"):
        op(z, ids, old, adv, mask, ref_logp=old, kl_kind="full")
    with pytest.raises(ValueError, match="non-finite"):
        op(z * torch.nan, ids, old, adv, mask, ref_logp=old)


def test_storage():
    x = torch.ones(17)
    ref = weakref.ref(x)
    timer = TrainingStep("cpu")
    with timer.region("step"), timer.region("communication"):
        report = timer.report(parameters=[x[1:]], gradients=[x], optimizer=[])
    assert report["live_storage_bytes"]["parameters"] == 68
    assert report["live_storage_bytes"]["gradients"] == 0
    assert report["live_storage_bytes"]["logits"] is None
    del x
    assert ref() is None
    assert timer.report()["elapsed_ms"]["step"] >= 0


def test_tp():
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("hccl" if DEVICE == "npu" else "gloo")
    try:
        rank = dist.get_rank() if world > 1 else 0
        width = 64 // world
        bounds = tuple((i * width, (i + 1) * width) for i in range(world))
        c = LogprobContract(
            role="train",
            dtype="fp32",
            mask=MaskSpec(4, (True, True, False, True)),
            sharding=ShardingSpec(rank, world, bounds, 61, 64),
            reduction=ReductionSpec(),
        )
        torch.manual_seed(123)
        z = torch.randn(2, 2, 64).to(DEVICE).requires_grad_()
        ids = torch.tensor([[60, 0], [-100, 32]], device=DEVICE)
        old = torch.full_like(ids, -4.0, dtype=torch.float32)
        adv = torch.tensor([1.0, -1.0], device=DEVICE)
        op = kernel_registry.get_op("chunked_grpo", DEVICE)
        lo, hi = bounds[rank]
        local = z[..., lo:hi].detach().contiguous().requires_grad_()
        r = op.vocab_parallel(
            local,
            ids,
            old,
            adv,
            old,
            contract=c,
            tp_group=dist.group.WORLD,
            num_vocab_tiles=8,
            chunk_rows=3,
            entropy_coef=0.1,
        )
        gold = op(z, ids, old, adv, ids >= 0, ref_logp=old, real_vocab=61, entropy_coef=0.1)
        torch.testing.assert_close(r.loss, gold.loss)
        r.loss.backward()
        gold.loss.backward()
        torch.testing.assert_close(local.grad, z.grad[..., lo:hi])
    finally:
        if world > 1:
            dist.destroy_process_group()


@pytest.mark.skipif(DEVICE != "npu", reason="Ascend reduction schedule")
def test_npu_logp_chunk_tail_bits():
    torch.manual_seed(17)
    x, w, b = [torch.randn(*s, device=DEVICE) for s in [(2, 3, 4), (19, 4), (19,)]]
    z = torch.nn.functional.linear(x, w, b).requires_grad_()
    ids = torch.tensor([[0, 2, -100], [7, 3, 16]], device=DEVICE)
    keep = torch.ones_like(z, dtype=torch.bool)
    keep[..., 1] = False
    old = torch.full((2, 3), -3.0, device=DEVICE)
    op = kernel_registry.get_op("chunked_grpo", DEVICE)

    def run(chunk):
        result = op(
            z,
            ids,
            old,
            z.new_ones(2),
            ids >= 0,
            ref_logp=old,
            real_vocab=17,
            vocab_mask=keep,
            temperature=1.3,
            chunk_rows=chunk,
        )
        return result.logp.detach().cpu().contiguous().view(torch.int32)

    expected = run(1)
    for chunk in (2, 4, 6):
        assert torch.equal(expected, run(chunk))


@pytest.mark.skipif(DEVICE != "npu", reason="Ascend C sampled statistics")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sampled_stats_tail_and_mask(dtype):
    torch.manual_seed(31)
    op = kernel_registry.get_op("chunked_grpo", DEVICE)
    x = torch.randn(2, 3, 4097, device=DEVICE, dtype=dtype)
    x[0, 1] = torch.nan
    x[..., -2] = -torch.inf
    x.requires_grad_()
    ids = torch.tensor([[0, -100, 4096], [3, 7, 4096]], device=DEVICE)
    mask = ids >= 0
    old = torch.full((2, 3), -8.0, device=DEVICE)
    adv = torch.tensor([-0.4, 0.6], device=DEVICE)
    ref = torch.randn_like(x)

    def run(chunk):
        out = op(
            x,
            ids,
            old,
            adv,
            mask,
            ref_logits=ref,
            beta=0.02,
            entropy_coef=0.1,
            chunk_rows=chunk,
        )
        assert out.backend == "ascend.grpo_stats_ascend"
        grad = torch.autograd.grad(out.loss, x)[0]
        assert torch.isfinite(grad).all() and not grad[0, 1].count_nonzero()
        return out.logp, out.entropy.reshape(1), grad

    first = run(1)
    for chunk in (4, 6):
        for left, right in zip(first, run(chunk), strict=True):
            assert torch.equal(
                left.detach().cpu().view(torch.uint8), right.detach().cpu().view(torch.uint8)
            )


@pytest.mark.skipif(DEVICE != "npu", reason="Ascend C wave boundaries")
def test_sampled_stats_across_waves():
    from rl_engine import _C_npu

    torch.manual_seed(45)
    logits = torch.randn(99, 257, device=DEVICE, dtype=torch.bfloat16)
    targets = torch.arange(99, device=DEVICE, dtype=torch.int32)
    stats = _C_npu.grpo_stats_ascend(logits, targets, 8)
    reference = torch.cat(
        [_C_npu.grpo_stats_ascend(x, y) for x, y in zip(logits.split(8), targets.split(8), strict=True)]
    )
    assert torch.equal(stats.cpu().view(torch.uint8), reference.cpu().view(torch.uint8))
    metadata = torch.cat((stats, torch.randn(99, 2, device=DEVICE)), dim=1)
    expected = _C_npu.grpo_grad_ascend(logits, targets, metadata, 8)
    for chunk in (1, 7, 49, 99):
        result = _C_npu.grpo_stats_ascend(logits, targets, chunk)
        grad = _C_npu.grpo_grad_ascend(logits, targets, metadata, chunk)
        assert torch.equal(stats.cpu().view(torch.uint8), result.cpu().view(torch.uint8))
        assert torch.equal(expected.cpu().view(torch.uint8), grad.cpu().view(torch.uint8))


@pytest.mark.skipif(DEVICE != "npu", reason="Ascend sampled loss")
def test_unmasked_loss_matches_general_path():
    from rl_engine.ops.loss.chunked_grpo import ChunkedGRPO

    torch.manual_seed(563)
    op = kernel_registry.get_op("chunked_grpo", DEVICE)
    logp, h, ref, old = [torch.randn(3, 7, device=DEVICE) for _ in range(4)]
    logp.requires_grad_()
    h.requires_grad_()
    adv = torch.tensor([-0.25, 0.0, 0.75], device=DEVICE)
    mask = torch.ones_like(logp, dtype=torch.bool)

    def run(fn):
        out = fn(logp, h, ref, old, adv, mask, beta=0.03, entropy_coef=0.02)
        return (*out[:5], *torch.autograd.grad(out.loss, (logp, h)))

    expected = run(lambda *a, **kw: ChunkedGRPO.from_statistics(op, *a, **kw))
    actual = run(op.from_statistics)
    for a, b in zip(expected, actual, strict=True):
        assert torch.equal(a.detach().cpu().reshape(-1).view(torch.uint8),
                           b.detach().cpu().reshape(-1).view(torch.uint8))
