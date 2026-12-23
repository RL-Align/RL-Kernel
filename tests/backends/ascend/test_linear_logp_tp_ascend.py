# SPDX-License-Identifier: Apache-2.0
"""Run directly under torchrun with --device npu for the HCCL comparison."""

import argparse
import json
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from rl_engine.backends.ascend.logprob import linear_logp as linear


class _CpuKernels:
    """Test only the host schedule and VJP, independently of Ascend C."""

    @staticmethod
    def lm_head_ascend(x, w, b, fp32):
        return torch.nn.functional.linear(
            x.double(), w.double(), None if b is None else b.double()
        ).float()

    @classmethod
    def fused_linear_logp_ascend_tiles(cls, x, w, b, ids, scale, bounds):
        return torch.stack(
            [
                cls.fused_linear_logp_ascend_stats(
                    x, w[lo:hi], None if b is None else b[lo:hi], ids - lo, scale
                )
                for lo, hi in bounds.tolist()
            ]
        )

    @classmethod
    def fused_linear_logp_ascend_stats(cls, x, w, b, ids, scale):
        logits = cls.lm_head_ascend(x, w, b, True)
        if scale is not None:
            logits.mul_(scale[:, None])
        m = logits.amax(1)
        total = (logits - m[:, None]).exp().sum(1)
        owner = (ids >= 0) & (ids < len(w))
        target = logits.gather(1, ids.clamp(0, len(w) - 1)[:, None]).flatten()
        return torch.stack((m, total, target.masked_fill(~owner, 0)), dim=1)


def _bits(a, b, name, device):
    a, b = a.cpu().contiguous(), b.cpu().contiguous()
    unequal = (
        (a.view(torch.uint8) != b.view(torch.uint8)).reshape(a.numel(), a.element_size()).any(1)
    )
    record = dict(
        tensor=name,
        compared_elements=a.numel(),
        bit_mismatch_count=int(unequal.sum()),
        max_abs_diff=float((a.float() - b.float()).abs().max()) if a.numel() else 0,
        first_mismatch=int(unequal.nonzero()[0].item()) if unequal.any() else None,
        non_finite_count=int((~torch.isfinite(a) | ~torch.isfinite(b)).sum()),
        actual_backend="ascend" if device == "npu" else "cpu_simulation",
        actual_kernel=(
            "fused_linear_logp_ascend_tiles+rowwise" if device == "npu" else "_CpuKernels"
        ),
    )
    print(json.dumps(record), flush=True)
    assert not record["bit_mismatch_count"] and not record["non_finite_count"]


def _compare(op, device, group, rows=7, vocab=264):
    rank = dist.get_rank(group) if group is not None else 0
    world = dist.get_world_size(group) if group is not None else 1
    lo, hi = rank * vocab // world, (rank + 1) * vocab // world
    torch.manual_seed(563)
    real = min(vocab, 257)
    x, w, b = (torch.randn(*shape) / 16 for shape in ((rows, 17), (vocab, 17), (vocab,)))
    w[real:] = float("nan")
    ids = torch.arange(rows) * 47 % real
    if rows:
        ids[-1] = real - 1
    upstream = torch.randn(rows)
    scale = torch.linspace(0.5, 1.5, rows)

    def run(start, end, tp, chunk):
        args = [v.to(device).detach().requires_grad_() for v in (x, w[start:end], b[start:end])]
        result = op(
            args[0],
            args[1],
            ids.to(device),
            args[2],
            tp_group=tp,
            vocab_start_index=start,
            global_vocab_size=vocab,
            real_vocab_size=real,
            strict=True,
            chunk_rows=chunk,
            inverse_temperature=scale.to(device),
        )
        return (
            result.detach().cpu(),
            *(g.cpu() for g in torch.autograd.grad(result, args, upstream.to(device))),
        )

    # tp_group=None must stay local even inside an initialized DP/CP world.
    full = run(0, vocab, None, 3)
    assert op.last_run["tp_world_size"] == 1
    actual = run(lo, hi, group, 2)
    if world > 1 and vocab == 257:
        # A new operator on one rank must be able to borrow the group cache.
        if rank == 0 and device == "npu":
            op = linear.FusedLinearLogpAscendOp()
        again = run(lo, hi, group, 2)
        for a, b_grad in zip(actual, again, strict=True):
            assert torch.equal(a.contiguous().view(torch.uint8), b_grad.contiguous().view(torch.uint8))
    assert not op.last_run["fallback"]
    oracle = [v.double().requires_grad_() for v in (x, w[:real], b[:real])]
    logits = torch.nn.functional.linear(*oracle) * scale.double()[:, None]
    ref = logits.log_softmax(-1).gather(1, ids[:, None]).flatten()
    dx, dw, db = torch.autograd.grad(ref, oracle, upstream.double())
    for expected, value in zip((ref, dx, dw, db), full, strict=True):
        torch.testing.assert_close(value[: len(expected)].double(), expected, atol=1e-5, rtol=0)
    assert not full[2][real:].count_nonzero() and not full[3][real:].count_nonzero()
    for i, name in enumerate(("logp", "dHidden", "dWeight", "dBias")):
        _bits(actual[i], full[i] if i < 2 else full[i][lo:hi], name, device)


def _simulate(group):
    op = object.__new__(linear.FusedLinearLogpAscendOp)
    with (
        patch.object(op, "_ascend_supported", return_value=True),
        patch.object(linear, "_C_npu", _CpuKernels),
        patch.object(
            linear, "collective_for_group",
            lambda group, device, **_: linear.TorchDistributedDeterministicCollective(group, device),
        ),
        patch.object(linear, "_rowwise_fp32", lambda a, b: (a.double() @ b.double()).float()),
    ):
        for rows, vocab in ((7, 264), (7, 257), (1, 520), (0, 264), (129, 32)):
            _compare(op, "cpu", group, rows, vocab)
        if group is not None:
            rank, world = dist.get_rank(group), dist.get_world_size(group)
            with pytest.raises(ValueError, match="partition"):
                op(
                    torch.ones(1, 2),
                    torch.ones(3, 2),
                    torch.tensor([1]),
                    tp_group=group,
                    vocab_start_index=0,
                    global_vocab_size=3 * world,
                )
            with pytest.raises(ValueError, match="agree"):
                op(
                    torch.ones(1, 2),
                    torch.ones(3, 2),
                    torch.tensor([rank]),
                    tp_group=group,
                    vocab_start_index=3 * rank,
                    global_vocab_size=3 * world,
                )


def test_cpu_schedule():
    _simulate(None)


def test_strict_no_fallback(monkeypatch):
    op = object.__new__(linear.FusedLinearLogpAscendOp)
    args = torch.ones(1, 2), torch.ones(3, 2), torch.tensor([0])
    with pytest.raises(RuntimeError, match="strict Ascend"):
        op(*args, strict=True)
    monkeypatch.setenv("RL_KERNEL_MODE", "auto")
    op(*args)
    assert op.last_run["fallback"]
    with pytest.raises(ValueError, match="target dtype"):
        op(*args[:2], args[2].float())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    device = parser.parse_args().device
    if device == "npu":
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl" if device == "npu" else "gloo")
    try:
        if device == "cpu":
            _simulate(dist.group.WORLD)
        else:
            for size in (257, 264, 520):
                _compare(linear.FusedLinearLogpAscendOp(), device, dist.group.WORLD, vocab=size)
    finally:
        dist.destroy_process_group()
