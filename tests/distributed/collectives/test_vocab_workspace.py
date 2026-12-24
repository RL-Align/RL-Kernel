# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun and RLK_PACK_DEVICE=cpu or npu."""

import os
import time

import pytest
import torch
import torch.distributed as dist

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.distributed.algorithms.vocab_workspace import VocabWorkspace
from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp


@pytest.mark.skipif(int(os.getenv("WORLD_SIZE", "1")) < 2, reason="requires torchrun")
def test_workspace():
    device = os.getenv("RLK_PACK_DEVICE", "cpu")
    if device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl" if device == "npu" else "gloo")
    group = dist.group.WORLD
    world, rank = dist.get_world_size(), dist.get_rank()
    size = (world + 1) * 512
    pool = VocabWorkspace(group, device, size)
    try:
        torch.manual_seed(100 + rank)
        rows = 69
        widths = [16] * world
        widths[0] += 8
        bounds = tuple((sum(widths[:i]), sum(widths[: i + 1])) for i in range(world))
        vocab = sum(widths)
        contract = LogprobContract(
            role="train",
            dtype="fp32",
            mask=MaskSpec(rows, (True,) * rows),
            sharding=ShardingSpec(rank, world, bounds, vocab - 3, vocab),
            reduction=ReductionSpec(),
        )
        args = dict(contract=contract, tp_group=group, num_vocab_tiles=vocab // 4)
        z = torch.randn(rows, widths[rank]).to(device).requires_grad_()
        ids = torch.arange(rows, device=device) % (vocab - 3)

        def run(op):
            result = op.apply_with_entropy(z, ids, **args)
            grad = torch.autograd.grad(sum(t.sum() for t in result), z)[0]
            return [t.detach().cpu().contiguous().view(torch.int32) for t in (*result, grad)]

        reference = run(VocabParallelLogprobOp())
        op = VocabParallelLogprobOp(workspace=pool)
        start = time.perf_counter()
        first = run(op)
        if device == "npu":
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                second = run(op)
            assert pool.waits == 1
        else:
            second = run(op)
        elapsed = time.perf_counter() - start
        assert all(
            torch.equal(a, b) and torch.equal(a, c)
            for a, b, c in zip(reference, first, second, strict=True)
        )
        assert pool.workspace_size_bytes == size and pool.transfers == 14
        assert pool.signature(object(), z.device) == -1
        with pytest.raises(ValueError, match="preflight"):
            run(VocabParallelLogprobOp(workspace=None if rank == 0 else pool))
        bad = ids.clone()
        if rank == 0:
            bad[0] = vocab
        with pytest.raises(ValueError, match="preflight|active target"):
            op(z, bad, **args)
        # The workspace must retire before backward, while the graph is still live.
        y, _ = op(z, ids, **args)
        pool.close()
        assert torch.isfinite(torch.autograd.grad(y.sum(), z)[0]).all()
        assert pool.workspace_size_bytes == 0
        with pytest.raises(ValueError, match="workspace"):
            run(op)
        print(
            dict(
                rank=rank,
                two_calls_seconds=elapsed,
                workspace_bytes=size,
                transfers=pool.transfers,
                stream_waits=pool.waits,
            )
        )
    finally:
        pool.close()
        dist.destroy_process_group()
