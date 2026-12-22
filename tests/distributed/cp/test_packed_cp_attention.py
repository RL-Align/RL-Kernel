# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare packed attention with independently unpacked full sequences."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.packed_cp_attention import run_packed_cp_attention
from rl_engine.reference.attention.cp_attention import DeterministicCPAttentionReferenceOp


def _check_shard(group, dtype):
    # Two sequences of 5 and 1 tokens, with an empty document in between.
    # CP2 splits the first as [0,1] [2,3] [4,-] [-,-], then the second as singleton blocks.
    if group is None:
        positions = [0, 1, 2, 3, 4, 5]
    elif dist.get_rank(group) == 0:
        positions = [0, 1, None, None, 5, None]
    else:
        positions = [2, 3, 4, None, None, None]

    def shard(full, fill):
        result = full.new_full((len(positions), *full.shape[1:]), fill)
        for local, logical in enumerate(positions):
            if logical is not None:
                result[local] = full[logical]
        return result

    generator = torch.Generator().manual_seed(641)

    def rand(heads):
        return torch.randn(6, heads, 8, generator=generator).to(dtype)

    q, k, v, dout = rand(4), rand(2), rand(2), rand(4)
    # Only one late query carries loss. Its KV gradients must reach rank zero.
    dout[:4] = 0
    dout[5:] = 0
    op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
    expected = []
    for seq in (slice(0, 5), slice(5, 6)):
        full = [x[seq].transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v, dout)]
        expected.append(op.backward_reference(*full, causal=True, scale=0.25, output_dtype=dtype))
    local = [shard(x, torch.nan).requires_grad_() for x in (q, k, v)]
    out = run_packed_cp_attention(*local, sequence_lengths=(5, 0, 1), cp_group=group, scale=0.25)
    out.backward(shard(dout, torch.nan))
    for result, field in zip(
        [out, *(x.grad for x in local)], ["out", "dq", "dk", "dv"], strict=True
    ):
        parts = [ref.out if field == "out" else getattr(ref.gradients, field) for ref in expected]
        full = torch.cat(parts, dim=2).squeeze(0).transpose(0, 1)
        assert torch.equal(result.contiguous().view(torch.uint8), shard(full, 0).view(torch.uint8))
    if group is not None and dist.get_rank(group) == 0:
        assert local[2].grad[:2].count_nonzero()


def _worker(rank, path):
    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        for dtype in (torch.float32, torch.bfloat16):
            _check_shard(dist.group.WORLD, dtype)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_ranks(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


def test_single_rank():
    _check_shard(None, torch.float32)


def test_empty_and_out_of_bounds():
    x = torch.empty(0, 2, 4, requires_grad=True)
    output = run_packed_cp_attention(x, x, x, sequence_lengths=(0,))
    output.sum().backward()
    assert x.grad.shape == x.shape
    with pytest.raises(ValueError, match="exceeds"):
        run_packed_cp_attention(x, x, x, sequence_lengths=(1,))
    with pytest.raises(ValueError, match="sequence"):
        run_packed_cp_attention(x, x, x, sequence_lengths=(-1,))
