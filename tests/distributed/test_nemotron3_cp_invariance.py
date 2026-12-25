# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Layout contracts and local adjoint checks for Nemotron-3 context parallelism."""

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.mamba2_cp import HybridCPTopologySpec, Mamba2CPContract


@pytest.mark.parametrize("cp", [1, 2, 4])
@pytest.mark.parametrize("length", [512, 550, 1000, 1024, 2048, 4096])
def test_contiguous_sequence_cuts(cp, length):
    plan = Mamba2CPContract.from_length(length, HybridCPTopologySpec(cp))
    assert sum(plan.sizes) == length
    assert all(n % 128 == 0 for n in plan.sizes[:-1])
    assert [i for rank in range(cp) for i in range(*plan.bounds(rank))] == list(range(length))
    if (length, cp) == (550, 2):
        assert plan.sizes == (256, 294)
    if (length, cp) == (1000, 4):
        assert plan.sizes == (256, 256, 256, 232)


@pytest.mark.parametrize(
    "offsets", [(1, 128, 232), (0, 127, 256), (0, 128, 128), (0, 128), (0, 256, 128), (0, True, 9)]
)
def test_bad_cuts(offsets):
    with pytest.raises(ValueError):
        Mamba2CPContract(HybridCPTopologySpec(2), offsets)


@pytest.mark.parametrize(
    "bad",
    [
        dict(cp_size=3),
        dict(tp_size=3),
        dict(tp_rank=-1),
        dict(tp_rank=1),
        dict(rope=True),
        dict(cp_size=True),
    ],
)
def test_bad_topology(bad):
    with pytest.raises(ValueError):
        HybridCPTopologySpec(**bad)


def test_geometry_and_local_length():
    plan = Mamba2CPContract.from_length(550, HybridCPTopologySpec(2))
    for bad in [dict(chunk_size=64), dict(halo=4), dict(state_dtype=torch.bfloat16)]:
        with pytest.raises(ValueError):
            replace(plan, **bad)
    with pytest.raises(ValueError):
        plan.validate_local(1, 256)
    with pytest.raises(ValueError):
        plan.bounds(2)
    with pytest.raises(ValueError):
        Mamba2CPContract.from_length(384, HybridCPTopologySpec(4))
    assert [HybridCPTopologySpec(4, 8, i).first_kv_head for i in range(8)] == [0] * 4 + [1] * 4


@pytest.mark.parametrize("reverse", [False, True])
def test_boundary_payloads(reverse):
    from rl_engine.backends.cuda.ssm.cp_comm import validate_boundary

    state = torch.zeros(1, 8, 64, 128)
    halo = torch.zeros(1, 8 * 96, 3, dtype=torch.float32 if reverse else torch.bfloat16)
    validate_boundary(state, halo, batch=1, heads=8, reverse=reverse)
    for a, b in [(state.bfloat16(), halo), (state, halo[..., :2]), (state, halo.half())]:
        with pytest.raises(ValueError):
            validate_boundary(a, b, batch=1, heads=8, reverse=reverse)


def test_ragged_order_excludes_wire_padding(monkeypatch):
    from rl_engine.backends.cuda.ssm import cp_comm

    sizes = (256, 256, 256, 232)
    rows = torch.arange(sum(sizes) * 6, dtype=torch.float32).view(2, -1, 3)
    shards = rows.split(sizes, dim=1)

    def gather(out, x, group):
        assert torch.count_nonzero(x[232:]) == 0
        out.fill_(torch.nan)
        for i, part in enumerate(shards):
            out[i * 256 : i * 256 + part.size(1)].copy_(part.transpose(0, 1))

    monkeypatch.setattr(cp_comm.dist, "get_rank", lambda group: 3)
    monkeypatch.setattr(cp_comm.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(cp_comm.dist, "all_gather_into_tensor", gather)
    actual = cp_comm.ordered_gather(shards[-1], sizes, None, axis=1)
    assert torch.equal(actual, rows)
    with pytest.raises(ValueError):
        cp_comm.ordered_gather(shards[0], sizes, None, axis=1)


def test_early_bf16_halo_cast_is_observable():
    # Three history tokens receive one, two and three remote products. Keep
    # those partials in FP32 through the local convolution's remaining taps.
    g = torch.Generator().manual_seed(434)
    dp = torch.randn(260, 64, generator=g)
    w = torch.randn(4, 64, generator=g).bfloat16().float()
    for token in (125, 126, 127):
        products = [dp[token + 3 - k] * w[k] for k in range(4)]
        remote = token + 4 - 128
        expected = sum(products).bfloat16()
        halo = sum(products[:remote])
        merged = sum(products[remote:], start=halo).bfloat16()
        early = sum(products[remote:], start=halo.bfloat16().float()).bfloat16()
        assert torch.equal(expected.view(torch.int16), merged.view(torch.int16))
        assert not torch.equal(early, expected)


def test_no_unvalidated_cpu_execution():
    from rl_engine.distributed.algorithms.nemotron3_cp import Nemotron3CP

    plan = Mamba2CPContract.from_length(550, HybridCPTopologySpec())
    with pytest.raises(ValueError, match="CUDA"):
        Nemotron3CP(plan, device="cpu")


def test_explicit_request_ownership_on_cpu():
    from rl_engine.backends.cuda.ssm.cp_comm import BoundaryTransport

    transport = object.__new__(BoundaryTransport)
    transport.device = torch.device("cpu")
    transport.world = 1
    for data in ([[0, 0], [0, 128]], [[-1, 0], [1, 0]], [[0, -3], [1, 0]]):
        with pytest.raises(ValueError, match="request IDs"):
            transport.check_requests(torch.tensor(data))
    transport.check_requests(torch.tensor([[1, 0], [0, 0]]))


def test_collectives_validate_counts_first(monkeypatch):
    from rl_engine.backends.cuda.ssm import cp_comm

    transport = object.__new__(cp_comm.BoundaryTransport)
    transport.device, transport.group, transport.world = torch.device("cpu"), None, 2
    seen = []

    def exchange(buf, value, group):
        assert not buf.is_inference()
        seen.append(value.numel())
        with torch.inference_mode(False):
            buf.copy_(value.repeat(2))
            buf[-1] += 1

    monkeypatch.setattr(cp_comm.dist, "all_gather_into_tensor", exchange)
    with torch.inference_mode(), pytest.raises(ValueError, match="request count"):
        transport.check_requests(torch.tensor([[7, 0], [11, 0]]))
    assert seen == [1]


def _hopper():
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )


@pytest.mark.skipif(not _hopper(), reason="requires Hopper")
def test_local_packed_handoff_and_missing_requests():
    pytest.importorskip("rl_engine.ops.ssm.mamba2_ssd")
    from benchmarks.distributed.benchmark_nemotron3_cp import qualify_packed
    from benchmarks.distributed.nemotron3_fixture import MIXER_PARAMS, sample
    from rl_engine.distributed.algorithms.nemotron3_cp import Nemotron3CP, packed_mixer

    plan = Mamba2CPContract.from_length(550, HybridCPTopologySpec())
    cp = Nemotron3CP(plan, device="cuda")
    params = (
        sample(6144, 4),
        sample(6144),
        sample(64, fp32=True, offset=-2.5),
        sample(64, fp32=True),
        sample(64, fp32=True, offset=1.0),
        sample(4096, offset=1.0),
    )
    assert qualify_packed(cp, dict(zip(MIXER_PARAMS, params, strict=True)))["bitwise_equal"]
    with pytest.raises(ValueError, match="complete local"):
        packed_mixer(
            [cp],
            *(sample(549, n) for n in (4096, 6144, 64)),
            *params,
            logical_keys=torch.zeros((1, 2), dtype=torch.int64, device="cuda"),
        )


@pytest.mark.skipif(not _hopper(), reason="requires Hopper")
def test_multi_rank_nemotron():
    """Launch under torchrun, against the integrated strict operator rows."""
    import os
    from datetime import timedelta

    import torch.distributed as dist

    from benchmarks.distributed.benchmark_nemotron3_cp import (
        groups,
        isolate,
        qualify_hybrid,
        qualify_packed,
    )
    from benchmarks.distributed.nemotron3_fixture import parameters
    from rl_engine.distributed.algorithms.nemotron3_cp import Nemotron3CP

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (2, 4):
        pytest.skip("launch under torchrun with two or four ranks")
    if os.environ.get("RL_KERNEL_DET_GEMM_BACKEND") != "sm90":
        pytest.fail("set RL_KERNEL_DET_GEMM_BACKEND=sm90")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        torch.manual_seed(434)
        weights = parameters()
        for tp, cp in [(1, 2)] if size == 2 else [(1, 2), (1, 4), (2, 2)]:
            spec, group, lanes = groups(tp, cp)
            plan = Mamba2CPContract.from_length(550, spec)
            runtime = Nemotron3CP(plan, device="cuda", group=group)
            with pytest.raises(ValueError, match="disagree"):
                runtime.transport.check_requests(
                    torch.tensor([[dist.get_rank(), 0]], device="cuda")
                )
            with pytest.raises(ValueError, match="request count"):
                count = 1 + runtime.transport.rank
                runtime.transport.check_requests(
                    torch.zeros((count, 2), device="cuda", dtype=torch.int64)
                )
            for kind in ("mamba", "attention"):
                isolate(runtime, lanes, weights, kind, 550, batch=2)
            if tp == 1:
                qualify_packed(runtime, weights)
            qualify_hybrid(runtime, lanes, weights, 550, "ME*")
            dist.barrier()
    finally:
        dist.destroy_process_group()
