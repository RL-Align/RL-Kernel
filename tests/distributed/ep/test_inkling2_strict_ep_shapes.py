# SPDX-License-Identifier: Apache-2.0
"""INK-56 topology: EP x DP shapes of the strict routed experts (CPU bookkeeping + GPU bits)."""

import json
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.validation.models.inkling2 import ep_shapes as shapes


def test_uneven_split_is_positive_and_sums():
    for total, parts in ((211, 8), (8, 8), (9, 4), (5, 1)):
        sizes = shapes.uneven_split(total, parts, seed=3)
        assert len(sizes) == parts and sum(sizes) == total and min(sizes) >= 1
    with pytest.raises(ValueError):
        shapes.uneven_split(3, 4, 0)
    for seed in range(50):  # DP groups must hold at least one token per EP rank
        assert min(shapes.uneven_split(211, 4, seed, minimum=2)) >= 2


def test_problem_is_skewed_with_dead_experts():
    p = shapes.make_problem(
        tokens=211, hidden=16, moe_hidden=8, experts=32, top_k=8, seed=0, skew=True
    )
    counts = torch.bincount(p.ids.reshape(-1), minlength=32)
    assert (counts == 0).sum() >= 8  # a quarter of the experts never fire
    assert counts[0::4].sum() > counts[1::4].sum() > 0  # hot quarter takes the load
    assert counts[3::4].sum() == 0
    assert all(len(set(row.tolist())) == 8 for row in p.ids)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, ep, queue):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=2),
    )
    try:
        report = shapes.run_check(
            ep=ep, backend="fake", tokens=61, hidden=32, moe_hidden=16, experts=32, device="cpu"
        )
        queue.put((rank, json.dumps(report)))
    except BaseException as error:  # surface the failure in the parent
        queue.put((rank, repr(error)))
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,ep", [(1, 1), (2, 2), (4, 4), (4, 2), (4, 1)])
def test_ep_dp_shapes_cpu_fake_backend(world, ep):
    if os.environ.get("WORLD_SIZE"):
        pytest.skip("spawns its own processes")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world, port, ep, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=180) for _ in range(world))
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, results
    report = json.loads(results[0])
    assert report["ok"], report
    assert report["global_digest"] == report["ep1_full_digest"]
    assert report["ep"] == ep and report["dp"] == world // ep
    assert report["experts_never_routed"] > 0
    assert sum(r["tokens"] for r in report["ranks"]) == 61


def test_ep_slices_are_contiguous_and_cover():
    for ep in (1, 2, 4, 8):
        slices = shapes.ep_slices(128, ep)
        assert [i for part in slices for i in part] == list(range(128))
        assert all(len(part) == 128 // ep for part in slices)
    with pytest.raises(ValueError, match="do not divide"):
        shapes.ep_slices(128, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("backend", ["triton", "reference"])
def test_distributed_gpu(backend):
    """Run under ``torchrun --nproc-per-node N -m pytest ... -k distributed_gpu``."""
    if not os.environ.get("WORLD_SIZE"):
        pytest.skip("needs torchrun")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        world = dist.get_world_size()
        for ep in [e for e in (1, 2, 4, 8) if world % e == 0]:
            report = shapes.run_check(ep=ep, backend=backend, device="cuda")
            assert report["ok"], report
    finally:
        if owned:
            dist.destroy_process_group()
