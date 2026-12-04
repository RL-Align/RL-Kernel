# SPDX-License-Identifier: Apache-2.0
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.inkling2_ep import (
    DeterministicReorderMixin,
    all_to_all_reduce_scatter,
    expand_token_rows,
    expert_dispatch_order,
    fixed_tree_fold,
    fold_rank_gradients,
    fold_slot_gradients,
    make_deterministic_dispatcher,
    ordered_reduce_scatter,
)


def _tree_reference(parts):
    level = list(parts)
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def test_order_and_rank_fold():
    ids = torch.tensor([[64, 1, 0, 33, 127, 12, 4, 2]])
    for ep in (1, 2, 4, 8):
        order, owner = expert_dispatch_order(ids, ep)
        assert torch.equal(ids.flatten()[order].long() // (128 // ep), owner)
    assert torch.equal(fold_rank_gradients(torch.tensor([[1e8], [-1e8], [1.0]])), torch.ones(1))


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fixed_tree_fold_is_the_collective_tree(world, dtype):
    parts = torch.randn(world, 513, generator=torch.Generator().manual_seed(world)).to(dtype)
    assert torch.equal(fixed_tree_fold(parts), _tree_reference(parts.unbind(0)))


def test_fixed_tree_fold_order_is_not_left_fold():
    parts = torch.tensor([[1.0], [1e8], [-1e8], [1.0]])
    assert fixed_tree_fold(parts).item() == 0.0  # (1 + 1e8) + (-1e8 + 1)
    assert fold_rank_gradients(parts).item() == 1.0
    with pytest.raises(ValueError, match="power-of-two"):
        fixed_tree_fold(torch.zeros(3, 1))


def _routes(tokens, top_k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(128, generator=g)[:top_k] for _ in range(tokens)])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_expand_token_rows_forward_bits_and_slot_ordered_backward(dtype):
    T, K, D = 37, 8, 24
    x = torch.randn(T, D, generator=torch.Generator().manual_seed(1)).to(dtype)
    ids = _routes(T, K)
    order = torch.argsort(ids.reshape(-1), stable=True)
    leaf = x.clone().requires_grad_(True)
    out = expand_token_rows(leaf, order, K)
    assert torch.equal(out, x[order // K])
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(2)).to(dtype)
    out.backward(grad)
    # explicit slot-order FP32 fold
    slots = torch.empty_like(grad)
    slots[order] = grad
    slots = slots.view(T, K, D).float()
    expected = slots[:, 0]
    for k in range(1, K):
        expected = expected + slots[:, k]
    assert torch.equal(leaf.grad, expected.to(dtype))
    assert torch.equal(fold_slot_gradients(grad, order, tokens=T, top_k=K), expected.to(dtype))


class AllToAllTokenDispatcher(torch.nn.Module):
    """TorchTitan's `_local_reorder`, verbatim, under the TorchTitan class name."""

    def __init__(self, top_k):
        super().__init__()
        self.top_k = top_k

    def _local_reorder(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        token_indices_experts_sorted_N = torch.argsort(topk_expert_ids_TK.view(-1), stable=True)
        topk_scores_experts_sorted_N = topk_scores_TK.view(-1)[token_indices_experts_sorted_N]
        token_indices_experts_sorted_N = token_indices_experts_sorted_N // self.top_k
        routed_input_ND = x_TD[token_indices_experts_sorted_N]
        return routed_input_ND, token_indices_experts_sorted_N, topk_scores_experts_sorted_N


class DeepEPTokenDispatcher(AllToAllTokenDispatcher):
    pass


def test_dispatcher_swap_keeps_forward_bits():
    T, K = 64, 8
    native = AllToAllTokenDispatcher(K)
    swapped = AllToAllTokenDispatcher(K)
    assert make_deterministic_dispatcher(swapped)
    assert isinstance(swapped, DeterministicReorderMixin)
    assert type(swapped).__name__ == "DeterministicAllToAllTokenDispatcher"
    assert not make_deterministic_dispatcher(DeepEPTokenDispatcher(K))
    x = torch.randn(T, 32, dtype=torch.bfloat16)
    ids = _routes(T, K, seed=3)
    scores = torch.rand(T, K)
    for a, b in zip(native._local_reorder(x, scores, ids), swapped._local_reorder(x, scores, ids)):
        assert torch.equal(a, b)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gloo_worker(rank, world, port, queue):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=2),
    )
    try:
        g = torch.Generator().manual_seed(100 + rank)
        local = torch.randn(world * 1001, generator=g)
        gathered = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(gathered, local)
        expected = fixed_tree_fold(torch.stack(gathered)).view(world, -1)[rank]
        out = torch.empty(1001)
        all_to_all_reduce_scatter(out, local, dist.group.WORLD)
        chunked = torch.empty(1001)
        all_to_all_reduce_scatter(chunked, local, dist.group.WORLD, chunk_bytes=4 * 97)
        queue.put((rank, torch.equal(out, expected), torch.equal(chunked, expected)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_all_to_all_reduce_scatter_cpu(world):
    if os.environ.get("WORLD_SIZE"):
        pytest.skip("spawns its own processes")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_gloo_worker, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = [queue.get(timeout=120) for _ in range(world)]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert all(ok and chunk_ok for _, ok, chunk_ok in results), results


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
def test_distributed_gpu(platform):
    """torchrun --nproc-per-node 8 -m pytest tests/distributed/ep/test_inkling2_ep.py"""
    if not torch.cuda.is_available() or (torch.version.hip is not None) != (platform == "rocm"):
        pytest.skip(f"{platform} required")
    if int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4, 8):
        pytest.skip("run under torchrun with 2/4/8 GPUs")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        x = torch.full((world * 2,), float(rank + 1), device="cuda")
        result = ordered_reduce_scatter(x, dist.group.WORLD, platform=platform)
        assert torch.equal(result, torch.full_like(result, world * (world + 1) / 2))
        # random data: equals the fixed tree of the gathered buffers; IPC path, if built, too
        g = torch.Generator(device="cuda").manual_seed(7 + rank)
        local = torch.randn(world * 4099, device="cuda", generator=g)
        gathered = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(gathered, local)
        expected = fixed_tree_fold(torch.stack(gathered)).view(world, -1)[rank]
        assert torch.equal(
            ordered_reduce_scatter(local, dist.group.WORLD, platform=platform), expected
        )
        try:
            from rl_engine.distributed.algorithms.inkling2_fsdp import _ipc_available
        except ImportError:  # pragma: no cover
            return
        if platform == "cuda" and _ipc_available():
            from rl_engine.distributed import create_deterministic_collective

            with create_deterministic_collective(
                group=dist.group.WORLD, max_size_bytes=1 << 20
            ) as collective:
                ipc = collective.reduce_scatter(local)
            assert torch.equal(ipc, expected)
    finally:
        dist.destroy_process_group()
