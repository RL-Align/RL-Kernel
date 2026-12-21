# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-32 verification suite: deterministic FSDP2 full-shard reduce-scatter, MoE EP,
and vLLM EP ownership alignment for Qwen4-35B-A3B.

CPU/Gloo multi-rank tests run via ``torch.multiprocessing.spawn`` with bounded
timeouts and verify actual executed ranks in every test.

CUDA multi-GPU validation (2x/4x/8x H20/H200 NCCL + ``deterministic_collective.cu``):
    pytest -q -m "ws2 and cuda_only" tests/distributed/ep/test_qwen4_ws2_fsdp2_ep.py
"""

from __future__ import annotations

import os
import socket
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from rl_engine.distributed.qwen4_fsdp2_ep import (
    CONTRACT_VERSION,
    QWEN4_NUM_EXPERTS,
    QWEN4_TOP_K,
    DeterministicFSDP2Collective,
    DeterministicFSDP2Sharder,
    EPDispatchPlan,
    ExpertOwnershipEntry,
    ExpertOwnershipLayout,
    Qwen4DistributedContractError,
    Qwen4EPOwnershipPlan,
    Qwen4ReducedMoEBlock,
    Qwen4WS2Provenance,
    SharedExpertOwnershipEntry,
    _canonical_row_linear_fp32,
    _dd_add_fp32,
    batch_invariant_linear,
    build_ep_dispatch_plan,
    build_veomni_ep_ownership,
    build_vllm_ep_ownership,
    compare_train_vllm_ep_ownership,
    compute_route_hash,
    ep_combine,
    ep_dispatch,
    raw_tensor_equal,
    validate_ownership_layout,
)

_GLOO_TIMEOUT = timedelta(seconds=30)
_FAULT_GLOO_TIMEOUT = timedelta(seconds=4)
_EP_SHARDED_PARAMS = ("expert_gate_proj", "expert_up_proj", "expert_down_proj")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _init_gloo(
    rank: int,
    world_size: int,
    port: int,
    *,
    timeout: timedelta = _GLOO_TIMEOUT,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )


def _gather_varlen_rows(
    local_tensor: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
) -> torch.Tensor:
    """Gather variable-length dim-0 tensors across ranks in rank order."""
    local_count = torch.tensor(
        [local_tensor.size(0)], dtype=torch.int64, device=local_tensor.device
    )
    counts = [torch.empty_like(local_count) for _ in range(world_size)]
    dist.all_gather(counts, local_count, group=group)
    sizes = [int(c.item()) for c in counts]
    max_rows = max(sizes) if sizes else 0
    pad_shape = (max_rows, *local_tensor.shape[1:])
    padded = torch.zeros(pad_shape, dtype=local_tensor.dtype, device=local_tensor.device)
    if local_tensor.size(0) > 0:
        padded[: local_tensor.size(0)] = local_tensor
    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded, group=group)
    parts = [gathered[r][: sizes[r]] for r in range(world_size) if sizes[r] > 0]
    if not parts:
        return torch.empty(
            (0, *local_tensor.shape[1:]), dtype=local_tensor.dtype, device=local_tensor.device
        )
    return torch.cat(parts, dim=0)


def _make_global_inputs(
    num_tokens: int = 8,
    hidden_size: int = 32,
    vocab_size: int = 32,
    dtype: torch.dtype = torch.float32,
    seed: int = 777,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(num_tokens, hidden_size, generator=gen) * 0.5).to(device=device, dtype=dtype)
    target_ids = torch.randint(0, vocab_size, (num_tokens,), generator=gen, dtype=torch.int64).to(
        device=device
    )
    dout_logits = (torch.randn(num_tokens, vocab_size, generator=gen) * 0.25).to(
        device=device, dtype=torch.float32
    )
    return x, target_ids, dout_logits


def _run_ws1_reference(
    *,
    num_tokens: int = 8,
    hidden_size: int = 32,
    moe_intermediate_size: int = 16,
    shared_intermediate_size: int = 16,
    num_experts: int = 16,
    top_k: int = QWEN4_TOP_K,
    vocab_size: int = 32,
    dtype: torch.dtype = torch.float32,
    reduction_order: str = "balanced_rank_tree",
    lr: float = 0.05,
    x_requires_grad: bool = True,
    override_topk_ids: torch.Tensor | None = None,
    override_topk_weights: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run the WS=1 golden reference forward, backward, and SGD update."""
    x_global, target_ids, dout_logits = _make_global_inputs(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        dtype=dtype,
        device=device,
    )
    model = Qwen4ReducedMoEBlock(
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        shared_intermediate_size=shared_intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        ep_size=1,
        ep_rank=0,
        dtype=dtype,
        reduction_order=reduction_order,
        include_frozen_ple=True,
    ).to(device=device)
    ple_before = model.ple_embedding.detach().clone()
    x_req = x_global.clone().requires_grad_(x_requires_grad)
    out = model(
        x_req,
        ep_group=None,
        target_token_ids=target_ids,
        override_topk_ids=override_topk_ids,
        override_topk_weights=override_topk_weights,
    )
    out["logits"].backward(dout_logits)

    # Single explicit cast point from unrounded FP32 main_grad -> param.dtype.
    grads: dict[str, torch.Tensor | None] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None and getattr(p, "main_grad", None) is None
            grads[name] = None
            continue
        mg = getattr(p, "main_grad", None)
        if mg is not None:
            grads[name] = mg.detach().to(p.dtype).clone()
        elif p.grad is not None:
            grads[name] = p.grad.detach().clone()
        else:
            grads[name] = torch.zeros_like(p)

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            grad = grads[name]
            assert grad is not None
            updated = (param.float() - float(lr) * grad.float()).to(param.dtype)
            param.copy_(updated)

    assert raw_tensor_equal(model.ple_embedding, ple_before)
    updated_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    return {
        "moe_out": out["moe_out"].detach().clone(),
        "logits": out["logits"].detach().clone(),
        "selected_logprobs": out["selected_logprobs"].detach().clone(),
        "topk_ids": out["topk_ids"].detach().clone(),
        "topk_weights": out["topk_weights"].detach().clone(),
        "route_hash": out["route_hash"],
        "grad_x": None if x_req.grad is None else x_req.grad.detach().clone(),
        "grads": grads,
        "updated_params": updated_params,
    }


# --------------------------------------------------------------------------- #
# 1. WS=1 Golden Reference & Order Discriminator Tests
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.ws2
def test_ws1_golden_reference_repeatable() -> None:
    ref1 = _run_ws1_reference(dtype=torch.float32)
    ref2 = _run_ws1_reference(dtype=torch.float32)
    assert raw_tensor_equal(ref1["moe_out"], ref2["moe_out"])
    assert raw_tensor_equal(ref1["logits"], ref2["logits"])
    assert raw_tensor_equal(ref1["selected_logprobs"], ref2["selected_logprobs"])
    assert ref1["route_hash"] == ref2["route_hash"]
    assert raw_tensor_equal(ref1["grad_x"], ref2["grad_x"])
    for name in ref1["grads"]:
        if ref1["grads"][name] is None:
            assert ref2["grads"][name] is None
        else:
            assert raw_tensor_equal(ref1["grads"][name], ref2["grads"][name])
    for name in ref1["updated_params"]:
        assert raw_tensor_equal(ref1["updated_params"][name], ref2["updated_params"][name])


def _worker_reduction_order_discriminator(
    rank: int,
    world_size: int,
    port: int,
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        vals = [float(2**24), 1.0, 1.0, float(-(2**24))]
        local_grad = torch.full((world_size,), vals[rank], dtype=torch.float32)

        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as tree_coll:
            tree_shard = tree_coll.reduce_scatter_1d(local_grad)

        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="rank_ascending"
        ) as asc_coll:
            asc_shard = asc_coll.reduce_scatter_1d(local_grad)

        if rank == 0:
            torch.save(
                {"tree": float(tree_shard[0].item()), "asc": float(asc_shard[0].item())},
                result_path,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_fsdp2_reduce_scatter_order_discriminator_4rank_gloo() -> None:
    """Prove balanced_rank_tree and rank_ascending execute distinct FP32 orders."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "disc.pt")
        mp.spawn(
            _worker_reduction_order_discriminator,
            args=(4, port, result_path),
            nprocs=4,
            join=True,
        )
        res = torch.load(result_path, weights_only=True)
        assert res["tree"] == 1.0
        assert res["asc"] == 0.0
        assert res["tree"] != res["asc"]


# --------------------------------------------------------------------------- #
# 2. FSDP2-Only (ws=2, ws=4) vs WS=1 Bitwise Parity (Normal FP32 & BF16 Params)
# --------------------------------------------------------------------------- #


class _SimpleFSDP2Block(nn.Module):
    def __init__(self, hidden: int = 32, out_dim: int = 16, dtype: torch.dtype = torch.float32):
        super().__init__()
        gen = torch.Generator().manual_seed(92301)
        self.w1 = nn.Parameter((torch.randn(out_dim, hidden, generator=gen) * 0.2).to(dtype))
        self.w2 = nn.Parameter((torch.randn(hidden, out_dim, generator=gen) * 0.2).to(dtype))
        self.frozen_ple = nn.Parameter(
            (torch.randn(8, hidden, generator=gen) * 0.2).to(dtype),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, *, reduction_order: str) -> torch.Tensor:
        h = batch_invariant_linear(x, self.w1, reduction_order=reduction_order, out_dtype=x.dtype)
        return batch_invariant_linear(
            h, self.w2, reduction_order=reduction_order, out_dtype=x.dtype
        )


def _worker_fsdp2_only(
    rank: int,
    world_size: int,
    port: int,
    dtype_name: str,
    reduction_order: str,
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        dtype = getattr(torch, dtype_name)
        num_tokens = 8
        hidden = 32
        out_dim = 16
        lr = 0.1
        gen = torch.Generator().manual_seed(12345)
        x_global = (torch.randn(num_tokens, hidden, generator=gen) * 0.5).to(dtype)
        dout_global = (torch.randn(num_tokens, hidden, generator=gen) * 0.25).to(dtype)

        local_n = num_tokens // world_size
        start = rank * local_n
        x_local = x_global[start : start + local_n].clone().requires_grad_(True)
        dout_local = dout_global[start : start + local_n].clone()

        model = _SimpleFSDP2Block(hidden=hidden, out_dim=out_dim, dtype=dtype)
        ple_before = model.frozen_ple.detach().clone()

        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order=reduction_order
        ) as coll:
            sharder = DeterministicFSDP2Sharder(model, coll, frozen_param_names=("frozen_ple",))
            sharder.all_gather_parameters()
            y_local = model(x_local, reduction_order=reduction_order)
            y_local.backward(dout_local)

            # Uses automatic unrounded FP32 param.main_grad / main_grad_lo (no FP32 leaf holders).
            grad_shards = sharder.reduce_scatter_gradients(target_dtype=dtype)
            sharder.sgd_step(grad_shards, lr=lr)
            updated_params = sharder.all_gather_parameters()

            full_grads = {
                name: coll.all_gather_1d(
                    g_shard, unpadded_numel=sharder.specs[name].orig_numel
                ).view(sharder.specs[name].shape)
                for name, g_shard in grad_shards.items()
            }
            y_gathered = _gather_varlen_rows(y_local.detach(), dist.group.WORLD, world_size)
            dx_gathered = _gather_varlen_rows(x_local.grad.detach(), dist.group.WORLD, world_size)

            assert raw_tensor_equal(model.frozen_ple, ple_before)
            assert model.frozen_ple.grad is None

            rank_list: list[int | None] = [None] * world_size
            dist.all_gather_object(rank_list, rank, group=dist.group.WORLD)
            executed_ranks = tuple(sorted(int(r) for r in rank_list if r is not None))

            if rank == 0:
                torch.save(
                    {
                        "y": y_gathered,
                        "dx": dx_gathered,
                        "grads": full_grads,
                        "updated": {k: v.detach().clone() for k, v in updated_params.items()},
                        "executed_ranks": executed_ranks,
                        "frozen_names": sharder.frozen_param_names,
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_fsdp2_only_vs_ws1_bitwise_parity(world_size: int, dtype_name: str) -> None:
    """Verify FSDP2 full-shard all-gather + reduce-scatter + SGD matches WS=1 bitwise."""
    dtype = getattr(torch, dtype_name)
    reduction_order = "balanced_rank_tree"
    lr = 0.1
    gen = torch.Generator().manual_seed(12345)
    x_global = (torch.randn(8, 32, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    dout_global = (torch.randn(8, 32, generator=gen) * 0.25).to(dtype)

    ref_model = _SimpleFSDP2Block(hidden=32, out_dim=16, dtype=dtype)
    ref_y = ref_model(x_global, reduction_order=reduction_order)
    ref_y.backward(dout_global)
    ref_grads = {
        name: p.main_grad.detach().to(dtype)
        for name, p in ref_model.named_parameters()
        if p.requires_grad
    }
    with torch.no_grad():
        for name, p in ref_model.named_parameters():
            if p.requires_grad:
                p.copy_((p.float() - lr * ref_grads[name].float()).to(p.dtype))
    ref_updated = {name: p.detach().clone() for name, p in ref_model.named_parameters()}

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "fsdp2.pt")
        mp.spawn(
            _worker_fsdp2_only,
            args=(world_size, port, dtype_name, reduction_order, result_path),
            nprocs=world_size,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    assert got["executed_ranks"] == tuple(range(world_size))
    assert got["frozen_names"] == ("frozen_ple",)
    assert raw_tensor_equal(got["y"], ref_y.detach())
    assert raw_tensor_equal(got["dx"], x_global.grad.detach())
    for name, ref_g in ref_grads.items():
        assert raw_tensor_equal(got["grads"][name], ref_g), f"grad mismatch on {name}"
    for name, ref_p in ref_updated.items():
        assert raw_tensor_equal(got["updated"][name], ref_p), f"updated weight mismatch on {name}"


# --------------------------------------------------------------------------- #
# 2b. Uneven Token Split Parity ([1, 3] vs [2, 2] vs WS=1) & VeOmni #1506
# --------------------------------------------------------------------------- #


class _ScalarLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batch_invariant_linear(x, self.w, reduction_order="balanced_rank_tree")


def _worker_uneven_split_dw(
    rank: int,
    world_size: int,
    port: int,
    splits: list[int],
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        x_global = torch.tensor(
            [[float(2**24)], [1.0], [1.0], [float(-(2**24))]], dtype=torch.float32
        )
        dout_global = torch.ones_like(x_global)
        start = sum(splits[:rank])
        end = start + splits[rank]
        model = _ScalarLinearModel()
        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as coll:
            sharder = DeterministicFSDP2Sharder(model, coll)
            sharder.all_gather_parameters()
            y = model(x_global[start:end])
            y.backward(dout_global[start:end])
            grad_shards = sharder.reduce_scatter_gradients()
            full_dw = coll.all_gather_1d(grad_shards["w"], unpadded_numel=1)
            if rank == 0:
                torch.save({"dw": float(full_dw[0].item())}, result_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize("splits", [[2, 2], [1, 3], [3, 1], [0, 4]])
def test_uneven_token_split_dw_matches_ws1_bitwise(splits: list[int]) -> None:
    """[2**24, 1, 1, -2**24] split as [1, 3], [2, 2], [3, 1], [0, 4] matches WS=1 bitwise."""
    x_global = torch.tensor([[float(2**24)], [1.0], [1.0], [float(-(2**24))]], dtype=torch.float32)
    ref_model = _ScalarLinearModel()
    ref_model(x_global).backward(torch.ones_like(x_global))
    ref_dw = float(ref_model.w.main_grad.item())
    assert ref_dw == 2.0

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "uneven.pt")
        mp.spawn(
            _worker_uneven_split_dw,
            args=(2, port, splits, result_path),
            nprocs=2,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)
        assert got["dw"] == ref_dw


@pytest.mark.unit
@pytest.mark.ws2
def test_veomni_1506_post_divide_and_singleton_axis() -> None:
    """Verify SUM + gradient_divide_factor post-divide and singleton axis no-double-divide."""
    coll = DeterministicFSDP2Collective(group=None, device="cpu")
    grad = torch.tensor([8.0, 12.0, 16.0], dtype=torch.float32)

    # Normal WS=1 applies gradient_divide_factor once.
    divided = coll.reduce_scatter_1d(grad, gradient_divide_factor=4.0)
    assert raw_tensor_equal(divided, torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32))

    # Singleton extra-parallel shard axis skips post-divide to prevent double division.
    singleton = coll.reduce_scatter_1d(
        grad, gradient_divide_factor=4.0, is_singleton_extra_parallel_axis=True
    )
    assert raw_tensor_equal(singleton, grad)

    # Invalid divide factor fails closed.
    with pytest.raises(Qwen4DistributedContractError, match="gradient_divide_factor"):
        coll.reduce_scatter_1d(grad, gradient_divide_factor=0.0)


# --------------------------------------------------------------------------- #
# 3. EP-Only (ep=2, ep=4) vs EP=1 Bitwise Parity & Edge Cases (Gloo)
# --------------------------------------------------------------------------- #


def _worker_ep_only(
    rank: int,
    world_size: int,
    port: int,
    split_sizes: list[int],
    scenario: str,
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        num_tokens = sum(split_sizes)
        num_experts = 16
        top_k = 4 if scenario == "single_rank_routing" else QWEN4_TOP_K
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens, hidden_size=32, vocab_size=32, dtype=torch.float32
        )

        override_ids = None
        override_weights = None
        if scenario == "single_rank_routing":
            e_local = num_experts // world_size
            base = torch.arange(top_k, dtype=torch.int64) % e_local
            override_ids = base.unsqueeze(0).expand(num_tokens, top_k).contiguous()
            w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
            override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()
        elif scenario == "skewed_routing":
            override_ids = (
                torch.arange(top_k, dtype=torch.int64)
                .unsqueeze(0)
                .expand(num_tokens, top_k)
                .contiguous()
            )
            w = torch.linspace(0.2, 0.05, top_k, dtype=torch.float32)
            w = w / w.sum()
            override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()

        start = sum(split_sizes[:rank])
        end = start + split_sizes[rank]
        x_local = x_global[start:end].clone().requires_grad_(True)
        t_local = target_ids[start:end].clone()
        dout_local = dout_logits[start:end].clone()
        o_ids = None if override_ids is None else override_ids[start:end].clone()
        o_w = None if override_weights is None else override_weights[start:end].clone()

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=num_experts,
            top_k=top_k,
            vocab_size=32,
            ep_size=world_size,
            ep_rank=rank,
            dtype=torch.float32,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        )
        out = model(
            x_local,
            ep_group=dist.group.WORLD,
            target_token_ids=t_local,
            override_topk_ids=o_ids,
            override_topk_weights=o_w,
        )
        out["logits"].backward(dout_local)

        moe_all = _gather_varlen_rows(out["moe_out"].detach(), dist.group.WORLD, world_size)
        logits_all = _gather_varlen_rows(out["logits"].detach(), dist.group.WORLD, world_size)
        dx_all = _gather_varlen_rows(x_local.grad.detach(), dist.group.WORLD, world_size)
        ids_all = _gather_varlen_rows(out["topk_ids"].detach(), dist.group.WORLD, world_size)
        w_all = _gather_varlen_rows(out["topk_weights"].detach(), dist.group.WORLD, world_size)

        gate_g = (
            model.expert_gate_proj.grad.detach()
            if model.expert_gate_proj.grad is not None
            else torch.zeros_like(model.expert_gate_proj)
        )
        up_g = (
            model.expert_up_proj.grad.detach()
            if model.expert_up_proj.grad is not None
            else torch.zeros_like(model.expert_up_proj)
        )
        down_g = (
            model.expert_down_proj.grad.detach()
            if model.expert_down_proj.grad is not None
            else torch.zeros_like(model.expert_down_proj)
        )
        gate_g_all = _gather_varlen_rows(gate_g, dist.group.WORLD, world_size)
        up_g_all = _gather_varlen_rows(up_g, dist.group.WORLD, world_size)
        down_g_all = _gather_varlen_rows(down_g, dist.group.WORLD, world_size)

        # Reduce router_weight via compensated (main_grad, main_grad_lo) for exact parity.
        r_hi = getattr(model.router_weight, "main_grad", None)
        r_lo = getattr(model.router_weight, "main_grad_lo", None)
        if r_hi is None:
            r_hi = torch.zeros_like(model.router_weight, dtype=torch.float32)
            r_lo = torch.zeros_like(model.router_weight, dtype=torch.float32)
        hi_parts = [torch.empty_like(r_hi) for _ in range(world_size)]
        lo_parts = [torch.empty_like(r_lo) for _ in range(world_size)]
        dist.all_gather(hi_parts, r_hi, group=dist.group.WORLD)
        dist.all_gather(lo_parts, r_lo, group=dist.group.WORLD)
        level = list(zip(hi_parts, lo_parts, strict=True))
        while len(level) > 1:
            level = [
                _dd_add_fp32(level[i][0], level[i][1], level[i + 1][0], level[i + 1][1])
                for i in range(0, len(level), 2)
            ]
        router_g_sum = level[0][0] + level[0][1]

        if rank == 0:
            torch.save(
                {
                    "moe_out": moe_all,
                    "logits": logits_all,
                    "dx": dx_all,
                    "route_hash": compute_route_hash(ids_all, w_all),
                    "expert_gate_grad": gate_g_all,
                    "expert_up_grad": up_g_all,
                    "expert_down_grad": down_g_all,
                    "router_grad": router_g_sum,
                    "executed_ranks": out["plan"].executed_ranks,
                },
                result_path,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize(
    ("ep_size", "split_sizes", "scenario"),
    [
        (2, [4, 4], "normal"),
        (4, [2, 2, 2, 2], "normal"),
        (2, [0, 8], "empty_rank"),
        (4, [0, 4, 0, 4], "empty_rank"),
        (4, [2, 2, 2, 2], "single_rank_routing"),
        (2, [3, 5], "skewed_routing"),
    ],
)
def test_ep_only_vs_ep1_bitwise_parity(ep_size: int, split_sizes: list[int], scenario: str) -> None:
    """Verify EP dispatch/combine forward and backward match EP=1 bitwise across edge cases."""
    num_tokens = sum(split_sizes)
    num_experts = 16
    top_k = 4 if scenario == "single_rank_routing" else QWEN4_TOP_K

    override_ids = None
    override_weights = None
    if scenario == "single_rank_routing":
        e_local = num_experts // ep_size
        base = torch.arange(top_k, dtype=torch.int64) % e_local
        override_ids = base.unsqueeze(0).expand(num_tokens, top_k).contiguous()
        w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
        override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()
    elif scenario == "skewed_routing":
        override_ids = (
            torch.arange(top_k, dtype=torch.int64)
            .unsqueeze(0)
            .expand(num_tokens, top_k)
            .contiguous()
        )
        w = torch.linspace(0.2, 0.05, top_k, dtype=torch.float32)
        w = w / w.sum()
        override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()

    ref = _run_ws1_reference(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        reduction_order="balanced_rank_tree",
        override_topk_ids=override_ids,
        override_topk_weights=override_weights,
    )

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "ep.pt")
        mp.spawn(
            _worker_ep_only,
            args=(ep_size, port, split_sizes, scenario, result_path),
            nprocs=ep_size,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    assert got["executed_ranks"] == tuple(range(ep_size))
    assert raw_tensor_equal(got["moe_out"], ref["moe_out"])
    assert raw_tensor_equal(got["logits"], ref["logits"])
    assert raw_tensor_equal(got["dx"], ref["grad_x"])
    assert got["route_hash"] == ref["route_hash"]
    assert raw_tensor_equal(got["expert_gate_grad"], ref["grads"]["expert_gate_proj"])
    assert raw_tensor_equal(got["expert_up_grad"], ref["grads"]["expert_up_proj"])
    assert raw_tensor_equal(got["expert_down_grad"], ref["grads"]["expert_down_proj"])
    if override_ids is None:
        assert raw_tensor_equal(got["router_grad"], ref["grads"]["router_weight"])


@pytest.mark.unit
@pytest.mark.ws2
def test_ep_token_permutation_invariance() -> None:
    """Permuting tokens must produce bit-identical per-token outputs and input gradients."""
    x, target_ids, dout = _make_global_inputs(num_tokens=8, hidden_size=32, vocab_size=32)
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.int64)
    inv_perm = torch.argsort(perm)

    model_orig = Qwen4ReducedMoEBlock(ep_size=1, ep_rank=0)
    x1 = x.clone().requires_grad_(True)
    out1 = model_orig(x1, target_token_ids=target_ids)
    out1["logits"].backward(dout)

    model_perm = Qwen4ReducedMoEBlock(ep_size=1, ep_rank=0)
    x2 = x.index_select(0, perm).clone().requires_grad_(True)
    out2 = model_perm(x2, target_token_ids=target_ids.index_select(0, perm))
    out2["logits"].backward(dout.index_select(0, perm))

    assert raw_tensor_equal(out2["moe_out"].index_select(0, inv_perm), out1["moe_out"])
    assert raw_tensor_equal(out2["logits"].index_select(0, inv_perm), out1["logits"])
    assert raw_tensor_equal(
        out2["selected_logprobs"].index_select(0, inv_perm), out1["selected_logprobs"]
    )
    assert raw_tensor_equal(x2.grad.index_select(0, inv_perm), x1.grad)


# --------------------------------------------------------------------------- #
# 3b. Empty-Expert Rank Backward with inputs.requires_grad=False (Finding #3)
# --------------------------------------------------------------------------- #


def _worker_input_no_grad_empty_expert(
    rank: int,
    world_size: int,
    port: int,
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port, timeout=_FAULT_GLOO_TIMEOUT)
    try:
        num_tokens = 8
        num_experts = 16
        top_k = 4
        lr = 0.05
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens, hidden_size=32, vocab_size=32, dtype=torch.float32
        )
        # Route ALL tokens exclusively to rank 0's experts [0..3], leaving rank 1 empty.
        override_ids = (
            torch.arange(top_k, dtype=torch.int64)
            .unsqueeze(0)
            .expand(num_tokens, top_k)
            .contiguous()
        )
        w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
        override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()

        local_n = num_tokens // world_size
        start = rank * local_n
        # Inputs do NOT require grad (frozen upstream layers), only MoE params train!
        x_local = x_global[start : start + local_n].clone().requires_grad_(False)
        t_local = target_ids[start : start + local_n].clone()
        dout_local = dout_logits[start : start + local_n].clone()

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=num_experts,
            top_k=top_k,
            vocab_size=32,
            ep_size=world_size,
            ep_rank=rank,
            dtype=torch.float32,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        )
        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as coll:
            sharder = DeterministicFSDP2Sharder(
                model,
                coll,
                frozen_param_names=("ple_embedding",),
                ep_sharded_param_names=_EP_SHARDED_PARAMS,
            )
            sharder.all_gather_parameters()
            out = model(
                x_local,
                ep_group=dist.group.WORLD,
                target_token_ids=t_local,
                override_topk_ids=override_ids[start : start + local_n],
                override_topk_weights=override_weights[start : start + local_n],
            )
            out["logits"].backward(dout_local)

            fsdp_grad_shards = sharder.reduce_scatter_gradients()
            sharder.sgd_step(fsdp_grad_shards, lr=lr)
            updated_fsdp = sharder.all_gather_parameters()

            ep_grads: dict[str, torch.Tensor] = {}
            ep_updated: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for pname in _EP_SHARDED_PARAMS:
                    param = getattr(model, pname)
                    mg = getattr(param, "main_grad", None)
                    g = mg.detach().to(param.dtype) if mg is not None else torch.zeros_like(param)
                    ep_grads[pname] = _gather_varlen_rows(g, dist.group.WORLD, world_size)
                    param.copy_((param.float() - lr * g.float()).to(param.dtype))
                    ep_updated[pname] = _gather_varlen_rows(
                        param.detach().clone(), dist.group.WORLD, world_size
                    )

            full_fsdp_grads = {
                name: coll.all_gather_1d(
                    g_shard, unpadded_numel=sharder.specs[name].orig_numel
                ).view(sharder.specs[name].shape)
                for name, g_shard in fsdp_grad_shards.items()
            }
            logits_all = _gather_varlen_rows(out["logits"].detach(), dist.group.WORLD, world_size)

            if rank == 0:
                torch.save(
                    {
                        "logits": logits_all,
                        "grads": {**full_fsdp_grads, **ep_grads},
                        "updated": {
                            **{k: v.detach().clone() for k, v in updated_fsdp.items()},
                            **ep_updated,
                        },
                        "executed_ranks": out["plan"].executed_ranks,
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_empty_expert_rank_backward_with_input_no_grad_no_deadlock() -> None:
    """x.requires_grad=False + all tokens routed to rank 0 completes cleanly with exact parity."""
    num_tokens = 8
    top_k = 4
    override_ids = (
        torch.arange(top_k, dtype=torch.int64).unsqueeze(0).expand(num_tokens, top_k).contiguous()
    )
    w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
    override_weights = w.unsqueeze(0).expand(num_tokens, top_k).contiguous()

    ref = _run_ws1_reference(
        num_tokens=num_tokens,
        num_experts=16,
        top_k=top_k,
        x_requires_grad=False,
        override_topk_ids=override_ids,
        override_topk_weights=override_weights,
        lr=0.05,
    )

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "no_grad.pt")
        mp.spawn(
            _worker_input_no_grad_empty_expert,
            args=(2, port, result_path),
            nprocs=2,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    assert got["executed_ranks"] == (0, 1)
    assert raw_tensor_equal(got["logits"], ref["logits"])
    for name, ref_g in ref["grads"].items():
        if ref_g is None:
            assert name not in got["grads"]
        else:
            assert raw_tensor_equal(got["grads"][name], ref_g), f"grad mismatch on {name}"
    for name, ref_p in ref["updated_params"].items():
        assert raw_tensor_equal(got["updated"][name], ref_p), f"weight mismatch on {name}"


# --------------------------------------------------------------------------- #
# 4. Combined FSDP2 + EP (ws=2, ws=4, FP32 & BF16) vs WS=1 Bitwise Parity
# --------------------------------------------------------------------------- #


def _worker_combined_fsdp2_ep(
    rank: int,
    world_size: int,
    port: int,
    dtype_name: str,
    result_path: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        dtype = getattr(torch, dtype_name)
        num_tokens = 8
        lr = 0.05
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens, hidden_size=32, vocab_size=32, dtype=dtype
        )
        local_n = num_tokens // world_size
        start = rank * local_n
        x_local = x_global[start : start + local_n].clone().requires_grad_(True)
        t_local = target_ids[start : start + local_n].clone()
        dout_local = dout_logits[start : start + local_n].clone()

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=16,
            top_k=QWEN4_TOP_K,
            vocab_size=32,
            ep_size=world_size,
            ep_rank=rank,
            dtype=dtype,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        )
        ple_before = model.ple_embedding.detach().clone()

        train_own = build_veomni_ep_ownership(num_experts=16, ep_size=world_size, layer_id=0)
        vllm_own = build_vllm_ep_ownership(num_experts=16, ep_size=world_size, layer_id=0)
        own_report = compare_train_vllm_ep_ownership(train_own, vllm_own)

        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as coll:
            sharder = DeterministicFSDP2Sharder(
                model,
                coll,
                frozen_param_names=("ple_embedding",),
                ep_sharded_param_names=_EP_SHARDED_PARAMS,
            )
            sharder.all_gather_parameters()

            out = model(x_local, ep_group=dist.group.WORLD, target_token_ids=t_local)
            out["logits"].backward(dout_local)

            # Uses automatic unrounded FP32 main_grad -> single cast to param dtype.
            fsdp_grad_shards = sharder.reduce_scatter_gradients()
            sharder.sgd_step(fsdp_grad_shards, lr=lr)
            updated_fsdp = sharder.all_gather_parameters()

            ep_grads: dict[str, torch.Tensor] = {}
            ep_updated: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for pname in _EP_SHARDED_PARAMS:
                    param = getattr(model, pname)
                    mg = getattr(param, "main_grad", None)
                    g = mg.detach().to(param.dtype) if mg is not None else torch.zeros_like(param)
                    ep_grads[pname] = _gather_varlen_rows(g, dist.group.WORLD, world_size)
                    param.copy_((param.float() - lr * g.float()).to(param.dtype))
                    ep_updated[pname] = _gather_varlen_rows(
                        param.detach().clone(), dist.group.WORLD, world_size
                    )

            assert raw_tensor_equal(model.ple_embedding, ple_before)
            assert model.ple_embedding.grad is None

            full_fsdp_grads = {
                name: coll.all_gather_1d(
                    g_shard, unpadded_numel=sharder.specs[name].orig_numel
                ).view(sharder.specs[name].shape)
                for name, g_shard in fsdp_grad_shards.items()
            }

            moe_all = _gather_varlen_rows(out["moe_out"].detach(), dist.group.WORLD, world_size)
            logits_all = _gather_varlen_rows(out["logits"].detach(), dist.group.WORLD, world_size)
            logp_all = _gather_varlen_rows(
                out["selected_logprobs"].detach(), dist.group.WORLD, world_size
            )
            dx_all = _gather_varlen_rows(x_local.grad.detach(), dist.group.WORLD, world_size)
            ids_all = _gather_varlen_rows(out["topk_ids"].detach(), dist.group.WORLD, world_size)
            w_all = _gather_varlen_rows(out["topk_weights"].detach(), dist.group.WORLD, world_size)
            global_route_hash = compute_route_hash(ids_all, w_all)

            provenance = Qwen4WS2Provenance(
                dp_size=world_size,
                fsdp_size=world_size,
                ep_size=world_size,
                reduction_order="balanced_rank_tree",
                accum_dtype="float32",
                param_dtype=str(dtype),
                ownership_sha256=own_report.ownership_sha256,
                route_hash=global_route_hash,
                fallback_used=False,
                frozen_param_names=sharder.frozen_param_names,
                executed_ranks=out["plan"].executed_ranks,
            )

            all_grads = {**full_fsdp_grads, **ep_grads}
            all_updated = {
                **{k: v.detach().clone() for k, v in updated_fsdp.items()},
                **ep_updated,
            }

            if rank == 0:
                torch.save(
                    {
                        "moe_out": moe_all,
                        "logits": logits_all,
                        "selected_logprobs": logp_all,
                        "dx": dx_all,
                        "route_hash": global_route_hash,
                        "grads": all_grads,
                        "updated_params": all_updated,
                        "provenance": provenance.to_dict(),
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize(
    ("world_size", "dtype_name"),
    [(2, "float32"), (4, "float32"), (2, "bfloat16")],
)
def test_combined_fsdp2_ep_qwen4_moe_vs_ws1_bitwise_parity(
    world_size: int, dtype_name: str
) -> None:
    """Combined FSDP2+EP on normal FP32/BF16 Qwen4 MoE block matches WS=1 bitwise."""
    dtype = getattr(torch, dtype_name)
    ref = _run_ws1_reference(
        num_tokens=8,
        num_experts=16,
        top_k=QWEN4_TOP_K,
        dtype=dtype,
        reduction_order="balanced_rank_tree",
        lr=0.05,
    )

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "combined.pt")
        mp.spawn(
            _worker_combined_fsdp2_ep,
            args=(world_size, port, dtype_name, result_path),
            nprocs=world_size,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    prov = got["provenance"]
    assert prov["contract_version"] == CONTRACT_VERSION
    assert prov["fallback_used"] is False
    assert prov["accum_dtype"] == "float32"
    assert prov["reduction_order"] == "balanced_rank_tree"
    assert prov["topology"] == {"dp": world_size, "fsdp": world_size, "ep": world_size}
    assert prov["executed_ranks"] == list(range(world_size))
    assert prov["frozen_param_names"] == ["ple_embedding"]

    assert raw_tensor_equal(got["moe_out"], ref["moe_out"])
    assert raw_tensor_equal(got["logits"], ref["logits"])
    assert raw_tensor_equal(got["selected_logprobs"], ref["selected_logprobs"])
    assert raw_tensor_equal(got["dx"], ref["grad_x"])
    assert got["route_hash"] == ref["route_hash"]

    for name, ref_g in ref["grads"].items():
        if ref_g is None:
            assert name not in got["grads"]
        else:
            assert raw_tensor_equal(got["grads"][name], ref_g), f"grad mismatch on {name}"

    for name, ref_p in ref["updated_params"].items():
        assert raw_tensor_equal(got["updated_params"][name], ref_p), f"weight mismatch on {name}"


def _worker_zero_token_rank_fsdp2_ep(
    rank: int,
    world_size: int,
    port: int,
    dtype_name: str,
    result_path: str,
) -> None:
    """Rank 0 gets all 8 tokens, rank 1 gets 0 tokens (untouched router/shared/head)."""
    _init_gloo(rank, world_size, port, timeout=_FAULT_GLOO_TIMEOUT)
    try:
        dtype = getattr(torch, dtype_name)
        num_tokens = 8
        lr = 0.05
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens, hidden_size=32, vocab_size=32, dtype=dtype
        )
        if rank == 0:
            x_local = x_global.clone().requires_grad_(True)
            t_local = target_ids.clone()
            dout_local = dout_logits.clone()
        else:
            x_local = torch.empty((0, 32), dtype=dtype, requires_grad=True)
            t_local = torch.empty((0,), dtype=torch.int64)
            dout_local = torch.empty((0, 32), dtype=torch.float32)

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=16,
            top_k=QWEN4_TOP_K,
            vocab_size=32,
            ep_size=world_size,
            ep_rank=rank,
            dtype=dtype,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        )
        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as coll:
            sharder = DeterministicFSDP2Sharder(
                model,
                coll,
                frozen_param_names=("ple_embedding",),
                ep_sharded_param_names=_EP_SHARDED_PARAMS,
            )
            sharder.all_gather_parameters()
            out = model(x_local, ep_group=dist.group.WORLD, target_token_ids=t_local)
            out["logits"].backward(dout_local)

            fsdp_grad_shards = sharder.reduce_scatter_gradients()
            sharder.sgd_step(fsdp_grad_shards, lr=lr)
            updated_fsdp = sharder.all_gather_parameters()

            ep_grads: dict[str, torch.Tensor] = {}
            ep_updated: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for pname in _EP_SHARDED_PARAMS:
                    param = getattr(model, pname)
                    mg = getattr(param, "main_grad", None)
                    g = mg.detach().to(param.dtype) if mg is not None else torch.zeros_like(param)
                    ep_grads[pname] = _gather_varlen_rows(g, dist.group.WORLD, world_size)
                    param.copy_((param.float() - lr * g.float()).to(param.dtype))
                    ep_updated[pname] = _gather_varlen_rows(
                        param.detach().clone(), dist.group.WORLD, world_size
                    )

            full_fsdp_grads = {
                name: coll.all_gather_1d(
                    g_shard, unpadded_numel=sharder.specs[name].orig_numel
                ).view(sharder.specs[name].shape)
                for name, g_shard in fsdp_grad_shards.items()
            }
            logits_all = _gather_varlen_rows(out["logits"].detach(), dist.group.WORLD, world_size)
            dx_all = _gather_varlen_rows(x_local.grad.detach(), dist.group.WORLD, world_size)
            if rank == 0:
                torch.save(
                    {
                        "logits": logits_all,
                        "dx": dx_all,
                        "grads": {**full_fsdp_grads, **ep_grads},
                        "updated": {
                            **{k: v.detach().clone() for k, v in updated_fsdp.items()},
                            **ep_updated,
                        },
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_zero_token_rank_fsdp2_ep_bitwise_parity(dtype_name: str) -> None:
    """Rank 1 with 0 tokens (untouched router/shared/head) reduces cleanly with WS=1 parity."""
    dtype = getattr(torch, dtype_name)
    ref = _run_ws1_reference(
        num_tokens=8,
        num_experts=16,
        top_k=QWEN4_TOP_K,
        dtype=dtype,
        reduction_order="balanced_rank_tree",
        lr=0.05,
    )
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "zero_tok.pt")
        mp.spawn(
            _worker_zero_token_rank_fsdp2_ep,
            args=(2, port, dtype_name, result_path),
            nprocs=2,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    assert raw_tensor_equal(got["logits"], ref["logits"])
    assert raw_tensor_equal(got["dx"], ref["grad_x"])
    for name, ref_g in ref["grads"].items():
        if ref_g is None:
            assert name not in got["grads"]
        else:
            assert raw_tensor_equal(got["grads"][name], ref_g), f"grad mismatch on {name}"
    for name, ref_p in ref["updated_params"].items():
        assert raw_tensor_equal(got["updated"][name], ref_p), f"weight mismatch on {name}"


def _worker_fsdp2_only_moe_untouched_experts(
    rank: int,
    world_size: int,
    port: int,
    result_path: str,
) -> None:
    """FSDP2-only MoE (ep_size=1 per rank) where each rank touches disjoint experts."""
    _init_gloo(rank, world_size, port, timeout=_FAULT_GLOO_TIMEOUT)
    try:
        num_tokens = 8
        lr = 0.05
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens, hidden_size=32, vocab_size=32, dtype=torch.bfloat16
        )
        # Rank 0 routes only to experts [0..3]; rank 1 routes only to experts [4..7].
        r0_ids = torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(4, 4).contiguous()
        r1_ids = (torch.arange(4, dtype=torch.int64) + 4).unsqueeze(0).expand(4, 4).contiguous()
        o_ids = r0_ids if rank == 0 else r1_ids
        w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
        o_w = w.unsqueeze(0).expand(4, 4).contiguous()

        start = rank * 4
        x_local = x_global[start : start + 4].clone().requires_grad_(True)
        t_local = target_ids[start : start + 4].clone()
        dout_local = dout_logits[start : start + 4].clone()

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=8,
            top_k=4,
            vocab_size=32,
            ep_size=1,
            ep_rank=0,
            dtype=torch.bfloat16,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        )
        with DeterministicFSDP2Collective(
            dist.group.WORLD, device="cpu", reduction_order="balanced_rank_tree"
        ) as coll:
            # No ep_sharded_param_names: ALL trainable params (including experts) are FSDP2-sharded.
            sharder = DeterministicFSDP2Sharder(model, coll, frozen_param_names=("ple_embedding",))
            sharder.all_gather_parameters()
            out = model(
                x_local,
                ep_group=None,
                target_token_ids=t_local,
                override_topk_ids=o_ids,
                override_topk_weights=o_w,
            )
            out["logits"].backward(dout_local)
            grad_shards = sharder.reduce_scatter_gradients()
            sharder.sgd_step(grad_shards, lr=lr)
            updated = sharder.all_gather_parameters()
            full_grads = {
                name: coll.all_gather_1d(
                    g_shard, unpadded_numel=sharder.specs[name].orig_numel
                ).view(sharder.specs[name].shape)
                for name, g_shard in grad_shards.items()
            }
            if rank == 0:
                torch.save(
                    {
                        "grads": full_grads,
                        "updated": {k: v.detach().clone() for k, v in updated.items()},
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_fsdp2_only_moe_untouched_experts_bitwise_parity() -> None:
    """FSDP2-only MoE with disjoint per-rank experts matches WS=1 bitwise."""
    r0_ids = torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(4, 4)
    r1_ids = (torch.arange(4, dtype=torch.int64) + 4).unsqueeze(0).expand(4, 4)
    all_ids = torch.cat([r0_ids, r1_ids], dim=0).contiguous()
    w = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
    all_w = w.unsqueeze(0).expand(8, 4).contiguous()

    ref = _run_ws1_reference(
        num_tokens=8,
        num_experts=8,
        top_k=4,
        dtype=torch.bfloat16,
        reduction_order="balanced_rank_tree",
        lr=0.05,
        override_topk_ids=all_ids,
        override_topk_weights=all_w,
    )
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "fsdp2_moe.pt")
        mp.spawn(
            _worker_fsdp2_only_moe_untouched_experts,
            args=(2, port, result_path),
            nprocs=2,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    for name, ref_g in ref["grads"].items():
        if ref_g is None:
            assert name not in got["grads"]
        else:
            assert raw_tensor_equal(got["grads"][name], ref_g), f"grad mismatch on {name}"
    for name, ref_p in ref["updated_params"].items():
        assert raw_tensor_equal(got["updated"][name], ref_p), f"weight mismatch on {name}"


# --------------------------------------------------------------------------- #
# 5. vLLM EP Ownership Alignment Tests (Including TP Metadata - Finding #6)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.ws2
@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_vllm_ep_ownership_alignment_matches_qwen4_256_experts(ep_size: int) -> None:
    train_layout = build_veomni_ep_ownership(
        num_experts=QWEN4_NUM_EXPERTS, ep_size=ep_size, tp_size=2, layer_id=2
    )
    vllm_layout = build_vllm_ep_ownership(
        num_experts=QWEN4_NUM_EXPERTS, ep_size=ep_size, tp_size=2, layer_id=2
    )
    report = compare_train_vllm_ep_ownership(train_layout, vllm_layout)
    assert report.matched is True
    assert report.num_experts == QWEN4_NUM_EXPERTS
    assert report.ep_size == ep_size
    assert report.tp_size == 2
    assert report.ownership_sha256 == train_layout.ownership_sha256
    assert report.ownership_sha256 == vllm_layout.ownership_sha256


@pytest.mark.unit
@pytest.mark.ws2
def test_vllm_ep_ownership_tp_mismatch_fails_and_changes_hash() -> None:
    """TP=1 vs TP=8 must report matched=False (or raise) and produce distinct SHA-256."""
    train_tp1 = build_veomni_ep_ownership(num_experts=16, ep_size=4, tp_size=1, layer_id=0)
    vllm_tp8 = build_vllm_ep_ownership(num_experts=16, ep_size=4, tp_size=8, layer_id=0)

    assert train_tp1.ownership_sha256 != vllm_tp8.ownership_sha256
    report = compare_train_vllm_ep_ownership(train_tp1, vllm_tp8, fail_on_mismatch=False)
    assert report.matched is False
    assert report.reason is not None and "tp_size mismatch" in report.reason

    with pytest.raises(Qwen4DistributedContractError, match="tp_size mismatch"):
        compare_train_vllm_ep_ownership(train_tp1, vllm_tp8)


@pytest.mark.unit
@pytest.mark.ws2
def test_vllm_ep_ownership_relaxed_flags_consistent() -> None:
    """Relaxing require_same_ep_size / tp_size / shared_expert_match succeeds consistently."""
    base_train = build_veomni_ep_ownership(num_experts=16, ep_size=4, tp_size=1, layer_id=0)

    # 1) require_same_ep_size=False allows ep_size 4 vs 2 (and shared replica diff if also relaxed).
    vllm_ep2 = build_vllm_ep_ownership(num_experts=16, ep_size=2, tp_size=1, layer_id=0)
    rep_ep = compare_train_vllm_ep_ownership(
        base_train,
        vllm_ep2,
        require_same_ep_size=False,
        require_shared_expert_match=False,
    )
    assert rep_ep.matched is True
    # Still fails when a non-relaxed dimension (tp_size) differs.
    vllm_ep2_tp8 = build_vllm_ep_ownership(num_experts=16, ep_size=2, tp_size=8, layer_id=0)
    rep_ep_bad_tp = compare_train_vllm_ep_ownership(
        base_train,
        vllm_ep2_tp8,
        require_same_ep_size=False,
        require_shared_expert_match=False,
        fail_on_mismatch=False,
    )
    assert rep_ep_bad_tp.matched is False

    # 2) require_same_tp_size=False allows tp_size 1 vs 8 when EP & shared match.
    vllm_tp8 = build_vllm_ep_ownership(num_experts=16, ep_size=4, tp_size=8, layer_id=0)
    rep_tp = compare_train_vllm_ep_ownership(base_train, vllm_tp8, require_same_tp_size=False)
    assert rep_tp.matched is True
    # Still fails when ep_size differs.
    rep_tp_bad_ep = compare_train_vllm_ep_ownership(
        base_train,
        vllm_ep2_tp8,
        require_same_tp_size=False,
        fail_on_mismatch=False,
    )
    assert rep_tp_bad_ep.matched is False

    # 3) require_shared_expert_match=False allows shared_expert_mode diff when EP & TP match.
    vllm_shared_tp = build_vllm_ep_ownership(
        num_experts=16, ep_size=4, tp_size=1, layer_id=0, shared_expert_mode="tp_sharded"
    )
    rep_sh = compare_train_vllm_ep_ownership(
        base_train, vllm_shared_tp, require_shared_expert_match=False
    )
    assert rep_sh.matched is True
    # Still fails when tp_size differs.
    vllm_shared_tp8 = build_vllm_ep_ownership(
        num_experts=16, ep_size=4, tp_size=8, layer_id=0, shared_expert_mode="tp_sharded"
    )
    rep_sh_bad_tp = compare_train_vllm_ep_ownership(
        base_train,
        vllm_shared_tp8,
        require_shared_expert_match=False,
        fail_on_mismatch=False,
    )
    assert rep_sh_bad_tp.matched is False


@pytest.mark.unit
@pytest.mark.ws2
def test_vllm_ep_ownership_detects_swapped_experts_and_drift() -> None:
    train_layout = build_veomni_ep_ownership(num_experts=16, ep_size=4, layer_id=0)

    perturbed_map = {eid: (eid // 4, eid % 4) for eid in range(16)}
    perturbed_map[0], perturbed_map[4] = perturbed_map[4], perturbed_map[0]
    vllm_swapped = build_vllm_ep_ownership(
        num_experts=16, ep_size=4, layer_id=0, expert_map=perturbed_map
    )
    with pytest.raises(Qwen4DistributedContractError, match="ownership drift"):
        compare_train_vllm_ep_ownership(train_layout, vllm_swapped)

    vllm_ep2 = build_vllm_ep_ownership(num_experts=16, ep_size=2, layer_id=0)
    with pytest.raises(Qwen4DistributedContractError, match="ep_size mismatch"):
        compare_train_vllm_ep_ownership(train_layout, vllm_ep2)

    vllm_tp_shared = build_vllm_ep_ownership(
        num_experts=16, ep_size=4, layer_id=0, shared_expert_mode="tp_sharded"
    )
    with pytest.raises(Qwen4DistributedContractError, match="shared expert ownership mismatch"):
        compare_train_vllm_ep_ownership(train_layout, vllm_tp_shared)

    bad_missing = ExpertOwnershipLayout(
        source="vllm_ep",
        num_experts=4,
        ep_size=2,
        tp_size=1,
        layer_id=0,
        routed_experts=(
            ExpertOwnershipEntry(0, 0, 0, "k0"),
            ExpertOwnershipEntry(1, 0, 1, "k1"),
            ExpertOwnershipEntry(2, 1, 0, "k2"),
        ),
        shared_expert=SharedExpertOwnershipEntry(0, (0, 1), "replicated", "sk"),
    )
    with pytest.raises(Qwen4DistributedContractError, match="missing global_expert_ids"):
        validate_ownership_layout(bad_missing)

    bad_dup = ExpertOwnershipLayout(
        source="vllm_ep",
        num_experts=4,
        ep_size=2,
        tp_size=1,
        layer_id=0,
        routed_experts=(
            ExpertOwnershipEntry(0, 0, 0, "k0"),
            ExpertOwnershipEntry(0, 0, 1, "k0"),
            ExpertOwnershipEntry(2, 1, 0, "k2"),
            ExpertOwnershipEntry(3, 1, 1, "k3"),
        ),
        shared_expert=SharedExpertOwnershipEntry(0, (0, 1), "replicated", "sk"),
    )
    with pytest.raises(Qwen4DistributedContractError, match="duplicate global_expert_id"):
        validate_ownership_layout(bad_dup)


@pytest.mark.unit
@pytest.mark.ws2
def test_shared_expert_ownership_strict_validation_and_compare() -> None:
    """Invalid shared-expert replica ranks, duplicates, mode, and empty key must fail closed."""
    valid_routed = (
        ExpertOwnershipEntry(0, 0, 0, "k0"),
        ExpertOwnershipEntry(1, 0, 1, "k1"),
        ExpertOwnershipEntry(2, 1, 0, "k2"),
        ExpertOwnershipEntry(3, 1, 1, "k3"),
    )
    bad_cases = [
        ("invalid_replica", SharedExpertOwnershipEntry(0, (-1, 99), "replicated", "sk")),
        ("duplicate_replica", SharedExpertOwnershipEntry(0, (0, 0), "replicated", "sk")),
        ("invalid_mode", SharedExpertOwnershipEntry(0, (0, 1), "unknown_mode", "sk")),
        ("empty_key", SharedExpertOwnershipEntry(0, (0, 1), "replicated", "   ")),
    ]
    for _label, bad_shared in bad_cases:
        layout_a = ExpertOwnershipLayout(
            source="veomni_fsdp2_ep",
            num_experts=4,
            ep_size=2,
            tp_size=1,
            layer_id=0,
            routed_experts=valid_routed,
            shared_expert=bad_shared,
        )
        layout_b = ExpertOwnershipLayout(
            source="vllm_ep",
            num_experts=4,
            ep_size=2,
            tp_size=1,
            layer_id=0,
            routed_experts=valid_routed,
            shared_expert=bad_shared,
        )
        with pytest.raises(Qwen4DistributedContractError):
            validate_ownership_layout(layout_a)
        # Even two identical invalid descriptors must fail closed (never matched=True).
        with pytest.raises(Qwen4DistributedContractError):
            compare_train_vllm_ep_ownership(layout_a, layout_b)


@pytest.mark.unit
@pytest.mark.ws2
def test_independent_pure_pytorch_oracle_kills_zero_mutant() -> None:
    """Verify linear and Qwen4 MoE math against an independent pure-PyTorch oracle.

    Never calls _canonical_row_linear_fp32 in the oracle so replacing it with
    zeros immediately fails both linear and MoE checks.
    """
    gen = torch.Generator().manual_seed(4242)
    x_lin = torch.randn(4, 16, generator=gen, dtype=torch.float32)
    w_lin = nn.Parameter(torch.randn(8, 16, generator=gen, dtype=torch.float32))
    dout_lin = torch.randn(4, 8, generator=gen, dtype=torch.float32)

    # 1) Direct linear check vs pure-PyTorch FP64 matmul oracle.
    y_oracle = F.linear(x_lin.double(), w_lin.detach().double()).float()
    dx_oracle = torch.matmul(dout_lin.double(), w_lin.detach().double()).float()
    dw_oracle = torch.matmul(dout_lin.double().t(), x_lin.double()).float()

    y_direct = _canonical_row_linear_fp32(x_lin, w_lin.detach())
    assert float(y_direct.abs().max().item()) > 0.1
    assert float((y_direct - y_oracle).abs().max().item()) < 1e-5

    x_req = x_lin.clone().requires_grad_(True)
    y_bi = batch_invariant_linear(x_req, w_lin)
    y_bi.backward(dout_lin)
    assert float(y_bi.abs().max().item()) > 0.1
    assert float((y_bi.detach() - y_oracle).abs().max().item()) < 1e-5
    assert float((x_req.grad - dx_oracle).abs().max().item()) < 1e-5
    assert float((w_lin.main_grad - dw_oracle).abs().max().item()) < 1e-5

    # 2) Full Qwen4ReducedMoEBlock check vs independent pure-PyTorch MoE oracle.
    x_moe, target_ids, dout_logits = _make_global_inputs(
        num_tokens=4, hidden_size=16, vocab_size=16, dtype=torch.float32, seed=999
    )
    sut = Qwen4ReducedMoEBlock(
        hidden_size=16,
        moe_intermediate_size=8,
        shared_intermediate_size=8,
        num_experts=8,
        top_k=4,
        vocab_size=16,
        ep_size=1,
        ep_rank=0,
        dtype=torch.float32,
        seed=5555,
    )
    x_sut = x_moe.clone().requires_grad_(True)
    sut_out = sut(x_sut, target_token_ids=target_ids)
    sut_out["logits"].backward(dout_logits)

    # Independent pure-PyTorch oracle (no _canonical_row_linear_fp32 / batch_invariant_linear).
    x_ref = x_moe.detach().double().requires_grad_(True)
    r_w = sut.router_weight.detach().double().requires_grad_(True)
    e_g = sut.expert_gate_proj.detach().double().requires_grad_(True)
    e_u = sut.expert_up_proj.detach().double().requires_grad_(True)
    e_d = sut.expert_down_proj.detach().double().requires_grad_(True)
    s_g = sut.shared_gate_proj.detach().double().requires_grad_(True)
    s_u = sut.shared_up_proj.detach().double().requires_grad_(True)
    s_d = sut.shared_down_proj.detach().double().requires_grad_(True)
    s_gw = sut.shared_gate_weight.detach().double().requires_grad_(True)
    lm_w = sut.lm_head_weight.detach().double().requires_grad_(True)

    probs = torch.softmax(F.linear(x_ref, r_w), dim=-1)
    top_w, top_ids = torch.topk(probs, k=4, dim=-1, largest=True, sorted=True)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    routed_ref = torch.zeros_like(x_ref)
    for t in range(x_ref.size(0)):
        for k in range(4):
            eid = int(top_ids[t, k].item())
            h_g = F.linear(x_ref[t : t + 1], e_g[eid])
            h_u = F.linear(x_ref[t : t + 1], e_u[eid])
            h_y = F.linear(F.silu(h_g) * h_u, e_d[eid])
            routed_ref[t] = routed_ref[t] + top_w[t, k] * h_y.squeeze(0)
    sh_act = F.silu(F.linear(x_ref, s_g)) * F.linear(x_ref, s_u)
    shared_ref = torch.sigmoid(F.linear(x_ref, s_gw)) * F.linear(sh_act, s_d)
    moe_ref = routed_ref + shared_ref
    logits_ref = F.linear(moe_ref, lm_w)
    logp_ref = F.log_softmax(logits_ref, dim=-1).gather(1, target_ids.unsqueeze(1)).squeeze(1)
    logits_ref.backward(dout_logits.double())

    assert float(sut_out["logits"].abs().max().item()) > 1e-3
    assert float((sut_out["logits"].detach() - logits_ref.float()).abs().max().item()) < 1e-5
    assert (
        float((sut_out["selected_logprobs"].detach() - logp_ref.float()).abs().max().item()) < 1e-5
    )
    assert float(x_sut.grad.abs().max().item()) > 1e-3
    assert float((x_sut.grad - x_ref.grad.float()).abs().max().item()) < 1e-5
    for sut_p, ref_g in (
        (sut.router_weight, r_w.grad),
        (sut.shared_gate_proj, s_g.grad),
        (sut.lm_head_weight, lm_w.grad),
        (sut.expert_gate_proj, e_g.grad),
    ):
        assert float(sut_p.main_grad.abs().max().item()) > 1e-4
        assert float((sut_p.main_grad - ref_g.float()).abs().max().item()) < 1e-5


# --------------------------------------------------------------------------- #
# 6. Fail-Closed Contract Error Tests (Strict Validation + Unilateral Faults)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.ws2
def test_fail_closed_contract_errors() -> None:
    with pytest.raises(Qwen4DistributedContractError, match="divisible"):
        Qwen4EPOwnershipPlan(num_experts=256, ep_size=3, ep_rank=0)

    with pytest.raises(Qwen4DistributedContractError, match="forbidden"):
        DeterministicFSDP2Collective(group=None, allow_non_deterministic_fallback=True)

    with pytest.raises(Qwen4DistributedContractError, match="forbidden"):
        Qwen4WS2Provenance(
            dp_size=1,
            fsdp_size=1,
            ep_size=1,
            reduction_order="balanced_rank_tree",
            accum_dtype="float32",
            param_dtype="float32",
            ownership_sha256="0" * 64,
            route_hash="0" * 64,
            fallback_used=True,
        )

    coll = DeterministicFSDP2Collective(group=None, device="cpu")
    with pytest.raises(Qwen4DistributedContractError, match="unsupported FSDP2 grad dtype"):
        coll.reduce_scatter_1d(torch.ones(4, dtype=torch.float64))
    with pytest.raises(Qwen4DistributedContractError, match="non-finite"):
        coll.reduce_scatter_1d(torch.tensor([1.0, float("nan"), 2.0, 3.0], dtype=torch.float32))

    # Finding #7: non-integer expert_ids rejected (never silently truncated).
    with pytest.raises(Qwen4DistributedContractError, match="integer dtype"):
        build_ep_dispatch_plan(
            torch.tensor([[0.9, 1.9]], dtype=torch.float32),
            num_experts=4,
            hidden_size=8,
            dtype=torch.float32,
        )

    # Finding #7: non-finite combine weights rejected.
    plan = build_ep_dispatch_plan(
        torch.tensor([[0, 1]], dtype=torch.int64),
        num_experts=4,
        hidden_size=8,
        dtype=torch.float32,
    )
    with pytest.raises(Qwen4DistributedContractError, match="non-finite"):
        ep_combine(
            torch.ones(2, 8, dtype=torch.float32),
            torch.tensor([[float("nan"), 0.5]], dtype=torch.float32),
            plan,
        )
    with pytest.raises(Qwen4DistributedContractError, match="topk_weights device"):
        ep_combine(
            torch.ones(2, 8, dtype=torch.float32),
            torch.empty((1, 2), dtype=torch.float32, device="meta"),
            plan,
        )

    # Finding #7: strict main_grads validation (dtype, numel/shape, completeness, extra keys).
    mod = _SimpleFSDP2Block()
    sharder = DeterministicFSDP2Sharder(mod, coll, frozen_param_names=("frozen_ple",))

    # Missing trainable key.
    with pytest.raises(Qwen4DistributedContractError, match="missing trainable parameter"):
        sharder.reduce_scatter_gradients(
            main_grads={"w1": torch.zeros_like(mod.w1, dtype=torch.float32)}
        )

    # Unexpected/misspelled key.
    with pytest.raises(Qwen4DistributedContractError, match="unexpected parameter"):
        sharder.reduce_scatter_gradients(
            main_grads={
                "w1": torch.zeros_like(mod.w1, dtype=torch.float32),
                "w2": torch.zeros_like(mod.w2, dtype=torch.float32),
                "w_typo": torch.zeros(1, dtype=torch.float32),
            }
        )

    # Non-FP32 main_grad dtype (BF16).
    with pytest.raises(Qwen4DistributedContractError, match="torch.float32"):
        sharder.reduce_scatter_gradients(
            main_grads={
                "w1": torch.zeros_like(mod.w1, dtype=torch.bfloat16),
                "w2": torch.zeros_like(mod.w2, dtype=torch.float32),
            }
        )

    # Wrong numel/shape.
    with pytest.raises(Qwen4DistributedContractError, match="does not match parameter shape"):
        sharder.reduce_scatter_gradients(
            main_grads={
                "w1": torch.zeros(mod.w1.numel() + 1, dtype=torch.float32),
                "w2": torch.zeros_like(mod.w2, dtype=torch.float32),
            }
        )

    # Non-finite main_grad.
    bad_w1 = torch.zeros_like(mod.w1, dtype=torch.float32)
    bad_w1[0, 0] = float("inf")
    with pytest.raises(Qwen4DistributedContractError, match="non-finite"):
        sharder.reduce_scatter_gradients(
            main_grads={
                "w1": bad_w1,
                "w2": torch.zeros_like(mod.w2, dtype=torch.float32),
            }
        )

    # Frozen parameter receiving a gradient fails closed.
    mod.frozen_ple.grad = torch.ones_like(mod.frozen_ple)
    with pytest.raises(Qwen4DistributedContractError, match="frozen parameter"):
        sharder.reduce_scatter_gradients()
    mod.frozen_ple.grad = None

    # Frozen parameter with .main_grad_lo set also fails closed.
    mod.frozen_ple.main_grad_lo = torch.zeros_like(mod.frozen_ple, dtype=torch.float32)
    with pytest.raises(Qwen4DistributedContractError, match="frozen parameter"):
        sharder.reduce_scatter_gradients()
    mod.frozen_ple.main_grad_lo = None

    # Automatic main_grad pair with wrong shape (2x2 param vs length-3 hi/lo) fails closed.
    tiny = nn.Module()
    tiny.w = nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    tiny_sharder = DeterministicFSDP2Sharder(tiny, coll)
    tiny.w.main_grad = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    tiny.w.main_grad_lo = torch.zeros(3, dtype=torch.float32)
    with pytest.raises(Qwen4DistributedContractError, match="does not match parameter shape"):
        tiny_sharder.reduce_scatter_gradients()

    # Partial automatic pair (main_grad without main_grad_lo) fails closed.
    tiny.w.main_grad = torch.ones(2, 2, dtype=torch.float32)
    tiny.w.main_grad_lo = None
    with pytest.raises(Qwen4DistributedContractError, match="partial automatic main_grad pair"):
        tiny_sharder.reduce_scatter_gradients()

    # Single-rank (group=None) malformed entry arguments raise Qwen4DistributedContractError.
    with pytest.raises(Qwen4DistributedContractError):
        DeterministicFSDP2Collective(group=None, device="invalid")
    with pytest.raises(Qwen4DistributedContractError, match="nn.Module"):
        DeterministicFSDP2Sharder(None, coll)  # type: ignore[arg-type]
    with pytest.raises(Qwen4DistributedContractError, match="frozen_param_names"):
        DeterministicFSDP2Sharder(mod, coll, frozen_param_names=None)  # type: ignore[arg-type]
    with pytest.raises(Qwen4DistributedContractError, match="frozen_param_names"):
        DeterministicFSDP2Sharder(mod, coll, frozen_param_names="frozen_ple")
    with pytest.raises(Qwen4DistributedContractError, match="Mapping"):
        sharder.reduce_scatter_gradients(main_grads=[])  # type: ignore[arg-type]


def _worker_unilateral_fault(
    rank: int,
    world_size: int,
    port: int,
    fault_kind: str,
    result_dir: str,
) -> None:
    _init_gloo(rank, world_size, port, timeout=_FAULT_GLOO_TIMEOUT)
    outcome = "missed"
    try:
        try:
            if fault_kind == "invalid_rank":
                # Rank 0 passes 1D topk_ids; rank 1 passes valid 2D topk_ids.
                ids = (
                    torch.tensor([0, 1], dtype=torch.int64)
                    if rank == 0
                    else torch.tensor([[0, 1]], dtype=torch.int64)
                )
                build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
            elif fault_kind == "invalid_id":
                # Rank 0 passes out-of-range expert id 99; rank 1 passes valid ids.
                ids = (
                    torch.tensor([[0, 99]], dtype=torch.int64)
                    if rank == 0
                    else torch.tensor([[0, 1]], dtype=torch.int64)
                )
                build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
            elif fault_kind == "invalid_combine":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                # Rank 0 passes wrong expert_outputs shape; rank 1 passes valid shape.
                rows = sum(plan.recv_counts)
                bad_out = (
                    torch.ones(rows + 1, 8, dtype=torch.float32)
                    if rank == 0
                    else torch.ones(rows, 8, dtype=torch.float32)
                )
                ep_combine(bad_out, torch.tensor([[0.5, 0.5]], dtype=torch.float32), plan)
            elif fault_kind == "corrupt_meta":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                if rank == 0:
                    bad_meta = plan.recv_meta.clone()
                    bad_meta[0, 0] = 999
                    plan = EPDispatchPlan(
                        ownership=plan.ownership,
                        ep_group=plan.ep_group,
                        num_local_tokens=plan.num_local_tokens,
                        top_k=plan.top_k,
                        hidden_size=plan.hidden_size,
                        send_counts=plan.send_counts,
                        recv_counts=plan.recv_counts,
                        send_token_indices=plan.send_token_indices,
                        send_slot_indices=plan.send_slot_indices,
                        send_global_expert_ids=plan.send_global_expert_ids,
                        recv_global_expert_ids=plan.recv_global_expert_ids,
                        recv_meta=bad_meta,
                        actual_computing_rank=plan.actual_computing_rank,
                        executed_ranks=plan.executed_ranks,
                    )
                rows = sum(plan.recv_counts)
                ep_combine(
                    torch.ones(rows, 8, dtype=torch.float32),
                    torch.tensor([[0.5, 0.5]], dtype=torch.float32),
                    plan,
                )
            elif fault_kind == "invalid_grad":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    g = torch.ones(4, dtype=torch.float32)
                    if rank == 0:
                        g[0] = float("nan")
                    coll.reduce_scatter_1d(g)
            elif fault_kind == "mismatched_model_ownership":
                # Finding #2: models constructed with ep_rank = 1 - rank must fail closed.
                model = Qwen4ReducedMoEBlock(
                    hidden_size=16,
                    moe_intermediate_size=8,
                    shared_intermediate_size=8,
                    num_experts=4,
                    top_k=2,
                    vocab_size=16,
                    ep_size=2,
                    ep_rank=1 - rank,
                    dtype=torch.float32,
                )
                x = torch.ones(2, 16, dtype=torch.float32)
                model(x, ep_group=dist.group.WORLD)
            elif fault_kind == "mismatched_num_experts":
                num_experts = 16 if rank == 0 else 32
                ids = torch.arange(4, dtype=torch.int64).unsqueeze(0)
                build_ep_dispatch_plan(
                    ids,
                    num_experts=num_experts,
                    hidden_size=16,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
            elif fault_kind == "init_invalid_order":
                order = "invalid_order" if rank == 0 else "balanced_rank_tree"
                DeterministicFSDP2Collective(dist.group.WORLD, device="cpu", reduction_order=order)
            elif fault_kind == "init_invalid_capacity":
                cap = 0 if rank == 0 else 1024
                DeterministicFSDP2Collective(dist.group.WORLD, device="cpu", max_size_bytes=cap)
            elif fault_kind == "init_fallback":
                DeterministicFSDP2Collective(
                    dist.group.WORLD,
                    device="cpu",
                    allow_non_deterministic_fallback=(rank == 0),
                )
            elif fault_kind == "sharder_unknown":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    frozen = ("nonexistent_param",) if rank == 0 else ("frozen_ple",)
                    DeterministicFSDP2Sharder(mod, coll, frozen_param_names=frozen)
            elif fault_kind == "sharder_unsupported_dtype":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = nn.Module()
                    dt = torch.float64 if rank == 0 else torch.float32
                    mod.w = nn.Parameter(torch.ones(4, dtype=dt))
                    DeterministicFSDP2Sharder(mod, coll)
            elif fault_kind == "model_bad_hidden":
                model = Qwen4ReducedMoEBlock(
                    hidden_size=16,
                    moe_intermediate_size=8,
                    shared_intermediate_size=8,
                    num_experts=4,
                    top_k=2,
                    vocab_size=16,
                    ep_size=2,
                    ep_rank=rank,
                )
                x = torch.ones(2, 12 if rank == 0 else 16, dtype=torch.float32)
                model(x, ep_group=dist.group.WORLD)
            elif fault_kind == "model_partial_override":
                model = Qwen4ReducedMoEBlock(
                    hidden_size=16,
                    moe_intermediate_size=8,
                    shared_intermediate_size=8,
                    num_experts=4,
                    top_k=2,
                    vocab_size=16,
                    ep_size=2,
                    ep_rank=rank,
                )
                x = torch.ones(2, 16, dtype=torch.float32)
                o_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64) if rank == 0 else None
                model(x, ep_group=dist.group.WORLD, override_topk_ids=o_ids)
            elif fault_kind == "model_bad_target":
                model = Qwen4ReducedMoEBlock(
                    hidden_size=16,
                    moe_intermediate_size=8,
                    shared_intermediate_size=8,
                    num_experts=4,
                    top_k=2,
                    vocab_size=16,
                    ep_size=2,
                    ep_rank=rank,
                )
                x = torch.ones(2, 16, dtype=torch.float32)
                targets = torch.tensor([0, 999 if rank == 0 else 1], dtype=torch.int64)
                model(x, ep_group=dist.group.WORLD, target_token_ids=targets)
            elif fault_kind == "meta_dtype":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                if rank == 0:
                    plan = EPDispatchPlan(
                        ownership=plan.ownership,
                        ep_group=plan.ep_group,
                        num_local_tokens=plan.num_local_tokens,
                        top_k=plan.top_k,
                        hidden_size=plan.hidden_size,
                        send_counts=plan.send_counts,
                        recv_counts=plan.recv_counts,
                        send_token_indices=plan.send_token_indices,
                        send_slot_indices=plan.send_slot_indices,
                        send_global_expert_ids=plan.send_global_expert_ids,
                        recv_global_expert_ids=plan.recv_global_expert_ids,
                        recv_meta=plan.recv_meta.to(torch.float32),
                        actual_computing_rank=plan.actual_computing_rank,
                        executed_ranks=plan.executed_ranks,
                    )
                rows = sum(plan.recv_counts)
                ep_combine(
                    torch.ones(rows, 8, dtype=torch.float32),
                    torch.tensor([[0.5, 0.5]], dtype=torch.float32),
                    plan,
                )
            elif fault_kind == "main_lo_shape":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    sharder = DeterministicFSDP2Sharder(
                        mod, coll, frozen_param_names=("frozen_ple",)
                    )
                    for p in (mod.w1, mod.w2):
                        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
                        p.main_grad_lo = torch.zeros_like(p, dtype=torch.float32)
                    if rank == 0:
                        mod.w1.main_grad_lo = "not_a_tensor"  # type: ignore[assignment]
                    sharder.reduce_scatter_gradients()
            elif fault_kind == "grad_none":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    g: Any = None if rank == 0 else torch.ones(4, dtype=torch.float32)
                    coll.reduce_scatter_1d(g)
            elif fault_kind == "main_hi_only":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    sharder = DeterministicFSDP2Sharder(
                        mod, coll, frozen_param_names=("frozen_ple",)
                    )
                    if rank == 0:
                        mod.w1.main_grad = torch.zeros_like(mod.w1, dtype=torch.float32)
                        mod.w1.main_grad_lo = None
                    sharder.reduce_scatter_gradients()
            elif fault_kind == "frozen_lo":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    sharder = DeterministicFSDP2Sharder(
                        mod, coll, frozen_param_names=("frozen_ple",)
                    )
                    if rank == 0:
                        mod.frozen_ple.main_grad_lo = torch.zeros_like(
                            mod.frozen_ple, dtype=torch.float32
                        )
                    sharder.reduce_scatter_gradients()
            elif fault_kind == "dispatch_bad_index":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                if rank == 0:
                    bad_idx = plan.send_token_indices.clone()
                    bad_idx[0] = 99
                    plan = EPDispatchPlan(
                        ownership=plan.ownership,
                        ep_group=plan.ep_group,
                        num_local_tokens=plan.num_local_tokens,
                        top_k=plan.top_k,
                        hidden_size=plan.hidden_size,
                        send_counts=plan.send_counts,
                        recv_counts=plan.recv_counts,
                        send_token_indices=bad_idx,
                        send_slot_indices=plan.send_slot_indices,
                        send_global_expert_ids=plan.send_global_expert_ids,
                        recv_global_expert_ids=plan.recv_global_expert_ids,
                        recv_meta=plan.recv_meta,
                        actual_computing_rank=plan.actual_computing_rank,
                        executed_ranks=plan.executed_ranks,
                    )
                ep_dispatch(torch.ones(1, 8, dtype=torch.float32), plan)
            elif fault_kind == "dispatch_bad_counts":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                if rank == 0:
                    plan = EPDispatchPlan(
                        ownership=plan.ownership,
                        ep_group=plan.ep_group,
                        num_local_tokens=plan.num_local_tokens,
                        top_k=plan.top_k,
                        hidden_size=plan.hidden_size,
                        send_counts=(2, 0),
                        recv_counts=plan.recv_counts,
                        send_token_indices=plan.send_token_indices,
                        send_slot_indices=plan.send_slot_indices,
                        send_global_expert_ids=plan.send_global_expert_ids,
                        recv_global_expert_ids=plan.recv_global_expert_ids,
                        recv_meta=plan.recv_meta,
                        actual_computing_rank=plan.actual_computing_rank,
                        executed_ranks=plan.executed_ranks,
                    )
                ep_dispatch(torch.ones(1, 8, dtype=torch.float32), plan)
            elif fault_kind == "weights_integer":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                w = (
                    torch.tensor([[1, 1]], dtype=torch.int64)
                    if rank == 0
                    else torch.tensor([[0.5, 0.5]], dtype=torch.float32)
                )
                ep_combine(torch.ones(sum(plan.recv_counts), 8, dtype=torch.float32), w, plan)
            elif fault_kind == "outputs_nan":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                out = torch.ones(sum(plan.recv_counts), 8, dtype=torch.float32)
                if rank == 0:
                    out[0, 0] = float("nan")
                ep_combine(out, torch.tensor([[0.5, 0.5]], dtype=torch.float32), plan)
            elif fault_kind == "dispatch_nonfinite":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                x = torch.ones(1, 8, dtype=torch.float32)
                if rank == 0:
                    x[0, 0] = float("nan")
                ep_dispatch(x, plan)
            elif fault_kind == "backward_nan":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                x = torch.ones(1, 8, dtype=torch.float32, requires_grad=True)
                disp = ep_dispatch(x, plan)
                y = ep_combine(disp, torch.tensor([[0.5, 0.5]], dtype=torch.float32), plan)
                grad_y = torch.ones_like(y)
                if rank == 0:
                    grad_y[0, 0] = float("nan")
                y.backward(grad_y)
            elif fault_kind == "init_bad_device":
                dev: Any = "invalid" if rank == 0 else "cpu"
                DeterministicFSDP2Collective(dist.group.WORLD, device=dev)
            elif fault_kind == "sharder_module_none":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod_arg: Any = None if rank == 0 else _SimpleFSDP2Block()
                    DeterministicFSDP2Sharder(mod_arg, coll)
            elif fault_kind == "sharder_frozen_none":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    frozen_arg: Any = None if rank == 0 else ("frozen_ple",)
                    DeterministicFSDP2Sharder(mod, coll, frozen_param_names=frozen_arg)
            elif fault_kind == "sharder_frozen_str":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    frozen_arg_s: Any = "frozen_ple" if rank == 0 else ("frozen_ple",)
                    DeterministicFSDP2Sharder(mod, coll, frozen_param_names=frozen_arg_s)
            elif fault_kind == "sharder_main_nonmapping":
                with DeterministicFSDP2Collective(dist.group.WORLD, device="cpu") as coll:
                    mod = _SimpleFSDP2Block()
                    sharder = DeterministicFSDP2Sharder(
                        mod, coll, frozen_param_names=("frozen_ple",)
                    )
                    mg_arg: Any = (
                        []
                        if rank == 0
                        else {
                            "w1": torch.zeros_like(mod.w1, dtype=torch.float32),
                            "w2": torch.zeros_like(mod.w2, dtype=torch.float32),
                        }
                    )
                    sharder.reduce_scatter_gradients(main_grads=mg_arg)
            elif fault_kind == "dispatch_plan_none":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                plan_arg: Any = None if rank == 0 else plan
                ep_dispatch(torch.ones(1, 8, dtype=torch.float32), plan_arg)
            elif fault_kind == "combine_plan_none":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                plan_arg_c: Any = None if rank == 0 else plan
                ep_combine(
                    torch.ones(sum(plan.recv_counts), 8, dtype=torch.float32),
                    torch.tensor([[0.5, 0.5]], dtype=torch.float32),
                    plan_arg_c,
                )
            elif fault_kind == "model_hidden_none":
                model = Qwen4ReducedMoEBlock(
                    hidden_size=16,
                    moe_intermediate_size=8,
                    shared_intermediate_size=8,
                    num_experts=4,
                    top_k=2,
                    vocab_size=16,
                    ep_size=2,
                    ep_rank=rank,
                )
                x_arg: Any = None if rank == 0 else torch.ones(2, 16, dtype=torch.float32)
                model(x_arg, ep_group=dist.group.WORLD)
            elif fault_kind == "weights_device_mismatch":
                ids = torch.tensor([[0, 2]], dtype=torch.int64)
                plan = build_ep_dispatch_plan(
                    ids,
                    num_experts=4,
                    hidden_size=8,
                    dtype=torch.float32,
                    ep_group=dist.group.WORLD,
                )
                w = (
                    torch.empty((1, 2), dtype=torch.float32, device="meta")
                    if rank == 0
                    else torch.tensor([[0.5, 0.5]], dtype=torch.float32)
                )
                ep_combine(torch.ones(sum(plan.recv_counts), 8, dtype=torch.float32), w, plan)
            else:
                raise ValueError(f"unknown fault_kind {fault_kind}")
        except Qwen4DistributedContractError:
            outcome = "contract_error"
        except Exception as exc:
            outcome = f"unexpected:{type(exc).__name__}:{exc}"
        (Path(result_dir) / f"rank_{rank}.txt").write_text(outcome)
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize(
    "fault_kind",
    [
        "invalid_rank",
        "invalid_id",
        "invalid_combine",
        "corrupt_meta",
        "invalid_grad",
        "mismatched_model_ownership",
        "mismatched_num_experts",
        "init_invalid_order",
        "init_invalid_capacity",
        "init_fallback",
        "sharder_unknown",
        "sharder_unsupported_dtype",
        "model_bad_hidden",
        "model_partial_override",
        "model_bad_target",
        "meta_dtype",
        "main_lo_shape",
        "grad_none",
        "main_hi_only",
        "frozen_lo",
        "dispatch_bad_index",
        "dispatch_bad_counts",
        "weights_integer",
        "outputs_nan",
        "dispatch_nonfinite",
        "backward_nan",
        "init_bad_device",
        "sharder_module_none",
        "sharder_frozen_none",
        "sharder_frozen_str",
        "sharder_main_nonmapping",
        "dispatch_plan_none",
        "combine_plan_none",
        "model_hidden_none",
        "weights_device_mismatch",
    ],
)
def test_two_sided_fail_closed_unilateral_faults_no_timeout(fault_kind: str) -> None:
    """All unilateral rank-0 faults & ownership mismatches fail closed on BOTH ranks."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(
            _worker_unilateral_fault,
            args=(2, port, fault_kind, tmpdir),
            nprocs=2,
            join=True,
        )
        assert (Path(tmpdir) / "rank_0.txt").read_text() == "contract_error"
        assert (Path(tmpdir) / "rank_1.txt").read_text() == "contract_error"


# --------------------------------------------------------------------------- #
# 7. Real Multi-GPU CUDA NCCL Validation (2+ CUDA GPUs, deterministic_collective.cu)
# --------------------------------------------------------------------------- #


def _worker_cuda_nccl_combined_fsdp2_ep(
    rank: int,
    world_size: int,
    port: int,
    result_path: str,
) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    try:
        num_tokens = 8
        lr = 0.05
        x_global, target_ids, dout_logits = _make_global_inputs(
            num_tokens=num_tokens,
            hidden_size=32,
            vocab_size=32,
            dtype=torch.bfloat16,
            device=device,
        )
        local_n = num_tokens // world_size
        start = rank * local_n
        x_local = x_global[start : start + local_n].clone().requires_grad_(True)
        t_local = target_ids[start : start + local_n].clone()
        dout_local = dout_logits[start : start + local_n].clone()

        model = Qwen4ReducedMoEBlock(
            hidden_size=32,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            num_experts=16,
            top_k=QWEN4_TOP_K,
            vocab_size=32,
            ep_size=world_size,
            ep_rank=rank,
            dtype=torch.bfloat16,
            reduction_order="balanced_rank_tree",
            include_frozen_ple=True,
        ).to(device=device)
        ple_before = model.ple_embedding.detach().clone()

        with DeterministicFSDP2Collective(
            dist.group.WORLD, device=device, reduction_order="balanced_rank_tree"
        ) as coll:
            sharder = DeterministicFSDP2Sharder(
                model,
                coll,
                frozen_param_names=("ple_embedding",),
                ep_sharded_param_names=_EP_SHARDED_PARAMS,
            )
            sharder.all_gather_parameters()
            out = model(x_local, ep_group=dist.group.WORLD, target_token_ids=t_local)
            out["logits"].backward(dout_local)

            fsdp_grad_shards = sharder.reduce_scatter_gradients()
            sharder.sgd_step(fsdp_grad_shards, lr=lr)
            updated_fsdp = sharder.all_gather_parameters()

            ep_grads: dict[str, torch.Tensor] = {}
            ep_updated: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for pname in _EP_SHARDED_PARAMS:
                    param = getattr(model, pname)
                    mg = getattr(param, "main_grad", None)
                    g = mg.detach().to(param.dtype) if mg is not None else torch.zeros_like(param)
                    ep_grads[pname] = _gather_varlen_rows(g, dist.group.WORLD, world_size).cpu()
                    param.copy_((param.float() - lr * g.float()).to(param.dtype))
                    ep_updated[pname] = _gather_varlen_rows(
                        param.detach().clone(), dist.group.WORLD, world_size
                    ).cpu()

            assert raw_tensor_equal(model.ple_embedding, ple_before)
            assert model.ple_embedding.grad is None
            assert getattr(model.ple_embedding, "main_grad", None) is None
            assert getattr(model.ple_embedding, "main_grad_lo", None) is None

            logits_all = _gather_varlen_rows(out["logits"].detach(), dist.group.WORLD, world_size)
            dx_all = _gather_varlen_rows(x_local.grad.detach(), dist.group.WORLD, world_size)
            full_fsdp_grads = {
                name: coll.all_gather_1d(g_shard, unpadded_numel=sharder.specs[name].orig_numel)
                .view(sharder.specs[name].shape)
                .cpu()
                for name, g_shard in fsdp_grad_shards.items()
            }

            if rank == 0:
                torch.save(
                    {
                        "logits": logits_all.cpu(),
                        "dx": dx_all.cpu(),
                        "grads": {**full_fsdp_grads, **ep_grads},
                        "updated": {
                            **{k: v.detach().cpu() for k, v in updated_fsdp.items()},
                            **ep_updated,
                        },
                        "executed_ranks": out["plan"].executed_ranks,
                    },
                    result_path,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.cuda_only
@pytest.mark.ws2
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires >= 2 visible CUDA GPUs for NCCL + DeterministicCollective validation",
)
def test_cuda_nccl_fsdp2_ep_parity() -> None:
    """Real 2-GPU CUDA NCCL + DeterministicCollective BF16 FSDP2+EP bitwise parity vs WS=1."""
    device0 = torch.device("cuda", 0)
    ref = _run_ws1_reference(
        num_tokens=8,
        num_experts=16,
        top_k=QWEN4_TOP_K,
        dtype=torch.bfloat16,
        reduction_order="balanced_rank_tree",
        lr=0.05,
        device=device0,
    )
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = str(Path(tmpdir) / "cuda_combined.pt")
        mp.spawn(
            _worker_cuda_nccl_combined_fsdp2_ep,
            args=(2, port, result_path),
            nprocs=2,
            join=True,
        )
        got = torch.load(result_path, weights_only=True)

    assert got["executed_ranks"] == (0, 1)
    assert raw_tensor_equal(got["logits"], ref["logits"].cpu())
    assert raw_tensor_equal(got["dx"], ref["grad_x"].cpu())
    for ep_name in _EP_SHARDED_PARAMS:
        assert ep_name in got["grads"], f"CUDA EP grad missing on {ep_name}"
        assert ep_name in got["updated"], f"CUDA EP weight missing on {ep_name}"
    for name, ref_g in ref["grads"].items():
        if ref_g is None:
            assert name not in got["grads"]
        else:
            assert name in got["grads"], f"CUDA grad missing on {name}"
            assert raw_tensor_equal(
                got["grads"][name], ref_g.cpu()
            ), f"CUDA grad mismatch on {name}"
    for name, ref_p in ref["updated_params"].items():
        assert name in got["updated"], f"CUDA weight missing on {name}"
        assert raw_tensor_equal(
            got["updated"][name], ref_p.cpu()
        ), f"CUDA weight mismatch on {name}"
