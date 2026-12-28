# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Multi-GPU NCCL tests for MAGI-2 EP expert-head exchange (RFC #1114 row 22)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.magi2.ep_head_exchange import _EPUndispatchFn, ep_head_moe_forward
from rl_engine.models.magi2.ep_head_plan import build_ep_head_plan
from rl_engine.models.magi2.slot_accumulation_moe_layer import magi2_core_mh_moe


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gather_grads(
    tensor: torch.Tensor | None,
    has_real: bool,
    ep_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Gather optional per-rank parameter grads to rank 0 (empty placeholder for dummy ranks)."""
    if tensor is None or not has_real:
        return []
    return [tensor.contiguous()]


def _ep_worker(
    rank: int,
    ep_size: int,
    num_heads: int,
    num_experts: int,
    seq_len_local: int,
    d_head: int,
    e_inter: int,
    valid_tokens_per_rank: tuple[int, ...] | None,
    inject_pad_garbage: bool,
    port: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=ep_size,
        timeout=timedelta(seconds=60),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        gen = torch.Generator(device="cpu").manual_seed(202622 + num_heads * 100 + ep_size)
        top_k = 6
        total_e = num_heads * num_experts
        total_s = ep_size * seq_len_local

        x_global = (
            torch.randn((total_s, num_heads, d_head), generator=gen, dtype=torch.bfloat16) * 0.4
        )
        g_global = (
            torch.randn((total_s, num_heads, d_head), generator=gen, dtype=torch.bfloat16) * 0.4
        )
        gate_global = torch.randn((total_e, d_head), generator=gen, dtype=torch.float32) * 0.2
        bias_global = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.1
        wg_global = (
            torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1
        )
        wu_global = (
            torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1
        )
        wd_global = (
            torch.randn((total_e, e_inter, d_head), generator=gen, dtype=torch.bfloat16) * 0.1
        )

        # Inject large non-zero garbage into padded rows if requested.
        if inject_pad_garbage and valid_tokens_per_rank is not None:
            for r, vt in enumerate(valid_tokens_per_rank):
                if vt < seq_len_local:
                    s0, s1 = r * seq_len_local + vt, (r + 1) * seq_len_local
                    x_global[s0:s1] = 100.0
                    g_global[s0:s1] = -50.0

        plan = build_ep_head_plan(ep_size=ep_size, num_heads=num_heads, num_experts=num_experts)
        rank_info = plan.rank_ownership(rank)

        x_local = (
            x_global[rank * seq_len_local : (rank + 1) * seq_len_local]
            .to(device)
            .detach()
            .requires_grad_(True)
        )
        g_local = g_global[rank * seq_len_local : (rank + 1) * seq_len_local].to(device)

        if rank_info.has_real_moe_heads:
            r0, r1 = rank_info.checkpoint_expert_row_slice  # type: ignore[misc]
            gate_l = gate_global[r0:r1].to(device).detach().requires_grad_(True)
            bias_l = bias_global[r0:r1].to(device).detach()
            wg_l = wg_global[r0:r1].to(device).detach().requires_grad_(True)
            wu_l = wu_global[r0:r1].to(device).detach().requires_grad_(True)
            wd_l = wd_global[r0:r1].to(device).detach().requires_grad_(True)
        else:
            # Pure dummy rank must work with None weights.
            gate_l = bias_l = wg_l = wu_l = wd_l = None

        res = ep_head_moe_forward(
            x_local,
            plan,
            ep_rank=rank,
            gate_local=gate_l,
            expert_bias_local=bias_l,
            w_gate_local=wg_l,
            w_up_local=wu_l,
            w_down_local=wd_l,
            valid_tokens_per_rank=valid_tokens_per_rank,
            top_k=top_k,
            route_scale=4.9,
            route_norm=True,
            router_use_triton=True,
            out_dtype=torch.bfloat16,
        )
        res.out.backward(g_local)

        # Gather outputs and dx across ranks.
        out_bufs = [torch.empty_like(res.out.detach()) for _ in range(ep_size)]
        dist.all_gather(out_bufs, res.out.detach().contiguous())
        out_full = torch.cat(out_bufs, dim=0)

        dx_bufs = [torch.empty_like(x_local.grad.detach()) for _ in range(ep_size)]
        dist.all_gather(dx_bufs, x_local.grad.detach().contiguous())
        dx_full = torch.cat(dx_bufs, dim=0)

        # Gather local parameter grads via padded slots (dummy ranks send zeros).
        local_e_cap = plan.local_num_heads * num_experts

        def _gather_param_grad(
            t: torch.Tensor | None, full_shape: tuple[int, ...], dtype: torch.dtype
        ) -> torch.Tensor:
            pad_buf = torch.zeros((local_e_cap, *full_shape[1:]), device=device, dtype=dtype)
            if t is not None:
                pad_buf[: t.shape[0]] = t.detach()
            bufs = [torch.empty_like(pad_buf) for _ in range(ep_size)]
            dist.all_gather(bufs, pad_buf)
            return torch.cat(bufs, dim=0)[:total_e].contiguous()

        dg_full = _gather_param_grad(
            gate_l.grad if gate_l is not None else None, gate_global.shape, torch.float32
        )
        dwg_full = _gather_param_grad(
            wg_l.grad if wg_l is not None else None, wg_global.shape, torch.bfloat16
        )
        dwu_full = _gather_param_grad(
            wu_l.grad if wu_l is not None else None, wu_global.shape, torch.bfloat16
        )
        dwd_full = _gather_param_grad(
            wd_l.grad if wd_l is not None else None, wd_global.shape, torch.bfloat16
        )

        if rank == 0:
            # Build unpadded 1-device reference input/grad.
            if valid_tokens_per_rank is not None:
                valid_idx = torch.cat(
                    [
                        torch.arange(
                            r * seq_len_local,
                            r * seq_len_local + vt,
                            device=device,
                            dtype=torch.int64,
                        )
                        for r, vt in enumerate(valid_tokens_per_rank)
                        if vt > 0
                    ]
                )
                x_ref = x_global.to(device).index_select(0, valid_idx).detach().requires_grad_(True)
                g_ref = g_global.to(device).index_select(0, valid_idx).detach()
                out_cmp = out_full.index_select(0, valid_idx)
                dx_cmp = dx_full.index_select(0, valid_idx)
                pad_mask = torch.ones(total_s, device=device, dtype=torch.bool)
                pad_mask[valid_idx] = False
                pad_zero_ok = bool(
                    torch.all(out_full[pad_mask] == 0) and torch.all(dx_full[pad_mask] == 0)
                )
            else:
                x_ref = x_global.to(device).detach().requires_grad_(True)
                g_ref = g_global.to(device).detach()
                out_cmp = out_full
                dx_cmp = dx_full
                pad_zero_ok = True

            gate_r = gate_global.to(device).detach().requires_grad_(True)
            bias_r = bias_global.to(device).detach()
            wg_r = wg_global.to(device).detach().requires_grad_(True)
            wu_r = wu_global.to(device).detach().requires_grad_(True)
            wd_r = wd_global.to(device).detach().requires_grad_(True)

            ref_res = magi2_core_mh_moe(
                x_ref,
                gate_r,
                bias_r,
                wg_r,
                wu_r,
                wd_r,
                num_heads=num_heads,
                num_experts=num_experts,
                top_k=top_k,
                route_scale=4.9,
                route_norm=True,
                router_use_triton=True,
                out_dtype=torch.bfloat16,
            )
            ref_res.out.backward(g_ref)

            checks = {
                "out_eq": bool(torch.equal(out_cmp, ref_res.out.detach())),
                "dx_eq": bool(torch.equal(dx_cmp, x_ref.grad.detach())),
                "dgate_eq": bool(torch.equal(dg_full, gate_r.grad.detach())),
                "dwg_eq": bool(torch.equal(dwg_full, wg_r.grad.detach())),
                "dwu_eq": bool(torch.equal(dwu_full, wu_r.grad.detach())),
                "dwd_eq": bool(torch.equal(dwd_full, wd_r.grad.detach())),
                "pad_zero_ok": pad_zero_ok,
            }
            checks["ok"] = all(checks.values())
            result_queue.put(checks)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _dummy_slot_leak_worker(rank: int, port: int, result_queue: mp.Queue) -> None:
    """Verify perturbing a dummy head slot before undispatch produces zero leakage."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        device = torch.device(f"cuda:{rank}")
        plan = build_ep_head_plan(ep_size=2, num_heads=3, num_experts=8)
        n_real = len(plan.rank_ownership(rank).real_global_heads)
        y_clean = torch.ones((8, plan.local_num_heads, 16), device=device, dtype=torch.float32)
        y_dirty = y_clean.clone()
        if n_real < plan.local_num_heads:
            y_dirty[:, n_real:, :] = 9999.0
        out_clean = _EPUndispatchFn.apply(
            y_clean, plan.ep_size, plan.local_num_heads, plan.num_heads, n_real, None
        )
        out_dirty = _EPUndispatchFn.apply(
            y_dirty, plan.ep_size, plan.local_num_heads, plan.num_heads, n_real, None
        )
        if rank == 0:
            result_queue.put({"eq": bool(torch.equal(out_clean, out_dirty))})
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("ep_size", "num_heads", "seq_len_local", "valid_tokens_per_rank"),
    [
        # Released 12 heads: even split at EP2 and EP4.
        (2, 12, 8, None),
        (4, 12, 6, None),
        # Reduced-head fixtures forcing dummy slots:
        # 3 heads @ EP2 -> rank 1 has 1 real head + 1 dummy slot (partially dummy).
        (2, 3, 8, None),
        # 6 heads @ EP4 -> rank 3 has 0 real heads + 2 dummy slots (fully dummy, None weights).
        (4, 6, 6, None),
        # Unequal padded token rows with garbage values isolated from outputs & grads.
        (2, 3, 8, (5, 3)),
        (4, 6, 6, (6, 4, 2, 5)),
    ],
)
def test_ep_head_exchange_bitwise_matches_single_gpu(
    ep_size: int,
    num_heads: int,
    seq_len_local: int,
    valid_tokens_per_rank: tuple[int, ...] | None,
) -> None:
    if torch.cuda.device_count() < ep_size:
        pytest.skip(f"needs >= {ep_size} CUDA GPUs")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    inject = valid_tokens_per_rank is not None
    mp.spawn(
        _ep_worker,
        args=(
            ep_size,
            num_heads,
            8,
            seq_len_local,
            32,
            32,
            valid_tokens_per_rank,
            inject,
            port,
            queue,
        ),
        nprocs=ep_size,
        join=True,
    )
    report = queue.get(timeout=10)
    assert report.get("ok"), f"EP={ep_size} H={num_heads} parity failed: {report}"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 CUDA GPUs")
def test_dummy_head_slot_perturbation_cannot_leak() -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_dummy_slot_leak_worker, args=(port, queue), nprocs=2, join=True)
    assert queue.get(timeout=10)["eq"] is True


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 CUDA GPUs")
def test_negative_control_padded_rows_without_mask_diverge() -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    # Compare garbage in padded rows (valid_tokens_per_rank=None) vs clean unpadded ref.
    # Use a helper check: unmasked garbage produces non-zero diff vs clean tokens.
    mp.spawn(
        _neg_unmasked_worker,
        args=(port, queue),
        nprocs=2,
        join=True,
    )
    assert queue.get(timeout=10)["diverged"] is True


def _neg_unmasked_worker(rank: int, port: int, result_queue: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        device = torch.device(f"cuda:{rank}")
        gen = torch.Generator(device="cpu").manual_seed(9999)
        num_heads, num_experts, d_head, e_inter = 3, 8, 32, 32
        total_e = num_heads * num_experts
        x_g = torch.randn((16, num_heads, d_head), generator=gen, dtype=torch.bfloat16) * 0.4
        g_g = torch.randn((16, num_heads, d_head), generator=gen, dtype=torch.bfloat16) * 0.4
        x_dirty = x_g.clone()
        x_dirty[5:8] = 100.0
        x_dirty[11:16] = 100.0
        gate_g = torch.randn((total_e, d_head), generator=gen, dtype=torch.float32) * 0.2
        bias_g = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.1
        wg_g = torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1
        wu_g = torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1
        wd_g = torch.randn((total_e, e_inter, d_head), generator=gen, dtype=torch.bfloat16) * 0.1

        plan = build_ep_head_plan(ep_size=2, num_heads=num_heads, num_experts=num_experts)
        r0, r1 = plan.rank_ownership(rank).checkpoint_expert_row_slice  # type: ignore[misc]
        x_l = x_dirty[rank * 8 : (rank + 1) * 8].to(device).detach()
        g_l = g_g[rank * 8 : (rank + 1) * 8].to(device)
        gate_l = gate_g[r0:r1].to(device).detach().requires_grad_(True)
        wg_l = wg_g[r0:r1].to(device).detach().requires_grad_(True)
        wu_l = wu_g[r0:r1].to(device).detach().requires_grad_(True)
        wd_l = wd_g[r0:r1].to(device).detach().requires_grad_(True)
        # Intentionally omit valid_tokens_per_rank.
        res = ep_head_moe_forward(
            x_l,
            plan,
            ep_rank=rank,
            gate_local=gate_l,
            expert_bias_local=bias_g[r0:r1].to(device),
            w_gate_local=wg_l,
            w_up_local=wu_l,
            w_down_local=wd_l,
            valid_tokens_per_rank=None,
        )
        res.out.backward(g_l)
        if rank == 0:
            valid_idx = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10], device=device)
            gate_r = gate_g[r0:r1].to(device).detach().requires_grad_(True)
            wg_r = wg_g[r0:r1].to(device).detach().requires_grad_(True)
            wu_r = wu_g[r0:r1].to(device).detach().requires_grad_(True)
            wd_r = wd_g[r0:r1].to(device).detach().requires_grad_(True)
            ref = magi2_core_mh_moe(
                x_g.to(device).index_select(0, valid_idx)[:, :2, :].contiguous(),
                gate_r,
                bias_g[r0:r1].to(device),
                wg_r,
                wu_r,
                wd_r,
                num_heads=2,
                num_experts=num_experts,
            )
            ref.out.backward(g_g.to(device).index_select(0, valid_idx)[:, :2, :].contiguous())
            diverged = not bool(torch.equal(wg_l.grad.detach(), wg_r.grad.detach()))
            result_queue.put({"diverged": diverged})
    finally:
        dist.barrier()
        dist.destroy_process_group()
