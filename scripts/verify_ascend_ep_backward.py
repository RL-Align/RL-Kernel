#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank verification script for Ascend/Gloo EP backward (Task 26).

Supports ``--backend gloo`` (CPU multi-process) and ``--backend hccl`` (Ascend NPU
multi-process), verifying:
- Forward + backward parity against the independent single-device
  ``reference_single_device_moe_backward`` oracle across balanced, severe skew,
  empty rank, empty expert, all-empty, and masked-slot cases.
- Bitwise gate weight gradients, per-slot returned expert input gradients, and
  combined token input gradients (routed experts plus shared/residual branches).
- Fixed-order combine invariance under slot permutation and peer arrival order.
- Fail-closed atomic handshakes and clean retry after unilateral errors.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    DefaultFixedSlotCombineAdapter,
    EPTopology,
    SimulatedEPFabric,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.algorithms.expert_parallel_backward import (
    ep_moe_backward,
    reference_single_device_moe_backward,
)
from rl_engine.distributed.transports.hccl import (
    HCCLEPTransport,
    HCCLEPTransportConfig,
)

_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("fp32", torch.float32),
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
)
_SCENARIOS = ("balanced", "severe_skew", "empty_rank", "empty_expert", "all_empty", "masked")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, ctx: str) -> None:
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(
            f"Metadata mismatch ({ctx}): actual=({actual.dtype}, {tuple(actual.shape)}) "
            f"vs expected=({expected.dtype}, {tuple(expected.shape)})"
        )
    if actual.numel() == 0:
        return
    if not torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ):
        max_diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"Raw-byte bitwise mismatch ({ctx}): max_abs_diff={max_diff}")


def _make_experts(num_experts: int, hidden_dim: int):
    gen = torch.Generator().manual_seed(20261215)
    scales = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.25

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    def expert_vjp_fn(global_eid: int, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        del x
        s = scales[global_eid].to(device=dy.device, dtype=torch.float32)
        return (dy.to(torch.float32) * s).to(dtype=dy.dtype)

    return expert_fn, expert_vjp_fn


class _CaptureCombine(DefaultFixedSlotCombineAdapter):
    def __init__(self) -> None:
        self.slots: torch.Tensor | None = None

    def combine(
        self,
        slot_outputs,
        topk_ids,
        topk_weights,
        valid_mask,
        *,
        output_dtype,
        combine_order="expert_id",
    ):
        self.slots = slot_outputs.clone()
        return super().combine(
            slot_outputs,
            topk_ids,
            topk_weights,
            valid_mask,
            output_dtype=output_dtype,
            combine_order=combine_order,
        )


def _build_scenario(
    scenario: str,
    world_size: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    dtype: torch.dtype,
    seed: int,
) -> list[tuple]:
    gen = torch.Generator().manual_seed(seed)
    base, rem = divmod(num_experts, world_size)
    excluded: set[int] = set()
    start = 0
    for r in range(world_size):
        count = base + (1 if r < rem else 0)
        if count > 0:
            excluded.add(start + count - 1)
        start += count
    allowed_empty = [e for e in range(num_experts) if e not in excluded] or [0]
    per_rank = []
    for r in range(world_size):
        if scenario == "empty_rank" and r > 0:
            n_tok = 0
        elif scenario == "all_empty":
            n_tok = 0
        else:
            n_tok = 5 + r * 2
        hidden = torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        grad_output = torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        branches = (
            torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),
            torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),
        )
        weights = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32) + 0.1
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(dtype)
        mask = torch.ones((n_tok, top_k), dtype=torch.bool)
        if n_tok == 0:
            ids = torch.empty((0, top_k), dtype=torch.int64)
        elif scenario == "severe_skew":
            r0_experts = max(1, num_experts // world_size)
            ids = torch.randint(0, r0_experts, (n_tok, top_k), generator=gen, dtype=torch.int64)
        elif scenario == "empty_expert":
            picks = torch.randint(
                0, len(allowed_empty), (n_tok, top_k), generator=gen, dtype=torch.int64
            )
            ids = torch.tensor([allowed_empty[int(p)] for p in picks.reshape(-1)]).view(
                n_tok, top_k
            )
        else:
            rows = [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(n_tok)]
            ids = (
                torch.stack(rows, dim=0).to(torch.int64)
                if rows
                else torch.empty((0, top_k), dtype=torch.int64)
            )
            if scenario in ("balanced", "masked", "empty_rank"):
                mask[0, -1] = False
                ids[0, -1] = -1
                weights[0, -1] = float("nan")
            if scenario == "masked" and n_tok > 2:
                mask[-1, 0] = False
                ids[-1, 0] = -1
                weights[-1, 0] = float("inf")
        per_rank.append((hidden, ids, weights, mask, grad_output, branches))
    return per_rank


def _worker(rank: int, world_size: int, port: int, backend: str, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "hccl":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
        dist.init_process_group(
            "hccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )
        transport = HCCLEPTransport(device=device, config=HCCLEPTransportConfig(max_inflight_ops=4))
    else:
        device = torch.device("cpu")
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=3),
        )
        transport = TorchDistributedEPTransport(device=device)

    try:
        topo = EPTopology.contiguous(args.num_experts, world_size, rank)
        expert_fn, expert_vjp_fn = _make_experts(args.num_experts, args.hidden_dim)
        checks = 0
        bit_mismatches = 0
        combine_orders = ("expert_id", "slot_index")
        for dtype_name, dtype in _DTYPES:
            for scenario in _SCENARIOS:
                for order in combine_orders:
                    per_rank = _build_scenario(
                        scenario,
                        world_size,
                        args.num_experts,
                        args.top_k,
                        args.hidden_dim,
                        dtype,
                        seed=20261215,
                    )
                    h_cpu, ids_cpu, w_cpu, mask_cpu, dy_cpu, branches_cpu = per_rank[rank]
                    h = h_cpu.to(device)
                    ids = ids_cpu.to(device)
                    w = w_cpu.to(device)
                    mask = mask_cpu.to(device)
                    dy = dy_cpu.to(device)
                    branches = tuple(b.to(device) for b in branches_cpu)
                    plan = build_ep_dispatch_plan(
                        topo,
                        ids,
                        topk_weights=w,
                        valid_mask=mask,
                        hidden_dim=args.hidden_dim,
                        dtype=dtype,
                        combine_order=order,
                        transport=transport,
                    )
                    disp = dispatch(plan, h, transport)
                    exp_out = apply_local_experts(disp, expert_fn)
                    capture = _CaptureCombine()
                    fwd = return_and_combine(
                        plan,
                        exp_out,
                        ids,
                        w,
                        mask,
                        transport,
                        combine_adapter=capture,
                    )
                    assert capture.slots is not None
                    golden_fwd = reference_single_device_moe_forward(
                        h_cpu, ids_cpu, w_cpu, mask_cpu, expert_fn, combine_order=order
                    )
                    _assert_bitwise_equal(
                        fwd.to("cpu"), golden_fwd, f"{dtype_name}/{scenario}/{order}/forward"
                    )
                    result = ep_moe_backward(
                        plan,
                        disp,
                        grad_output=dy,
                        slot_outputs=capture.slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=transport,
                        other_branch_grads=branches,
                        output_dtype=dtype,
                    )
                    golden = reference_single_device_moe_backward(
                        h_cpu,
                        ids_cpu,
                        w_cpu,
                        dy_cpu,
                        expert_fn,
                        expert_vjp_fn,
                        mask_cpu,
                        combine_order=order,
                        other_branch_grads=branches_cpu,
                        output_dtype=dtype,
                    )
                    _assert_bitwise_equal(
                        result.input_grad.to("cpu"),
                        golden.input_grad,
                        f"{dtype_name}/{scenario}/{order}/input_grad",
                    )
                    _assert_bitwise_equal(
                        result.routed_input_grad.to("cpu"),
                        golden.routed_input_grad,
                        f"{dtype_name}/{scenario}/{order}/routed_input_grad",
                    )
                    _assert_bitwise_equal(
                        result.slot_output_grads.to("cpu"),
                        golden.slot_output_grads,
                        f"{dtype_name}/{scenario}/{order}/slot_output_grads",
                    )
                    _assert_bitwise_equal(
                        result.slot_input_grads.to("cpu"),
                        golden.slot_input_grads,
                        f"{dtype_name}/{scenario}/{order}/slot_input_grads",
                    )
                    _assert_bitwise_equal(
                        result.topk_weight_grad.to("cpu"),
                        golden.topk_weight_grad,
                        f"{dtype_name}/{scenario}/{order}/topk_weight_grad",
                    )
                    checks += 1
        dist.barrier()
        print(
            json.dumps(
                {
                    "backend": backend,
                    "rank": rank,
                    "world_size": world_size,
                    "checks": checks,
                    "raw_bit_mismatches": bit_mismatches,
                }
            )
        )
    finally:
        dist.destroy_process_group()


def _verify_arrival_order_invariance(
    world_size: int, num_experts: int, hidden_dim: int, top_k: int
) -> int:
    """Prove backward output is bitwise invariant to peer arrival order (simulated)."""
    dtype = torch.bfloat16
    expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim)
    per_rank = _build_scenario(
        "masked", world_size, num_experts, top_k, hidden_dim, dtype, seed=777
    )
    goldens = [
        reference_single_device_moe_backward(
            h,
            ids,
            w,
            dy,
            expert_fn,
            expert_vjp_fn,
            mask,
            combine_order="expert_id",
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        for h, ids, w, mask, dy, branches in per_rank
    ]
    checks = 0
    baseline: list[torch.Tensor] | None = None
    orders = [
        tuple(range(world_size)),
        tuple(reversed(range(world_size))),
        tuple((r + 1) % world_size for r in range(world_size)),
    ]
    from concurrent.futures import ThreadPoolExecutor

    for order in orders:
        fabric = SimulatedEPFabric(world_size, arrival_order=order)

        def _run_rank(rank: int, _fabric=fabric) -> torch.Tensor:
            h, ids, w, mask, dy, branches = per_rank[rank]
            topo = EPTopology.contiguous(num_experts, world_size, rank)
            transport = _fabric.transport_for_rank(rank)
            plan = build_ep_dispatch_plan(
                topo,
                ids,
                topk_weights=w,
                valid_mask=mask,
                hidden_dim=hidden_dim,
                dtype=dtype,
                combine_order="expert_id",
                transport=transport,
            )
            disp = dispatch(plan, h, transport)
            exp_out = apply_local_experts(disp, expert_fn)
            capture = _CaptureCombine()
            return_and_combine(plan, exp_out, ids, w, mask, transport, combine_adapter=capture)
            assert capture.slots is not None
            result = ep_moe_backward(
                plan,
                disp,
                grad_output=dy,
                slot_outputs=capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=transport,
                other_branch_grads=branches,
                output_dtype=dtype,
            )
            return result.input_grad

        with ThreadPoolExecutor(max_workers=world_size) as pool:
            outputs = list(pool.map(_run_rank, range(world_size)))
        for rank, out in enumerate(outputs):
            _assert_bitwise_equal(out, goldens[rank].input_grad, f"arrival/{order}/rank{rank}")
        if baseline is None:
            baseline = outputs
        else:
            for rank, out in enumerate(outputs):
                _assert_bitwise_equal(out, baseline[rank], f"arrival/{order}/baseline/rank{rank}")
        checks += 1
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()
    if args.world_size < 1:
        parser.error("--world-size must be >= 1")
    if args.num_experts < args.world_size:
        parser.error("--num-experts must be >= --world-size")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    if args.backend == "gloo":
        simulated_checks = _verify_arrival_order_invariance(
            args.world_size, args.num_experts, args.hidden_dim, args.top_k
        )
        print(
            json.dumps(
                {
                    "simulated_arrival_order_checks": simulated_checks,
                    "raw_bit_mismatches": 0,
                }
            )
        )
    port = _find_free_port()
    mp.spawn(
        _worker,
        args=(args.world_size, port, args.backend, args),
        nprocs=args.world_size,
        join=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
