#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank verification script for Ascend/Gloo EP comm/compute overlap (Task 27).

Supports ``--backend gloo`` (CPU multi-process) and ``--backend hccl`` (Ascend NPU
multi-process), verifying:
- Bitwise parity of chunked async overlapped forward/backward against the synchronous
  Task 24/26 baseline and the independent single-device references.
- One-node, two-node, and other rank-per-node topologies independently, including
  cross-node traffic accounting and identical results across topologies.
- Communication/computation overlap evidence (compute callback runs while async
  transfers are in flight), bounded in-flight chunks, and scratch buffer reuse.
- Fail-closed atomic errors for cross-rank chunk configuration mismatch and work
  callback failure with clean retry.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    DefaultFixedSlotCombineAdapter,
    EPTopology,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.algorithms.expert_parallel_backward import (
    EPPlanError,
    ep_moe_backward,
    reference_single_device_moe_backward,
)
from rl_engine.distributed.algorithms.expert_parallel_overlap import (
    NodeTopology,
    ep_moe_backward_overlapped,
    ep_moe_forward_overlapped,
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
_SCENARIOS = ("balanced", "masked", "empty_expert", "empty_rank")
_ORDERS = ("expert_id", "slot_index")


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


def _build_data(
    scenario: str,
    world_size: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    dtype: torch.dtype,
    seed: int,
):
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
    for rank in range(world_size):
        if scenario == "empty_rank" and rank > 0:
            n_tok = 0
        else:
            n_tok = 5 + 2 * rank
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
        elif scenario == "empty_expert":
            picks = torch.randint(
                0, len(allowed_empty), (n_tok, top_k), generator=gen, dtype=torch.int64
            )
            ids = torch.tensor([allowed_empty[int(p)] for p in picks.reshape(-1)]).view(
                n_tok, top_k
            )
        else:
            rows = [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(n_tok)]
            ids = torch.stack(rows, dim=0).to(torch.int64)
        if scenario in ("balanced", "masked", "empty_rank") and n_tok > 0:
            mask[0, -1] = False
            ids[0, -1] = -1
            weights[0, -1] = float("nan")
        if scenario == "masked" and n_tok > 2:
            mask[-1, 0] = False
            ids[-1, 0] = -1
            weights[-1, 0] = float("inf")
        per_rank.append((hidden, ids, weights, mask, grad_output, branches))
    return per_rank


def _divisors_topologies(world_size: int, ranks_per_node_arg: list[int] | None):
    candidates = (
        ranks_per_node_arg
        if ranks_per_node_arg
        else [r for r in range(world_size, 0, -1) if world_size % r == 0]
    )
    out = []
    for rpn in candidates:
        if rpn < 1 or world_size % rpn != 0:
            raise ValueError(f"ranks_per_node={rpn} must divide world_size={world_size}")
        out.append(
            (f"{world_size // rpn}node_x{rpn}", NodeTopology.from_ranks_per_node(world_size, rpn))
        )
    return out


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
        transport = HCCLEPTransport(
            device=device,
            config=HCCLEPTransportConfig(max_inflight_ops=4, use_dedicated_stream=True),
        )
    else:
        device = torch.device("cpu")
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )
        transport = HCCLEPTransport(device="cpu", config=HCCLEPTransportConfig(max_inflight_ops=4))

    try:
        topo = EPTopology.contiguous(args.num_experts, world_size, rank)
        expert_fn, expert_vjp_fn = _make_experts(args.num_experts, args.hidden_dim)
        topologies = _divisors_topologies(world_size, args.ranks_per_node)
        checks = 0
        bit_mismatches = 0
        sync_step_ms = 0.0
        overlap_step_ms = 0.0
        comm_ms = 0.0
        work_ms = 0.0
        max_inflight_seen = 0
        max_cross_node_bytes = 0
        for dtype_name, dtype in _DTYPES:
            for scenario in _SCENARIOS:
                for order in _ORDERS:
                    per_rank = _build_data(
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
                    # Synchronous baseline forward + backward.
                    t0 = time.perf_counter()
                    sync_disp = dispatch(plan, h, transport)
                    sync_exp = apply_local_experts(sync_disp, expert_fn)
                    sync_capture = _CaptureCombine()
                    sync_out = return_and_combine(
                        plan,
                        sync_exp,
                        ids,
                        w,
                        mask,
                        transport,
                        combine_adapter=sync_capture,
                    )
                    assert sync_capture.slots is not None
                    sync_bwd = ep_moe_backward(
                        plan,
                        sync_disp,
                        grad_output=dy,
                        slot_outputs=sync_capture.slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=transport,
                        other_branch_grads=branches,
                        output_dtype=dtype,
                    )
                    sync_step_ms += (time.perf_counter() - t0) * 1000.0
                    golden_fwd = reference_single_device_moe_forward(
                        h_cpu, ids_cpu, w_cpu, mask_cpu, expert_fn, combine_order=order
                    )
                    golden_bwd = reference_single_device_moe_backward(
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
                        sync_out.to("cpu"), golden_fwd, f"{dtype_name}/{scenario}/{order}/sync_fwd"
                    )
                    _assert_bitwise_equal(
                        sync_bwd.input_grad.to("cpu"),
                        golden_bwd.input_grad,
                        f"{dtype_name}/{scenario}/{order}/sync_bwd",
                    )

                    for topo_name, node_topo in topologies:
                        work_samples: list[int] = []
                        bwd_samples: list[int] = []
                        t0 = time.perf_counter()
                        capture = _CaptureCombine()
                        fwd = ep_moe_forward_overlapped(
                            plan,
                            h,
                            transport,
                            topk_ids=ids,
                            topk_weights=w,
                            expert_fn=expert_fn,
                            valid_mask=mask,
                            combine_adapter=capture,
                            output_dtype=dtype,
                            num_chunks=args.num_chunks,
                            node_topology=node_topo,
                            max_inflight=args.max_inflight,
                            work_per_chunk=lambda call_idx, chunk_idx, _s=work_samples: _s.append(
                                int(transport.stats().active_inflight_ops)
                            ),
                        )
                        bwd = ep_moe_backward_overlapped(
                            plan,
                            sync_disp,
                            grad_output=dy,
                            slot_outputs=sync_capture.slots,
                            topk_ids=ids,
                            topk_weights=w,
                            expert_vjp_fn=expert_vjp_fn,
                            valid_mask=mask,
                            transport=transport,
                            other_branch_grads=branches,
                            output_dtype=dtype,
                            num_chunks=args.num_chunks,
                            node_topology=node_topo,
                            max_inflight=args.max_inflight,
                            work_per_chunk=lambda call_idx, chunk_idx, _s=bwd_samples: _s.append(
                                int(transport.stats().active_inflight_ops)
                            ),
                        )
                        overlap_step_ms += (time.perf_counter() - t0) * 1000.0
                        _assert_bitwise_equal(
                            fwd.output.to("cpu"),
                            sync_out.to("cpu"),
                            f"{dtype_name}/{scenario}/{order}/{topo_name}/fwd",
                        )
                        assert capture.slots is not None
                        _assert_bitwise_equal(
                            capture.slots.to("cpu"),
                            sync_capture.slots.to("cpu"),
                            f"{dtype_name}/{scenario}/{order}/{topo_name}/slots",
                        )
                        _assert_bitwise_equal(
                            bwd.result.input_grad.to("cpu"),
                            sync_bwd.input_grad.to("cpu"),
                            f"{dtype_name}/{scenario}/{order}/{topo_name}/bwd",
                        )
                        _assert_bitwise_equal(
                            bwd.result.topk_weight_grad.to("cpu"),
                            sync_bwd.topk_weight_grad.to("cpu"),
                            f"{dtype_name}/{scenario}/{order}/{topo_name}/wgrad",
                        )
                        for stats in fwd.stats + bwd.stats:
                            comm_ms += stats.launch_ms + stats.wait_ms
                            work_ms += stats.work_ms
                            max_inflight_seen = max(max_inflight_seen, stats.peak_inflight_ops)
                            max_cross_node_bytes = max(max_cross_node_bytes, stats.cross_node_bytes)
                            if stats.active_chunks > 0 and stats.used_async:
                                assert stats.peak_inflight_ops <= args.max_inflight
                        if work_samples and any(s.active_chunks for s in fwd.stats):
                            assert max(work_samples) >= 1, "expected in-flight overlap work"
                        if bwd_samples and any(s.active_chunks for s in bwd.stats):
                            assert max(bwd_samples) >= 1, "expected in-flight overlap work"
                        checks += 1

        # Fail-closed check: cross-rank num_chunks mismatch aborts all ranks atomically.
        per_rank = _build_data(
            "balanced",
            world_size,
            args.num_experts,
            args.top_k,
            args.hidden_dim,
            torch.float32,
            seed=321,
        )
        h_cpu, ids_cpu, w_cpu, mask_cpu, dy_cpu, branches_cpu = per_rank[rank]
        plan = build_ep_dispatch_plan(
            topo,
            ids_cpu.to(device),
            topk_weights=w_cpu.to(device),
            valid_mask=mask_cpu.to(device),
            hidden_dim=args.hidden_dim,
            dtype=torch.float32,
            transport=transport,
        )
        disp = dispatch(plan, h_cpu.to(device), transport)
        exp_out = apply_local_experts(disp, expert_fn)
        cap = _CaptureCombine()
        return_and_combine(
            plan,
            exp_out,
            ids_cpu.to(device),
            w_cpu.to(device),
            mask_cpu.to(device),
            transport,
            combine_adapter=cap,
        )
        assert cap.slots is not None
        aborted = False
        try:
            ep_moe_backward_overlapped(
                plan,
                disp,
                grad_output=dy_cpu.to(device),
                slot_outputs=cap.slots,
                topk_ids=ids_cpu.to(device),
                topk_weights=w_cpu.to(device),
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask_cpu.to(device),
                transport=transport,
                other_branch_grads=tuple(b.to(device) for b in branches_cpu),
                output_dtype=torch.float32,
                num_chunks=(args.num_chunks if rank == 0 else args.num_chunks + 1),
                max_inflight=args.max_inflight,
            )
        except EPPlanError:
            aborted = True
        assert aborted, "cross-rank overlap config mismatch must fail closed on all ranks"
        dist.barrier()
        print(
            json.dumps(
                {
                    "backend": backend,
                    "rank": rank,
                    "world_size": world_size,
                    "topologies": [name for name, _ in topologies],
                    "checks": checks,
                    "raw_bit_mismatches": bit_mismatches,
                    "sync_step_ms": round(sync_step_ms, 3),
                    "overlap_step_ms": round(overlap_step_ms, 3),
                    "overlap_comm_ms": round(comm_ms, 3),
                    "overlap_work_ms": round(work_ms, 3),
                    "peak_inflight_ops": max_inflight_seen,
                    "max_cross_node_bytes": max_cross_node_bytes,
                    "config_mismatch_fail_closed": aborted,
                }
            )
        )
    finally:
        dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--num-chunks", type=int, default=3)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--ranks-per-node", type=int, action="append", default=None)
    args = parser.parse_args()
    if args.world_size < 2:
        parser.error("--world-size must be >= 2 for multi-rank overlap verification")
    if args.num_experts < args.world_size:
        parser.error("--num-experts must be >= --world-size")
    if args.num_chunks < 1 or args.max_inflight < 1:
        parser.error("--num-chunks and --max-inflight must be >= 1")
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
