#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank verification script for Ascend/Gloo EP comm/compute overlap (Task 27).

Supports ``--backend gloo`` (CPU multi-process) and ``--backend hccl`` (Ascend NPU
multi-process), verifying per topology and with equal workload:
- Bitwise parity of chunked async overlapped forward/backward against the synchronous
  Task 24/26 baseline and the independent single-device references.
- Separate host wall-clock timings for the synchronous baseline and overlapped path,
  including the synchronous all-to-all communication baseline (measured by a timing
  transport proxy) and overlapped chunk launch/wait/work times. These timings are host
  elapsed times (``perf_counter``); device evidence is reported separately.
- One-node, two-node, and other rank-per-node topologies independently, including
  cross-node traffic accounting and identical results across topologies.
- Communication/computation overlap evidence (compute callback runs while async
  transfers are in flight), bounded in-flight chunks, and scratch buffer reuse.
- Fail-closed atomic errors for cross-rank chunk configuration mismatch, one-sided
  ``max_inflight=0``, and one-sided expert-callback failure, with clean retry.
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
    build_ep_overlap_plan,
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


def _sync_device(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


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


def _work_unit(x: torch.Tensor) -> torch.Tensor:
    """Deterministic real tensor computation used for equal overlap callback work."""
    xf = x.to(torch.float32)
    if xf.numel() == 0:
        return xf.sum()
    return (torch.mm(xf, xf.transpose(0, 1)) * 0.5).sum()


def _shared_branch(x: torch.Tensor) -> torch.Tensor:
    """Deterministic shared-expert-like branch used in both sync and overlapped paths."""
    return (x.to(torch.float32) * 0.25 + 0.125).to(dtype=x.dtype)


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


class _CommTimingTransport:
    """Synchronous-baseline proxy measuring host elapsed time in all_to_all_v."""

    def __init__(self, base) -> None:
        self._base = base
        self.comm_ms = 0.0
        self.all_to_all_calls = 0

    @property
    def world_size(self) -> int:
        return int(self._base.world_size)

    @property
    def rank(self) -> int:
        return int(self._base.rank)

    @property
    def backend_id(self) -> str:
        return str(self._base.backend_id)

    @property
    def device(self):
        return getattr(self._base, "device", None)

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        return self._base.all_gather_int64(local_vec)

    def all_to_all_v(self, send_buf, send_counts, recv_counts) -> torch.Tensor:
        t0 = time.perf_counter()
        try:
            return self._base.all_to_all_v(send_buf, send_counts, recv_counts)
        finally:
            self.comm_ms += (time.perf_counter() - t0) * 1000.0
            self.all_to_all_calls += 1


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
            (
                f"{world_size // rpn}node_x{rpn}",
                NodeTopology.from_ranks_per_node(world_size, rpn),
            )
        )
    return out


def _new_topology_report(num_nodes: int) -> dict:
    return {
        "num_nodes": num_nodes,
        "checks": 0,
        "raw_bit_mismatches": 0,
        "sync_step_host_ms": 0.0,
        "sync_comm_host_ms": 0.0,
        "sync_all_to_all_calls": 0,
        "overlap_step_host_ms": 0.0,
        "overlap_comm_host_ms": 0.0,
        "overlap_launch_host_ms": 0.0,
        "overlap_wait_host_ms": 0.0,
        "overlap_work_host_ms": 0.0,
        "peak_inflight_ops": 0,
        "max_cross_node_bytes": 0,
        "buffer_allocations": 0,
        "buffer_reuses": 0,
        "sync_work_units": 0,
        "overlap_work_units": 0,
    }


def _worker(rank: int, world_size: int, port: int, backend: str, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    device_evidence: dict = {
        "backend": backend,
        "timer_scope": "host_wall_clock_perf_counter",
        "device_timing_collected": False,
    }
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
        device_evidence.update(
            {
                "device_type": "npu",
                "device_name": torch.npu.get_device_name(device),
                "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
                "cann_version": str(getattr(torch.version, "cann", "unknown")),
                "device_count": int(torch.npu.device_count()),
                "note": (
                    "host timings are perf_counter wall-clock with device synchronization "
                    "before/after every timed step and the median of timing_repeats runs per "
                    "combo/topology; peak_device_memory_bytes is device-side torch_npu "
                    "max_memory_allocated (device-wide since process start), not an "
                    "event-based device timing"
                ),
            }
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
        device_evidence.update(
            {
                "device_type": "cpu",
                "note": "CPU/Gloo simulation only; no accelerator/device timing evidence",
            }
        )

    try:
        topo = EPTopology.contiguous(args.num_experts, world_size, rank)
        expert_fn, expert_vjp_fn = _make_experts(args.num_experts, args.hidden_dim)
        topologies = _divisors_topologies(world_size, args.ranks_per_node)
        topology_reports = {
            name: _new_topology_report(node_topo.num_nodes) for name, node_topo in topologies
        }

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

                    for topo_name, node_topo in topologies:
                        report = topology_reports[topo_name]
                        check_prefix = f"{dtype_name}/{scenario}/{order}/{topo_name}"
                        dispatch_overlap_plan = build_ep_overlap_plan(
                            plan,
                            direction="dispatch",
                            num_chunks=args.num_chunks,
                            node_topology=node_topo,
                            max_inflight=args.max_inflight,
                        )
                        return_overlap_plan = build_ep_overlap_plan(
                            plan,
                            direction="return",
                            num_chunks=args.num_chunks,
                            node_topology=node_topo,
                            max_inflight=args.max_inflight,
                        )
                        step_work_units = 2 * (
                            dispatch_overlap_plan.num_chunks + return_overlap_plan.num_chunks
                        )

                        def _run_sync_once(
                            plan=plan,
                            h=h,
                            ids=ids,
                            w=w,
                            mask=mask,
                            dy=dy,
                            branches=branches,
                            expert_fn=expert_fn,
                            expert_vjp_fn=expert_vjp_fn,
                            dtype=dtype,
                            step_work_units=step_work_units,
                        ) -> dict:
                            sync_proxy = _CommTimingTransport(transport)
                            _sync_device(device)
                            t0 = time.perf_counter()
                            sync_shared = _shared_branch(h)
                            sync_work_acc = [_work_unit(h) for _ in range(step_work_units)]
                            sync_disp = dispatch(plan, h, sync_proxy)
                            sync_exp = apply_local_experts(sync_disp, expert_fn)
                            sync_capture = _CaptureCombine()
                            sync_out = return_and_combine(
                                plan,
                                sync_exp,
                                ids,
                                w,
                                mask,
                                sync_proxy,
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
                                transport=sync_proxy,
                                other_branch_grads=branches,
                                output_dtype=dtype,
                            )
                            _sync_device(device)
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            assert sync_proxy.all_to_all_calls == 4
                            return {
                                "host_ms": elapsed,
                                "comm_ms": sync_proxy.comm_ms,
                                "calls": sync_proxy.all_to_all_calls,
                                "work_units": len(sync_work_acc),
                                "shared": sync_shared,
                                "out": sync_out,
                                "slots": sync_capture.slots,
                                "bwd": sync_bwd,
                            }

                        def _run_overlap_once(
                            plan=plan,
                            h=h,
                            ids=ids,
                            w=w,
                            mask=mask,
                            dy=dy,
                            branches=branches,
                            expert_fn=expert_fn,
                            expert_vjp_fn=expert_vjp_fn,
                            dtype=dtype,
                            node_topo=node_topo,
                            dispatch_overlap_plan=dispatch_overlap_plan,
                            return_overlap_plan=return_overlap_plan,
                        ) -> dict:
                            work_samples: list[int] = []
                            bwd_samples: list[int] = []
                            fwd_work_acc: list[torch.Tensor] = []
                            bwd_work_acc: list[torch.Tensor] = []

                            def _fwd_work(
                                call_idx: int,
                                chunk_idx: int,
                                _s=work_samples,
                                _a=fwd_work_acc,
                                _h=h,
                            ) -> None:
                                del call_idx, chunk_idx
                                _s.append(int(transport.stats().active_inflight_ops))
                                _a.append(_work_unit(_h))

                            def _bwd_work(
                                call_idx: int,
                                chunk_idx: int,
                                _s=bwd_samples,
                                _a=bwd_work_acc,
                                _h=h,
                            ) -> None:
                                del call_idx, chunk_idx
                                _s.append(int(transport.stats().active_inflight_ops))
                                _a.append(_work_unit(_h))

                            _sync_device(device)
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
                                shared_branch_fn=_shared_branch,
                                work_per_chunk=_fwd_work,
                                dispatch_overlap_plan=dispatch_overlap_plan,
                                return_overlap_plan=return_overlap_plan,
                            )
                            bwd = ep_moe_backward_overlapped(
                                plan,
                                fwd.dispatch_result,
                                grad_output=dy,
                                slot_outputs=capture.slots,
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
                                work_per_chunk=_bwd_work,
                                dispatch_overlap_plan=dispatch_overlap_plan,
                                return_overlap_plan=return_overlap_plan,
                            )
                            _sync_device(device)
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            return {
                                "host_ms": elapsed,
                                "fwd": fwd,
                                "bwd": bwd,
                                "capture": capture,
                                "stats": fwd.stats + bwd.stats,
                                "work_samples": work_samples,
                                "bwd_samples": bwd_samples,
                                "fwd_work_acc": fwd_work_acc,
                                "bwd_work_acc": bwd_work_acc,
                            }

                        # Warm both paths and device before timing this combo/topology.
                        _run_sync_once()
                        _run_overlap_once()
                        _sync_device(device)

                        sync_runs = [_run_sync_once() for _ in range(args.timing_repeats)]
                        overlap_runs = [_run_overlap_once() for _ in range(args.timing_repeats)]
                        sync_sel = sorted(sync_runs, key=lambda r: r["host_ms"])[
                            args.timing_repeats // 2
                        ]
                        overlap_sel = sorted(overlap_runs, key=lambda r: r["host_ms"])[
                            args.timing_repeats // 2
                        ]
                        sync_ref = sync_runs[-1]
                        overlap_ref = overlap_runs[-1]

                        report["sync_step_host_ms"] += sync_sel["host_ms"]
                        report["sync_comm_host_ms"] += sync_sel["comm_ms"]
                        report["sync_all_to_all_calls"] += sync_sel["calls"]
                        report["sync_work_units"] += sync_sel["work_units"]
                        _assert_bitwise_equal(
                            sync_ref["out"].to("cpu"),
                            golden_fwd,
                            f"{check_prefix}/sync_fwd",
                        )
                        _assert_bitwise_equal(
                            sync_ref["bwd"].input_grad.to("cpu"),
                            golden_bwd.input_grad,
                            f"{check_prefix}/sync_bwd",
                        )

                        report["overlap_step_host_ms"] += overlap_sel["host_ms"]
                        fwd = overlap_ref["fwd"]
                        bwd = overlap_ref["bwd"]
                        capture = overlap_ref["capture"]
                        _assert_bitwise_equal(
                            fwd.output.to("cpu"),
                            sync_ref["out"].to("cpu"),
                            f"{check_prefix}/fwd",
                        )
                        assert capture.slots is not None
                        _assert_bitwise_equal(
                            fwd.shared_output.to("cpu"),
                            sync_ref["shared"].to("cpu"),
                            f"{check_prefix}/shared",
                        )
                        _assert_bitwise_equal(
                            capture.slots.to("cpu"),
                            sync_ref["slots"].to("cpu"),
                            f"{check_prefix}/slots",
                        )
                        _assert_bitwise_equal(
                            bwd.result.input_grad.to("cpu"),
                            sync_ref["bwd"].input_grad.to("cpu"),
                            f"{check_prefix}/bwd",
                        )
                        _assert_bitwise_equal(
                            bwd.result.topk_weight_grad.to("cpu"),
                            sync_ref["bwd"].topk_weight_grad.to("cpu"),
                            f"{check_prefix}/wgrad",
                        )
                        for stats in overlap_sel["stats"]:
                            report["overlap_comm_host_ms"] += stats.launch_ms + stats.wait_ms
                            report["overlap_launch_host_ms"] += stats.launch_ms
                            report["overlap_wait_host_ms"] += stats.wait_ms
                            report["overlap_work_host_ms"] += stats.work_ms
                            report["peak_inflight_ops"] = max(
                                report["peak_inflight_ops"], stats.peak_inflight_ops
                            )
                            report["max_cross_node_bytes"] = max(
                                report["max_cross_node_bytes"], stats.cross_node_bytes
                            )
                            report["buffer_allocations"] += stats.buffer_allocations
                            report["buffer_reuses"] += stats.buffer_reuses
                            if stats.active_chunks > 0 and stats.used_async:
                                assert stats.peak_inflight_ops <= args.max_inflight
                        work_samples = overlap_sel["work_samples"]
                        bwd_samples = overlap_sel["bwd_samples"]
                        if work_samples and any(s.active_chunks for s in fwd.stats):
                            assert max(work_samples) >= 1, "expected in-flight overlap work"
                        if bwd_samples and any(s.active_chunks for s in bwd.stats):
                            assert max(bwd_samples) >= 1, "expected in-flight overlap work"
                        overlap_work_units = sum(s.work_calls for s in overlap_sel["stats"])
                        assert overlap_work_units == step_work_units
                        assert (
                            len(overlap_sel["fwd_work_acc"]) + len(overlap_sel["bwd_work_acc"])
                            == step_work_units
                        )
                        assert sync_sel["work_units"] == step_work_units
                        report["overlap_work_units"] += overlap_work_units
                        report["checks"] += 1

        # Fail-closed evidence over the real transport (all ranks must abort together).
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
        h = h_cpu.to(device)
        ids = ids_cpu.to(device)
        w = w_cpu.to(device)
        mask = mask_cpu.to(device)
        dy = dy_cpu.to(device)
        branches = tuple(b.to(device) for b in branches_cpu)
        fail_plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=args.hidden_dim,
            dtype=torch.float32,
            transport=transport,
        )
        fail_disp = dispatch(fail_plan, h, transport)
        fail_slots = apply_local_experts(fail_disp, expert_fn)
        fail_capture = _CaptureCombine()
        fail_sync_out = return_and_combine(
            fail_plan,
            fail_slots,
            ids,
            w,
            mask,
            transport,
            combine_adapter=fail_capture,
        )
        assert fail_capture.slots is not None
        fail_sync_bwd = ep_moe_backward(
            fail_plan,
            fail_disp,
            grad_output=dy,
            slot_outputs=fail_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=torch.float32,
        )
        fail_overlap_capture = _CaptureCombine()
        fail_overlap_fwd = ep_moe_forward_overlapped(
            fail_plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            combine_adapter=fail_overlap_capture,
            output_dtype=torch.float32,
            num_chunks=args.num_chunks,
            max_inflight=args.max_inflight,
        )
        assert fail_overlap_capture.slots is not None

        col_sums = [
            sum(fail_plan.global_send_matrix[src][dst] for src in range(world_size))
            for dst in range(world_size)
        ]
        fail_rank = next(r for r, count in enumerate(col_sums) if count > 0)

        def _fail_check(label: str, fn) -> float:
            t0 = time.perf_counter()
            aborted = False
            try:
                fn()
            except EPPlanError:
                aborted = True
            elapsed = (time.perf_counter() - t0) * 1000.0
            assert aborted, f"{label} must abort atomically on every rank"
            assert elapsed < 5000.0, f"{label} took {elapsed:.1f} ms (possible peer hang)"
            return round(elapsed, 3)

        def _overlap_bwd(
            num_chunks: int = args.num_chunks,
            max_inflight: int = args.max_inflight,
            vjp=expert_vjp_fn,
            ctx_dispatch=None,
            ctx_slots=None,
        ):
            return ep_moe_backward_overlapped(
                fail_plan,
                fail_overlap_fwd.dispatch_result if ctx_dispatch is None else ctx_dispatch,
                grad_output=dy,
                slot_outputs=fail_overlap_capture.slots if ctx_slots is None else ctx_slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=vjp,
                valid_mask=mask,
                transport=transport,
                other_branch_grads=branches,
                output_dtype=torch.float32,
                num_chunks=num_chunks,
                max_inflight=max_inflight,
            )

        def _overlap_fwd(max_inflight: int = args.max_inflight, expert=expert_fn):
            return ep_moe_forward_overlapped(
                fail_plan,
                h,
                transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert,
                valid_mask=mask,
                output_dtype=torch.float32,
                num_chunks=args.num_chunks,
                max_inflight=max_inflight,
            )

        fail_closed = {
            "config_mismatch_host_ms": _fail_check(
                "config_mismatch",
                lambda: _overlap_bwd(
                    num_chunks=(args.num_chunks if rank == 0 else args.num_chunks + 1)
                ),
            ),
            "max_inflight_zero_host_ms": _fail_check(
                "max_inflight_zero",
                lambda: _overlap_bwd(max_inflight=(0 if rank == 0 else args.max_inflight)),
            ),
        }

        def _bad_expert(eid: int, x: torch.Tensor) -> torch.Tensor:
            if rank == fail_rank:
                raise RuntimeError("injected one-sided expert_fn failure")
            return expert_fn(eid, x)

        fail_closed["expert_fn_error_host_ms"] = _fail_check(
            "expert_fn_error", lambda: _overlap_fwd(expert=_bad_expert)
        )

        def _bad_vjp(eid: int, x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
            if rank == fail_rank:
                raise RuntimeError("injected one-sided expert_vjp failure")
            return expert_vjp_fn(eid, x, grad)

        fail_closed["expert_vjp_error_host_ms"] = _fail_check(
            "expert_vjp_error", lambda: _overlap_bwd(vjp=_bad_vjp)
        )

        # Clean retry after all aborted calls: retry backward uses this retry
        # forward's dispatch/slot context rather than the pre-abort context.
        retry_capture = _CaptureCombine()
        retry_fwd = ep_moe_forward_overlapped(
            fail_plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            combine_adapter=retry_capture,
            output_dtype=torch.float32,
            num_chunks=args.num_chunks,
            max_inflight=args.max_inflight,
        )
        assert retry_capture.slots is not None
        _assert_bitwise_equal(retry_fwd.output.to("cpu"), fail_sync_out.to("cpu"), "retry_fwd")
        retry_bwd = _overlap_bwd(
            ctx_dispatch=retry_fwd.dispatch_result,
            ctx_slots=retry_capture.slots,
        )
        _assert_bitwise_equal(
            retry_bwd.result.input_grad.to("cpu"),
            fail_sync_bwd.input_grad.to("cpu"),
            "retry_bwd",
        )
        fail_closed["clean_retry_bitwise_equal"] = True

        if backend == "hccl":
            try:
                device_evidence["peak_device_memory_bytes"] = int(
                    torch.npu.max_memory_allocated(device)
                )
            except Exception as exc:  # pragma: no cover - platform-dependent
                device_evidence["peak_device_memory_bytes_error"] = str(exc)

        for report in topology_reports.values():
            if report["sync_step_host_ms"] > 0:
                report["overlap_over_sync_step_ratio_host"] = round(
                    report["overlap_step_host_ms"] / report["sync_step_host_ms"], 6
                )
            report["work_units_match"] = report["sync_work_units"] == report["overlap_work_units"]
        dist.barrier()
        print(
            json.dumps(
                {
                    "backend": backend,
                    "rank": rank,
                    "world_size": world_size,
                    "timer_scope": "host_wall_clock_perf_counter",
                    "timing_repeats": args.timing_repeats,
                    "timing_aggregation": ("median_per_combo_topology_of_device_synchronized_runs"),
                    "device_evidence": device_evidence,
                    "topologies": topology_reports,
                    "fail_closed": fail_closed,
                    "config_mismatch_fail_closed": True,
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
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=3,
        help="timed repetitions per combo/topology (median host step is reported)",
    )
    args = parser.parse_args()
    if args.timing_repeats < 1:
        parser.error("--timing-repeats must be >= 1")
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
