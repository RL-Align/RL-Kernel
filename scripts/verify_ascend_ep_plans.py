#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank verification script for Ascend/Gloo EP plans, dispatch, and return.

Supports ``--backend gloo`` (CPU multi-process) and ``--backend hccl`` (Ascend NPU
multi-process), verifying:
- Balanced routing, severe skew (all to rank 0), empty rank (0 local tokens),
  empty local experts, and all-empty steps without 0-numel HCCL crashes or hangs.
- Independent owner-rank audit: checks ``dist.get_rank()`` against an independent
  contiguous owner formula inside every local expert execution.
- Per-slot ``(source_rank, token_idx, slot_idx, expert_id, owner_rank)`` identity
  and exact-once coverage audit on both received and returned payloads.
- Peer completion-order independence under the peer-rank-major ``EPTransport``
  contract (plus slot-order independence) using strict raw-byte comparison.
- Single-device CPU golden vs distributed EP raw-byte parity across fp32/bf16/fp16.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rl_engine.distributed.algorithms.expert_parallel import (  # noqa: E402
    DefaultFixedSlotCombineAdapter,
    DefaultTokenDispatchAdapter,
    EPTopology,
    EPTransport,
    SimulatedEPFabric,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)

_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("fp32", torch.float32),
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, ctx: str) -> None:
    """Strict raw-byte equality (checks dtype, shape, and uint8 byte representation)."""
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(
            f"Metadata mismatch ({ctx}): actual=({actual.dtype}, {tuple(actual.shape)}) "
            f"vs expected=({expected.dtype}, {tuple(expected.shape)})"
        )
    if actual.numel() == 0:
        return
    a_bytes = actual.contiguous().view(torch.uint8)
    e_bytes = expected.contiguous().view(torch.uint8)
    if not torch.equal(a_bytes, e_bytes):
        max_diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"Raw-byte bitwise mismatch ({ctx}): max_abs_diff={max_diff}")


def _independent_contiguous_owner(expert_id: int, num_experts: int, world_size: int) -> int:
    """Independent contiguous block owner oracle (does not call EPTopology)."""
    base, rem = divmod(num_experts, world_size)
    offset = 0
    for r in range(world_size):
        count = base + (1 if r < rem else 0)
        if offset <= expert_id < offset + count:
            return r
        offset += count
    raise AssertionError(f"expert_id {expert_id} out of range [0, {num_experts})")


def _make_deterministic_expert_fn(num_experts: int, hidden_dim: int):
    """Batch-size-independent per-expert affine transform for bitwise EP parity checks."""
    gen = torch.Generator().manual_seed(20261215)
    scales = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.25

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    return expert_fn


def _build_scenario(
    scenario: str,
    world_size: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    dtype: torch.dtype,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Generate per-rank (hidden_states, topk_ids, topk_weights, valid_mask) on CPU."""
    gen = torch.Generator().manual_seed(seed)
    per_rank: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for r in range(world_size):
        if scenario == "empty_rank" and r > 0:
            n_tok = 0
        elif scenario == "all_empty":
            n_tok = 0
        else:
            n_tok = 5 + r * 2

        hidden = torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        weights = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32) + 0.1
        weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(dtype)
        valid_mask = torch.ones((n_tok, top_k), dtype=torch.bool)

        if n_tok == 0:
            topk_ids = torch.empty((0, top_k), dtype=torch.int64)
        elif scenario == "balanced":
            rows = []
            for _ in range(n_tok):
                perm = torch.randperm(num_experts, generator=gen)[:top_k]
                rows.append(perm)
            topk_ids = torch.stack(rows, dim=0).to(torch.int64)
            if n_tok >= 2:
                valid_mask[0, -1] = False
                topk_ids[0, -1] = -1
        elif scenario == "severe_skew":
            r0_experts = max(1, num_experts // world_size)
            topk_ids = torch.randint(
                0, r0_experts, (n_tok, top_k), generator=gen, dtype=torch.int64
            )
        elif scenario == "empty_rank":
            rows = []
            for _ in range(n_tok):
                perm = torch.randperm(num_experts, generator=gen)[:top_k]
                rows.append(perm)
            topk_ids = torch.stack(rows, dim=0).to(torch.int64)
        elif scenario == "empty_expert":
            even_ids = torch.arange(0, num_experts, 2, dtype=torch.int64)
            idx = torch.randint(0, even_ids.numel(), (n_tok, top_k), generator=gen)
            topk_ids = even_ids[idx]
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        per_rank.append((hidden, topk_ids, weights, valid_mask))
    return per_rank


def _verify_arrival_order_invariance(world_size: int, num_experts: int, hidden_dim: int) -> None:
    """Prove 0-bit raw-byte equality across peer completion orders & slot permutations."""
    top_k = min(3, num_experts)
    expert_fn = _make_deterministic_expert_fn(num_experts, hidden_dim)
    orders = [
        tuple(range(world_size)),
        tuple(reversed(range(world_size))),
        tuple((r + 1) % world_size for r in range(world_size)),
    ]

    for dtype_name, dtype in _DTYPES:
        per_rank = _build_scenario(
            "balanced", world_size, num_experts, top_k, hidden_dim, dtype, seed=777
        )
        goldens = [
            reference_single_device_moe_forward(h, ids, w, m, expert_fn)
            for h, ids, w, m in per_rank
        ]

        baseline_outputs: list[torch.Tensor] | None = None
        for order in orders:
            for reverse_slots in (False, True):
                fabric = SimulatedEPFabric(world_size, arrival_order=order)

                def _run_rank(
                    r: int,
                    *,
                    _fabric: SimulatedEPFabric = fabric,
                    _per_rank: list[
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
                    ] = per_rank,
                    _reverse_slots: bool = reverse_slots,
                    _dtype: torch.dtype = dtype,
                ) -> torch.Tensor:
                    topo = EPTopology.contiguous(num_experts, world_size, r)
                    transport = _fabric.transport_for_rank(r)
                    h, ids, w, m = _per_rank[r]
                    if _reverse_slots:
                        ids = torch.flip(ids, dims=[1])
                        w = torch.flip(w, dims=[1])
                        m = torch.flip(m, dims=[1])
                    plan = build_ep_dispatch_plan(
                        topo,
                        ids,
                        topk_weights=w,
                        valid_mask=m,
                        hidden_dim=hidden_dim,
                        dtype=_dtype,
                        transport=transport,
                    )
                    plan.verify_invariants()
                    disp = dispatch(plan, h, transport)
                    exp_out = apply_local_experts(disp, expert_fn)
                    return return_and_combine(plan, exp_out, ids, w, m, transport)

                with ThreadPoolExecutor(max_workers=world_size) as pool:
                    outs = list(pool.map(_run_rank, range(world_size)))

                for r in range(world_size):
                    _assert_bitwise_equal(
                        outs[r],
                        goldens[r],
                        f"arrival_order={order}, reverse_slots={reverse_slots}, "
                        f"dtype={dtype_name}, rank={r}",
                    )
                if baseline_outputs is None:
                    baseline_outputs = outs
                else:
                    for r in range(world_size):
                        _assert_bitwise_equal(
                            outs[r],
                            baseline_outputs[r],
                            f"vs_canonical order={order}, reverse_slots={reverse_slots}, "
                            f"dtype={dtype_name}, rank={r}",
                        )


class _SlotIdentityObserver(DefaultFixedSlotCombineAdapter):
    """Captures pre-combine returned slot payloads for per-slot identity verification."""

    def __init__(self) -> None:
        self.captured_slots: torch.Tensor | None = None

    def combine(
        self,
        slot_outputs: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        combine_order: str = "expert_id",
    ) -> torch.Tensor:
        self.captured_slots = slot_outputs.detach().to("cpu").clone()
        return super().combine(
            slot_outputs,
            topk_ids,
            topk_weights,
            valid_mask,
            output_dtype=output_dtype,
            combine_order=combine_order,
        )


class _SlotTaggingDispatchAdapter(DefaultTokenDispatchAdapter):
    """Audit-only pack adapter tagging each valid slot with its canonical slot_idx."""

    def __init__(self, send_slot_indices: torch.Tensor) -> None:
        self._send_slot_indices = send_slot_indices

    def pack_for_dispatch(
        self,
        hidden_states: torch.Tensor,
        send_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        packed = super().pack_for_dispatch(hidden_states, send_token_indices)
        if packed.size(0) > 0:
            packed = packed.clone()
            packed[:, 2] = self._send_slot_indices.to(device=packed.device, dtype=packed.dtype)
        return packed


def _audit_owner_and_slot_identity(
    *,
    scenario: str,
    rank: int,
    world_size: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    topology: EPTopology,
    transport: EPTransport,
) -> None:
    """Independently verify executing owner rank & exact-once per-slot identity.

    Carries the full 5-tuple ``(source_rank, token_idx, slot_idx, expert_id, exec_rank)``
    through dispatch, expert execution, and return so even duplicate experts within the
    same token (e.g. ``[0, 1, 0]``) are uniquely distinguished per slot.
    """
    per_rank = _build_scenario(
        scenario, world_size, num_experts, top_k, 5, torch.float32, seed=4242
    )
    _, ids_cpu, w_cpu, m_cpu = per_rank[rank]
    n_tok = ids_cpu.size(0)

    # Encode exact (source_rank, token_idx) into each token row in fp32 (exact integers).
    h_id_cpu = torch.zeros((n_tok, 5), dtype=torch.float32)
    for t in range(n_tok):
        h_id_cpu[t, 0] = float(rank)
        h_id_cpu[t, 1] = float(t)

    plan = build_ep_dispatch_plan(
        topology,
        ids_cpu.to(device),
        topk_weights=w_cpu.to(device),
        valid_mask=m_cpu.to(device),
        hidden_dim=5,
        dtype=torch.float32,
        transport=transport,
    )
    plan.verify_invariants()
    saved = plan.saved_route
    send_slot_indices = (
        saved.valid_slot_indices.index_select(0, saved.send_perm)
        if saved.num_valid_slots > 0
        else torch.empty((0,), dtype=torch.int64, device=device)
    )
    tag_adapter = _SlotTaggingDispatchAdapter(send_slot_indices)
    disp = dispatch(plan, h_id_cpu.to(device), transport, dispatch_adapter=tag_adapter)

    observed_local: list[tuple[int, int, int, int, int]] = []
    actual_rank = dist.get_rank()

    def _identity_expert(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        want_owner = _independent_contiguous_owner(global_eid, num_experts, world_size)
        if actual_rank != want_owner:
            raise AssertionError(
                f"Owner mismatch on scenario={scenario}: expert {global_eid} executed on "
                f"rank {actual_rank}, independent expected owner is {want_owner}"
            )
        x_cpu = x.detach().to("cpu")
        out = x.clone()
        out[:, 3] = float(global_eid)
        out[:, 4] = float(actual_rank)
        for row_idx in range(x_cpu.size(0)):
            src_r = int(x_cpu[row_idx, 0].item())
            tok_i = int(x_cpu[row_idx, 1].item())
            slot_i = int(x_cpu[row_idx, 2].item())
            observed_local.append((src_r, tok_i, slot_i, global_eid, actual_rank))
        # Reserve the all-zero row for masked slots, including when every ID is zero.
        return out + 1

    exp_out = apply_local_experts(disp, _identity_expert)
    observer = _SlotIdentityObserver()
    return_and_combine(
        plan,
        exp_out,
        ids_cpu.to(device),
        w_cpu.to(device),
        m_cpu.to(device),
        transport,
        combine_adapter=observer,
    )

    # 1) Verify returned pre-combine slots match exact (rank, token_idx, slot_idx, eid, owner).
    assert observer.captured_slots is not None
    expected_slots = torch.zeros((n_tok, top_k, 5), dtype=torch.float32)
    for t in range(n_tok):
        for k in range(top_k):
            if bool(m_cpu[t, k].item()):
                eid = int(ids_cpu[t, k].item())
                owner = _independent_contiguous_owner(eid, num_experts, world_size)
                expected_slots[t, k, 0] = float(rank + 1)
                expected_slots[t, k, 1] = float(t + 1)
                expected_slots[t, k, 2] = float(k + 1)
                expected_slots[t, k, 3] = float(eid + 1)
                expected_slots[t, k, 4] = float(owner + 1)
    _assert_bitwise_equal(
        observer.captured_slots,
        expected_slots,
        f"slot_identity scenario={scenario} rank={rank}",
    )

    # 2) Gather all executed (src_rank, tok_idx, slot_idx, eid, exec_rank) globally and verify
    #    exact-once coverage against the independent global expected set.
    gathered_obs: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(world_size)]
    dist.all_gather_object(gathered_obs, observed_local)
    actual_tuples = sorted(item for sub in gathered_obs for item in sub)
    expected_tuples = sorted(
        (
            src_r,
            t,
            k,
            int(ids_r[t, k].item()),
            _independent_contiguous_owner(int(ids_r[t, k].item()), num_experts, world_size),
        )
        for src_r, (_, ids_r, _, m_r) in enumerate(per_rank)
        for t in range(ids_r.size(0))
        for k in range(top_k)
        if bool(m_r[t, k].item())
    )
    if actual_tuples != expected_tuples:
        raise AssertionError(
            f"Global owner/slot coverage mismatch on scenario={scenario}: "
            f"actual_len={len(actual_tuples)}, expected_len={len(expected_tuples)}"
        )


def _distributed_worker(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    num_experts: int,
    hidden_dim: int,
) -> None:
    if backend == "hccl":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=3),
    )
    try:
        transport = TorchDistributedEPTransport(device=device)
        topology = EPTopology.contiguous(num_experts, world_size, rank)
        top_k = min(3, num_experts)
        base_expert_fn = _make_deterministic_expert_fn(num_experts, hidden_dim)
        actual_rank = dist.get_rank()

        def checked_expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
            want_owner = _independent_contiguous_owner(global_eid, num_experts, world_size)
            if actual_rank != want_owner:
                raise AssertionError(
                    f"Placement audit failed: expert {global_eid} executed on rank {actual_rank}, "
                    f"expected contiguous owner {want_owner}"
                )
            return base_expert_fn(global_eid, x)

        scenarios = ("balanced", "severe_skew", "empty_rank", "empty_expert", "all_empty")

        for scenario in scenarios:
            _audit_owner_and_slot_identity(
                scenario=scenario,
                rank=rank,
                world_size=world_size,
                num_experts=num_experts,
                top_k=top_k,
                device=device,
                topology=topology,
                transport=transport,
            )

            for dtype_name, dtype in _DTYPES:
                per_rank = _build_scenario(
                    scenario, world_size, num_experts, top_k, hidden_dim, dtype, seed=2026
                )
                h_cpu, ids_cpu, w_cpu, m_cpu = per_rank[rank]
                golden_cpu = reference_single_device_moe_forward(
                    h_cpu, ids_cpu, w_cpu, m_cpu, base_expert_fn
                )

                h_dev = h_cpu.to(device=device)
                ids_dev = ids_cpu.to(device=device)
                w_dev = w_cpu.to(device=device)
                m_dev = m_cpu.to(device=device)

                plan = build_ep_dispatch_plan(
                    topology,
                    ids_dev,
                    topk_weights=w_dev,
                    valid_mask=m_dev,
                    hidden_dim=hidden_dim,
                    dtype=dtype,
                    transport=transport,
                )
                plan.verify_invariants()

                disp = dispatch(plan, h_dev, transport)
                exp_out = apply_local_experts(disp, checked_expert_fn)
                out_dev = return_and_combine(plan, exp_out, ids_dev, w_dev, m_dev, transport)
                out_cpu = out_dev.to("cpu")

                _assert_bitwise_equal(
                    out_cpu,
                    golden_cpu,
                    f"backend={backend}, ws={world_size}, rank={rank}, "
                    f"scenario={scenario}, dtype={dtype_name}",
                )

        dist.barrier()
        if rank == 0:
            print(
                f"[PASS] backend={backend} world_size={world_size} "
                f"scenarios={list(scenarios)} dtypes={[d for d, _ in _DTYPES]} "
                f"(independent owner/slot identity audit + 0-bit raw-byte parity)"
            )
    finally:
        dist.destroy_process_group()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify deterministic EP plans, dispatch & return")
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.world_size < 1:
        raise ValueError("--world-size must be >= 1")
    if args.num_experts < args.world_size:
        raise ValueError("--num-experts must be >= --world-size")

    if args.backend == "hccl":
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:
            print(f"[SKIP/ERROR] torch_npu unavailable for --backend hccl: {exc}", file=sys.stderr)
            return 2
        if torch.npu.device_count() < args.world_size:
            print(
                f"[ERROR] Need {args.world_size} Ascend NPUs, found {torch.npu.device_count()}",
                file=sys.stderr,
            )
            return 2

    _verify_arrival_order_invariance(args.world_size, args.num_experts, args.hidden_dim)
    print(
        f"[PASS] peer completion-order & slot-order raw-byte equality "
        f"(world_size={args.world_size}, dtypes={[d for d, _ in _DTYPES]})"
    )

    port = _find_free_port()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    mp.spawn(
        _distributed_worker,
        args=(args.world_size, args.backend, port, args.num_experts, args.hidden_dim),
        nprocs=args.world_size,
        join=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
