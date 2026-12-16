# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Task 23 verification & accounting harness for Ascend TP/CP collectives.

Scope separation:
- ``--backend gloo`` (CPU simulation): measures transport time
  (``transport_time_ms``), bounded gather workspace bytes, chunked-vs-oracle
  bitwise equality, cross-TP nested-prefix invariance (for
  ``fixed_tree_per_add_round_v1``), CP ``(out, lse)`` merge parity, and a
  synthetic vocab-parallel logprob check on random logits.  It does NOT
  substitute for real Ascend NPU acceptance.
- ``--backend hccl`` (Ascend NPU hardware): additionally measures real Ascend
  HCCL transport/synchronization overhead and per-rank NPU peak memory via
  ``torch.npu.max_memory_allocated``; end-to-end trainer/rollout logprob parity
  on real Qwen3.6 weights remains a separate full-model NPU acceptance step.

Examples
--------
Local CPU/Gloo simulation (4 ranks):
    python3 scripts/verify_ascend_tp_cp_collectives.py --backend gloo --world-size 4

Ascend NPU hardware (8 NPUs, HCCL):
    python3 scripts/verify_ascend_tp_cp_collectives.py --backend hccl --world-size 8
"""

from __future__ import annotations

import argparse
import json
import socket
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.contracts.collectives import (
    CollectiveOrder,
    build_ascend_cp_attention_merge_spec,
    build_ascend_tp_sum_spec,
    resolve_cp_merge_accuracy_tolerance,
)
from rl_engine.distributed.transports.hccl import AscendDeterministicCollective


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _standalone_fixed_tree_reduce(
    leaves: torch.Tensor,
    *,
    order: CollectiveOrder,
) -> torch.Tensor:
    """Independent balanced binary-tree reduction oracle (no call to hccl.fixed_tree_reduce).

    Implements the contracted reduction schedules directly from raw leaves:
    - ``fixed_tree_per_add_round_v1``: pairwise addition in FP32 with per-add
      round back to the wire dtype.
    - ``ascend_fixed_tree_fp32_acc_v1``: pairwise addition in FP32 throughout
      with a single downcast to the wire dtype at the root.
    """
    n = int(leaves.size(0))
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"standalone fixed-tree oracle requires power-of-two leaves, got {n}")
    wire_dtype = leaves.dtype
    if order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
        level = [leaves[i].clone() for i in range(n)]
        while len(level) > 1:
            next_level: list[torch.Tensor] = []
            for idx in range(0, len(level), 2):
                s = level[idx].to(torch.float32) + level[idx + 1].to(torch.float32)
                next_level.append(s if wire_dtype == torch.float32 else s.to(wire_dtype))
            level = next_level
        return level[0]
    if order is CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1:
        level_f32 = [leaves[i].to(torch.float32, copy=True) for i in range(n)]
        while len(level_f32) > 1:
            level_f32 = [
                level_f32[idx] + level_f32[idx + 1] for idx in range(0, len(level_f32), 2)
            ]
        root = level_f32[0]
        return root if wire_dtype == torch.float32 else root.to(wire_dtype)
    raise ValueError(f"unsupported reduction order for standalone oracle: {order!r}")


def _bit_mismatch_count(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(
            f"shape/dtype mismatch: {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"
        )
    view_dtype = {
        torch.float32: torch.int32,
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
    }[a.dtype]
    return int((a.contiguous().view(view_dtype) != b.contiguous().view(view_dtype)).sum().item())


def _standalone_same_device_cp_merge(
    partials: list[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent same-device fixed-order online-softmax merge (Layer 2 oracle).

    Follows the exact contracted recurrence (ascending global_block_index,
    FP32 logaddexp + exp weights, masked -inf sanitization, single final_write
    downcast) without calling merge_cp_attention_partials_ordered.
    """
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].to(torch.float32)
    first_lse = ordered[0][2].to(torch.float32)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()

    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.to(torch.float32)
        cur_lse = lse_part.to(torch.float32)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse

    final_out = acc_out if output_dtype == torch.float32 else acc_out.to(output_dtype)
    return final_out, acc_lse


def _standalone_cpu_fp64_cp_merge(
    partials: list[tuple[int, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent CPU FP64 online-softmax merge reference (Layer 3 accuracy oracle)."""
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].cpu().to(torch.float64)
    first_lse = ordered[0][2].cpu().to(torch.float64)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()

    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.cpu().to(torch.float64)
        cur_lse = lse_part.cpu().to(torch.float64)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse

    return acc_out, acc_lse


def _synthetic_vocab_parallel_logprob(
    collective: AscendDeterministicCollective,
    local_logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_start: int,
    *,
    order: CollectiveOrder,
) -> torch.Tensor:
    """Compute vocab-parallel logprob using deterministic TP collectives.

    Uses:
    - order-free global max across vocab shards (exact)
    - fixed-tree float sum of exp(x - max) across vocab shards
    - fixed-tree float sum of masked target logit across vocab shards
    """
    local_f32 = local_logits.to(torch.float32)
    local_max = local_f32.max(dim=-1).values
    global_max = collective.all_reduce_order_free(local_max, op="max")

    shifted = local_f32 - global_max.unsqueeze(-1)
    local_sum_exp = torch.exp(shifted).sum(dim=-1)
    global_sum_exp = collective.all_reduce(local_sum_exp, order=order)

    vocab_end = vocab_start + local_logits.size(-1)
    in_shard = (targets >= vocab_start) & (targets < vocab_end)
    safe_idx = (targets - vocab_start).clamp(0, local_logits.size(-1) - 1)
    gathered = local_f32.gather(-1, safe_idx.unsqueeze(-1)).squeeze(-1)
    local_target = torch.where(in_shard, gathered, torch.zeros_like(gathered))
    global_target = collective.all_reduce(local_target, order=order)

    return global_target - global_max - torch.log(global_sum_exp)


def _worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    max_workspace_bytes: int,
    order_name: str,
    result_queue: Any,
) -> None:
    use_npu = backend == "hccl"
    if use_npu:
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
        timeout=timedelta(minutes=5),
    )
    try:
        order = CollectiveOrder(order_name)
        report: dict[str, Any] = {
            "backend": backend,
            "execution_mode": "ascend_npu_hccl" if use_npu else "cpu_gloo_simulation",
            "measured_in_this_run": (
                [
                    "hccl_transport_time_ms",
                    "bounded_gather_workspace_bytes",
                    "chunked_vs_cpu_oracle_bitwise_equality",
                    "synthetic_vocab_parallel_logprob_parity",
                    "cp_attention_lse_merge_bitwise_parity",
                ]
                if use_npu
                else [
                    "gloo_transport_time_ms",
                    "synthetic_workspace_bytes",
                    "chunked_vs_cpu_oracle_bitwise_equality",
                    "synthetic_vocab_parallel_logprob_parity",
                    "cp_attention_lse_merge_bitwise_parity",
                ]
            ),
            "npu_only_acceptance_remaining": (
                [
                    "real_npu_peak_memory_via_torch_npu_max_memory_allocated",
                    "end_to_end_qwen36_trainer_vs_rollout_logprob_parity",
                ]
                if use_npu
                else [
                    "real_ascend_hccl_sync_and_transport_time",
                    "real_npu_peak_memory_via_torch_npu_max_memory_allocated",
                    "native_ascendc_kernel_execution",
                    "end_to_end_qwen36_trainer_vs_rollout_logprob_parity",
                ]
            ),
            "world_size": world_size,
            "order": order.value,
            "max_workspace_bytes": max_workspace_bytes,
            "configs": [],
        }
        npu_peak_measured = False
        tp_sizes = [ws for ws in (1, 2, 4, 8) if ws <= world_size]
        groups = {tp: dist.new_group(ranks=list(range(tp))) for tp in tp_sizes}

        for tp_size in tp_sizes:
            group = groups[tp_size]
            if rank < tp_size:
                if use_npu and device.type == "npu":
                    torch.npu.reset_peak_memory_stats(device)
                with AscendDeterministicCollective(
                    group=group,
                    device=device,
                    max_size_bytes=16 * 1024 * 1024,
                    max_workspace_bytes=max_workspace_bytes,
                    reduction_order=order,
                    allow_cpu_simulation=not use_npu,
                    enable_accounting=True,
                    config_name=f"tp{tp_size}_cp1",
                    tp_world_size=tp_size,
                    cp_world_size=1,
                ) as coll:
                    g_rank = dist.get_rank(group=group)
                    spec = build_ascend_tp_sum_spec(
                        site="layers.0.mlp.down_proj.tp_reduce",
                        world_size=tp_size,
                        wire_dtype="bf16",
                        order=order,
                        max_workspace_bytes=max_workspace_bytes,
                    )
                    prov = coll.provenance(spec, message_bytes=4096 * 2)

                    # 1. Chunked vs CPU golden oracle bitwise check on BF16 tensor
                    gen = torch.Generator().manual_seed(20260563)
                    all_leaves_cpu = torch.randn(
                        8, 257, 16, dtype=torch.float32, generator=gen
                    ).to(dtype=torch.bfloat16)
                    leaves_per_rank = 8 // tp_size
                    rank_inputs_cpu = [
                        _standalone_fixed_tree_reduce(
                            all_leaves_cpu[r * leaves_per_rank : (r + 1) * leaves_per_rank],
                            order=order,
                        )
                        for r in range(tp_size)
                    ]
                    local_input = rank_inputs_cpu[g_rank].to(device=device)
                    out = coll.all_reduce(local_input, spec=spec)
                    expected_cpu = _standalone_fixed_tree_reduce(
                        torch.stack(rank_inputs_cpu, dim=0), order=order
                    )
                    assert torch.equal(out.cpu(), expected_cpu), f"TP={tp_size} bitwise mismatch"
                    if order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
                        canonical_cpu = _standalone_fixed_tree_reduce(
                            all_leaves_cpu, order=order
                        )
                        assert torch.equal(out.cpu(), canonical_cpu), (
                            f"TP={tp_size} cross-TP nested-prefix mismatch"
                        )

                    # 2. Reduced synthetic TP vocab-parallel logprob parity check
                    v_gen = torch.Generator().manual_seed(998877)
                    vocab_size = 64
                    num_tokens = 16
                    full_logits = torch.randn(
                        num_tokens, vocab_size, dtype=torch.float32, generator=v_gen
                    ).to(device=device, dtype=torch.bfloat16)
                    targets = torch.randint(0, vocab_size, (num_tokens,), generator=v_gen).to(
                        device=device
                    )
                    shard = vocab_size // tp_size
                    local_logits = full_logits[
                        :, g_rank * shard : (g_rank + 1) * shard
                    ].contiguous()
                    tp_logp = _synthetic_vocab_parallel_logprob(
                        coll,
                        local_logits,
                        targets,
                        g_rank * shard,
                        order=order,
                    )
                    ref_f32 = full_logits.to(torch.float32)
                    ref_logp = torch.log_softmax(ref_f32, dim=-1).gather(
                        -1, targets.unsqueeze(-1)
                    ).squeeze(-1)
                    logp_entry = coll.accounting.record_logprob_validation(
                        name=f"synthetic_vocab_parallel_tp{tp_size}",
                        train_logp=tp_logp,
                        rollout_logp=ref_logp,
                        threshold=1e-5,
                    )
                    assert logp_entry["passed"], f"logprob parity failed: {logp_entry}"

                    # 3. 3-Layer CP attention (out, lse) merge verification
                    cp_spec = build_ascend_cp_attention_merge_spec(
                        site="layers.0.self_attn.cp_merge",
                        cp_world_size=tp_size,
                        wire_dtype="bf16",
                    )
                    cp_tol = resolve_cp_merge_accuracy_tolerance("bf16")
                    all_partials_cpu = []
                    for r in range(tp_size):
                        c_gen = torch.Generator().manual_seed(4242 + r)
                        r_out = torch.randn(1, 4, 8, 16, generator=c_gen).to(dtype=torch.bfloat16)
                        r_lse = torch.randn(1, 4, 8, generator=c_gen, dtype=torch.float32)
                        all_partials_cpu.append((tp_size - 1 - r, r_out, r_lse))
                    local_blk, local_out_cpu, local_lse_cpu = all_partials_cpu[g_rank]
                    local_out_dev = local_out_cpu.to(device=device)
                    local_lse_dev = local_lse_cpu.to(device=device)

                    # Layer 1: Transport integrity (bitwise)
                    gathered_out = coll.all_gather(local_out_dev.unsqueeze(0))
                    gathered_lse = coll.all_gather(local_lse_dev.unsqueeze(0))
                    transport_bit_mismatch = sum(
                        _bit_mismatch_count(gathered_out[r].cpu(), all_partials_cpu[r][1])
                        + _bit_mismatch_count(gathered_lse[r].cpu(), all_partials_cpu[r][2])
                        for r in range(tp_size)
                    )
                    assert transport_bit_mismatch == 0, (
                        f"CP transport bit mismatch: {transport_bit_mismatch}"
                    )

                    # Layer 2: Same-device determinism / invariance (bitwise)
                    merged_out, merged_lse = coll.merge_cp_attention_partials(
                        local_out_dev,
                        local_lse_dev,
                        global_block_index=local_blk,
                        spec=cp_spec,
                    )
                    repeat_out, repeat_lse = coll.merge_cp_attention_partials(
                        local_out_dev,
                        local_lse_dev,
                        global_block_index=local_blk,
                        spec=cp_spec,
                    )
                    repeat_bit_mismatch = _bit_mismatch_count(
                        merged_out, repeat_out
                    ) + _bit_mismatch_count(merged_lse, repeat_lse)
                    assert repeat_bit_mismatch == 0, (
                        f"CP repeat bit mismatch: {repeat_bit_mismatch}"
                    )

                    peer_outs = coll.all_gather(merged_out.unsqueeze(0))
                    peer_lses = coll.all_gather(merged_lse.unsqueeze(0))
                    cross_rank_bit_mismatch = sum(
                        _bit_mismatch_count(peer_outs[r], merged_out)
                        + _bit_mismatch_count(peer_lses[r], merged_lse)
                        for r in range(tp_size)
                    )
                    assert cross_rank_bit_mismatch == 0, (
                        f"CP cross-rank bit mismatch: {cross_rank_bit_mismatch}"
                    )

                    all_partials_dev = [
                        (blk, o_cpu.to(device=device), l_cpu.to(device=device))
                        for blk, o_cpu, l_cpu in all_partials_cpu
                    ]
                    same_dev_out, same_dev_lse = _standalone_same_device_cp_merge(
                        all_partials_dev, output_dtype=torch.bfloat16
                    )
                    same_device_bit_mismatch = _bit_mismatch_count(
                        merged_out, same_dev_out
                    ) + _bit_mismatch_count(merged_lse, same_dev_lse)
                    assert same_device_bit_mismatch == 0, (
                        f"CP same-device bit mismatch: {same_device_bit_mismatch}"
                    )

                    # Layer 3: Accuracy vs independent CPU FP64 reference (contract tolerances)
                    fp64_out, fp64_lse = _standalone_cpu_fp64_cp_merge(all_partials_cpu)
                    merged_out_f64 = merged_out.cpu().to(torch.float64)
                    merged_lse_f64 = merged_lse.cpu().to(torch.float64)
                    max_abs_diff_out = float((merged_out_f64 - fp64_out).abs().max().item())
                    max_abs_diff_lse = float((merged_lse_f64 - fp64_lse).abs().max().item())
                    assert torch.allclose(
                        merged_out_f64,
                        fp64_out,
                        atol=cp_tol.out_atol,
                        rtol=cp_tol.out_rtol,
                    ), (
                        f"CP out accuracy failed: max_abs={max_abs_diff_out} "
                        f"(atol={cp_tol.out_atol}, rtol={cp_tol.out_rtol})"
                    )
                    assert torch.allclose(
                        merged_lse_f64,
                        fp64_lse,
                        atol=cp_tol.lse_atol,
                        rtol=cp_tol.lse_rtol,
                    ), (
                        f"CP lse accuracy failed: max_abs={max_abs_diff_lse} "
                        f"(atol={cp_tol.lse_atol}, rtol={cp_tol.lse_rtol})"
                    )

                    config_npu_peaks: list[int] | None = None
                    if use_npu and device.type == "npu":
                        torch.npu.synchronize(device)
                        local_peak = int(torch.npu.max_memory_allocated(device))
                        gathered_peaks: list[int | None] = [None] * tp_size
                        dist.all_gather_object(gathered_peaks, local_peak, group=group)
                        config_npu_peaks = [int(p) for p in gathered_peaks if p is not None]
                        npu_peak_measured = True

                    if g_rank == 0:
                        config_entry: dict[str, Any] = {
                            "tp_world_size": tp_size,
                            "provenance": prov.to_dict(),
                            "accounting": coll.accounting.summary(),
                            "cp_merge_verification": {
                                "transport_bit_mismatch": transport_bit_mismatch,
                                "same_device_bit_mismatch": same_device_bit_mismatch,
                                "cross_rank_bit_mismatch": cross_rank_bit_mismatch,
                                "repeat_bit_mismatch": repeat_bit_mismatch,
                                "max_abs_diff_out": max_abs_diff_out,
                                "max_abs_diff_lse": max_abs_diff_lse,
                                "accuracy_tolerance": cp_tol.to_dict(),
                            },
                        }
                        if config_npu_peaks is not None:
                            config_entry["npu_peak_memory_bytes"] = max(config_npu_peaks)
                            config_entry["per_rank_npu_peak_memory_bytes"] = config_npu_peaks
                        report["configs"].append(config_entry)
            dist.barrier()

        if rank == 0:
            if npu_peak_measured and report["configs"]:
                report["npu_peak_memory_bytes"] = max(
                    int(cfg["npu_peak_memory_bytes"]) for cfg in report["configs"]
                )
                report["measured_in_this_run"].append("npu_peak_memory_bytes")
                remaining = report["npu_only_acceptance_remaining"]
                peak_item = "real_npu_peak_memory_via_torch_npu_max_memory_allocated"
                if peak_item in remaining:
                    remaining.remove(peak_item)
            result_queue.put(report)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Ascend deterministic TP/CP collectives")
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--world-size", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--max-workspace-bytes", type=int, default=4096)
    parser.add_argument(
        "--order",
        choices=(
            CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value,
            CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1.value,
        ),
        default=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value,
    )
    args = parser.parse_args()

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    mp.spawn(
        _worker,
        args=(
            args.world_size,
            _find_free_port(),
            args.backend,
            args.max_workspace_bytes,
            args.order,
            result_queue,
        ),
        nprocs=args.world_size,
        join=True,
    )
    report = result_queue.get(timeout=30)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
