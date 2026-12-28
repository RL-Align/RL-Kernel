# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Multi-GPU NCCL tests for Wan 2.1/2.2 tensor-parallel operators (RFC #1352 row 24)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.cuda.gemm.wan_tp_linear import (
    DEFAULT_CANONICAL_SPLITS,
    pairwise_tree_reduce_fp32,
    validate_wan_tp_config,
    wan_tp_column_parallel_linear,
    wan_tp_rmsnorm,
    wan_tp_row_parallel_linear,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_validate_wan_tp_config_excludes_tp8_for_1p3b() -> None:
    for tp in (1, 2, 4):
        validate_wan_tp_config(tp, num_heads=12, hidden_size=1536, canonical_splits=4)
        validate_wan_tp_config(tp, num_heads=24, hidden_size=3072, canonical_splits=4)

    # Wan 1.3B has 12 heads: TP=8 must be explicitly rejected even with canonical_splits=8.
    with pytest.raises(ValueError, match="TP=8 is excluded for 12-head"):
        validate_wan_tp_config(8, num_heads=12, hidden_size=1536, canonical_splits=8)

    # Non-power-of-two or tp_size > canonical_splits rejected.
    with pytest.raises(ValueError, match="power of 2"):
        validate_wan_tp_config(3, num_heads=12, hidden_size=1536, canonical_splits=4)
    with pytest.raises(ValueError, match="must divide canonical_splits"):
        validate_wan_tp_config(4, num_heads=24, hidden_size=3072, canonical_splits=2)


def _tp_worker(
    rank: int,
    tp_size: int,
    port: int,
    m: int,
    hidden: int,
    inter: int,
    lora_rank: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=tp_size,
        timeout=timedelta(seconds=60),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        gen = torch.Generator(device="cpu").manual_seed(20261228 + hidden)
        dtype = torch.bfloat16

        # Build identical global tensors on all ranks via fixed CPU seed.
        x = (torch.randn((m, hidden), generator=gen, dtype=dtype) * 0.5).to(device)
        w_col = (torch.randn((inter, hidden), generator=gen, dtype=dtype) * 0.1).to(device)
        b_col = (torch.randn((inter,), generator=gen, dtype=torch.float32) * 0.05).to(device)
        a_col = (torch.randn((lora_rank, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
            device
        )
        b_lora_col = (
            torch.randn((inter, lora_rank), generator=gen, dtype=torch.float32) * 0.05
        ).to(device)

        x_mid = (torch.randn((m, inter), generator=gen, dtype=dtype) * 0.5).to(device)
        w_row = (torch.randn((hidden, inter), generator=gen, dtype=dtype) * 0.1).to(device)
        b_row = (torch.randn((hidden,), generator=gen, dtype=torch.float32) * 0.05).to(device)
        a_row = (torch.randn((lora_rank, inter), generator=gen, dtype=torch.float32) * 0.05).to(
            device
        )
        b_lora_row = (
            torch.randn((hidden, lora_rank), generator=gen, dtype=torch.float32) * 0.05
        ).to(device)

        rms_w = (1.0 + 0.2 * torch.randn((hidden,), generator=gen, dtype=dtype)).to(device)
        lora_scale = 0.25

        # Shards owned by this rank.
        n_shard = inter // tp_size
        k_shard = inter // tp_size
        h_shard = hidden // tp_size

        w_col_s = w_col[rank * n_shard : (rank + 1) * n_shard].contiguous()
        b_col_s = b_col[rank * n_shard : (rank + 1) * n_shard].contiguous()
        bl_col_s = b_lora_col[rank * n_shard : (rank + 1) * n_shard].contiguous()

        x_mid_s = x_mid[:, rank * k_shard : (rank + 1) * k_shard].contiguous()
        w_row_s = w_row[:, rank * k_shard : (rank + 1) * k_shard].contiguous()
        a_row_s = a_row[:, rank * k_shard : (rank + 1) * k_shard].contiguous()

        x_h_s = x[:, rank * h_shard : (rank + 1) * h_shard].contiguous()
        rms_w_s = rms_w[rank * h_shard : (rank + 1) * h_shard].contiguous()

        # 1. Column-parallel linear (plain + bias + unmerged LoRA).
        y_col = wan_tp_column_parallel_linear(x, w_col_s, b_col_s)
        y_col_lora = wan_tp_column_parallel_linear(
            x, w_col_s, b_col_s, lora_a=a_col, lora_b_shard=bl_col_s, lora_scale=lora_scale
        )

        # 2. Row-parallel linear (plain + bias + unmerged LoRA) with canonical binary FP32 tree.
        y_row = wan_tp_row_parallel_linear(
            x_mid_s,
            w_row_s,
            b_row,
            tp_size=tp_size,
            canonical_splits=DEFAULT_CANONICAL_SPLITS,
        )
        y_row_lora = wan_tp_row_parallel_linear(
            x_mid_s,
            w_row_s,
            b_row,
            tp_size=tp_size,
            canonical_splits=DEFAULT_CANONICAL_SPLITS,
            lora_a_shard=a_row_s,
            lora_b=b_lora_row,
            lora_scale=lora_scale,
        )

        # 3. Distributed RMSNorm across TP ranks.
        y_rms_s = wan_tp_rmsnorm(
            x_h_s,
            rms_w_s,
            eps=1e-6,
            tp_size=tp_size,
            canonical_splits=DEFAULT_CANONICAL_SPLITS,
        )

        # Gather column-parallel & RMSNorm shards to compare against TP=1 reference.
        def _gather_dim(t: torch.Tensor, dim: int) -> torch.Tensor:
            if tp_size == 1:
                return t
            bufs = [torch.empty_like(t) for _ in range(tp_size)]
            dist.all_gather(bufs, t.contiguous())
            return torch.cat(bufs, dim=dim).contiguous()

        y_col_full = _gather_dim(y_col, dim=-1)
        y_col_lora_full = _gather_dim(y_col_lora, dim=-1)
        y_rms_full = _gather_dim(y_rms_s, dim=-1)

        if rank == 0:
            # 1-GPU strict reference using the exact same canonical binary FP32 tree.
            ref_col = wan_tp_column_parallel_linear(x, w_col, b_col)
            ref_col_lora = wan_tp_column_parallel_linear(
                x, w_col, b_col, lora_a=a_col, lora_b_shard=b_lora_col, lora_scale=lora_scale
            )
            ref_row = wan_tp_row_parallel_linear(
                x_mid,
                w_row,
                b_row,
                tp_size=1,
                canonical_splits=DEFAULT_CANONICAL_SPLITS,
            )
            ref_row_lora = wan_tp_row_parallel_linear(
                x_mid,
                w_row,
                b_row,
                tp_size=1,
                canonical_splits=DEFAULT_CANONICAL_SPLITS,
                lora_a_shard=a_row,
                lora_b=b_lora_row,
                lora_scale=lora_scale,
            )
            ref_rms = wan_tp_rmsnorm(
                x,
                rms_w,
                eps=1e-6,
                tp_size=1,
                canonical_splits=DEFAULT_CANONICAL_SPLITS,
            )

            col_eq = bool(torch.equal(y_col_full, ref_col))
            col_lora_eq = bool(torch.equal(y_col_lora_full, ref_col_lora))
            row_eq = bool(torch.equal(y_row, ref_row))
            row_lora_eq = bool(torch.equal(y_row_lora, ref_row_lora))
            rms_eq = bool(torch.equal(y_rms_full, ref_rms))

            result_queue.put(
                {
                    "ok": col_eq and col_lora_eq and row_eq and row_lora_eq and rms_eq,
                    "col_eq": col_eq,
                    "col_lora_eq": col_lora_eq,
                    "row_eq": row_eq,
                    "row_lora_eq": row_lora_eq,
                    "rms_eq": rms_eq,
                }
            )
    except BaseException as exc:  # pragma: no cover - surfaced to parent pytest process
        if rank == 0:
            result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _neg_all_reduce_worker(
    rank: int,
    tp_size: int,
    port: int,
    result_queue: mp.Queue,
) -> None:
    """Negative control: ordinary all_reduce of BF16 rank-local sums diverges from FP32 tree."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=tp_size,
        timeout=timedelta(seconds=60),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        gen = torch.Generator(device="cpu").manual_seed(777)
        # Include large cancelling terms so BF16 rounding / non-tree FP32 fold loses precision.
        m, k, n = 64, 1536, 1536
        x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((n, k), generator=gen, dtype=torch.bfloat16)
        scale = torch.tensor([1e3, -1e3, 1.0, 1e-2], dtype=torch.float32)
        leaf_k = k // tp_size
        xs = x[:, rank * leaf_k : (rank + 1) * leaf_k].to(device) * scale[rank].to(torch.bfloat16)
        ws = w[:, rank * leaf_k : (rank + 1) * leaf_k].to(device)

        # Rank-local BF16 partial sum reduced with ordinary NCCL all_reduce.
        local_bf16 = torch.matmul(xs.float(), ws.float().t()).to(torch.bfloat16)
        naive_ar = local_bf16.clone()
        dist.all_reduce(naive_ar, op=dist.ReduceOp.SUM)

        # Fixed binary FP32 tree reduction over exact same rank-local FP32 partials.
        local_fp32 = torch.matmul(xs.float(), ws.float().t())
        gathered = [torch.empty_like(local_fp32) for _ in range(tp_size)]
        dist.all_gather(gathered, local_fp32.contiguous())
        tree_bf16 = pairwise_tree_reduce_fp32(gathered).to(torch.bfloat16)

        if rank == 0:
            diverged = not bool(torch.equal(naive_ar, tree_bf16))
            max_abs = float((naive_ar.float() - tree_bf16.float()).abs().max().item())
            result_queue.put({"diverged": diverged, "max_abs_diff": max_abs})
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("tp_size", "m", "hidden", "inter", "lora_rank"),
    [
        # Wan 1.3B (H=1536, I=8960, 12 heads): TP=1, 2, 4.
        (1, 64, 1536, 8960, 64),
        (2, 64, 1536, 8960, 64),
        (4, 64, 1536, 8960, 64),
        # Wan 5B (H=3072, I=13824, 24 heads): TP=1, 2, 4.
        (1, 32, 3072, 13824, 64),
        (2, 32, 3072, 13824, 64),
        (4, 32, 3072, 13824, 64),
    ],
)
def test_wan_tp_bitwise_matches_single_gpu_tree(
    tp_size: int,
    m: int,
    hidden: int,
    inter: int,
    lora_rank: int,
) -> None:
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"needs >= {tp_size} CUDA GPUs")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    mp.spawn(
        _tp_worker,
        args=(tp_size, port, m, hidden, inter, lora_rank, queue),
        nprocs=tp_size,
        join=True,
    )
    report = queue.get(timeout=10)
    assert report.get("ok"), f"TP={tp_size} parity failed: {report}"


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs >= 4 CUDA GPUs")
def test_negative_control_ordinary_all_reduce_diverges_from_fixed_tree() -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_neg_all_reduce_worker, args=(4, port, queue), nprocs=4, join=True)
    report = queue.get(timeout=10)
    assert report["diverged"], f"expected ordinary all_reduce to diverge, got {report}"
