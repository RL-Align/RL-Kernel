# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Multi-GPU tests for Wan 2.1/2.2 tensor-parallel operators (RFC #1352 row 24)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_tp_linear import (
    DEFAULT_CANONICAL_SPLITS,
    pairwise_tree_reduce_fp32,
    validate_wan_tp_config,
    validate_wan_tp_profile_compatibility,
    wan_tp_column_parallel_linear,
    wan_tp_profile_spec,
    wan_tp_rmsnorm,
    wan_tp_row_parallel_linear,
)
from rl_engine.distributed.algorithms.collectives import DeterministicCollective

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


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


def test_wan_tp_profile_compatibility_checks() -> None:
    rollout_tp4 = wan_tp_profile_spec(tp_size=4, canonical_splits=4, gemm="fast")
    trainer_tp1 = wan_tp_profile_spec(tp_size=1, canonical_splits=4, gemm="fast")
    assert rollout_tp4["collective_backend"] == DeterministicCollective.backend_id
    assert trainer_tp1["collective_backend"] == "none"

    # Same canonical_splits, reduction_tree, contract, and gemm -> compatible across TP=4 vs TP=1.
    validate_wan_tp_profile_compatibility(rollout_tp4, trainer_tp1)

    # Different leaf count (2 vs 4) must be rejected.
    trainer_splits2 = wan_tp_profile_spec(tp_size=1, canonical_splits=2, gemm="fast")
    with pytest.raises(ValueError, match="canonical_splits"):
        validate_wan_tp_profile_compatibility(rollout_tp4, trainer_splits2)

    # Different gemm mode must be rejected.
    trainer_ieee = wan_tp_profile_spec(tp_size=1, canonical_splits=4, gemm="ieee")
    with pytest.raises(ValueError, match="gemm"):
        validate_wan_tp_profile_compatibility(rollout_tp4, trainer_ieee)

    # Flat Row 07 / Row 13 profile without the canonical reduction tree must be rejected.
    flat_row13 = {"contract": "wan-lora-linear-v1", "gemm": "fast"}
    with pytest.raises(ValueError, match="cannot compare"):
        validate_wan_tp_profile_compatibility(rollout_tp4, flat_row13)


def test_wan_tp_gt1_rejects_autograd_gradients() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="rollout-only"):
        wan_tp_row_parallel_linear(x, w, tp_size=2, canonical_splits=4)

    rw = torch.ones(16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="rollout-only"):
        wan_tp_rmsnorm(x.detach(), rw, tp_size=2, canonical_splits=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("gemm", ["fast", "ieee"])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [True, False])
def test_wan_tp_row_parallel_tp1_backward_and_determinism(
    gemm: str,
    lora_dtype: torch.dtype,
    with_bias: bool,
) -> None:
    """tp_size=1 row-parallel linear supports full backward matching FP64 reference."""
    torch.manual_seed(20261229)
    device = torch.device("cuda")
    m, k, n, r = 64, 512, 256, 16
    scale = 3.0 / 7.0

    x0 = (torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5).detach()
    w0 = (torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.1).detach()
    b0 = (torch.randn(n, device=device, dtype=torch.float32) * 0.05).detach() if with_bias else None
    a0 = (torch.randn(r, k, device=device, dtype=lora_dtype) * 0.05).detach()
    b_l0 = (torch.randn(n, r, device=device, dtype=lora_dtype) * 0.05).detach()
    dy = torch.randn(m, n, device=device, dtype=torch.bfloat16)

    def _run_once():
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        bias = b0.clone().requires_grad_(True) if b0 is not None else None
        a = a0.clone().requires_grad_(True)
        bl = b_l0.clone().requires_grad_(True)
        y = wan_tp_row_parallel_linear(
            x,
            w,
            bias,
            tp_size=1,
            canonical_splits=DEFAULT_CANONICAL_SPLITS,
            lora_a_shard=a,
            lora_b=bl,
            lora_scale=scale,
            gemm=gemm,
        )
        y.backward(dy)
        return y.detach(), x.grad, w.grad, (None if bias is None else bias.grad), a.grad, bl.grad

    y1, dx1, dw1, db1, da1, dbl1 = _run_once()
    y2, dx2, dw2, db2, da2, dbl2 = _run_once()

    # Exact bitwise determinism on repeated backward pass.
    assert torch.equal(y1, y2)
    assert torch.equal(dx1, dx2)
    assert torch.equal(dw1, dw2)
    if with_bias:
        assert db1 is not None and torch.equal(db1, db2)
    assert torch.equal(da1, da2)
    assert torch.equal(dbl1, dbl2)
    assert da1.dtype == lora_dtype and dbl1.dtype == lora_dtype

    # Verify accuracy against FP64 reference with the contract's BF16 factor rounding.
    xr = x0.double().requires_grad_(True)
    wr = w0.double().requires_grad_(True)
    br = b0.double().requires_grad_(True) if b0 is not None else None
    ar = a0.to(torch.bfloat16).double().requires_grad_(True)
    blr = b_l0.to(torch.bfloat16).double().requires_grad_(True)
    zr = F.linear(xr, ar)
    if gemm == "fast":
        zr = zr.to(torch.bfloat16).double()
    yr = F.linear(xr, wr, br) + scale * F.linear(zr, blr)
    yr.backward(dy.double())

    tol_out = WS1_RED_BF16
    tol_grad_lora = WS1_RED_BF16 if (gemm == "fast" or lora_dtype == torch.bfloat16) else WS1_RED_FP32
    torch.testing.assert_close(y1.float() / _rms(yr), yr.float() / _rms(yr), **tol_out)
    torch.testing.assert_close(dx1.float() / _rms(xr.grad), xr.grad.float() / _rms(xr.grad), **tol_out)
    torch.testing.assert_close(dw1.float() / _rms(wr.grad), wr.grad.float() / _rms(wr.grad), **tol_out)
    if with_bias:
        assert db1 is not None
        torch.testing.assert_close(
            db1.float() / _rms(br.grad), br.grad.float() / _rms(br.grad), **WS1_RED_FP32
        )
    torch.testing.assert_close(
        da1.float() / _rms(ar.grad), ar.grad.float() / _rms(ar.grad), **tol_grad_lora
    )
    torch.testing.assert_close(
        dbl1.float() / _rms(blr.grad), blr.grad.float() / _rms(blr.grad), **tol_grad_lora
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wan_tp_row_parallel_tp1_plain_no_lora_backward() -> None:
    device = torch.device("cuda")
    x = torch.randn(32, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
    y = wan_tp_row_parallel_linear(x, w, None, tp_size=1, canonical_splits=4)
    y.backward(dy)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wan_tp_rmsnorm_tp1_backward_matches_fp64() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    x0 = torch.randn(32, 512, device=device, dtype=torch.bfloat16)
    w0 = 1.0 + 0.1 * torch.randn(512, device=device, dtype=torch.bfloat16)
    dy = torch.randn(32, 512, device=device, dtype=torch.bfloat16)

    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    y = wan_tp_rmsnorm(x, w, eps=1e-6, tp_size=1, canonical_splits=4)
    y.backward(dy)

    xr = x0.double().requires_grad_(True)
    wr = w0.double().requires_grad_(True)
    rstd = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    yr = xr * rstd * wr
    yr.backward(dy.double())

    torch.testing.assert_close(y.float() / _rms(yr), yr.float() / _rms(yr), **WS1_RED_BF16)
    torch.testing.assert_close(
        x.grad.float() / _rms(xr.grad), xr.grad.float() / _rms(xr.grad), **WS1_RED_BF16
    )
    torch.testing.assert_close(
        w.grad.float() / _rms(wr.grad), wr.grad.float() / _rms(wr.grad), **WS1_RED_BF16
    )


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
    collective: DeterministicCollective | None = None
    try:
        device = torch.device(f"cuda:{rank}")
        if tp_size > 1:
            collective = DeterministicCollective(group=dist.group.WORLD, device=device)

        with torch.no_grad():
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

            # 2. Row-parallel linear (plain + bias + unmerged LoRA) via DeterministicCollective.
            y_row = wan_tp_row_parallel_linear(
                x_mid_s,
                w_row_s,
                b_row,
                collective=collective,
                tp_size=tp_size,
                canonical_splits=DEFAULT_CANONICAL_SPLITS,
            )
            y_row_lora = wan_tp_row_parallel_linear(
                x_mid_s,
                w_row_s,
                b_row,
                collective=collective,
                tp_size=tp_size,
                canonical_splits=DEFAULT_CANONICAL_SPLITS,
                lora_a_shard=a_row_s,
                lora_b=b_lora_row,
                lora_scale=lora_scale,
            )

            # 3. Distributed RMSNorm across TP ranks via DeterministicCollective.
            y_rms_s = wan_tp_rmsnorm(
                x_h_s,
                rms_w_s,
                eps=1e-6,
                collective=collective,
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
        if collective is not None:
            collective.close()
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
    collective: DeterministicCollective | None = None
    try:
        device = torch.device(f"cuda:{rank}")
        collective = DeterministicCollective(group=dist.group.WORLD, device=device)
        gen = torch.Generator(device="cpu").manual_seed(777)
        m, k, n = 64, 1536, 1536
        x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((n, k), generator=gen, dtype=torch.bfloat16)
        scale = torch.tensor([1e3, -1e3, 1.0, 1e-2], dtype=torch.float32)
        leaf_k = k // tp_size
        xs = x[:, rank * leaf_k : (rank + 1) * leaf_k].to(device) * scale[rank].to(torch.bfloat16)
        ws = w[:, rank * leaf_k : (rank + 1) * leaf_k].to(device)

        local_bf16 = torch.matmul(xs.float(), ws.float().t()).to(torch.bfloat16)
        naive_ar = local_bf16.clone()
        dist.all_reduce(naive_ar, op=dist.ReduceOp.SUM)

        local_fp32 = torch.matmul(xs.float(), ws.float().t())
        tree_bf16 = collective.all_reduce(local_fp32.contiguous()).to(torch.bfloat16)

        if rank == 0:
            diverged = not bool(torch.equal(naive_ar, tree_bf16))
            max_abs = float((naive_ar.float() - tree_bf16.float()).abs().max().item())
            result_queue.put({"diverged": diverged, "max_abs_diff": max_abs})
    finally:
        if collective is not None:
            collective.close()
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
