# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash TP/SP/vocab-parallel invariance (RFC #1408 row 29)."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.hy41_flash.tp_sp_vocab import (
    CONTRACT,
    HY41_HEAD_DIM,
    HY41_SPARSE_HEADS,
    HY41_SWA_HEADS,
    TPShardPlan,
    hy41_sp_block_forward,
    hy41_sp_gather_sequence,
    hy41_sp_scatter_sequence,
    hy41_tp_column_linear,
    hy41_tp_ihc_latent_fp32_logp,
    hy41_tp_multihead_out_proj,
    validate_tp_shard_plan,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_negative_shard_plan_and_reduction_validation() -> None:
    assert CONTRACT == "hy41-tp-sp-vocab-invariance-v1"
    with pytest.raises(ValueError, match=r"\[wrong_shard_owner\]"):
        validate_tp_shard_plan(
            TPShardPlan(tp_size=2, dim=3072, num_global_tiles=8, shard_owners=(1, 0))
        )
    with pytest.raises(ValueError, match=r"\[non_canonical_reduction\]"):
        validate_tp_shard_plan(
            TPShardPlan(
                tp_size=2,
                dim=3072,
                num_global_tiles=8,
                shard_owners=(0, 1),
                reduction_order="nccl_all_reduce",
            )
        )
    with pytest.raises(ValueError, match=r"\[invalid_tp_size\]"):
        validate_tp_shard_plan(
            TPShardPlan(tp_size=3, dim=3072, num_global_tiles=9, shard_owners=(0, 1, 2))
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_29a_tp_projections_and_heads_bitwise_equal(tp_size: int) -> None:
    torch.manual_seed(0)
    T, H_IN, H_OUT = 32, 3072, 1536
    x = torch.randn(T, H_IN, device="cuda", dtype=torch.bfloat16)
    w_col = torch.randn(H_OUT, H_IN, device="cuda", dtype=torch.bfloat16)
    g_col = torch.randn(T, H_OUT, device="cuda", dtype=torch.bfloat16)

    # Column-parallel TP=1 reference.
    x_ref = x.clone().requires_grad_(True)
    w_ref = w_col.clone().requires_grad_(True)
    (y_ref,) = hy41_tp_column_linear(x_ref, [w_ref], num_global_tiles=8)
    y_ref.backward(g_col)

    x_tp = x.clone().requires_grad_(True)
    w_shards = [c.detach().clone().requires_grad_(True) for c in w_col.chunk(tp_size, dim=0)]
    y_shards = hy41_tp_column_linear(x_tp, w_shards, num_global_tiles=8)
    y_tp = torch.cat(y_shards, dim=-1)
    y_tp.backward(g_col)
    assert torch.equal(y_tp, y_ref)
    assert torch.equal(x_tp.grad, x_ref.grad)
    assert torch.equal(torch.cat([w.grad for w in w_shards], dim=0), w_ref.grad)

    # Row-parallel TP=1 reference (32H Sparse & 64H SWA output projections).
    for num_heads in (HY41_SPARSE_HEADS, HY41_SWA_HEADS):
        attn = torch.randn(T, num_heads, HY41_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        w_o = torch.randn(H_IN, num_heads * HY41_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        g_o = torch.randn(T, H_IN, device="cuda", dtype=torch.bfloat16)

        a_ref = attn.clone().requires_grad_(True)
        wo_ref = w_o.clone().requires_grad_(True)
        yo_ref = hy41_tp_multihead_out_proj(
            [a_ref], [wo_ref], num_heads=num_heads, num_global_k_tiles=8
        )
        yo_ref.backward(g_o)

        a_shards = [c.detach().clone().requires_grad_(True) for c in attn.chunk(tp_size, dim=1)]
        wo_shards = [c.detach().clone().requires_grad_(True) for c in w_o.chunk(tp_size, dim=1)]
        yo_tp = hy41_tp_multihead_out_proj(
            a_shards, wo_shards, num_heads=num_heads, num_global_k_tiles=8
        )
        yo_tp.backward(g_o)
        assert torch.equal(yo_tp, yo_ref)
        assert torch.equal(torch.cat([a.grad for a in a_shards], dim=1), a_ref.grad)
        assert torch.equal(torch.cat([w.grad for w in wo_shards], dim=1), wo_ref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_len", [64, 67])
@pytest.mark.parametrize("sp_size", [2, 4, 8])
def test_29b_sp_on_off_restore_bitwise_equal(seq_len: int, sp_size: int) -> None:
    torch.manual_seed(1)
    B, HC, H = 2, 4, 512
    streams = torch.randn(B, seq_len, HC, H, device="cuda", dtype=torch.bfloat16)
    ihc_w = torch.randn(HC, device="cuda", dtype=torch.float32)
    norm_w = torch.ones(H, device="cuda", dtype=torch.float32)
    proj_w = torch.randn(H, H, device="cuda", dtype=torch.bfloat16)

    ref = hy41_sp_block_forward(streams, ihc_w, norm_w, proj_w, sp_size=1)
    out = hy41_sp_block_forward(streams, ihc_w, norm_w, proj_w, sp_size=sp_size)
    assert out.shape == ref.shape
    assert torch.equal(out, ref)

    # Verify padded-token contamination does not affect restored logical prefix.
    shards, meta = hy41_sp_scatter_sequence(streams, sp_size=sp_size, pad_to_multiple=True)
    if meta.padded_seq_len > meta.logical_seq_len:
        shards[-1][:, -1].fill_(float("nan"))
    restored = hy41_sp_gather_sequence(shards, meta)
    assert torch.equal(restored, streams)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_29c_ihc_latent_fp32_vocab_logp_bitwise_equal(tp_size: int) -> None:
    torch.manual_seed(2)
    T, HC, H, LAT = 16, 4, 512, 256
    real_v, padded_v = 1536, 2048
    streams = torch.randn(T, HC, H, device="cuda", dtype=torch.float32)
    ihc_w = torch.randn(HC, device="cuda", dtype=torch.float32)
    w_down = torch.randn(LAT, H, device="cuda", dtype=torch.float32)
    w_up = torch.randn(H, LAT, device="cuda", dtype=torch.float32)
    norm_w = torch.ones(H, device="cuda", dtype=torch.float32)
    lm_w = torch.randn(padded_v, H, device="cuda", dtype=torch.float32)
    targets = torch.randint(0, real_v, (T,), device="cuda", dtype=torch.long)
    active = torch.ones(T, device="cuda", dtype=torch.bool)
    active[::4] = False

    w_d_ref = w_down.clone().requires_grad_(True)
    w_u_ref = w_up.clone().requires_grad_(True)
    lm_ref = lm_w.clone().requires_grad_(True)
    lp_ref, lse_ref = hy41_tp_ihc_latent_fp32_logp(
        streams,
        ihc_w,
        [w_d_ref],
        [w_u_ref],
        norm_w,
        [lm_ref],
        targets,
        active,
        real_vocab_size=real_v,
        num_vocab_tiles=16,
        num_latent_tiles=8,
    )
    (lp_ref.sum() + lse_ref.sum() * 0.25).backward()

    w_d_shards = [c.detach().clone().requires_grad_(True) for c in w_down.chunk(tp_size, dim=0)]
    w_u_shards = [c.detach().clone().requires_grad_(True) for c in w_up.chunk(tp_size, dim=1)]
    lm_shards = [c.detach().clone().requires_grad_(True) for c in lm_w.chunk(tp_size, dim=0)]
    lp_tp, lse_tp = hy41_tp_ihc_latent_fp32_logp(
        streams,
        ihc_w,
        w_d_shards,
        w_u_shards,
        norm_w,
        lm_shards,
        targets,
        active,
        real_vocab_size=real_v,
        num_vocab_tiles=16,
        num_latent_tiles=8,
    )
    (lp_tp.sum() + lse_tp.sum() * 0.25).backward()

    assert torch.equal(lp_tp, lp_ref)
    assert torch.equal(lse_tp, lse_ref)
    assert torch.equal(torch.cat([w.grad for w in w_d_shards], dim=0), w_d_ref.grad)
    assert torch.equal(torch.cat([w.grad for w in w_u_shards], dim=1), w_u_ref.grad)
    assert torch.equal(torch.cat([w.grad for w in lm_shards], dim=0), lm_ref.grad)


def _tp_sp_vocab_nccl_worker(rank: int, world_size: int, port: int, ref_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        dev = f"cuda:{rank}"
        # 29a row-parallel projection over real NCCL.
        attn = ref["attn"].to(dev)
        wo = ref["wo"].to(dev)
        a_local = attn.chunk(world_size, dim=1)[rank].contiguous()
        wo_local = wo.chunk(world_size, dim=1)[rank].contiguous()
        y_o = hy41_tp_multihead_out_proj(
            [a_local],
            [wo_local],
            num_heads=HY41_SPARSE_HEADS,
            num_global_k_tiles=8,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
        )
        assert torch.equal(y_o.cpu(), ref["y_o"])

        # 29b SP block forward over real NCCL (ragged seq_len=67).
        y_sp = hy41_sp_block_forward(
            ref["streams_sp"].to(dev),
            ref["ihc_w"].to(dev),
            ref["norm_w"].to(dev),
            ref["proj_w"].to(dev),
            sp_size=world_size,
            rank=rank,
            sp_group=dist.group.WORLD,
        )
        assert torch.equal(y_sp.cpu(), ref["y_sp"])

        # 29c end-to-end iHC + TP latent + vocab-parallel FP32 logprob over real NCCL.
        lp, lse = hy41_tp_ihc_latent_fp32_logp(
            ref["streams_c"].to(dev),
            ref["ihc_w"].to(dev),
            [ref["w_down"].to(dev).chunk(world_size, dim=0)[rank].contiguous()],
            [ref["w_up"].to(dev).chunk(world_size, dim=1)[rank].contiguous()],
            ref["norm_w"].to(dev),
            [ref["lm_w"].to(dev).chunk(world_size, dim=0)[rank].contiguous()],
            ref["targets"].to(dev),
            ref["active"].to(dev),
            real_vocab_size=1536,
            num_vocab_tiles=16,
            num_latent_tiles=8,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
        )
        assert torch.equal(lp.cpu(), ref["lp"])
        assert torch.equal(lse.cpu(), ref["lse"])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 GPUs")
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_multi_gpu_nccl_tp_sp_vocab_bitwise_equal(tmp_path, world_size: int) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, found {torch.cuda.device_count()}")
    torch.manual_seed(42)
    T, HC, H, LAT = 16, 4, 512, 256
    attn = torch.randn(T, HY41_SPARSE_HEADS, HY41_HEAD_DIM, device="cuda:0", dtype=torch.bfloat16)
    wo = torch.randn(H, HY41_SPARSE_HEADS * HY41_HEAD_DIM, device="cuda:0", dtype=torch.bfloat16)
    y_o = hy41_tp_multihead_out_proj(
        [attn], [wo], num_heads=HY41_SPARSE_HEADS, num_global_k_tiles=8
    )

    streams_sp = torch.randn(2, 67, HC, H, device="cuda:0", dtype=torch.bfloat16)
    ihc_w = torch.randn(HC, device="cuda:0", dtype=torch.float32)
    norm_w = torch.ones(H, device="cuda:0", dtype=torch.float32)
    proj_w = torch.randn(H, H, device="cuda:0", dtype=torch.bfloat16)
    y_sp = hy41_sp_block_forward(streams_sp, ihc_w, norm_w, proj_w, sp_size=1)

    streams_c = torch.randn(T, HC, H, device="cuda:0", dtype=torch.float32)
    w_down = torch.randn(LAT, H, device="cuda:0", dtype=torch.float32)
    w_up = torch.randn(H, LAT, device="cuda:0", dtype=torch.float32)
    lm_w = torch.randn(2048, H, device="cuda:0", dtype=torch.float32)
    targets = torch.randint(0, 1536, (T,), device="cuda:0", dtype=torch.long)
    active = torch.ones(T, device="cuda:0", dtype=torch.bool)
    lp, lse = hy41_tp_ihc_latent_fp32_logp(
        streams_c,
        ihc_w,
        [w_down],
        [w_up],
        norm_w,
        [lm_w],
        targets,
        active,
        real_vocab_size=1536,
        num_vocab_tiles=16,
        num_latent_tiles=8,
    )

    ref_path = str(tmp_path / f"ref_ws2_{world_size}.pt")
    torch.save(
        {
            "attn": attn.cpu(),
            "wo": wo.cpu(),
            "y_o": y_o.cpu(),
            "streams_sp": streams_sp.cpu(),
            "ihc_w": ihc_w.cpu(),
            "norm_w": norm_w.cpu(),
            "proj_w": proj_w.cpu(),
            "y_sp": y_sp.cpu(),
            "streams_c": streams_c.cpu(),
            "w_down": w_down.cpu(),
            "w_up": w_up.cpu(),
            "lm_w": lm_w.cpu(),
            "targets": targets.cpu(),
            "active": active.cpu(),
            "lp": lp.cpu(),
            "lse": lse.cpu(),
        },
        ref_path,
    )
    mp.spawn(
        _tp_sp_vocab_nccl_worker,
        args=(world_size, _find_free_port(), ref_path),
        nprocs=world_size,
        join=True,
    )
