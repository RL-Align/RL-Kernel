# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Ulysses CP exchanges bound to varlen sink attention (RFC #1114 row 20)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.cuda.model_specific.magi2.varlen_sink_attention import (
    BACKEND_ID as ATTN_BACKEND_ID,
)
from rl_engine.backends.cuda.model_specific.magi2.varlen_sink_attention import (
    varlen_sink_attention_with_metadata,
)
from rl_engine.models.magi2.ulysses_cp_exchange import (
    BACKEND_ID,
    CONTRACT,
    EXCHANGE_KIND,
    gather_valid_from_cp_ranks,
    magi2_ulysses_cp_attention,
    shard_tensor_for_cp_rank,
    ulysses_forward_all_to_all,
)
from rl_engine.models.magi2.ulysses_plan import (
    TokenKind,
    UlyssesPlanError,
    build_ulysses_plan_from_offsets,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_ragged_plan(
    seqlens: list[int],
    *,
    layout_pad: int,
    cp_size: int,
    num_heads: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    rank_order: tuple[int, ...] | None = None,
):
    cu = [0]
    for length in seqlens:
        cu.append(cu[-1] + length)
    total_valid = cu[-1]
    cu_t = torch.tensor(cu, dtype=torch.int32)
    mm_t = torch.tensor([i % 3 for i in range(total_valid)], dtype=torch.int32)
    return build_ulysses_plan_from_offsets(
        cu_t,
        mm_t,
        cp_size=cp_size,
        total_tokens=total_valid + layout_pad,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rank_order=rank_order,
    )


def _cp_worker(
    rank: int,
    world_size: int,
    port: int,
    seqlens: list[int],
    layout_pad: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rank_order: tuple[int, ...] | None,
    use_sink: bool,
    causal: bool,
    softcap: float,
    dtype: torch.dtype,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        plan = _make_ragged_plan(
            seqlens,
            layout_pad=layout_pad,
            cp_size=world_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rank_order=rank_order,
        )
        # Generate identical full reference inputs on every rank via fixed CPU seed.
        gen = torch.Generator(device="cpu").manual_seed(20261228)
        total_valid = plan.total_valid_tokens
        q_full = (
            torch.randn((total_valid, num_heads, head_dim), generator=gen, dtype=dtype) * 0.5
        ).to(device)
        k_full = (
            torch.randn((total_valid, num_kv_heads, head_dim), generator=gen, dtype=dtype) * 0.5
        ).to(device)
        v_full = (
            torch.randn((total_valid, num_kv_heads, head_dim), generator=gen, dtype=dtype) * 0.5
        ).to(device)
        sink_full = (
            (torch.randn((1, num_heads), generator=gen, dtype=torch.float32) * 1.1).to(device)
            if use_sink
            else None
        )
        grad_out_full = (
            torch.randn((total_valid, num_heads, head_dim), generator=gen, dtype=dtype) * 0.5
        ).to(device)

        # Shard inputs with nonzero garbage in LAYOUT_PAD / CP_PAD rows to prove zero leakage.
        q_local = (
            shard_tensor_for_cp_rank(q_full, plan, rank, pad_fill_value=13.5)
            .detach()
            .clone()
            .requires_grad_(True)
        )
        k_local = (
            shard_tensor_for_cp_rank(k_full, plan, rank, pad_fill_value=-9.25)
            .detach()
            .clone()
            .requires_grad_(True)
        )
        v_local = (
            shard_tensor_for_cp_rank(v_full, plan, rank, pad_fill_value=7.75)
            .detach()
            .clone()
            .requires_grad_(True)
        )
        sink_param = (
            sink_full.detach().clone().requires_grad_(True) if sink_full is not None else None
        )
        grad_out_local = shard_tensor_for_cp_rank(grad_out_full, plan, rank, pad_fill_value=-19.0)

        res = magi2_ulysses_cp_attention(
            q_local,
            k_local,
            v_local,
            plan,
            sink=sink_param,
            softcap=softcap,
            causal=causal,
        )
        prov = res.provenance
        assert prov.contract == CONTRACT
        assert prov.backend_id == BACKEND_ID
        assert prov.actual_exchange_kind == EXCHANGE_KIND
        assert prov.actual_rank_order == plan.rank_order
        assert prov.plan_rank_order == plan.rank_order
        assert prov.cp_size == world_size
        assert prov.cp_rank == rank
        assert prov.num_valid_tokens == plan.total_valid_tokens
        assert prov.num_layout_pad_tokens == plan.layout_pad_tokens
        assert prov.num_cp_pad_tokens == plan.cp_pad_tokens
        assert prov.attention_backend_id == ATTN_BACKEND_ID

        # Pad rows in out_local must be strictly zero even though inputs had nonzero pad garbage.
        info = plan.rank_assignment(rank)
        pad_mask = (info.local_token_kinds != int(TokenKind.VALID)).to(device=device)
        if bool(pad_mask.any().item()):
            assert torch.all(res.out_local[pad_mask] == 0)

        res.out_local.backward(grad_out_local)

        # Pad rows in dq/dk/dv must be strictly zero even with nonzero grad_out on pad rows.
        assert q_local.grad is not None and k_local.grad is not None and v_local.grad is not None
        if bool(pad_mask.any().item()):
            assert torch.all(q_local.grad[pad_mask] == 0)
            assert torch.all(k_local.grad[pad_mask] == 0)
            assert torch.all(v_local.grad[pad_mask] == 0)

        # Gather valid rows across CP ranks in canonical plan.rank_order.
        out_gathered = gather_valid_from_cp_ranks(res.out_local.detach(), plan)
        dq_gathered = gather_valid_from_cp_ranks(q_local.grad.detach(), plan)
        dk_gathered = gather_valid_from_cp_ranks(k_local.grad.detach(), plan)
        dv_gathered = gather_valid_from_cp_ranks(v_local.grad.detach(), plan)

        # Gather LSE in canonical head order (head_local shape is (local_H, T_valid)).
        lse_gathered_list = [torch.empty_like(res.lse_head_local) for _ in range(world_size)]
        dist.all_gather(lse_gathered_list, res.lse_head_local.detach().contiguous())
        lse_gathered = torch.cat(
            [lse_gathered_list[r] for r in plan.rank_order], dim=0
        ).contiguous()

        dsink_gathered = None
        if sink_param is not None:
            dsink_local = sink_param.grad[:, info.head_start : info.head_end].contiguous()
            dsink_list = [torch.empty_like(dsink_local) for _ in range(world_size)]
            dist.all_gather(dsink_list, dsink_local)
            dsink_gathered = torch.cat([dsink_list[r] for r in plan.rank_order], dim=1).contiguous()

        # Negative control 1: passing a mismatched rank_order must raise UlyssesPlanError.
        if world_size >= 2:
            wrong_order = tuple(reversed(plan.rank_order))
            with pytest.raises(UlyssesPlanError, match="does not match plan.rank_order"):
                magi2_ulysses_cp_attention(
                    q_local.detach(),
                    k_local.detach(),
                    v_local.detach(),
                    plan,
                    sink=sink_full,
                    rank_order=wrong_order,
                )

        if rank == 0:
            # One-device strict Row 13 reference.
            q_ref = q_full.detach().clone().requires_grad_(True)
            k_ref = k_full.detach().clone().requires_grad_(True)
            v_ref = v_full.detach().clone().requires_grad_(True)
            s_ref = (
                sink_full.detach().clone().requires_grad_(True) if sink_full is not None else None
            )
            cu_ref = plan.attention_cu_seqlens.to(device=device, dtype=torch.int32)
            ref_res = varlen_sink_attention_with_metadata(
                q_ref,
                k_ref,
                v_ref,
                cu_ref,
                cu_ref,
                sink=s_ref,
                softcap=softcap,
                causal=causal,
            )
            ref_res.out.backward(grad_out_full)

            # Bitwise equality across output, LSE, and all gradients.
            out_eq = bool(torch.equal(out_gathered, ref_res.out))
            lse_eq = bool(torch.equal(lse_gathered, ref_res.lse))
            dq_eq = bool(torch.equal(dq_gathered, q_ref.grad))
            dk_eq = bool(torch.equal(dk_gathered, k_ref.grad))
            dv_eq = bool(torch.equal(dv_gathered, v_ref.grad))
            ds_eq = (
                bool(torch.equal(dsink_gathered, s_ref.grad))
                if s_ref is not None and dsink_gathered is not None
                else True
            )

            # Negative control 2: injecting nonzero pad tokens into attention (not slicing
            # [:total_valid_tokens]) must measurably change output when pad > 0.
            pad_neg_ok = True
            if plan.cp_padded_tokens > plan.total_valid_tokens:
                q_all_pad = torch.cat(
                    [
                        q_full,
                        torch.full(
                            (plan.cp_padded_tokens - plan.total_valid_tokens, num_heads, head_dim),
                            5.0,
                            dtype=dtype,
                            device=device,
                        ),
                    ],
                    dim=0,
                )
                k_all_pad = torch.cat(
                    [
                        k_full,
                        torch.full(
                            (
                                plan.cp_padded_tokens - plan.total_valid_tokens,
                                num_kv_heads,
                                head_dim,
                            ),
                            5.0,
                            dtype=dtype,
                            device=device,
                        ),
                    ],
                    dim=0,
                )
                v_all_pad = torch.cat(
                    [
                        v_full,
                        torch.full(
                            (
                                plan.cp_padded_tokens - plan.total_valid_tokens,
                                num_kv_heads,
                                head_dim,
                            ),
                            5.0,
                            dtype=dtype,
                            device=device,
                        ),
                    ],
                    dim=0,
                )
                cu_ext = cu_ref.clone()
                cu_ext[-1] = plan.cp_padded_tokens
                if not causal:
                    ext_res = varlen_sink_attention_with_metadata(
                        q_all_pad,
                        k_all_pad,
                        v_all_pad,
                        cu_ext,
                        cu_ext,
                        sink=sink_full,
                        softcap=softcap,
                        causal=False,
                    )
                    pad_neg_ok = not bool(torch.equal(ext_res.out[:total_valid], ref_res.out))
                else:
                    # With causal masking, future pad rows do not alter valid forward outputs,
                    # but they DO attend back to valid K/V rows and corrupt dV if unsliced.
                    pad_len = plan.cp_padded_tokens - plan.total_valid_tokens
                    q_ext_g = (
                        torch.cat(
                            [
                                q_full,
                                torch.zeros(
                                    (pad_len, num_heads, head_dim), dtype=dtype, device=device
                                ),
                            ],
                            dim=0,
                        )
                        .detach()
                        .clone()
                        .requires_grad_(True)
                    )
                    k_ext_g = (
                        torch.cat(
                            [
                                k_full,
                                torch.zeros(
                                    (pad_len, num_kv_heads, head_dim), dtype=dtype, device=device
                                ),
                            ],
                            dim=0,
                        )
                        .detach()
                        .clone()
                        .requires_grad_(True)
                    )
                    v_ext_g = (
                        torch.cat(
                            [
                                v_full,
                                torch.zeros(
                                    (pad_len, num_kv_heads, head_dim), dtype=dtype, device=device
                                ),
                            ],
                            dim=0,
                        )
                        .detach()
                        .clone()
                        .requires_grad_(True)
                    )
                    ext_res = varlen_sink_attention_with_metadata(
                        q_ext_g,
                        k_ext_g,
                        v_ext_g,
                        cu_ext,
                        cu_ext,
                        sink=sink_full,
                        softcap=softcap,
                        causal=True,
                    )
                    go_ext = torch.cat(
                        [
                            grad_out_full,
                            torch.full(
                                (pad_len, num_heads, head_dim),
                                10.0,
                                dtype=dtype,
                                device=device,
                            ),
                        ],
                        dim=0,
                    )
                    ext_res.out.backward(go_ext)
                    pad_neg_ok = v_ext_g.grad is not None and not bool(
                        torch.equal(v_ext_g.grad[:total_valid], v_ref.grad)
                    )

            result_queue.put(
                {
                    "ok": out_eq and lse_eq and dq_eq and dk_eq and dv_eq and ds_eq and pad_neg_ok,
                    "out_eq": out_eq,
                    "lse_eq": lse_eq,
                    "dq_eq": dq_eq,
                    "dk_eq": dk_eq,
                    "dv_eq": dv_eq,
                    "ds_eq": ds_eq,
                    "pad_neg_ok": pad_neg_ok,
                    "rank_order": list(prov.actual_rank_order),
                    "pad_counts": [
                        prov.num_valid_tokens,
                        prov.num_layout_pad_tokens,
                        prov.num_cp_pad_tokens,
                    ],
                }
            )
    except BaseException as exc:  # pragma: no cover - surfaced to parent pytest process
        if rank == 0:
            result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        dist.barrier()
        dist.destroy_process_group()


def test_exchange_rejects_uninitialized_dist_and_bad_shapes() -> None:
    plan = _make_ragged_plan([17, 13], layout_pad=2, cp_size=2, num_heads=8, num_kv_heads=4)
    x = torch.zeros((plan.tokens_per_rank, 8, 128))
    if not dist.is_initialized():
        with pytest.raises(UlyssesPlanError, match="torch.distributed must be initialized"):
            ulysses_forward_all_to_all(x, plan)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 CUDA GPUs")
@pytest.mark.parametrize(
    ("seqlens", "layout_pad", "rank_order", "use_sink", "causal", "softcap"),
    [
        ([19, 11, 23], 2, None, True, False, 0.0),
        ([17, 13, 19], 3, (1, 0), True, False, 25.0),
        ([25, 9], 0, (1, 0), False, True, 0.0),
    ],
)
def test_ulysses_cp2_bitwise_matches_single_gpu_row13(
    seqlens: list[int],
    layout_pad: int,
    rank_order: tuple[int, ...] | None,
    use_sink: bool,
    causal: bool,
    softcap: float,
) -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    mp.spawn(
        _cp_worker,
        args=(
            2,
            port,
            seqlens,
            layout_pad,
            24,
            8,
            128,
            rank_order,
            use_sink,
            causal,
            softcap,
            torch.bfloat16,
            queue,
        ),
        nprocs=2,
        join=True,
    )
    report = queue.get(timeout=10)
    assert report.get("ok"), f"CP2 parity failed: {report}"


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs >= 4 CUDA GPUs")
@pytest.mark.parametrize(
    ("seqlens", "layout_pad", "rank_order", "use_sink", "causal", "softcap"),
    [
        # total_valid=53, layout_pad=2 -> layout_total=55, cp_padded=56 (both pad classes).
        ([19, 11, 23], 2, None, True, False, 0.0),
        # Non-default rank_order permutation with both padding classes and learnable sink.
        ([17, 13, 19], 1, (2, 0, 3, 1), True, False, 30.0),
        # Causal + sink=None + non-default rank_order.
        ([21, 15, 7], 2, (3, 1, 0, 2), False, True, 0.0),
    ],
)
def test_ulysses_cp4_bitwise_matches_single_gpu_row13(
    seqlens: list[int],
    layout_pad: int,
    rank_order: tuple[int, ...] | None,
    use_sink: bool,
    causal: bool,
    softcap: float,
) -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _find_free_port()
    mp.spawn(
        _cp_worker,
        args=(
            4,
            port,
            seqlens,
            layout_pad,
            24,
            8,
            128,
            rank_order,
            use_sink,
            causal,
            softcap,
            torch.bfloat16,
            queue,
        ),
        nprocs=4,
        join=True,
    )
    report = queue.get(timeout=10)
    assert report.get("ok"), f"CP4 parity failed: {report}"
