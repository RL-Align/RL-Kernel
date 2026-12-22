# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 36 on CPU: strict MoE backward vs autograd, TP/EP vs TP1.

The strict backward fixes its own cast points (see ``moe_grad``), so it is
compared with torch autograd of the golden MoE by relative error. TP and EP
gradients are compared with TP1 over gloo; the bitwise claim is the GPU gate
(``benchmarks/distributed/vidu_s3_ws2_matrix.py``).
"""

from __future__ import annotations

import os
import socket
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.vidu_s3 import moe_grad
from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import preset
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import random_block_weights

LAYER = 1


def _cfg():
    return replace(
        preset("avatar-pro"),
        hidden_size=512,
        num_attention_heads=4,
        num_layers=4,
        ffn_hidden_size=256,
        condition_ffn_hidden_size=256,
        num_experts=16,
        expert_hidden_size=64,
        top_k=4,
    )


def _data(cfg, tokens=21, seed=3):
    w = random_block_weights(cfg, LAYER, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(tokens, cfg.hidden_size, generator=g).to(torch.bfloat16)
    g_out = torch.randn(tokens, cfg.hidden_size, generator=g).to(torch.bfloat16)
    return w, x, g_out


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def test_strict_backward_matches_autograd_of_the_golden_moe():
    cfg = _cfg()
    w, x, g_out = _data(cfg)
    sw = tp_block.shard_block_weights(cfg, w, LAYER, par.SINGLE)
    got = moe_grad.moe_tp_train(cfg, sw, x, g_out, x.shape[0], par.SINGLE)

    leaves = {
        "x": x.clone().requires_grad_(),
        "proj": w["x_mlp.router.proj.weight"].clone().requires_grad_(),
        "gate": w["x_mlp.router.gate.weight"].clone().requires_grad_(),
        "fc1": w["x_mlp.experts.linear_fc1.weight"].clone().requires_grad_(),
        "fc2": w["x_mlp.experts.linear_fc2.weight"].clone().requires_grad_(),
    }
    out, routing = ops.moe(
        leaves["x"],
        leaves["proj"],
        leaves["gate"],
        w["x_mlp.router.expert_bias"],
        leaves["fc1"],
        leaves["fc2"],
        cfg.top_k,
    )
    (out.float() * g_out.float()).sum().backward()
    assert torch.equal(routing.indices.sort(-1).values, got.routing.indices.sort(-1).values)
    torch.testing.assert_close(got.out.float(), out.float(), atol=3e-2, rtol=3e-2)
    pairs = {
        "x": got.grads.x,
        "proj": got.grads.proj,
        "gate": got.grads.gate,
        "fc1": got.grads.fc1,
        "fc2": got.grads.fc2,
    }
    for name, strict in pairs.items():
        ref = leaves[name].grad
        assert ref is not None
        assert _rel(strict, ref) < 1e-2, (name, _rel(strict, ref))


def test_strict_backward_is_deterministic():
    cfg = _cfg()
    w, x, g_out = _data(cfg)
    sw = tp_block.shard_block_weights(cfg, w, LAYER, par.SINGLE)
    a = moe_grad.moe_tp_train(cfg, sw, x, g_out, x.shape[0], par.SINGLE)
    b = moe_grad.moe_tp_train(cfg, sw, x, g_out, x.shape[0], par.SINGLE)
    for ga, gb in zip(a.grads, b.grads):
        assert torch.equal(ga, gb)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, failures) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        cfg = _cfg()
        w, x, g_out = _data(cfg)
        total = x.shape[0]
        ref = moe_grad.moe_tp_train(
            cfg,
            tp_block.shard_block_weights(cfg, w, LAYER, par.SINGLE),
            x,
            g_out,
            total,
            par.SINGLE,
        )
        tp = par.TPGroup(world, rank, dist.group.WORLD)
        cols = slice(rank * 64 // world, (rank + 1) * 64 // world)
        rows_hd = slice(rank * 512 // world, (rank + 1) * 512 // world)
        mine = par.split_sequence

        got = moe_grad.moe_tp_train(
            cfg,
            tp_block.shard_block_weights(cfg, w, LAYER, tp),
            mine(x, tp),
            mine(g_out, tp),
            total,
            tp,
        )
        checks = {
            "out": (got.out, mine(ref.out, tp)),
            "x": (got.grads.x, mine(ref.grads.x, tp)),
            "fc1": (got.grads.fc1, ref.grads.fc1[:, :, cols]),
            "fc2": (got.grads.fc2, ref.grads.fc2[:, cols]),
            "proj": (got.grads.proj, ref.grads.proj[rows_hd]),
            "gate": (got.grads.gate, ref.grads.gate[:, rows_hd]),
        }
        ep = tp_block.EPGroup(world, rank, dist.group.WORLD)
        owned = ep.owned(cfg.num_experts)
        got_ep = moe_grad.moe_ep_train(
            cfg,
            tp_block.shard_block_weights(cfg, w, LAYER, par.SINGLE, ep),
            mine(x, tp),
            mine(g_out, tp),
            total,
            ep,
        )
        checks.update(
            {
                "ep_out": (got_ep.out, mine(ref.out, tp)),
                "ep_x": (got_ep.grads.x, mine(ref.grads.x, tp)),
                "ep_fc1": (got_ep.grads.fc1, ref.grads.fc1[owned]),
                "ep_fc2": (got_ep.grads.fc2, ref.grads.fc2[owned]),
                "ep_proj": (got_ep.grads.proj, ref.grads.proj),
                "ep_gate": (got_ep.grads.gate, ref.grads.gate),
            }
        )
        for name, (a, b) in checks.items():
            torch.testing.assert_close(a, b, msg=name)
    except Exception as exc:  # pragma: no cover - reported by the parent
        failures.put(f"rank {rank}: {type(exc).__name__}: {exc}")
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_tp_and_ep_gradients_match_tp1_over_gloo(world):
    ctx = mp.get_context("spawn")
    failures = ctx.SimpleQueue()
    try:
        mp.spawn(_worker, args=(world, _free_port(), failures), nprocs=world, join=True)
    except Exception:
        msgs = []
        while not failures.empty():
            msgs.append(failures.get())
        raise AssertionError("\n".join(msgs) or "worker failed")
