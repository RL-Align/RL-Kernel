# SPDX-License-Identifier: Apache-2.0
"""The trainer's strict MLA block gives the same gradients at TP1 and TP2.

Runs the real ``_forward_mla`` in two gloo processes. The CUDA kernels are plain FP64 torch, and the
column / row linears follow Megatron: a column linear's input copy sums the gradient over TP, a row
linear reduces its output. A latent whose gradient is summed twice shows up as a factor of TP.
"""

from __future__ import annotations

import datetime
import os
import socket
import sys
from types import ModuleType, SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

TP, HEADS, T, HIDDEN, Q_LORA, KV_LORA, NOPE, EXTRA, V = 2, 4, 6, 10, 5, 7, 4, 3, 4


class _Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous().clone()
        dist.all_reduce(g, group=ctx.group)
        return g, None


class _Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        y = x.contiguous().clone()
        dist.all_reduce(y, group=group)
        return y

    @staticmethod
    def backward(ctx, g):
        return g, None


def _copy(x, group=None):
    return x if group is None else _Copy.apply(x, group)


def _stub_modules() -> None:
    mappings = ModuleType("megatron.core.tensor_parallel.mappings")
    mappings.copy_to_tensor_model_parallel_region = _copy
    layers = ModuleType("miles_plugins.models.kimi_k3.layers")
    layers._linear = lambda module, x: module(x)
    for module in (mappings, layers):
        parts = module.__name__.split(".")
        for i in range(1, len(parts)):
            sys.modules.setdefault(".".join(parts[:i]), ModuleType(".".join(parts[:i])))
        sys.modules[module.__name__] = module


def _block(rank: int, tp: int, group):
    """The attention module of one TP rank; the same full weights at every TP size."""
    g = torch.Generator().manual_seed(0)
    heads = slice(rank * HEADS // tp, (rank + 1) * HEADS // tp)

    def w(rows, cols):
        return torch.randn(rows, cols, generator=g, dtype=torch.float64)

    def per_head(width, cols):
        return w(HEADS * width, cols).view(HEADS, width, cols)[heads].reshape(-1, cols)

    q_a, kv_a = w(Q_LORA, HIDDEN).requires_grad_(), w(KV_LORA + EXTRA, HIDDEN).requires_grad_()
    q_b, kv_b, gate = (
        per_head(NOPE + EXTRA, Q_LORA),
        per_head(NOPE + V, KV_LORA),
        per_head(V, HIDDEN),
    )
    o = w(HIDDEN, HEADS * V).view(HIDDEN, HEADS, V)[:, heads].reshape(HIDDEN, -1)
    norm = SimpleNamespace(weight=None)
    none = SimpleNamespace(weight=None, bias=None)
    return SimpleNamespace(
        cp_size=1, tp_group=group, local_num_heads=HEADS // tp, qk_nope_head_dim=NOPE,
        qk_extra_head_dim=EXTRA, v_head_dim=V, kv_lora_rank=KV_LORA, index_topk=T,
        indexer=SimpleNamespace(
            num_heads=1, head_dim=1, wq_b=none, wk=none, k_norm=none, weights_proj=none
        ),
        q_a_layernorm=norm, kv_a_layernorm=norm, q_a=q_a, kv_a=kv_a,
        q_a_proj=lambda x: x @ q_a.t(),
        kv_a_proj_with_mqa=lambda x: x @ kv_a.t(),
        q_b_proj=lambda x: _copy(x, group) @ q_b.t(),
        kv_b_proj=lambda x: _copy(x, group) @ kv_b.t(),
        g_proj=lambda x: _copy(x, group) @ gate.t(),
        o_proj=lambda x: x @ o.t() if group is None else _Reduce.apply(x @ o.t(), group),
    )  # fmt: skip


def _run(sf, attn):
    x = torch.randn(T, 1, HIDDEN, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    x.requires_grad_()
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q=torch.tensor([0, T]))
    out = sf.make_forward_mla(lambda *a, **k: None)(attn, x, packed)
    out.square().sum().backward()
    return {"out": out.detach(), "x": x.grad, "q_a": attn.q_a.grad, "kv_a": attn.kv_a.grad}


def _worker(rank: int, port: int) -> None:
    _stub_modules()
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full as sf

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=TP,
        timeout=datetime.timedelta(seconds=20),
    )  # fmt: skip

    def attend(q, k, v, idx, *, scale):
        s = torch.einsum("thd,shd->tsh", q, k) * scale
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        return torch.einsum("tsh,shd->thd", s.masked_fill(~mask[..., None], -1e30).softmax(1), v)

    sf._active, sf._visit = lambda op: True, lambda *a, **k: None
    sf.sm.canonical_rmsnorm = lambda x, *a: x / x.square().mean(-1, keepdim=True).sqrt()
    sf.sm.indexer_payload = lambda *a: (None,) * 4
    sf.sm.select_topk = lambda *a: torch.zeros(T, T, dtype=torch.int64)
    sf.sm.sparse_attention_autograd = attend
    sf.sm.mla_gated_output = lambda o, gp, d: (o * torch.sigmoid(gp).view(o.shape)).reshape(T, -1)

    ref, got = _run(sf, _block(0, 1, None)), _run(sf, _block(rank, TP, dist.group.WORLD))
    for name in ref:
        torch.testing.assert_close(got[name], ref[name], msg=lambda m, n=name: f"{n}: {m}")
    dist.destroy_process_group()


def test_strict_mla_gradients_do_not_depend_on_tp():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port,), nprocs=TP)
