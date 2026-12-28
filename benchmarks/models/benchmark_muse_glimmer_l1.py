# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer L1 strict layer vs native PyTorch: time per fusion group and per layer.

Real widths (hidden 6656, FFN 19968, 32 query / 2 KV heads of 128), random BF16 weights, one
sliding and one full layer. Each fusion group of ``rl_engine.models.muse_glimmer.model`` is
timed on the strict backend and against a native baseline (cuBLAS ``F.linear``, eager norms,
``F.silu``, SDPA / FlexAttention), for a prefill of ``--tokens`` and a decode step of
``--batch`` sequences at context ``--context``. The acceptance bound is strict <= 1.10x native
per group, per layer and end to end; the ratio column reports it. A native baseline is a
lower bound only when it is as fused as the engine's own kernels, so the engine-native run
on H100 remains the final reference.

Usage:
    python benchmarks/models/benchmark_muse_glimmer_l1.py --backend cuda --tokens 8192
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from rl_engine.models.muse_glimmer import gen2
from rl_engine.models.muse_glimmer import model as m
from rl_engine.models.muse_glimmer.paged import MuseKVPool
from rl_engine.models.muse_glimmer.workload import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    VARIANTS,
    load_manifest,
)

H, FFN, HQ, HK, D = 6656, 19968, 32, 2, 128


def _time(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / iters


def _layer(kind, index):
    g = torch.Generator(device="cuda").manual_seed(index)

    def w(*shape, scale=None):
        t = torch.randn(*shape, generator=g, device="cuda")
        return (t * (scale if scale is not None else shape[-1] ** -0.5)).bfloat16()

    norm = [w(H, scale=0.1) for _ in range(5)]
    projections = dict(
        q_proj=w(HQ * D, H),
        k_proj=w(HK * D, H),
        v_proj=w(HK * D, H),
        gate_proj=w(HQ * D, H),
        o_proj=w(H, HQ * D),
        mlp_gate_proj=w(FFN, H),
        mlp_up_proj=w(FFN, H),
        mlp_down_proj=w(H, FFN),
    )
    return m.MuseLayerWeights(
        index=index,
        kind=kind,
        input_layernorm=norm[0],
        post_attention_layernorm=norm[1],
        pre_feedforward_layernorm=norm[2],
        post_feedforward_layernorm=norm[3],
        next_input_layernorm=norm[4],
        # The layout the model loader gives them: the fused gen-2 ops read packed rows.
        **gen2.pack_layer(projections, gen2.active_ops()),
    )


def _rms(x, w, eps, offset=True):
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * ((1 + w.float()) if offset else w.float())).bfloat16()


def _sliding_prefill(n):
    """Native sliding-window prefill: compiled FlexAttention, else a masked SDPA."""
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError:
        flex_attention = None
    if flex_attention is not None:
        mask = create_block_mask(
            lambda b, h, qi, ki: (ki <= qi) & (qi - ki < 2048), None, None, n, n, device="cuda"
        )
        flex = torch.compile(flex_attention)
        return lambda q, k, v: flex(q, k, v, block_mask=mask, enable_gqa=True)
    i = torch.arange(n, device="cuda")
    dense = (i[None] <= i[:, None]) & (i[:, None] - i[None] < 2048)
    return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=dense, enable_gqa=True)


def _native_attention(kind, n, batch, context):
    """Contiguous-KV native attention of the same shape: prefill of ``n`` or ``batch``
    single-query decodes over ``context`` keys (2048 on sliding layers)."""
    if batch is None:
        q = torch.randn(1, HQ, n, D, device="cuda").bfloat16()
        k, v = (torch.randn(1, HK, n, D, device="cuda").bfloat16() for _ in range(2))
        if kind == SLIDING_ATTENTION and n > 2048:
            attend = _sliding_prefill(n)
            return lambda: attend(q, k, v)
        return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    keys = min(context, 2048) if kind == SLIDING_ATTENTION else context
    q = torch.randn(batch, HQ, 1, D, device="cuda").bfloat16()
    k, v = (torch.randn(batch, HK, keys, D, device="cuda").bfloat16() for _ in range(2))
    return lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def _groups(kernels, w_i, x, layout, kv, native_attention):
    u, residual = x.normed, x.residual
    q, k, v, gate = m.attention_inputs(w_i, u, layout.positions, kernels)
    attn = m.gated_attention(w_i.kind, q, k, v, gate, layout, kv, kernels)
    mid = m.project_add_norm(
        attn,
        w_i.o_proj,
        residual,
        w_i.post_attention_layernorm,
        w_i.pre_feedforward_layernorm,
        kernels,
    )
    act = m.gated_mlp(w_i, mid.normed, kernels)
    cfg = kernels.config
    strict = {
        "qkvg+F2": lambda: m.attention_inputs(w_i, u, layout.positions, kernels),
        "attention": lambda: m.gated_attention(w_i.kind, q, k, v, gate, layout, kv, kernels),
        "o+F1": lambda: m.project_add_norm(
            attn,
            w_i.o_proj,
            residual,
            w_i.post_attention_layernorm,
            w_i.pre_feedforward_layernorm,
            kernels,
        ),
        "gate/up+F5": lambda: m.gated_mlp(w_i, mid.normed, kernels),
        "down+F1": lambda: m.project_add_norm(
            act,
            w_i.mlp_down_proj,
            mid.residual,
            w_i.post_feedforward_layernorm,
            w_i.next_input_layernorm,
            kernels,
        ),
        "layer": lambda: m.decoder_layer(w_i, x, layout, m.TP1, kv, kernels=kernels),
    }

    def n_qkvg():
        return [F.linear(u, t) for t in (w_i.q_proj, w_i.k_proj, w_i.v_proj, w_i.gate_proj)]

    def n_close(y, wt, res, post, pre):
        r = (res.float() + _rms(F.linear(y, wt), post, cfg.post_eps).float()).bfloat16()
        return r, _rms(r, pre, cfg.rms_eps)

    native = {
        "qkvg+F2": n_qkvg,
        "attention": native_attention,
        "o+F1": lambda: n_close(
            attn, w_i.o_proj, residual, w_i.post_attention_layernorm, w_i.pre_feedforward_layernorm
        ),
        "gate/up+F5": lambda: F.silu(F.linear(mid.normed, w_i.mlp_gate_proj))
        * F.linear(mid.normed, w_i.mlp_up_proj),
        "down+F1": lambda: n_close(
            act,
            w_i.mlp_down_proj,
            mid.residual,
            w_i.post_feedforward_layernorm,
            w_i.next_input_layernorm,
        ),
    }
    native["layer"] = lambda: [native[g]() for g in list(native)[:5]]
    return strict, native


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cuda", choices=["cuda", "triton"])
    parser.add_argument("--variant", default="1.0", choices=sorted(VARIANTS))
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()
    text = load_manifest(variant=args.variant).text_config
    cfg = m.MuseConfig.from_text_config(text, args.variant, layers=4)
    kernels = m.MuseKernels.build(cfg, args.backend, device="cuda", rope_length=131072)
    print(f"{'phase':8} {'kind':8} {'group':11} {'strict ms':>10} {'native ms':>10} {'ratio':>6}")
    with torch.no_grad():
        for kind, index in ((SLIDING_ATTENTION, 0), (FULL_ATTENTION, 3)):
            w_i = _layer(kind, index)
            for phase in ("prefill", "decode"):
                if phase == "prefill":
                    lens = [args.tokens]
                    layout = m.MuseStepLayout.from_lens(lens, device="cuda")
                    kv_i, opened = None, None
                else:
                    pool = MuseKVPool(
                        [kind],
                        kv_heads=HK,
                        pages={kind: args.batch * (args.context // 16 + 2)},
                        device="cuda",
                    )
                    seqs = list(range(args.batch))
                    for b in seqs:
                        pool.add(b)
                    # Allocate the context without running it (zero KV), then one decode token.
                    pool.prepare(seqs, [args.context - 1] * args.batch)
                    layout, step = pool.prepare(seqs, [1] * args.batch)
                    opened = step.open(layout, backend=args.backend)
                    (kv_i,) = opened.__enter__()
                t = layout.num_tokens
                x0 = torch.randn(t, H, device="cuda").bfloat16()
                x = m.MuseHidden(x0, _rms(x0, w_i.input_layernorm, cfg.rms_eps))
                attention = _native_attention(
                    kind,
                    args.tokens,
                    None if phase == "prefill" else args.batch,
                    args.context,
                )
                strict, native = _groups(kernels, w_i, x, layout, kv_i, attention)
                for group in strict:
                    s, n = _time(strict[group]), _time(native[group])
                    print(f"{phase:8} {kind[:8]:8} {group:11} {s:10.3f} {n:10.3f} {s / n:6.2f}")
                if opened is not None:
                    opened.__exit__(None, None, None)


if __name__ == "__main__":
    main()
