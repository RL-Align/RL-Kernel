# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict attention: single-layer timing and cross-checks against flex / FA4.

Shapes are Inkling-2-Mini attention (Hq 24, Hkv 8, D 128, d_rel extent 1024), one
layer, sequences up to 6144 tokens.  ``flex`` is a copy of Miles TorchTitan
``relative_attention`` (``torch.compile(flex_attention)`` + document block mask);
``fa4`` is SGLang's FA4 (``sglang.kernels.ops.attention.flash_attention_v4``, the
``rel_bias`` path, forward only), used when importable.

    python benchmarks/inkling2_strict_attention_bench.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from functools import cache

import torch

from rl_engine.models.inkling2 import strict_attention as sa

HQ, HKV, D, E = 24, 8, 128, 1024


def timed(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def make_inputs(lengths, seed=0, qk_scale=2.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    total = sum(lengths)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    q = rnd(total, HQ, D, scale=qk_scale).bfloat16()
    k = rnd(total, HKV, D, scale=qk_scale).bfloat16()
    v = rnd(total, HKV, D).bfloat16()
    rel = rnd(total, HQ, E, scale=0.5).bfloat16()
    cu = torch.tensor(
        [0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device="cuda"
    )
    return q, k, v, rel, cu


# ---- Miles TorchTitan relative_attention (layers.py), verbatim semantics -------------


@cache
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=True)


def flex_block_mask(cu, window):
    from torch.nn.attention.flex_attention import create_block_mask

    lengths = (cu[1:] - cu[:-1]).tolist()
    positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    doc_ids = torch.cumsum((positions == 0).int(), dim=0) - 1

    def mask_mod(b, h, q_idx, kv_idx):
        keep = (q_idx >= kv_idx) & (doc_ids[q_idx] == doc_ids[kv_idx])
        if window is not None:
            keep = keep & (q_idx - kv_idx <= window)
        return keep

    n = doc_ids.shape[0]
    return create_block_mask(mask_mod, None, None, n, n, device="cuda")


def flex_relative_attention(q, k, v, rel, block_mask, scale):
    from torch.nn.attention.flex_attention import AuxRequest

    extent = rel.shape[-1]
    rel_hte = rel.permute(1, 0, 2).contiguous()

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        bias = rel_hte[h, q_idx, distance.clamp(0, extent - 1)]
        return torch.where(
            (distance >= 0) & (distance < extent), score + bias.to(score.dtype), score
        )

    out, aux = _compiled_flex()(
        q.permute(1, 0, 2).unsqueeze(0),
        k.permute(1, 0, 2).unsqueeze(0),
        v.permute(1, 0, 2).unsqueeze(0),
        score_mod=score_mod,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
    )
    return out[0].permute(1, 0, 2).float(), aux.lse[0].permute(1, 0)


def _fa4():
    try:
        from sglang.kernels.ops.attention import flash_attention_v4 as fa4
    except Exception:  # noqa: BLE001 - optional comparator
        return None
    return fa4


def diff(a, b):
    a, b = a.float(), b.float()
    return {"max_abs": (a - b).abs().max().item(), "rel_l2": ((a - b).norm() / b.norm()).item()}


def bench_training(lengths, is_local, results, fa4):
    window = sa.attention_window(is_local)
    scale = D**-0.5
    q, k, v, rel, cu = make_inputs(lengths)
    tag = f"{'local' if is_local else 'full'} {'+'.join(map(str, lengths))}"
    row = {"case": tag, "tokens": sum(lengths)}
    g_out = torch.randn(q.shape, device="cuda")
    g_lse = torch.randn(q.shape[:2], device="cuda")

    ours = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
    row["ours_fwd_ms"] = timed(
        lambda: sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
    )
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]

    def ours_fb():
        for t in leaves:
            t.grad = None
        o, lse = sa.strict_relative_attention(*leaves, cu, is_local=is_local)
        torch.autograd.backward((o, lse), (g_out, g_lse))

    row["ours_fwd_bwd_ms"] = timed(ours_fb)
    ours_grads = [t.grad.clone() for t in leaves]

    mask = flex_block_mask(cu, window)
    ref = flex_relative_attention(q, k, v, rel, mask, scale)
    row["flex_fwd_ms"] = timed(lambda: flex_relative_attention(q, k, v, rel, mask, scale))
    fleaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]

    def flex_fb():
        for t in fleaves:
            t.grad = None
        o, lse = flex_relative_attention(*fleaves, mask, scale)
        torch.autograd.backward((o, lse), (g_out, g_lse))

    row["flex_fwd_bwd_ms"] = timed(flex_fb)
    row["vs_flex_out"] = diff(ours[0], ref[0])
    row["vs_flex_lse"] = diff(ours[1], ref[1])
    row["vs_flex_grad"] = {
        n: diff(a, b.grad) for n, a, b in zip("q k v rel".split(), ours_grads, fleaves)
    }

    if fa4 is not None:
        max_len = max(lengths)
        out_buf = torch.empty(q.shape, dtype=torch.float32, device="cuda")

        def fa4_fwd():
            return fa4.flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                softmax_scale=scale,
                causal=True,
                window_size=(window, 0) if is_local else (-1, -1),
                rel_bias=rel,
                return_softmax_lse=True,
                out=out_buf,
                num_splits=1,
                pack_gqa=False,
            )

        try:
            res = fa4_fwd()
            out_fa, lse_fa = res if isinstance(res, tuple) else (res, None)
            row["fa4_fwd_ms"] = timed(fa4_fwd)
            row["vs_fa4_out"] = diff(ours[0], out_fa)
            if lse_fa is not None:
                lse_fa = lse_fa if lse_fa.shape == ours[1].shape else lse_fa.transpose(0, 1)
                row["vs_fa4_lse"] = diff(ours[1], lse_fa)
        except Exception as exc:  # noqa: BLE001
            row["fa4_error"] = repr(exc)[:300]
    results.append(row)
    print(json.dumps(row), flush=True)


def bench_decode(batch, ctx, is_local, results, fa4, page=128):
    window = sa.attention_window(is_local)
    lengths = [ctx] * batch
    q_all, k, v, rel_all, cu = make_inputs(lengths, seed=3)
    pages_per = (ctx + page - 1) // page
    perm = torch.randperm(batch * pages_per, device="cuda").int()
    table = perm.view(batch, pages_per)
    k_cache = torch.empty((batch * pages_per * page, HKV, D), dtype=k.dtype, device="cuda")
    v_cache = torch.empty_like(k_cache)
    for b in range(batch):
        for p in range(pages_per):
            dst = int(table[b, p]) * page
            n = min(page, ctx - p * page)
            k_cache[dst : dst + n] = k[b * ctx + p * page : b * ctx + p * page + n]
            v_cache[dst : dst + n] = v[b * ctx + p * page : b * ctx + p * page + n]
    last = cu[1:] - 1
    q, rel = q_all[last.long()], rel_all[last.long()]
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
    starts = torch.full((batch,), ctx - 1, dtype=torch.int32, device="cuda")
    tag = f"decode {'local' if is_local else 'full'} B{batch}x{ctx}"
    row = {"case": tag}

    def ours_dec(pack=None):
        return sa.strict_relative_attention_paged(
            q, k_cache, v_cache, rel, cu_q, starts, table, is_local=is_local, pack_gqa=pack
        )

    out = ours_dec()  # auto: GQA-packed for decode
    row["ours_fwd_ms"] = timed(ours_dec)
    unpacked = ours_dec(False)
    row["ours_unpacked_fwd_ms"] = timed(lambda: ours_dec(False))
    full = sa.strict_relative_attention(q_all, k, v, rel_all, cu, is_local=is_local)
    row["bitwise_vs_training"] = bool(
        torch.equal(out[0], full[0][last.long()])
        and torch.equal(out[1], full[1][last.long()])
        and torch.equal(unpacked[0], out[0])
        and torch.equal(unpacked[1], out[1])
    )
    if fa4 is not None:
        seqlens = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
        kc = k_cache.view(-1, page, HKV, D)
        vc = v_cache.view(-1, page, HKV, D)

        def fa4_dec():
            return fa4.flash_attn_with_kvcache(
                q,
                kc,
                vc,
                cache_seqlens=seqlens,
                page_table=table,
                cu_seqlens_q=cu_q,
                max_seqlen_q=1,
                softmax_scale=D**-0.5,
                causal=True,
                window_size=(window, 0) if is_local else (-1, -1),
                rel_bias=rel,
                return_softmax_lse=True,
                pack_gqa=False,
            )

        try:
            res = fa4_dec()
            out_fa = res[0] if isinstance(res, tuple) else res
            row["fa4_fwd_ms"] = timed(fa4_dec)
            row["vs_fa4_out"] = diff(out[0], out_fa)
        except Exception as exc:  # noqa: BLE001
            row["fa4_error"] = repr(exc)[:300]
    results.append(row)
    print(json.dumps(row), flush=True)


def bench_semantics(results, fa4):
    """Window / extent boundary check: a large bias at distance 1023 makes the key at
    the window edge (and, on full layers, the extent cut-off) dominate the result."""
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kern

    lengths = [2500, 1500]
    q, k, v, rel, cu = make_inputs(lengths, seed=5, qk_scale=0.5)
    rel[..., E - 1] = 8.0
    scale = D**-0.5
    for is_local in (True, False):
        window = sa.attention_window(is_local)
        ref = flex_relative_attention(q, k, v, rel, flex_block_mask(cu, window), scale)
        row = {"case": f"semantics {'local' if is_local else 'full'} bias[1023]=8"}
        for w in [window - 1, window, window + 1] if is_local else [None]:
            ours = kern.inkling2_attention_varlen(q, k, v, rel, cu, window=w)
            row[f"vs_flex_lse_window{w}"] = diff(ours[1], ref[1])["max_abs"]
            if fa4 is not None:
                out_fa, lse_fa = fa4.flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=max(lengths),
                    max_seqlen_k=max(lengths),
                    softmax_scale=scale,
                    causal=True,
                    window_size=(window, 0) if is_local else (-1, -1),
                    rel_bias=rel,
                    return_softmax_lse=True,
                    num_splits=1,
                    pack_gqa=False,
                )
                lse_fa = lse_fa if lse_fa.shape == ours[1].shape else lse_fa.transpose(0, 1)
                row[f"vs_fa4_lse_window{w}"] = diff(ours[1], lse_fa)["max_abs"]
        results.append(row)
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    fa4 = _fa4()
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "fa4": fa4 is not None,
                "gpu": torch.cuda.get_device_name(),
            }
        ),
        flush=True,
    )
    results = []
    bench_semantics(results, fa4)
    for lengths in ([6144], [6144, 4096, 2048, 1024]):
        for is_local in (True, False):
            bench_training(lengths, is_local, results, fa4)
    for is_local in (True, False):
        bench_decode(32, 6144, is_local, results, fa4)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
