# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 09 gate (``qk_rmsnorm_rope_identity``): fused Q/K norm + RoPE + identity.

Forward, bitwise against the eager golden chain
``apply_rotary(rms_norm(x, w), phases) + r_embed[...]`` (and, with ``--upstream``,
against the released ``RMSNorm`` modules + released ``apply_rotary``), for:

* Mini (``F.rms_norm`` fp32 weight) and Pro (bf16 weight after the cast) orders;
* video Q/K and history K + ``r_embed[0]``; reference Q/K + ``r_embed[id]``;
  audio Q/K (32 of 128 rotated, tail passes); Mini history K (normed, re-roped
  only); Pro history K (raw, re-normed); Editing Pro ``fused`` rotation; one-row
  ``low_precision`` segment tables; ``[B,H,T,D]`` layout.

Backward: bitwise run to run; ``dx`` invariant to batch size, token count and
head placement (permutation and TP-style head shards); ``dweight``/``d r_embed``
bitwise run to run; all gradients within ``--tol`` of an fp64 autograd reference
(the eager bf16 golden's own error is recorded next to ours).

usage: python benchmarks/vidu_s3/qk_rmsnorm_rope_identity_gate.py --out gate.json [--upstream DIR]
Runs on any CUDA GPU with Triton (no SM-specific path). Exit code 1 on any failure.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402
from _rope_gate_common import Report, import_released  # noqa: E402

from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables  # noqa: E402
from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope  # noqa: E402
from rl_engine.reference.vidu_s3 import ops as golden_ops  # noqa: E402
from rl_engine.reference.vidu_s3 import rope as golden  # noqa: E402

BF = torch.bfloat16
EPS = 1e-6


def golden_chain(x, w, phases, *, weight_in_fp32, normalize=True, embed=None, ids=None, **rot):
    n = golden_ops.rms_norm(x, w, eps=EPS, weight_in_fp32=weight_in_fp32) if normalize else x
    y = golden.apply_rotary(n, phases, **rot)
    if embed is None:
        return y
    e = embed[0] if ids is None else embed[ids]
    return y + (e.unsqueeze(1) if ids is not None and x.ndim == 3 else e)


def released_chain(
    rel, x, w, phases, *, weight_in_fp32, normalize=True, embed=None, ids=None, **rot
):
    if normalize:
        if weight_in_fp32:
            norm = rel.dense.RMSNorm(128, dtype=BF).to(x.device)
        else:
            norm = rel.moe.RMSNorm(128).to(x.device)
        with torch.no_grad():
            norm.weight.copy_(w)
        x = norm(x)
    y = rel.rope.apply_rotary(x, phases, **rot)
    if embed is None:
        return y
    e = embed[0] if ids is None else embed[ids]
    return y + (e.unsqueeze(1) if ids is not None and x.ndim == 3 else e)


def fp64_reference(x, w, phases, *, normalize, embed, ids):
    """Exact-arithmetic twin in fp64 for gradient accuracy (tables as given)."""
    x64 = x.detach().double().requires_grad_(True)
    w64 = w.detach().double().requires_grad_(True) if w is not None else None
    e64 = embed.detach().double().requires_grad_(True) if embed is not None else None
    n = x64
    if normalize:
        n = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + EPS) * w64
    cos, sin, widths = phases
    rot = sum(widths)
    starts, ws, cols = [], [], []
    a = 0
    for wd in widths:
        local = torch.arange(wd, device=x.device)
        starts.append(torch.full((wd,), a, device=x.device))
        ws.append(torch.full((wd,), wd, device=x.device))
        cols.append(a // 2 + local % (wd // 2))
        a += wd
    start_c, width_c, col_c = torch.cat(starts), torch.cat(ws), torch.cat(cols)
    ch = torch.arange(rot, device=x.device)
    first = (ch - start_c) < width_c // 2
    partner = torch.where(first, ch + width_c // 2, ch - width_c // 2)
    head = n[..., :rot]
    other = torch.where(first, -head[..., partner], head[..., partner])
    c = cos.double()[:, col_c]
    s = sin.double()[:, col_c]
    if x.ndim == 3:
        c, s = c[:, None, :], s[:, None, :]
    y = torch.cat((head * c + other * s, n[..., rot:]), dim=-1)
    if e64 is not None:
        e = e64[0] if ids is None else e64[ids]
        if ids is not None and x.ndim == 3:
            e = e.unsqueeze(1)
        y = y + e
    return y, x64, w64, e64


def make_case(dev, gen, *, tokens, heads, batch=None):
    shape = (tokens, heads, 128) if batch is None else (batch, heads, tokens, 128)
    x = (torch.randn(shape, generator=gen) * 3 + 0.5).to(BF).to(dev)
    w = (1 + 0.2 * torch.randn(128, generator=gen)).to(BF).to(dev)
    embed = (0.5 * torch.randn(8, 128, generator=gen)).to(BF).to(dev)
    return x, w, embed


def forward_checks(rep: Report, dev, released) -> None:
    gen = torch.Generator().manual_seed(1)
    for variant, wf32, mode in (("mini", True, "exp2"), ("pro", False, "exp")):
        video = tables.video_rotary(((3, 30, 52),), 16, 128, dev, mode=mode)
        hist = tables.video_rotary(((16, 30, 52),), 0, 128, dev, mode=mode)
        refs_grid = ((1, 30, 52), (1, 20, 36))
        refs = tables.video_rotary(refs_grid, 0, 128, dev, mode=mode, pinned=True)
        audio = tables.temporal_rotary(133, 25, 32, dev, mode=mode, interpolation=25 / 3)
        ids = torch.tensor(
            [i for i, g in enumerate(refs_grid, 1) for _ in range(g[1] * g[2])], device=dev
        )
        x, w, embed = make_case(dev, gen, tokens=video.cos.shape[0], heads=32)
        xh, _, _ = make_case(dev, gen, tokens=hist.cos.shape[0], heads=8)
        xr, _, _ = make_case(dev, gen, tokens=refs.cos.shape[0], heads=32)
        xa, _, _ = make_case(dev, gen, tokens=25, heads=32)
        xb, _, _ = make_case(dev, gen, tokens=3 * 16 * 16, heads=8, batch=2)
        vb = tables.video_rotary(((3, 16, 16),), 4, 128, dev, mode=mode)
        cases = (
            ("video_qk+r0", x, video, dict(embed=embed)),
            ("history_k+r0", xh, hist, dict(embed=embed)),
            ("reference_qk+rid", xr, refs, dict(embed=embed, ids=ids)),
            ("audio_qk", xa, audio, {}),
            ("history_k_normed_reroped+r0", xh, hist, dict(embed=embed, normalize=False)),
            ("video_qk.bhtd+r0", xb, vb, dict(embed=embed)),
            ("video_qk.no_add", x, video, {}),
        )
        for name, inp, ph, kw in cases:
            normalize = kw.get("normalize", True)
            ours = qk_norm_rope(
                inp,
                w,
                ph,
                weight_in_fp32=wf32,
                normalize=normalize,
                r_embed=kw.get("embed"),
                embed_ids=kw.get("ids"),
            )
            ref = golden_chain(inp, w, ph, weight_in_fp32=wf32, **kw)
            rep.bitwise(f"fwd[{variant},{name}]", ours, ref)
            if released is not None:
                rel = released_chain(released, inp, w, ph, weight_in_fp32=wf32, **kw)
                rep.bitwise(f"fwd[{variant},{name}].vs_released", ours, rel)
    # Editing Pro: pow tables, fused rotation, Pro cast order; segment low precision.
    edit = tables.video_rotary(((1, 30, 52),), 6, 128, dev, mode="pow")
    seg = tables.temporal_rotary(2, 1, 128, dev, mode="pow", dtype=BF)
    x, w, embed = make_case(dev, gen, tokens=edit.cos.shape[0], heads=32)
    for wf32 in (False, True):
        tag = "pro" if not wf32 else "mini"
        for name, ph, rot in (
            ("editing.fused", edit, {"fused": True}),
            ("segment.lowp", seg, {"low_precision": True}),
        ):
            ours = qk_norm_rope(x, w, ph, weight_in_fp32=wf32, **rot)
            ref = golden_chain(x, w, ph, weight_in_fp32=wf32, **rot)
            rep.bitwise(f"fwd[{tag},{name}]", ours, ref)
            if released is not None:
                rel = released_chain(released, x, w, ph, weight_in_fp32=wf32, **rot)
                rep.bitwise(f"fwd[{tag},{name}].vs_released", ours, rel)


def _grads(x, w, phases, embed, ids, g, *, wf32, normalize=True):
    xx = x.detach().clone().requires_grad_(True)
    ww = w.detach().clone().requires_grad_(True)
    ee = embed.detach().clone().requires_grad_(True)
    out = qk_norm_rope(
        xx, ww, phases, weight_in_fp32=wf32, normalize=normalize, r_embed=ee, embed_ids=ids
    )
    out.backward(g)
    return xx.grad, (ww.grad if normalize else None), ee.grad


def backward_checks(rep: Report, dev, tol: float) -> None:
    gen = torch.Generator().manual_seed(2)
    for variant, wf32, mode in (("mini", True, "exp2"), ("pro", False, "exp")):
        video = tables.video_rotary(((3, 24, 40),), 16, 128, dev, mode=mode)
        T = video.cos.shape[0]
        x, w, embed = make_case(dev, gen, tokens=T, heads=16)
        g = torch.randn(x.shape, generator=gen).to(BF).to(dev)
        refs_grid = ((1, 24, 40), (1, 12, 20))
        refs = tables.video_rotary(refs_grid, 0, 128, dev, mode=mode, pinned=True)
        ids = torch.tensor(
            [i for i, gg in enumerate(refs_grid, 1) for _ in range(gg[1] * gg[2])], device=dev
        )
        xr, _, _ = make_case(dev, gen, tokens=refs.cos.shape[0], heads=16)
        gr = torch.randn(xr.shape, generator=gen).to(BF).to(dev)
        audio = tables.temporal_rotary(0, 75, 32, dev, mode=mode, interpolation=25 / 3)
        xa, _, _ = make_case(dev, gen, tokens=75, heads=16)
        ga = torch.randn(xa.shape, generator=gen).to(BF).to(dev)
        for name, inp, ph, gg, ii, normalize in (
            ("video+r0", x, video, g, None, True),
            ("reference+rid", xr, refs, gr, ids, True),
            ("audio", xa, audio, ga, None, True),
            ("normed_reroped+r0", x, video, g, None, False),
        ):
            runs = [
                _grads(inp, w, ph, embed, ii, gg, wf32=wf32, normalize=normalize) for _ in range(3)
            ]
            same = all(
                all((a is None and b is None) or torch.equal(a, b) for a, b in zip(runs[0], r))
                for r in runs[1:]
            )
            rep.flag(f"bwd[{variant},{name}].run_to_run_bitwise", same)
            dx, dw, de = runs[0]
            y64, x64, w64, e64 = fp64_reference(
                inp, w if normalize else None, ph, normalize=normalize, embed=embed, ids=ii
            )
            y64.backward(gg.double())
            # Eager bf16 golden through autograd, for comparison.
            xe = inp.detach().clone().requires_grad_(True)
            we = w.detach().clone().requires_grad_(True)
            ee = embed.detach().clone().requires_grad_(True)
            golden_chain(
                xe, we, ph, weight_in_fp32=wf32, normalize=normalize, embed=ee, ids=ii
            ).backward(gg)

            def err(a, b):
                return float((a.double() - b.double()).abs().max() / b.double().abs().max())

            rep.close(
                f"bwd[{variant},{name}].dx_vs_fp64",
                dx,
                x64.grad,
                tol,
                golden_rel_err=err(xe.grad, x64.grad),
            )
            if normalize:
                rep.close(
                    f"bwd[{variant},{name}].dweight_vs_fp64",
                    dw,
                    w64.grad,
                    tol,
                    golden_rel_err=err(we.grad, w64.grad),
                )
            rep.close(
                f"bwd[{variant},{name}].dembed_vs_fp64",
                de,
                e64.grad,
                tol,
                golden_rel_err=err(ee.grad, e64.grad),
            )

        # Invariance of the row-local dx.
        dx_full = _grads(x, w, video, embed, None, g, wf32=wf32)[0]
        cut = 2 * 24 * 40 + 17  # token-count invariance: a prefix of tokens
        part = tables.RotaryPhases(video.cos[:cut], video.sin[:cut], video.widths)
        dx_cut = _grads(x[:cut], w, part, embed, None, g[:cut], wf32=wf32)[0]
        rep.flag(f"bwd[{variant}].dx_token_count_invariant", torch.equal(dx_cut, dx_full[:cut]))
        perm = torch.randperm(x.shape[1], generator=gen).to(dev)
        dx_perm = _grads(x[:, perm], w, video, embed, None, g[:, perm], wf32=wf32)[0]
        rep.flag(
            f"bwd[{variant}].dx_head_permutation_invariant", torch.equal(dx_perm, dx_full[:, perm])
        )
        shard = slice(4, 8)  # a TP rank's heads
        dx_shard = _grads(x[:, shard], w, video, embed, None, g[:, shard], wf32=wf32)[0]
        rep.flag(
            f"bwd[{variant}].dx_head_shard_invariant", torch.equal(dx_shard, dx_full[:, shard])
        )
        vb = tables.video_rotary(((3, 16, 16),), 4, 128, dev, mode=mode)
        xb, _, _ = make_case(dev, gen, tokens=vb.cos.shape[0], heads=8, batch=3)
        gb = torch.randn(xb.shape, generator=gen).to(BF).to(dev)
        dx_b = _grads(xb, w, vb, embed, None, gb, wf32=wf32)[0]
        alone = all(
            torch.equal(
                _grads(xb[i : i + 1], w, vb, embed, None, gb[i : i + 1], wf32=wf32)[0],
                dx_b[i : i + 1],
            )
            for i in range(3)
        )
        rep.flag(f"bwd[{variant}].dx_batch_invariant", alone)
        out_b = qk_norm_rope(xb, w, vb, weight_in_fp32=wf32, r_embed=embed)
        out_1 = torch.cat(
            [
                qk_norm_rope(xb[i : i + 1], w, vb, weight_in_fp32=wf32, r_embed=embed)
                for i in range(3)
            ]
        )
        rep.flag(f"fwd[{variant}].batch_invariant", torch.equal(out_b, out_1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--upstream", default=None, help="local shengshu-ai/Vidu-S3 clone (optional)")
    ap.add_argument("--tol", type=float, default=1e-2, help="max|err|/max|ref| vs fp64 autograd")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA is required")
        return 2
    dev = torch.device("cuda")
    released = import_released(args.upstream) if args.upstream else None
    rep = Report("rfc1015-row09-qk_rmsnorm_rope_identity")
    forward_checks(rep, dev, released)
    backward_checks(rep, dev, args.tol)
    ok = rep.write(
        args.out, released_compared=released is not None, arch_specific=False, tol=args.tol
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
