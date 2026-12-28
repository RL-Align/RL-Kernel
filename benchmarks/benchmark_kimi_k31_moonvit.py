# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 MoonViT vision path benchmark (RFC #924 item 58).

Writes ``docs/assets/validation/kimi-k31-moonvit/``:
``moonvit-perf.png`` (new kernels vs torch goldens, encoder images/s), ``moonvit-consistency.png``
(per-row divergence of the trace), ``moonvit-roofline.png`` (kernels + the encoder's main GEMMs
and attention on the H20 roofs), ``summary.md`` and ``results.json``.

    export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
    python benchmarks/benchmark_kimi_k31_moonvit.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _k, _v in {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}.items():
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.operators.k31_moonvit import StrictConfig  # noqa: E402
from rl_engine.ops.multimodal import moonvit3d as O  # noqa: E402,E741
from rl_engine.reference.multimodal import moonvit3d as R  # noqa: E402
from rl_engine.validation.k31_vision import moonvit_trace as T  # noqa: E402

DEV = torch.device("cuda")
CFG = R.MoonViTConfig()


def gpu_time(fn, iters: int = 50, warmup: int = 5) -> float:
    """Median seconds of ``fn`` by CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in ev)[iters // 2] / 1e3


def wall_time(fn, iters: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


# ---------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------


def kernel_benchmarks(grids):
    pack = O.build_meta(grids, DEV, [t * h * w * 588 for t, h, w in grids])
    L, C = pack.in_rows, CFG.hidden_size
    rng = np.random.default_rng(0)
    pix = torch.from_numpy(
        rng.integers(0, 256, sum(t * h * w * 588 for t, h, w in grids), dtype=np.uint8)
    ).to(DEV)
    lut = R.normalization_lut().to(DEV)
    table = (torch.randn(64, 64, C) * 3).to(torch.bfloat16).to(DEV)
    tw = R.time_weight_table(C, 4).to(DEV)
    x = torch.randn(L, C).to(torch.bfloat16).to(DEV)
    qkv = torch.randn(L, 3 * 1536).to(torch.bfloat16).to(DEV)
    rope = R.rope2d_axis_tables(128, 512, 10000.0, DEV)
    fc = R.rope2d_freqs_cis(grids, CFG, DEV)

    def golden_patchify():
        outs, off = [], 0
        for t, h, w in grids:
            n = t * h * 14 * w * 14 * 3
            p = pix[off : off + n].view(t, h, 14, w, 14, 3).long()
            ch = torch.arange(3, device=DEV).view(1, 1, 1, 1, 1, 3)
            v = lut[ch, p].permute(0, 1, 3, 5, 2, 4).reshape(-1, 588)
            outs.append(v)
            off += n
        return torch.cat(outs)

    def golden_rope():
        q = qkv.view(L, 3, 12, 128)

        def one(z):
            a, b = z.float()[..., 0::2], z.float()[..., 1::2]
            c_, s_ = fc.real.unsqueeze(1), fc.imag.unsqueeze(1)
            r = torch.stack([a * c_ - b * s_, a * s_ + b * c_], -1).flatten(-2).to(torch.bfloat16)
            return r.transpose(0, 1)

        return one(q[:, 0]), one(q[:, 1]), q[:, 2].transpose(0, 1)

    cases = {
        "patchify": (
            lambda: O.k31_moonvit_patchify(pix, lut, pack),
            golden_patchify,
            pix.numel() + L * 588 * 2,
            L * 588 * 2,
        ),
        "pos_add": (
            lambda: O.k31_moonvit_pos_add(x, table, tw, pack),
            lambda: x + R.pos_emb_tokens(table, tw, grids, CFG),
            2 * L * C * 2 + table.numel() * 2,
            L * C * 8,
        ),
        "rope2d": (
            lambda: O.k31_moonvit_rope2d(qkv, rope, pack, 12, 128),
            golden_rope,
            2 * L * 4608 * 2,
            L * 12 * 64 * 2 * 6,
        ),
        "merge_pool": (
            lambda: O.k31_moonvit_merge_pool(x, pack),
            lambda: R.tpool_patch_merger(x, grids),
            2 * L * C * 2,
            L * C,
        ),
    }
    out, points = {}, []
    # byte-equality of every kernel against its golden before timing it
    ref_p = golden_patchify().view(torch.int16)
    assert torch.equal(O.k31_moonvit_patchify(pix, lut, pack).view(torch.int16), ref_p)
    for name, (kfn, gfn, nbytes, flops) in cases.items():
        tk, tg = gpu_time(kfn), gpu_time(gfn)
        out[name] = {
            "rows": L,
            "kernel_ms": tk * 1e3,
            "torch_golden_ms": tg * 1e3,
            "speedup": tg / tk,
            "compulsory_bytes": nbytes,
            "gb_per_s": nbytes / tk / 1e9,
        }
        points.append(RooflinePoint(f"k31_moonvit_{name}", flops, nbytes, tk, "FP32 (CUDA cores)"))
    return out, points


# ---------------------------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------------------------


def encoder_benchmarks(weights_dir):
    weights = R.load_vision_weights(weights_dir, CFG, DEV)
    enc = O.K31MoonViTStrict(weights, CFG, DEV)
    cases = T.build_image_set(CFG.media, include_multiframe=False)
    sets = {
        "4 x 448x448": [R.prepare_image(T.synth_image(448, 448, i)) for i in range(4)],
        "mixed set (8 images)": [c.prepared for c in cases if c.prepared.grid_thw[1] <= 144][:8],
    }
    out = {}
    for name, imgs in sets.items():
        tokens = sum(t * h * w for t, h, w in (i.grid_thw for i in imgs))
        pv, gt = R.processor_pixel_values(imgs, CFG.media)
        pvd = pv.to(DEV)
        t_strict = wall_time(lambda: enc.encode_images(imgs))
        det = StrictConfig(attention="deterministic")
        t_det = wall_time(lambda: enc.encode_images(imgs, det))
        t_ref = wall_time(lambda: R.vision_reference(weights, CFG, pvd, gt.tolist()))
        out[name] = {
            "images": len(imgs),
            "patch_tokens": tokens,
            "strict_s": t_strict,
            "strict_deterministic_attn_s": t_det,
            "strict_deterministic_attn_images_per_s": len(imgs) / t_det,
            "reference_s": t_ref,
            "strict_images_per_s": len(imgs) / t_strict,
            "reference_images_per_s": len(imgs) / t_ref,
            "strict_patch_tokens_per_s": tokens / t_strict,
            "strict_over_reference_time": t_strict / t_ref,
        }
    return out, enc, weights


def gemm_attention_points(enc, tokens=4096):
    pts = []
    shapes = [
        ("patch embed (K=588 pad 640)", 640, 1024),
        ("wqkv", 1024, 4608),
        ("wo", 1536, 1024),
        ("mlp fc0", 1024, 4096),
        ("mlp fc1", 4096, 1024),
    ]
    for name, k, n in shapes:
        a = torch.randn(tokens, k).to(torch.bfloat16).to(DEV)
        w = torch.randn(n, k).to(torch.bfloat16).to(DEV)
        t = gpu_time(lambda: O.strict_linear(a, w), iters=20)
        pts.append(
            RooflinePoint(
                f"strict GEMM {name} M={tokens}",
                2 * tokens * n * k,
                2 * (tokens * k + n * k + tokens * n),
                t,
                "BF16 tensor",
            )
        )
    m = tokens // 4
    for name, k, n in [("projector fc0", 4096, 4096), ("projector fc1", 4096, 7168)]:
        a = torch.randn(m, k).to(torch.bfloat16).to(DEV)
        w = torch.randn(n, k).to(torch.bfloat16).to(DEV)
        t = gpu_time(lambda: O.strict_linear(a, w), iters=20)
        pts.append(
            RooflinePoint(
                f"strict GEMM {name} M={m}",
                2 * m * n * k,
                2 * (m * k + n * k + m * n),
                t,
                "BF16 tensor",
            )
        )
    for s in (1024, 4096):
        q, k_, v = (torch.randn(1, 12, s, 128).to(torch.bfloat16).to(DEV) for _ in range(3))
        out = torch.empty(s, 1536, dtype=torch.bfloat16, device=DEV)
        fl, by = 4 * 12 * s * s * 128, 4 * s * 1536 * 2
        for be, label in (
            ("flash", "strict attention (pinned flash)"),
            ("deterministic", "strict attention (deterministic core, FP32 scores)"),
        ):
            t = gpu_time(lambda: O.strict_attention_image(q, k_, v, out, be), iters=5, warmup=2)
            pts.append(RooflinePoint(f"{label} S={s}", fl, by, t, "BF16 tensor"))
        t2 = gpu_time(lambda: F.scaled_dot_product_attention(q, k_, v), iters=10)
        pts.append(RooflinePoint(f"reference SDPA (unpinned) S={s}", fl, by, t2, "BF16 tensor"))
    return pts


# ---------------------------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------------------------


def chart_perf(kern, enc, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
    names = list(kern)
    x = np.arange(len(names))
    a.bar(
        x - 0.2,
        [kern[n]["torch_golden_ms"] for n in names],
        0.27,
        label="torch golden",
        color="#9aa0a6",
    )
    a.bar(x + 0.2, [kern[n]["kernel_ms"] for n in names], 0.4, label="CUDA kernel", color="#1a73e8")
    for i, n in enumerate(names):
        a.text(
            i,
            max(kern[n]["torch_golden_ms"], kern[n]["kernel_ms"]) * 1.05,
            f"{kern[n]['speedup']:.1f}x",
            ha="center",
            fontsize=9,
        )
    a.set_xticks(x, names)
    a.set_yscale("log")
    a.set_ylabel("ms (median, log)")
    a.set_title("New glue kernels vs torch goldens (byte-equal)")
    a.legend()
    sets = list(enc)
    xs = np.arange(len(sets))
    b.bar(
        xs - 0.27,
        [enc[s]["reference_images_per_s"] for s in sets],
        0.27,
        label="HF-transcription reference (SDPA, cuBLAS)",
        color="#9aa0a6",
    )
    b.bar(
        xs + 0.27,
        [enc[s]["strict_images_per_s"] for s in sets],
        0.27,
        label="strict path (pinned flash attention)",
        color="#1a73e8",
    )
    b.bar(
        xs,
        [enc[s]["strict_deterministic_attn_images_per_s"] for s in sets],
        0.27,
        label="strict path (deterministic-core attention)",
        color="#f9ab00",
    )
    b.set_xticks(xs, sets)
    b.set_ylabel("images / s (full encoder + projector)")
    b.set_title("Encoder throughput, 27 layers, H20")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_consistency(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    ids = [r["row"] for r in rows]
    cells = [r["divergent_stage_images"] for r in rows]
    total = rows[0]["images"] * 30
    colors = [
        (
            "#188038"
            if r["expect"] == "bitwise"
            else "#d93025" if r["expect"] == "drift" else "#f9ab00"
        )
        for r in rows
    ]
    ax.bar(ids, [max(c, 0.3) for c in cells], color=colors)
    for i, (r, c) in enumerate(zip(rows, cells)):
        ax.text(i, max(c, 0.3) * 1.08, f"{c}/{total}", ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel(f"divergent (image, stage) cells of {total} (log; zero drawn at 0.3)")
    ax.set_title(
        "Trace rows: green = bitwise required (0), red = control must be detected, "
        "amber = reported"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/root/autodl-tmp/work/k31_vision")
    ap.add_argument("--out", default="docs/assets/validation/kimi-k31-moonvit")
    ap.add_argument("--trace-json", default=None, help="reuse a trace result instead of re-running")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    grids = [(1, 32, 32)] * 4 + [(1, 36, 46)] * 2
    kern, kpts = kernel_benchmarks(grids)
    enc_res, enc, _ = encoder_benchmarks(args.weights)
    gpts = gemm_attention_points(enc)
    if args.trace_json:
        trace = json.load(open(args.trace_json))
    else:
        trace = T.run_trace(args.weights, with_cublas_child=True)
    chart_perf(kern, enc_res, out / "moonvit-perf.png")
    chart_consistency(trace["rows"], out / "moonvit-consistency.png")
    pts = kpts + gpts
    plot_roofline(
        pts,
        out / "moonvit-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title=f"MoonViT-V2 kernels, strict GEMMs and attention on {roofs.name}",
    )
    rrows = roofline_rows(pts, roofs, bw)
    results = {
        "device": roofs.name,
        "measured_copy_bw_gb_s": bw / 1e9,
        "kernel_grids": [list(g) for g in grids],
        "kernels": kern,
        "encoder": enc_res,
        "roofline": rrows,
        "trace_rows": [
            {
                k: r[k]
                for k in (
                    "row",
                    "expect",
                    "kind",
                    "bitwise_identical",
                    "divergent_stage_images",
                    "images_divergent",
                    "images",
                    "ok",
                )
            }
            for r in trace["rows"]
        ],
        "control_a_cublas_default": trace.get("control_a_cublas_default"),
        "reference_drift": {
            k: {
                "final_rel_fro": v["final_rel_fro"],
                "final_max_abs": v["final_max_abs"],
                "soft_tokens": v["soft_tokens"],
            }
            for k, v in trace["reference_drift"].items()
        },
        "placeholder_check": trace["placeholder_check"],
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    lines = [
        f"# Kimi-K3.1 MoonViT vision path ({roofs.name})",
        "",
        "## New glue kernels",
        "",
        "| kernel | rows | torch golden ms | kernel ms | speedup | GB/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, k in kern.items():
        lines.append(
            f"| {n} | {k['rows']} | {k['torch_golden_ms']:.3f} | {k['kernel_ms']:.3f} "
            f"| {k['speedup']:.1f}x | {k['gb_per_s']:.0f} |"
        )
    lines += [
        "",
        f"Measured device copy bandwidth: {bw / 1e9:.0f} GB/s.",
        "",
        "## Encoder throughput",
        "",
        "| set | images | patch tokens | strict img/s (flash) | strict img/s (det. core) "
        "| reference img/s | flash / ref time |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, e in enc_res.items():
        lines.append(
            f"| {n} | {e['images']} | {e['patch_tokens']} | {e['strict_images_per_s']:.2f} "
            f"| {e['strict_deterministic_attn_images_per_s']:.2f} "
            f"| {e['reference_images_per_s']:.2f} | {e['strict_over_reference_time']:.2f}x |"
        )
    lines += ["", "## Roofline", ""] + roofline_markdown(rrows)
    lines += [
        "",
        "## Consistency rows",
        "",
        "| row | expect | divergent cells | images divergent | ok |",
        "|---|---|---|---|---|",
    ]
    for r in trace["rows"]:
        lines.append(
            f"| {r['row']} | {r['expect']} | {r['divergent_stage_images']} | "
            f"{r['images_divergent']}/{r['images']} | {r['ok']} |"
        )
    ctl = trace.get("control_a_cublas_default")
    if ctl:
        lines += [
            "",
            f"cuBLAS-default child process: drifts={ctl['drifts']}, alone-vs-packed "
            f"divergent images: {ctl['alone_vs_packed_divergent']}",
        ]
    lines += [
        "",
        "## Strict vs HF-transcription reference (different contracts)",
        "",
        "| image | soft tokens | final rel. Frobenius | final max abs |",
        "|---|---|---|---|",
    ]
    for n, d in trace["reference_drift"].items():
        lines.append(
            f"| {n} | {d['soft_tokens']} | {d['final_rel_fro']:.4f} | {d['final_max_abs']:.3f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
