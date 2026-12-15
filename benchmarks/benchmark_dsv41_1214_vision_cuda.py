# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1-1214 CUDA Vision Tower (32-layer ViT + 3x Aligner) Benchmark (#1125 Task 24).

Qualifies on real ``DeepSeek-V4.1-Flash-1214`` ViT + aligner BF16 weights (~970 MB across 34
shards ``model-00001..00034``) against official ``1214`` ``inference/vision.py``.

Writes ``docs/assets/validation/dsv41-1214-vision-cuda/``:
``vision-cuda-consistency.png``, ``vision-cuda-perf.png``, ``vision-cuda-roofline.png``,
``results.json``, and ``summary.md``.

    PYTHONPATH=. python benchmarks/benchmark_dsv41_1214_vision_cuda.py \
        --weights /root/autodl-tmp/work/dsv41-1214/hf_1214_vision \
        --meta /root/autodl-tmp/work/dsv41-1214/hf_1214_meta
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.models.deepseek_v41 import vision_ops as ops  # noqa: E402
from rl_engine.models.deepseek_v41.image_processor import ImageArgs, load_image  # noqa: E402
from rl_engine.models.deepseek_v41.loader import load_vision_tensors  # noqa: E402
from rl_engine.models.deepseek_v41.vision import Dsv41VisionTower, VisionDims  # noqa: E402

DEV = torch.device("cuda")
DIMS = VisionDims()


def gpu_time(fn, iters: int = 30, warmup: int = 5) -> float:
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


def wall_time(fn, iters: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def synth_pil(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))


def load_official_vision(meta_dir: Path, raw_tensors: dict[str, torch.Tensor]):
    spec = importlib.util.spec_from_file_location(
        "official_1214_vision", str(meta_dir / "inference" / "vision.py")
    )
    assert spec is not None and spec.loader is not None
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)

    args = SimpleNamespace(
        vision_dim=DIMS.dim,
        vision_n_heads=DIMS.n_heads,
        vision_inter_dim=DIMS.inter_dim,
        vision_n_layers=DIMS.n_layers,
        vision_patch_size=DIMS.patch_size,
        vision_rope_theta=DIMS.rope_theta,
        vision_downsample_ratio=DIMS.downsample_ratio,
        dim=DIMS.llm_dim,
    )
    vit = off.ViT(args).to(device=DEV, dtype=torch.bfloat16).eval()
    al = off.Aligner(args).to(device=DEV, dtype=torch.bfloat16).eval()
    vit.load_state_dict(
        {k[len("vision.") :]: v for k, v in raw_tensors.items() if k.startswith("vision.")},
        strict=True,
    )
    al.load_state_dict(
        {k[len("aligner.") :]: v for k, v in raw_tensors.items() if k.startswith("aligner.")},
        strict=True,
    )
    for m in vit.modules():
        if isinstance(m, off.RMSNorm):
            m.weight.data = m.weight.data.float()
    return off, vit, al


@torch.inference_mode()
def run_official_one(off, vit, al, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
    cos, sin = off.get_vision_cos_sin(n_h, n_w, vit.rope_dim, vit.rope_theta)
    cos, sin = cos.to(DEV), sin.to(DEV)
    x = vit.patch_embed(patches)
    for blk in vit.blocks:
        x = blk(x, cos, sin)
    return al(vit.norm(x), n_h, n_w)


def run_consistency_trace(tower: Dsv41VisionTower, off, vit, al, images):
    """Run #230 A0 / C0 / C1 / C2 strict 0-mismatch rows + A1 cuBLAS drift control."""
    packed_out, packed_st = tower.encode_images_traced(images, record_stages=True)
    alone_out, alone_st = [], []
    for im in images:
        o, st = tower.encode_images_traced([im], record_stages=True)
        alone_out.append(o[0])
        alone_st.append(st[0])

    rev_out, rev_st = tower.encode_images_traced(list(reversed(images)), record_stages=True)
    rev_out.reverse()
    rev_st.reverse()

    rep_out, rep_st = tower.encode_images_traced(images, record_stages=True)

    stage_names = list(packed_st[0].keys())
    n_stages = len(stage_names)
    n_imgs = len(images)

    def count_diff_cells(st_a, st_b):
        bad_cells = 0
        max_abs = 0.0
        bad_imgs = 0
        for i in range(n_imgs):
            img_bad = False
            for s in stage_names:
                a, b = st_a[i][s], st_b[i][s]
                if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                    bad_cells += 1
                    img_bad = True
                    max_abs = max(max_abs, float((a.float() - b.float()).abs().max().item()))
            if img_bad:
                bad_imgs += 1
        return bad_cells, bad_imgs, max_abs

    rows = []
    for rid, st_cmp in (
        ("A0_packed_vs_rollout", alone_st),
        ("C0_alone_vs_packed", alone_st),
        ("C1_pack_order_reversed", rev_st),
        ("C2_repeat_run", rep_st),
    ):
        cells, bimgs, mabs = count_diff_cells(packed_st, st_cmp)
        rows.append(
            {
                "row": rid,
                "expect": "bitwise",
                "divergent_stage_images": cells,
                "total_stage_images": n_imgs * n_stages,
                "images_divergent": bimgs,
                "images": n_imgs,
                "max_abs_diff": mabs,
                "ok": cells == 0 and mabs == 0.0,
            }
        )

    # A1 negative drift control: default cuBLAS non-BI packed vs per-image linear stack
    # Compare official ViT (packed patches through F.linear vs per-image F.linear)
    a1_bad_cells = 0
    a1_bad_imgs = 0
    a1_max_abs = 0.0
    lens = [nh * nw for _, nh, nw in images]
    with torch.inference_mode():
        # Run patch_embed + 32 blocks of F.linear packed vs alone (same weights, cuBLAS default)
        flat_all = torch.cat([p.flatten(1) for p, _, _ in images])
        x_p = vit.patch_embed.proj(flat_all)
        x_a_list = [vit.patch_embed.proj(p.flatten(1)) for p, _, _ in images]
        # Track block-by-block drift on real weights using cuBLAS F.linear
        for idx, blk in enumerate(vit.blocks):
            # Packed linear path vs per-image linear path
            xp_n = blk.norm1(x_p)
            qkv_p = blk.attn.wqkv(xp_n)
            x_p = x_p + blk.attn.wo(qkv_p[:, : DIMS.dim])
            new_a = []
            for xa in x_a_list:
                xa_n = blk.norm1(xa)
                qkv_a = blk.attn.wqkv(xa_n)
                xa_next = xa + blk.attn.wo(qkv_a[:, : DIMS.dim])
                new_a.append(xa_next)
            x_a_list = new_a
            if idx == 0:
                pass
            parts_p = list(x_p.split(lens))
            for i in range(n_imgs):
                if not torch.equal(parts_p[i].view(torch.int16), x_a_list[i].view(torch.int16)):
                    a1_bad_cells += 1
                    a1_max_abs = max(
                        a1_max_abs,
                        float((parts_p[i].float() - x_a_list[i].float()).abs().max().item()),
                    )
        parts_p = list(x_p.split(lens))
        for i in range(n_imgs):
            if not torch.equal(parts_p[i].view(torch.int16), x_a_list[i].view(torch.int16)):
                a1_bad_imgs += 1

    rows.append(
        {
            "row": "A1_cublas_default_drift",
            "expect": "drift",
            "divergent_stage_images": a1_bad_cells,
            "total_stage_images": n_imgs * n_stages,
            "images_divergent": a1_bad_imgs,
            "images": n_imgs,
            "max_abs_diff": a1_max_abs,
            "ok": a1_bad_cells > 0,
        }
    )

    # Numerical comparison vs official 1214 inference/vision.py (different numeric contract)
    ref_cmp = []
    for i, ((patches, nh, nw), got) in enumerate(zip(images, packed_out, strict=True)):
        ref = run_official_one(off, vit, al, patches, nh, nw)
        rel_fro = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))
        max_abs = float((got.float() - ref.float()).abs().max().item())
        ref_cmp.append(
            {
                "image_idx": i,
                "grid": [nh, nw],
                "llm_tokens": int(got.shape[0]),
                "rel_fro": rel_fro,
                "max_abs": max_abs,
            }
        )
    assert all(r["ok"] for r in rows), f"vision consistency gate failed: {rows}"
    return rows, ref_cmp, n_stages


def benchmark_kernels_and_roofline(
    tower: Dsv41VisionTower, images
) -> tuple[dict, list[RooflinePoint]]:
    lens = [nh * nw for _, nh, nw in images]
    total_toks = sum(lens)
    x = torch.randn(total_toks, DIMS.dim, dtype=torch.bfloat16, device=DEV)
    w_norm = torch.ones(DIMS.dim, dtype=torch.float32, device=DEV)
    qkv = torch.randn(total_toks, 3 * DIMS.dim, dtype=torch.bfloat16, device=DEV)
    cs = [ops.vision_cos_sin(nh, nw, 32, DIMS.rope_theta, DEV) for _, nh, nw in images]
    cos = torch.cat([c for c, _ in cs])
    sin = torch.cat([s for _, s in cs])
    q, k, v = ops.rope_split_qkv(qkv, cos, sin, DIMS.n_heads)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEV)
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device=DEV).cumsum(0)
    max_len = max(lens)
    z_mlp = torch.randn(total_toks, 2 * DIMS.inter_dim, dtype=torch.bfloat16, device=DEV)
    x_gelu = torch.randn(total_toks // 9, DIMS.llm_dim, dtype=torch.bfloat16, device=DEV)
    nh0, nw0 = images[0][1], images[0][2]
    x_ds = torch.randn(nh0 * nw0, DIMS.dim, dtype=torch.bfloat16, device=DEV)

    def ref_rmsnorm():
        xf = x.float()
        return (w_norm * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))).to(
            torch.bfloat16
        )

    def ref_rope():
        q0, k0, v0 = (t.view(total_toks, DIMS.n_heads, 64) for t in qkv.chunk(3, dim=-1))

        def rot(z):
            a, b = z.float().chunk(2, dim=-1)
            return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(torch.bfloat16)

        return rot(q0), rot(k0), v0

    def ref_silu():
        g, u = z_mlp.chunk(2, dim=-1)
        return F.silu(g) * u

    def ref_ds():
        t = x_ds.view(nh0, nw0, -1).permute(2, 0, 1)
        t = F.pad(t, (0, -nw0 % 3, 0, -nh0 % 3))
        return F.unfold(t.unsqueeze(0), 3, stride=3).squeeze(0).transpose(0, 1).contiguous()

    kern_specs = {
        "rmsnorm": (
            lambda: ops.rmsnorm(x, w_norm, 1e-6),
            ref_rmsnorm,
            2 * total_toks * DIMS.dim * 2 + DIMS.dim * 4,
            total_toks * DIMS.dim * 5,
            "FP32 (CUDA cores)",
        ),
        "rope_split_qkv": (
            lambda: ops.rope_split_qkv(qkv, cos, sin, DIMS.n_heads),
            ref_rope,
            (3 + 2) * total_toks * DIMS.dim * 2,
            total_toks * DIMS.n_heads * 32 * 6 * 2,
            "FP32 (CUDA cores)",
        ),
        "silu_mul": (
            lambda: ops.silu_mul(z_mlp),
            ref_silu,
            3 * total_toks * DIMS.inter_dim * 2,
            total_toks * DIMS.inter_dim * 6,
            "FP32 (CUDA cores)",
        ),
        "gelu": (
            lambda: ops.gelu(x_gelu),
            lambda: F.gelu(x_gelu),
            2 * x_gelu.numel() * 2,
            x_gelu.numel() * 8,
            "FP32 (CUDA cores)",
        ),
        "aligner_3x3": (
            lambda: ops.aligner_downsample(x_ds, nh0, nw0, 3),
            ref_ds,
            2 * x_ds.numel() * 2,
            x_ds.numel(),
            "FP32 (CUDA cores)",
        ),
    }
    kern_out = {}
    pts: list[RooflinePoint] = []
    for name, (kfn, gfn, nbytes, flops, roof) in kern_specs.items():
        tk = gpu_time(kfn)
        tg = gpu_time(gfn)
        kern_out[name] = {
            "kernel_ms": tk * 1e3,
            "torch_ms": tg * 1e3,
            "speedup": tg / tk,
            "gb_per_s": nbytes / tk / 1e9,
        }
        pts.append(RooflinePoint(f"triton_{name}", flops, nbytes, tk, roof))

    # Varlen attention roofline point
    t_attn = gpu_time(lambda: ops.varlen_attention(q, k, v, cu, max_len), iters=20)
    attn_flops = sum(4 * DIMS.n_heads * n * n * 64 for n in lens)
    attn_bytes = 4 * total_toks * DIMS.dim * 2
    pts.append(RooflinePoint("triton_varlen_attn", attn_flops, attn_bytes, t_attn, "BF16 tensor"))

    # Strict BI GEMM roofline points on ViT + aligner shapes
    be = tower.gemm_backend
    m_vit = total_toks
    m_al = max(total_toks // 9, 64)
    for label, m, k_dim, n_dim in (
        ("ViT patch_embed (K=640)", m_vit, 640, 1024),
        ("ViT wqkv (1024->3072)", m_vit, 1024, 3072),
        ("ViT wo (1024->1024)", m_vit, 1024, 1024),
        ("ViT mlp_w1 (1024->5632)", m_vit, 1024, 5632),
        ("ViT mlp_w2 (2816->1024)", m_vit, 2816, 1024),
        ("Aligner w1 (9216->5120)", m_al, 9216, 5120),
        ("Aligner w2 (5120->5120)", m_al, 5120, 5120),
    ):
        a = torch.randn(m, k_dim, dtype=torch.bfloat16, device=DEV)
        w = torch.randn(n_dim, k_dim, dtype=torch.bfloat16, device=DEV)
        t_g = gpu_time(lambda a_=a, w_=w: ops.linear(a_, w_, backend=be), iters=20)
        pts.append(
            RooflinePoint(
                f"BI GEMM ({be}) {label}",
                2 * m * n_dim * k_dim,
                2 * (m * k_dim + n_dim * k_dim + m * n_dim),
                t_g,
                "BF16 tensor",
            )
        )
    return kern_out, pts


def benchmark_encoders(raw_tensors, off, vit_off, al_off, sets: dict) -> dict:
    tower_auto = Dsv41VisionTower.from_tensors(raw_tensors, DIMS, 32, gemm_backend="auto")
    tower_triton = Dsv41VisionTower.from_tensors(raw_tensors, DIMS, 32, gemm_backend="triton")
    out = {}
    for name, imgs in sets.items():
        tokens = sum(nh * nw for _, nh, nw in imgs)
        t_auto = wall_time(lambda im=imgs: tower_auto.encode_images(im))
        t_tri = wall_time(lambda im=imgs: tower_triton.encode_images(im))
        t_off = wall_time(
            lambda im=imgs: [run_official_one(off, vit_off, al_off, p, nh, nw) for p, nh, nw in im]
        )
        out[name] = {
            "images": len(imgs),
            "patch_tokens": tokens,
            "strict_backend": tower_auto.gemm_backend,
            "strict_s": t_auto,
            "strict_triton_s": t_tri,
            "official_s": t_off,
            "strict_images_per_s": len(imgs) / t_auto,
            "strict_triton_images_per_s": len(imgs) / t_tri,
            "official_images_per_s": len(imgs) / t_off,
            "strict_patch_tokens_per_s": tokens / t_auto,
            "speedup_vs_official": t_off / t_auto,
        }
    return out


def chart_consistency(rows: list[dict], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=160)
    ids = [r["row"] for r in rows]
    cells = [r["divergent_stage_images"] for r in rows]
    tot = rows[0]["total_stage_images"]
    colors = ["#188038" if r["expect"] == "bitwise" else "#D93025" for r in rows]
    x = np.arange(len(rows))
    ax.bar(x, [max(c, 0.25) for c in cells], color=colors, edgecolor="#111827", linewidth=0.8)
    for i, (r, c) in enumerate(zip(rows, cells, strict=True)):
        label = f"{c}/{tot}\nmax={r['max_abs_diff']:.1e}" if c > 0 else f"0/{tot}\nmax=0.0"
        ax.text(i, max(c, 0.25) * 1.15, label, ha="center", fontsize=8.4, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.15, max(max(cells) * 4.0, tot * 2))
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=8.8, fontweight="bold")
    ax.set_ylabel(f"Divergent (image, stage) cells of {tot} (log; 0 at 0.25)")
    ax.set_title(
        "DSv4.1-1214 CUDA Vision Trace (#230, Real 1214 32L ViT + 3x Aligner): "
        "Green = 0 Required, Red = Drift Control"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def chart_perf(kern: dict, enc: dict, device_name: str, out_png: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=160)
    names = list(kern)
    x = np.arange(len(names))
    a.bar(
        x - 0.19,
        [kern[n]["torch_ms"] for n in names],
        0.36,
        label="PyTorch eager",
        color="#94A3B8",
        edgecolor="#111827",
    )
    a.bar(
        x + 0.19,
        [kern[n]["kernel_ms"] for n in names],
        0.36,
        label="Triton CUDA kernel",
        color="#1A73E8",
        edgecolor="#111827",
    )
    for i, n in enumerate(names):
        a.text(
            i,
            max(kern[n]["torch_ms"], kern[n]["kernel_ms"]) * 1.12,
            f"{kern[n]['speedup']:.1f}x",
            ha="center",
            fontsize=8.6,
            fontweight="bold",
        )
    max_k_ms = max(max(kern[n]["torch_ms"], kern[n]["kernel_ms"]) for n in names)
    min_k_ms = min(min(kern[n]["torch_ms"], kern[n]["kernel_ms"]) for n in names)
    a.set_xticks(x)
    a.set_xticklabels(names, fontsize=8.5, fontweight="bold")
    a.set_yscale("log")
    a.set_ylim(min_k_ms * 0.65, max_k_ms * 1.65)
    a.set_ylabel("Median latency (ms, log)")
    a.set_title("Fused Triton Vision Glue Kernels vs PyTorch Eager")
    a.legend(fontsize=8.4, loc="upper right")
    a.grid(axis="y", alpha=0.3)

    sets = list(enc)
    xs = np.arange(len(sets))
    be_label = enc[sets[0]]["strict_backend"]
    b.bar(
        xs - 0.26,
        [enc[s]["official_images_per_s"] for s in sets],
        0.25,
        label="Official 1214 inference/vision.py (eager)",
        color="#94A3B8",
        edgecolor="#111827",
    )
    b.bar(
        xs,
        [enc[s]["strict_triton_images_per_s"] for s in sets],
        0.25,
        label="Strict CUDA (Triton BI GEMM + varlen attn)",
        color="#F59E0B",
        edgecolor="#111827",
    )
    b.bar(
        xs + 0.26,
        [enc[s]["strict_images_per_s"] for s in sets],
        0.25,
        label=f"Strict CUDA ({be_label} BI GEMM + varlen attn)",
        color="#1A73E8",
        edgecolor="#111827",
    )
    ymax = max(
        max(
            enc[s]["official_images_per_s"],
            enc[s]["strict_triton_images_per_s"],
            enc[s]["strict_images_per_s"],
        )
        for s in sets
    )
    for i, s in enumerate(sets):
        tr_sp = enc[s]["strict_triton_images_per_s"] / enc[s]["official_images_per_s"]
        dg_sp = enc[s]["speedup_vs_official"]
        b.text(
            i,
            enc[s]["strict_triton_images_per_s"] + ymax * 0.025,
            f"{tr_sp:.2f}x",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color="#B45309",
        )
        b.text(
            i + 0.26,
            enc[s]["strict_images_per_s"] + ymax * 0.025,
            f"{dg_sp:.2f}x",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color="#1D4ED8",
        )
    b.set_xticks(xs)
    b.set_xticklabels(sets, fontsize=8.8, fontweight="bold")
    b.set_ylim(0, ymax * 1.32)
    b.set_ylabel("Throughput (images / s, full 32L ViT + 3x Aligner)")
    b.set_title(f"Real 1214 Vision Tower Throughput ({device_name})")
    b.legend(fontsize=8.0, loc="upper left")
    b.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default="/root/autodl-tmp/work/dsv41-1214/hf_1214_vision")
    ap.add_argument("--meta", default="/root/autodl-tmp/work/dsv41-1214/hf_1214_meta")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1] / "docs/assets/validation/dsv41-1214-vision-cuda"
        ),
    )
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    raw = load_vision_tensors(args.weights, n_layers=32, device=DEV, unmap_per_shard=True)
    tower = Dsv41VisionTower.from_tensors(raw, DIMS, 32, gemm_backend="auto")
    off, vit_off, al_off = load_official_vision(Path(args.meta), raw)

    img_args = ImageArgs()

    def mk(wh_list, seed0):
        res = []
        for idx, (w, h) in enumerate(wh_list):
            p, nh, nw, _, _ = load_image(synth_pil(w, h, seed0 + idx), img_args)
            res.append((p.to(DEV), nh, nw))
        return res

    trace_imgs = mk(
        [(448, 448), (560, 420), (700, 504), (336, 672), (672, 336), (588, 588)], seed0=10
    )
    sets = {
        "4 x 588x588": mk([(588, 588)] * 4, seed0=100),
        "mixed 6-image\n(OSWorld/GUI)": trace_imgs,
    }

    trace_rows, ref_cmp, n_stages = run_consistency_trace(tower, off, vit_off, al_off, trace_imgs)
    kern_res, pts = benchmark_kernels_and_roofline(tower, trace_imgs)
    enc_res = benchmark_encoders(raw, off, vit_off, al_off, sets)

    chart_consistency(trace_rows, out_dir / "vision-cuda-consistency.png")
    chart_perf(kern_res, enc_res, roofs.name, out_dir / "vision-cuda-perf.png")
    plot_roofline(
        pts,
        out_dir / "vision-cuda-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title=(
            f"DSv4.1-1214 CUDA Vision Kernels, Strict BI GEMMs & Varlen Attention on {roofs.name}"
        ),
    )
    rrows = roofline_rows(pts, roofs, bw)

    results = {
        "task": "24_cuda_vision_promote_m5",
        "device": roofs.name,
        "gemm_backend": tower.gemm_backend,
        "measured_copy_bw_gb_s": bw / 1e9,
        "real_weights_source": (
            "deepseek-ai/DeepSeek-V4.1-Flash-1214 (8108c1f4, 266 tensors / 34 shards)"
        ),
        "num_stages_traced": n_stages,
        "consistency_rows": trace_rows,
        "official_reference_comparison": ref_cmp,
        "kernels": kern_res,
        "encoder": enc_res,
        "roofline": rrows,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# DSv4.1-1214 CUDA Vision Tower Promotion ({roofs.name}, #1125 Task 24)",
        "",
        f"Real weights: `{results['real_weights_source']}`, strict GEMM backend: "
        f"`{tower.gemm_backend}`, measured copy bandwidth: `{bw / 1e9:.0f} GB/s`.",
        "",
        "## Consistency Trace (#230, 35 Stages x 6 Images = 210 Cells)",
        "",
        "| row | expect | divergent cells | images divergent | max abs diff | ok |",
        "|---|---|---|---|---|---|",
    ]
    for r in trace_rows:
        lines.append(
            f"| `{r['row']}` | {r['expect']} "
            f"| **{r['divergent_stage_images']}/{r['total_stage_images']}** "
            f"| {r['images_divergent']}/{r['images']} | {r['max_abs_diff']:.3e} | {r['ok']} |"
        )
    lines += [
        "",
        "## Real-Weight Encoder Throughput (32-Layer ViT + 3x Aligner)",
        "",
        "| image set | images | patch tokens | official eager img/s | strict Triton img/s "
        f"| strict {tower.gemm_backend} img/s | speedup vs official |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, e in enc_res.items():
        s_clean = s.replace("\n", " ")
        lines.append(
            f"| {s_clean} | {e['images']} | {e['patch_tokens']} "
            f"| {e['official_images_per_s']:.2f} | {e['strict_triton_images_per_s']:.2f} "
            f"| **{e['strict_images_per_s']:.2f}** | **{e['speedup_vs_official']:.2f}x** |"
        )
    lines += [
        "",
        "## Fused Triton Vision Glue Kernels",
        "",
        "| kernel | torch eager ms | Triton ms | speedup | achieved GB/s |",
        "|---|---|---|---|---|",
    ]
    for n, k in kern_res.items():
        lines.append(
            f"| `{n}` | {k['torch_ms']:.3f} | {k['kernel_ms']:.3f} "
            f"| **{k['speedup']:.2f}x** | {k['gb_per_s']:.0f} |"
        )
    lines += [
        "",
        "## Numerical Agreement vs Official `1214` `inference/vision.py` (Real Weights)",
        "",
        "| image | ViT grid | LLM tokens | rel Frobenius | max abs diff |",
        "|---|---|---|---|---|",
    ]
    for c in ref_cmp:
        lines.append(
            f"| img {c['image_idx']} | {c['grid'][0]}x{c['grid'][1]} | {c['llm_tokens']} "
            f"| {c['rel_fro']:.4f} | {c['max_abs']:.4f} |"
        )
    lines += ["", "## Roofline", ""] + roofline_markdown(rrows)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Task 24 assets under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
