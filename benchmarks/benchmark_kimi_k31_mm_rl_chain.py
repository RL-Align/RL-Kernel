# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 multimodal RL full chain (RFC #924 item 60): consistency, performance, roofline.

* consistency: the item-60 matrix (WS1 rows, ablations, update / DP rows, v0 -> v1 flow) on real
  checkpoint tensors plus a first-drift heatmap (stage x ablation);
* perf: per-stage times of one RL step (vision encode, prefill, decode, trainer forward, loss,
  backward, reduce, optimizer, sync), tokens/s, images/s, and the new CUDA loss kernel vs torch;
* roofline: the loss kernel against the H20 peaks.

Run from the repo root on the H20 (strict det-GEMM environment):
``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONPATH=. python
benchmarks/benchmark_kimi_k31_mm_rl_chain.py``. Output:
``docs/assets/validation/kimi-k31-mm-rl-chain/``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.diagnostics.k31_mm_rl import MM_ROWS, STAGES  # noqa: E402
from rl_engine.ops.loss.k31_mm_rl_loss import (  # noqa: E402
    k31_mm_rl_grpo_loss,
    k31_mm_rl_grpo_loss_reference,
)
from rl_engine.validation.k31_mm_rl.lora import GradStore  # noqa: E402
from rl_engine.validation.k31_mm_rl.matrix import Env  # noqa: E402
from rl_engine.validation.k31_mm_rl.run import run_all, strict_env_ok, verdicts  # noqa: E402

OUT = Path("docs/assets/validation/kimi-k31-mm-rl-chain")
OK, BAD, INFO = "#2a9d8f", "#d1495b", "#8d99ae"


def _time_cuda(fn, reps: int = 30, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    return statistics.median(ts)


def loss_kernel_ab(n_seq: int, rows_per_seq: int, seed: int = 0) -> dict:
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = n_seq * rows_per_seq
    logp = -torch.rand(t, device="cuda", generator=g) * 3
    old = logp + 0.05 * torch.randn(t, device="cuda", generator=g)
    lab = torch.randint(0, 1000, (t,), device="cuda", generator=g, dtype=torch.int32)
    lab[torch.rand(t, device="cuda", generator=g) < 0.3] = -100
    cu = torch.arange(0, t + 1, rows_per_seq, device="cuda", dtype=torch.int32)
    adv = torch.randn(n_seq, device="cuda", generator=g)
    k = k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    r = k31_mm_rl_grpo_loss_reference(logp, old, lab, cu, adv)
    equal = bool(
        torch.equal(k.loss.view(torch.int32), r.loss.view(torch.int32))
        and torch.equal(k.dlogp.view(torch.int32), r.dlogp.view(torch.int32))
    )
    tk = _time_cuda(lambda: k31_mm_rl_grpo_loss(logp, old, lab, cu, adv))
    tr = _time_cuda(lambda: k31_mm_rl_grpo_loss_reference(logp, old, lab, cu, adv))
    return {
        "sequences": n_seq, "rows": t, "kernel_s": tk, "torch_golden_s": tr,
        "speedup": tr / tk, "byte_equal": equal,
        "bytes": t * 16 + n_seq * 4, "flops": t * 20,
    }  # fmt: skip


def perf_chain(m, fix1, repeats: int) -> dict:
    """Warm per-stage timings of one RL step on the v1 fixture (no state change kept)."""
    rl = m.rl
    n = len(fix1.seqs)
    out: dict = {}
    n_images = sum(len(s.prompt.images) for s in fix1.seqs)
    runs = []
    for _ in range(repeats):
        keep = [list(s.gen) for s in fix1.seqs]
        run = rl.rollout(fix1.seqs, chunk=m.chunk)
        for s, g in zip(fix1.seqs, keep):
            s.gen = g
        runs.append(run)
    best = min(runs, key=lambda r: r.out.seconds)
    out["rollout"] = {
        "vision_encode_s": best.vision_seconds,
        "prefill_s": best.out.prefill_seconds,
        "decode_s": best.out.decode_seconds,
        "prefill_tokens": best.out.prefill_tokens,
        "decode_tokens": best.out.decode_tokens,
        "images": n_images,
    }
    snap_state = rl.state.snapshot()
    gps = []
    for _ in range(repeats):
        gs = GradStore()
        _, adv = rl.advantages(fix1.seqs, fix1.group)
        gp = rl.grad_pass(fix1.seqs, fix1.lay, adv, [list(range(n))], store=gs)
        gps.append(gp["timings"])
    out["trainer"] = {k: min(g[k] for g in gps) for k in gps[0]}
    out["trainer"]["tokens"] = int(fix1.lay.fx.total)
    gs = GradStore()
    _, adv = rl.advantages(fix1.seqs, fix1.group)
    rl.grad_pass(fix1.seqs, fix1.lay, adv, [list(range(n))], store=gs)
    res = rl.step(gs, n)
    out["update"] = res.timings
    rl.state.reset(snap_state)
    rl.set_trainer_adapters(rl.state.adapters())
    # kernel vs torch loss inside the real step
    _, adv = rl.advantages(fix1.seqs, fix1.group)
    lg = torch.randn(int(fix1.lay.fx.total), device=rl.dev).abs().neg()
    out["loss_real_layout"] = {
        "kernel_s": _time_cuda(lambda: rl.loss(fix1.lay, lg, adv, True)),
        "torch_s": _time_cuda(lambda: rl.loss(fix1.lay, lg, adv, False)),
    }
    return out


def chart_consistency(res, path: Path) -> None:
    rows, ver = res["rows"], verdicts(res["rows"])
    ids = [r.row_id for r in MM_ROWS if r.row_id in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.15, 1]})
    a1.set_xlim(0, 10)
    a1.set_ylim(0, len(ids))
    a1.invert_yaxis()
    a1.axis("off")
    a1.set_title("Consistency matrix (strict, fixed replay)")
    for i, rid in enumerate(ids):
        spec = next(r for r in MM_ROWS if r.row_id == rid)
        if spec.expect == "report":
            col, txt = INFO, "reported"
        elif spec.expect == "bitwise":
            col, txt = (OK, "bitwise 0") if ver[rid] else (BAD, "NOT 0")
        else:
            fd = rows[rid].get("first_drift") or {}
            col = OK if ver[rid] else BAD
            txt = f"drift @ {fd.get('stage')}/{fd.get('op')}"
        a1.add_patch(plt.Rectangle((0, i + 0.08), 1.2, 0.84, color=col))
        a1.text(0.6, i + 0.5, rid, ha="center", va="center", color="white", fontweight="bold")
        a1.text(1.35, i + 0.5, spec.label[:62], va="center", fontsize=8.5)
        a1.text(9.9, i + 0.5, txt, va="center", ha="right", fontsize=8.5)
    abl = [r for r in ("M1", "M2", "M3", "M4", "M5", "M6") if r in rows]
    mat = np.zeros((len(STAGES), len(abl)))
    ann = [["" for _ in abl] for _ in STAGES]
    for j, r in enumerate(abl):
        st = rows[r].get("stages", {})
        fd = rows[r].get("first_drift") or {}
        for i, s in enumerate(STAGES):
            keys = [k for k in st if k == s or k.startswith(s + "_")]
            bad = any(not st[k].get("bitwise_zero", True) for k in keys)
            mat[i, j] = 2 if fd.get("stage") == s else (1 if bad else 0)
            if fd.get("stage") == s:
                ann[i][j] = str(fd.get("op"))[:14]
    a2.imshow(mat, cmap=ListedColormap([OK, "#edae49", BAD]), vmin=0, vmax=2, aspect="auto")
    a2.set_xticks(range(len(abl)), abl)
    a2.set_yticks(range(len(STAGES)), STAGES)
    for i in range(len(STAGES)):
        for j in range(len(abl)):
            a2.text(j, i, ann[i][j], ha="center", va="center", fontsize=7, color="white")
    a2.set_title("First drift, stage x ablation (red = first, amber = downstream, green = clean)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_perf(perf, ab, path: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    r, t, u = perf["rollout"], perf["trainer"], perf["update"]
    stages = {
        "vision (rollout)": r["vision_encode_s"],
        "prefill": r["prefill_s"],
        "decode": r["decode_s"],
        "vision+merge (trainer)": t["vision_merge_s"], "trainer fwd": t["forward_s"],
        "loss": t["loss_s"], "backward": t["backward_s"], "reduce": u["reduce_s"],
        "AdamW": u["optimizer_s"],
    }  # fmt: skip
    axs[0].barh(list(stages), list(stages.values()), color="#00798c")
    axs[0].set_xscale("log")
    axs[0].invert_yaxis()
    axs[0].set_xlabel("seconds (warm, min of repeats)")
    axs[0].set_title("Per-stage time of one RL step")
    thr = {
        "prefill tok/s": r["prefill_tokens"] / r["prefill_s"],
        "decode tok/s": r["decode_tokens"] / r["decode_s"],
        "trainer fwd tok/s": t["tokens"] / t["forward_s"],
        "trainer fwd+bwd tok/s": t["tokens"] / (t["forward_s"] + t["backward_s"]),
        "rollout vision img/s": r["images"] / r["vision_encode_s"],
    }
    axs[1].barh(list(thr), list(thr.values()), color="#66a182")
    axs[1].set_xscale("log")
    axs[1].invert_yaxis()
    axs[1].set_title("Throughput")
    labels = [f"{a['rows'] // 1000}k rows" for a in ab]
    x = np.arange(len(ab))
    axs[2].bar(x - 0.2, [a["torch_golden_s"] * 1e6 for a in ab], 0.4, label="torch golden",
               color=INFO)  # fmt: skip
    axs[2].bar(x + 0.2, [a["kernel_s"] * 1e6 for a in ab], 0.4, label="CUDA kernel", color=OK)
    axs[2].set_xticks(x, labels)
    axs[2].set_yscale("log")
    axs[2].set_ylabel("us")
    axs[2].legend()
    axs[2].set_title("k31_mm_rl_grpo_loss: kernel vs torch (byte-equal)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if not strict_env_ok():
        raise SystemExit("set CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 first")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roofs = device_roofs()
    env = Env()
    res = run_all(env, log=lambda s: print(s, flush=True))
    m = res["matrix"]
    perf = perf_chain(m, m.fix_v1, args.repeats)
    ab = [loss_kernel_ab(8, 4096), loss_kernel_ab(64, 16384), loss_kernel_ab(256, 65536)]
    big = ab[-1]
    bw = measured_copy_bandwidth()
    pts = [RooflinePoint("k31_mm_rl_grpo_loss (CUDA)", big["flops"], big["bytes"], big["kernel_s"])]
    rrows = roofline_rows(pts, roofs, bw)
    ver = verdicts(res["rows"])

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, torch.Tensor):
            return o.tolist() if o.numel() < 64 else f"<tensor {tuple(o.shape)}>"
        if isinstance(o, (int, float, str, bool)) or o is None:
            return o
        return str(o)

    rows_json = clean({k: v for k, v in res["rows"].items()})
    doc = {
        "device": roofs.name, "sampling": res["sampling"], "verdicts": ver, "rows": rows_json,
        "perf": clean(perf), "loss_kernel_ab": ab, "roofline": rrows,
        "measured_copy_bandwidth_gb_s": bw / 1e9, "wall_seconds": res["seconds"],
        "emulation_note": "DP rows emulate 2 ranks on ONE GPU, no NCCL",
    }  # fmt: skip
    (out / "results.json").write_text(json.dumps(doc, indent=1))
    chart_consistency(res, out / "consistency.png")
    chart_perf(perf, ab, out / "perf.png")
    plot_roofline(pts, out / "roofline.png", roofs=roofs, measured_bw=bw,
                  title="k31_mm_rl_grpo_loss on " + roofs.name)  # fmt: skip
    lines = [
        "# Kimi-K3.1 multimodal RL full chain (item 60)", "",
        f"Device: {roofs.name}. Generated {time.strftime('%Y-%m-%d')}.", "",
        "## Consistency", "", "| row | expectation | result | first drift |", "|---|---|---|---|",
    ]  # fmt: skip
    for r in MM_ROWS:
        if r.row_id not in rows_json:
            continue
        v = rows_json[r.row_id]
        fd = v.get("first_drift") if isinstance(v, dict) else None
        lines.append(
            f"| {r.row_id} | {r.expect} | {'PASS' if ver.get(r.row_id) else 'FAIL'} | "
            f"{fd if fd else '-'} |"
        )
    lines += ["", "## Performance (warm)", "", "| stage | seconds |", "|---|---|"]
    for grp in ("rollout", "trainer", "update"):
        for k, v in doc["perf"][grp].items():
            lines.append(f"| {grp}.{k} | {v} |")
    tr, up, ro = doc["perf"]["trainer"], doc["perf"]["update"], doc["perf"]["rollout"]
    step = sum(v for k, v in tr.items() if k.endswith("_s")) + sum(up.values())
    step += ro["vision_encode_s"] + ro["prefill_s"] + ro["decode_s"]
    shares = {
        "rollout (vision+prefill+decode)": ro["vision_encode_s"] + ro["prefill_s"] + ro["decode_s"],
        "trainer vision+merge": tr["vision_merge_s"], "trainer forward": tr["forward_s"],
        "loss kernel": tr["loss_s"], "backward": tr["backward_s"],
        "reduce+AdamW": sum(up.values()),
    }  # fmt: skip
    lines += ["", f"One RL step: {step:.2f} s. Share of the step:", ""]
    lines += [f"* {k}: {100 * v / step:.1f}%" for k, v in shares.items()]
    lines += [
        "",
        "Bottleneck: the trainer backward (host launch bound: the DSA sparse-attention backward "
        "stand-in issues ~6e5 small kernels, see docs/contracts/mm_rl_full_chain.md); the loss "
        "kernel is a negligible share.",
    ]
    lines += [
        "",
        "## Loss kernel vs torch",
        "",
        "| rows | kernel us | torch us | speedup | byte-equal |",
        "|---|---|---|---|---|",
    ]
    for a in ab:
        lines.append(
            f"| {a['rows']} | {a['kernel_s'] * 1e6:.1f} | {a['torch_golden_s'] * 1e6:.1f} | "
            f"{a['speedup']:.1f}x | {a['byte_equal']} |"
        )
    lines += ["", "## Roofline", ""] + roofline_markdown(rrows)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
