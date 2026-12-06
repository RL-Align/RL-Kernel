# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts and the 93-layer stage-map report for Kimi-K3.1 PP (RFC #924 item 33).

``python ws2_k31_pp_plot.py --summary <cmp>/summary.json [<cmp2>/summary.json] --out <dir>``

Writes ``k31pp-consistency.png`` (every cell vs PP1, negative controls), ``k31pp-timing.png``
(train-phase wall time per cell), ``k31pp-wire.png`` (AttnRes state bytes per token on the
93-layer boundaries), ``k31pp-footprint.png`` (checkpoint GiB per stage, 93 layers) and
``full93_stage_maps.json`` (PP2/4/8 block-aligned and PP16 even-layer maps, validated against
the pinned config, with per-stage key counts and bytes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette (light mode): categorical slots 1-3, status good / critical, text, grid
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
GOOD, BAD, WARN = "#0aac23", "#dc3c3d", "#fbb315"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

EXPECT = {  # what a negative control must produce
    "ctl_wire_hidden": "refused",
    "ctl_wire_grad": "refused",
    "ctl_wire_dtype": "refused",
    "ctl_drop_state": "refused",
    "ctl_stage_hidden": "drift",
    "ctl_stage_grad": "drift",
}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _expected(ok: bool, expect: str | None) -> bool:
    """A normal cell must be bitwise; a drift control must differ; a refused one has no data."""
    if expect is None:
        return ok
    return not ok if expect == "drift" else True


def _cell_texts(r: dict[str, Any]) -> list[tuple[str, bool]]:
    """``(text, as_expected)`` per column for one cell."""
    name = r["name"]
    expect = EXPECT.get(name)
    refused = any(str(v).startswith("refused") for v in r["handoffs"].values())
    cols = []
    for ph in ("eval", "train", "post"):
        d = r[f"logp_{ph}"]
        if not d.get("tokens"):
            cols.append(("refused" if refused else "-", expect == "refused"))
            continue
        ok = d["mismatched"] == 0
        txt = f"{d['mismatched']}/{d['tokens']}"
        cols.append((txt, _expected(ok, expect)))
    g = r.get("lora_grads")
    if g:
        ok = g["unequal"] == 0
        cols.append((f"{g['unequal']} of {g['keys']} differ", _expected(ok, expect)))
    else:
        cols.append(("-", expect == "refused"))
    m = r.get("sync_manifest")
    if m:
        ok = bool(m.get("digests_equal_pp1")) and not m.get("wrong_owner") and not m.get("missing")
        cols.append(("= PP1" if ok else "differs", _expected(ok, expect)))
    else:
        cols.append(("-", expect == "refused"))
    if refused:
        why = next(v for v in r["handoffs"].values() if str(v).startswith("refused"))
        short = why.split(":")[1].strip() if ":" in why else why
        cols.append((f"refused ({short})", expect == "refused"))
    else:
        drift = r.get("first_drift_train") or r.get("first_drift_eval")
        txt = "agreed" if drift is None else f"agreed; drift @ {drift['node']} row {drift['row']}"
        cols.append((txt, expect != "refused"))
    return cols


def consistency_chart(rows: list[dict[str, Any]], path: Path) -> None:
    heads = ["eval logp\nmismatch", "train logp\nmismatch", "post-update\nlogp mismatch",
             "LoRA grads", "adapter sync\ndigests", "handoff digests"]  # fmt: skip
    n = len(rows)
    fig, ax = plt.subplots(figsize=(15, 0.42 * n + 1.4))
    ax.set_xlim(0, len(heads) + 2.2)
    ax.set_ylim(n, -1)
    ax.axis("off")
    ax.text(0, -0.6, "cell (PP, cuts)", fontsize=8, color=INK2, va="center")
    widths = [1, 1, 1, 1, 1, 1.8]
    xs = [2.2]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    for x, h in zip(xs, heads):
        ax.text(x + 0.05, -0.6, h, fontsize=7.5, color=INK2, va="center")
    for i, r in enumerate(rows):
        label = f"{r['name']}  (PP{r['pp']}, {r['cuts']})"
        ax.text(0, i, label, fontsize=7.5, color=INK, va="center")
        for x, w, (txt, ok) in zip(xs, widths, _cell_texts(r)):
            ax.add_patch(plt.Rectangle((x, i - 0.4), w - 0.06, 0.8, color=GOOD if ok else BAD,
                                       alpha=0.16, lw=0))  # fmt: skip
            icon = "✓" if ok else "✗"
            ax.text(x + 0.05, i, f"{icon} {txt}", fontsize=6.8, color=INK, va="center")
    ax.set_title(
        "Kimi-K3.1 13-layer fixture: every PP cell vs PP1 on B200 (✓ = as expected; "
        "controls are expected to be refused or localized)",
        fontsize=9, color=INK, loc="left",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def timing_chart(rows: list[dict[str, Any]], path: Path) -> None:
    rows = [r for r in rows if r.get("timing", {}).get("train") and not r["name"].startswith("ctl")]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
    names = [r["name"] for r in rows]
    vals = [r["timing"]["train"] for r in rows]
    ax.barh(names, vals, color=S1, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.1f} s", va="center", fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("train phase wall time, 4 passes x 3072 tokens (s)", fontsize=8, color=INK2)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title("Train phase (fwd + bwd) per cell; not a throughput claim (fixture, TP 1)",
                 fontsize=9, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def full93_report(out: Path) -> dict[str, Any]:
    from rl_engine.models.kimi_k31.config import KimiK31Config, load_release_config_dict
    from rl_engine.models.kimi_k31.pipeline_map import (
        plan_stages,
        stage_footprint_bytes,
        validate_stage_map,
    )
    from rl_engine.validation.k31_capacity_fixture.capacity import KimiK31Spec

    cfg = KimiK31Config.from_dict(load_release_config_dict())
    spec = KimiK31Spec()
    maps = {
        "pp2_block_aligned": plan_stages(93, 2),
        "pp4_block_aligned": plan_stages(93, 4),
        "pp8_block_aligned": plan_stages(93, 8),
        "pp16_even_layers": plan_stages(93, 16, policy="even_layers"),
    }
    report = {}
    for name, m in maps.items():
        rep = validate_stage_map(m, cfg)
        rep["footprint"] = stage_footprint_bytes(m, spec)
        rep["wire_bytes_per_token"] = [b.wire_bytes_per_token(spec.hidden_size)
                                       for b in m.boundaries()]  # fmt: skip
        report[name] = rep
    (out / "full93_stage_maps.json").write_text(json.dumps(report, indent=1))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    from rl_engine.contracts.operators.attn_res import attn_res_layer_schedule

    sched = attn_res_layer_schedule(93)
    every = [(c, (sched[c].entries_in + 1) * spec.hidden_size * 2 / 1024) for c in range(1, 93)]
    ax.step([c for c, _ in every], [w for _, w in every], where="post", color=AXIS, lw=1.2,
            label="any cut layer")  # fmt: skip
    styles = (
        ("pp16_even_layers", dict(marker="s", ms=7, color=S2, mec="white", mew=1.5)),
        ("pp8_block_aligned", dict(marker="o", ms=12, mfc="none", mec=S1, mew=2)),
    )
    for name, style in styles:
        bs = report[name]["boundaries"]
        xs = [b["layer"] for b in bs]
        ys = [w / 1024 for w in report[name]["wire_bytes_per_token"]]
        ax.plot(xs, ys, ls="none", label=name.replace("_", " ") + " cuts", **style)
    ax.set_xlabel("boundary = first layer of the receiving stage", fontsize=8, color=INK2)
    ax.set_ylabel("KiB per token, one direction", fontsize=8, color=INK2)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax.set_title("93 layers: AttnRes state on the wire = (k + 1) x 7168 x BF16; k grows by one "
                 "per block", fontsize=9, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "k31pp-wire.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for ax, name in zip(axes, ("pp2_block_aligned", "pp4_block_aligned", "pp8_block_aligned")):
        rows = report[name]["footprint"]
        x = list(range(len(rows)))
        attn = [r["attention_bytes"] / 2**30 for r in rows]
        mlp = [(r["mlp_bytes"] + r["norm_attnres_bytes"]) / 2**30 for r in rows]
        emb = [(r["embedding_bytes"] + r["head_bytes"]) / 2**30 for r in rows]
        ax.bar(x, mlp, color=S1, width=0.6, label="MoE / dense MLP + norms")
        ax.bar(x, attn, bottom=mlp, color=S2, width=0.6, label="KDA / DSA attention")
        ax.bar(x, emb, bottom=[a + b for a, b in zip(mlp, attn)], color=S3, width=0.6,
               label="embedding / LM head")  # fmt: skip
        tot = [a + b + c for a, b, c in zip(mlp, attn, emb)]
        for xi, t in zip(x, tot):
            ax.text(xi, t, f"{t:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"s{i}" for i in x], fontsize=7)
        ax.set_title(name.replace("_", " "), fontsize=8.5, color=INK, loc="left", pad=14)
        _style(ax)
    axes[0].set_ylabel("checkpoint GiB per stage", fontsize=8, color=INK2)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("93-layer text checkpoint per stage (MXFP4 routed experts, BF16 rest; #970 "
                 "planner formulas)", fontsize=9, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "k31pp-footprint.png", dpi=160)
    plt.close(fig)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for s in args.summary:
        rows += [r for r in json.loads(Path(s).read_text()) if not r.get("missing")]
    if rows:
        consistency_chart(rows, out / "k31pp-consistency.png")
        timing_chart(rows, out / "k31pp-timing.png")
    full93_report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
