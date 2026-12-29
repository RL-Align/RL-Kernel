# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts and summary for the full 93-layer Kimi-K3.1 chain (RFC #924 item 29).

    python benchmarks/plot_kimi_k31_full93_chain.py --summary OUT/summary.json \\
        --out docs/assets/validation/kimi-k31-full93-chain

Writes ``results.json`` (the run summary without host-specific fields), ``summary.md`` and two
charts: ``full93-drift-growth.png`` (mismatching rows per layer, controls vs strict cells) and
``full93-capacity.png`` (weights per pipeline rank against one B200's HBM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894")  # validated categorical slots 1-3 (light surface)
HBM_GIB = 178.4  # usable HBM of one B200 as reported by the driver
STRICT = (
    "S1_train_vs_rollout",
    "S2_train_reordered",
    "S3_train_subset",
    "S4_rollout_other_schedule",
)
CONTROLS = ("C1_cublas_gemm", "C2_arrival_combine", "C3_stale_expert")
DROP_RANK_KEYS = ("host_index", "c_extension", "traceback")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def drift_chart(s: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    _style(ax)
    total = s["fixture"]["tokens"]
    placed: list = []  # label y positions already used, so end labels never overlap
    for color, key in zip(SERIES, CONTROLS):
        row = s["cells"].get(key)
        if not row:
            continue
        by = dict((int(k), int(v)) for k, v in row.get("drift_rows_by_layer", []))
        xs = list(range(93))
        ys = [by.get(i, 0) for i in xs]
        ax.plot(xs, ys, color=color, linewidth=2, label=key)
        f = row["drift"]["first_drift"]
        if f is not None and f["layer"] >= 0:
            ax.plot([f["layer"]], [by.get(f["layer"], 0)], "o", color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=2)  # fmt: skip
        last = next((x for x in reversed(xs) if ys[x] > 0), None)
        if last is not None:
            y = float(ys[last])
            while any(abs(y - p) < total * 0.05 for p in placed):
                y -= total * 0.05
            placed.append(y)
            ax.annotate(f"{key.split('_')[0]}: first drift L{f['layer']} {f['name']}",
                        (last, ys[last]), xytext=(last + 1.5, y), textcoords="data",
                        fontsize=8, color=TEXT, va="center")  # fmt: skip
    strict_zero = all(s["cells"].get(k, {}).get("bitwise_zero") for k in STRICT if k in s["cells"])
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.text(20, total * 0.08, f"strict cells S1-S4: 0 rows at every layer ({strict_zero=})",
            fontsize=8, color=TEXT2)  # fmt: skip
    ax.set_xlim(-1, 104)
    ax.set_ylim(0, total * 1.05)
    ax.set_xlabel("decoder layer (0-based)", color=TEXT2)
    ax.set_ylabel(f"rows differing (of {total})", color=TEXT2)
    ax.set_title("Kimi-K3.1 full 93-layer chain: drift growth of the negative controls",
                 color=TEXT, fontsize=11, loc="left")  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def capacity_chart(s: dict, path: Path) -> None:
    ranks = s["ranks"]
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    _style(ax)
    xs = [r["rank"] for r in ranks]
    res = [r["resident_bytes"] / 2**30 for r in ranks]
    peak = [r["peak_mem"] / 2**30 for r in ranks]
    ax.bar(xs, res, width=0.6, color=SERIES[0], label="resident checkpoint weights")
    ax.plot(xs, peak, "o", color=SERIES[1], markersize=8, markeredgecolor="white",
            markeredgewidth=2, label="peak allocated (whole run)")  # fmt: skip
    ax.axhline(HBM_GIB, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(len(xs) - 0.5, HBM_GIB + 3, f"one B200: {HBM_GIB:.0f} GiB", ha="right", fontsize=8,
            color=TEXT2)  # fmt: skip
    for x, r in zip(xs, ranks):
        a, b = r["layers"]
        ax.text(x, 4, f"L{a}-{b - 1}", ha="center", fontsize=7, color="white", rotation=90)
    ax.set_xticks(xs)
    ax.set_xlabel("pipeline rank (8 per node)", color=TEXT2)
    ax.set_ylabel("GiB", color=TEXT2)
    ax.set_ylim(0, HBM_GIB * 1.12)
    ax.set_title("Released checkpoint (MXFP4 experts kept packed) placed on 2 x 8 B200",
                 color=TEXT, fontsize=11, loc="left")  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary_md(s: dict) -> str:
    fx = s["fixture"]
    lines = [
        "# Kimi-K3.1 full 93-layer text chain (RFC #924 item 29)",
        "",
        f"Checkpoint: `{s['checkpoint']['repo_id']}` @ `{s['checkpoint']['commit_sha']}`, "
        f"{s['checkpoint']['scope']}. {s['world']} x {s['env']['gpu']} "
        f"({s['world'] // 8} nodes), one contiguous layer range per rank. Fixture: "
        f"{fx['kind']}, requests {fx['lengths']} ({fx['tokens']} tokens); rollout chunk "
        f"{s['rollout_schedule']['chunk']}, {s['rollout_schedule']['decode_tokens']} decode "
        f"tokens per request. Code `{s['env']['git_sha'][:12]}`.",
        "",
        f"Train NLL (mean -logp over {fx['tokens']} next tokens): "
        f"{s['cells']['S0_train']['nll_mean']:.4f}; logp SHA-256 "
        f"`{s['cells']['S0_train']['logp_sha256'][:16]}`.",
        "",
        "| cell | comparison | boundaries compared | identical | logp rows differing |"
        " result | first drift |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, row in sorted(s["cells"].items(), key=lambda kv: (kv[0][0] != "S", kv[0])):
        if key == "S0_train":
            continue
        cases = row.get("cases", {"": row})
        for name, c in cases.items():
            d = c["drift"]
            f = d["first_drift"]
            fd = (
                "-" if f is None else f"L{f['layer']} {f['group']}/{f['name']} (req {f['request']})"
            )
            if key.startswith("C"):
                res = "detected, localized" if row.get("first_drift_correct") else "NOT localized"
                if not row.get("detected"):
                    res = "NOT detected"
            else:
                res = "bitwise" if c["bitwise_zero"] else "DRIFT"
            label = key + (f" [{name}]" if name else "")
            lines.append(
                f"| {label} | {'strict train vs this run'} | {d['compared_boundaries']} | "
                f"{d['identical_boundaries']} | {c['logp']['rows_differing']} | {res} | {fd} |"
            )
    lines += ["", "| rank | layers | load s | resident GiB | peak GiB |", "|---|---|---|---|---|"]
    for r in s["ranks"]:
        a, b = r["layers"]
        lines.append(
            f"| {r['rank']} | {a}-{b - 1} | {r['load_seconds']} | "
            f"{r['resident_bytes'] / 2**30:.1f} | {r['peak_mem'] / 2**30:.1f} |"
        )
    lines += ["", "Timing (seconds, whole pipeline):", ""]
    for key, row in s["cells"].items():
        if "seconds" in row:
            lines.append(f"- {key}: {row['seconds']:.1f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = json.load(open(a.summary))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in s.get("ranks", []):
        for k in DROP_RANK_KEYS:
            r.pop(k, None)
    s.get("plan_info", {}).pop("layer_bytes", None)
    (out / "results.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    drift_chart(s, out / "full93-drift-growth.png")
    capacity_chart(s, out / "full93-capacity.png")
    (out / "summary.md").write_text(summary_md(s))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
