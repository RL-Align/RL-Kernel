# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: strict against native from interleaved repeats, with the spread.

One job runs the arms in blocks on the same exclusive node (``native-1 strict-1 native-2
strict-2``), every response at the same fixed length (``--fixed-response-len``) and without the
strict arm's readback, then one strict arm *with* readback. The last arm carries the provenance of
the strict code and, against the timed strict arms, measures what the readback costs.

Inputs per arm: ``<launch-dir>/<arm>/launch.json`` and ``<perf-dir>/<arm>-perf.jsonl``
(``kimi_k31_perf_steps``). Refused, because the comparison would not be like for like:

* a step whose token count is not ``samples x fixed length``, or differs between arms;
* arms whose resolved Miles arguments differ;
* a native arm with a strict variable, a timed strict arm without ``STRICT=1`` or with a readback
  directory, a readback arm without one; strict arms that differ in any other variable;
* blocks that are not one native arm followed by one strict arm.

For each phase the report gives every arm's median, minimum and maximum over the measured steps and
strict / native per block and pooled. The verdict rule is fixed here, before any run: ``slower``
(``faster``) only if in *every* block all strict steps are slower (faster) than all native steps;
anything else is ``no claim``. The readback cost uses the same rule, readback arm against all timed
strict steps.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from tools.validation import kimi_k31_perf_report as report994

SCHEMA = "kimi-k31.perf-repeats.v1"
PREFIX = "RL_KERNEL_KIMI_K31_"
PHASES = ("rollout_s", "train_s", "logprob_s", "sync_s", "step_s")
TITLES = {
    "rollout_s": "Rollout",
    "train_s": "Train (with trainer logp)",
    "logprob_s": "Trainer logp",
    "sync_s": "Weight sync",
    "step_s": "E2E step",
}
RULE = (
    "slower / faster only if the native and strict step ranges do not overlap, in the same "
    "direction, in every block; otherwise no claim"
)
COLORS = {"native": "#257de0", "strict": "#f47230", "readback": "#7a7a7a"}


def role(arm: str) -> str:
    for name in ("native", "strict"):
        if arm == name or arm.startswith(f"{name}-"):
            return name
    raise ValueError(f"arm {arm!r} must be named native-<n> or strict-<n>")


def spread(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def compare(base: list[float], other: list[float]) -> str:
    """``slower`` / ``faster``: every value of ``other`` lies above / below all of ``base``."""
    if min(other) > max(base):
        return "slower"
    if max(other) < min(base):
        return "faster"
    return "overlap"


def phase_values(rows: list[dict[str, Any]], phase: str) -> list[float]:
    # Miles does not sync after the last rollout: that step has sync_s 0 and is shorter
    if phase in ("sync_s", "step_s"):
        rows = [r for r in rows if r["sync_s"] > 0]
    return [float(r[phase]) for r in rows]


def check_arms(launches: dict[str, dict[str, Any]], readback_arm: str) -> int:
    """Refuse arms that did not run the same thing; returns the fixed response length."""
    first = next(iter(launches.values()))
    length = first.get("fixed_response_len")
    if not length:
        raise ValueError("arms did not run with --fixed-response-len")
    strict_env: dict[str, str] | None = None
    for arm, launch in launches.items():
        if launch["train_args"] != first["train_args"] or launch["derived"] != first["derived"]:
            raise ValueError(f"{arm}: Miles arguments or layout differ from the first arm")
        if launch.get("fixed_response_len") != length:
            raise ValueError(f"{arm}: another fixed response length")
        env = {
            k.removeprefix(PREFIX): v
            for k, v in launch.get("arm_env", {}).items()
            if k != f"{PREFIX}PERF_DIR"
        }
        readback = env.pop("READBACK_DIR", None)
        if role(arm) == "native":
            if env or readback:
                raise ValueError(f"{arm}: native arm with {sorted(env) or ['READBACK_DIR']}")
            continue
        if env.get("STRICT") != "1":
            raise ValueError(f"{arm}: strict arm without STRICT=1")
        if bool(readback) != (arm == readback_arm):
            raise ValueError(f"{arm}: readback must be on in {readback_arm} only")
        if strict_env is not None and env != strict_env:
            raise ValueError(f"{arm}: strict variables differ between the strict arms")
        strict_env = env
    return int(length)


def check_work(rows: dict[str, list[dict[str, Any]]], length: int) -> int:
    """Every step of every arm trains on the same ``samples x length`` tokens."""
    work = {
        (r["samples"], r["generated_tokens"], r["optimized_tokens"])
        for arm_rows in rows.values()
        for r in arm_rows
    }
    if len(work) != 1:
        raise ValueError(f"unequal work over steps or arms: {sorted(work)}")
    samples, generated, optimized = next(iter(work))
    if generated != samples * length or optimized != generated:
        raise ValueError(f"{samples} samples of {length} tokens, but {generated} / {optimized}")
    return int(generated)


def build(
    launches: dict[str, dict[str, Any]],
    rows: dict[str, list[dict[str, Any]]],
    order: list[str],
    readback_arm: str,
    warmup: int,
) -> dict[str, Any]:
    if len(order) < 4 or len(order) % 2 or len(set(order)) != len(order):
        raise ValueError("need at least two blocks of native, strict")
    blocks = [(order[i], order[i + 1]) for i in range(0, len(order), 2)]
    if any((role(a), role(b)) != ("native", "strict") for a, b in blocks):
        raise ValueError("each block is one native arm followed by one strict arm")
    if readback_arm in order or role(readback_arm) != "strict":
        raise ValueError("the readback arm is a strict arm outside the timed blocks")
    names = [*order, readback_arm]
    length = check_arms({a: launches[a] for a in names}, readback_arm)
    tokens = check_work({a: rows[a] for a in names}, length)
    if len({len(rows[a]) for a in names}) != 1:
        raise ValueError("arms ran a different number of steps")
    derived = launches[order[0]]["derived"]
    gpus, nodes = int(derived["num_gpus"]), int(launches[order[0]]["num_nodes"])
    arms: dict[str, Any] = {}
    measured: dict[str, list[dict[str, Any]]] = {}
    for arm in names:
        summary = report994.summarize(rows[arm], launches[arm]["run_id"], gpus, nodes, warmup)
        measured[arm] = rows[arm][warmup:]
        phases = {p: phase_values(measured[arm], p) for p in PHASES}
        if any(len(v) < 2 for v in phases.values()):
            raise ValueError(f"{arm}: fewer than two measured steps")
        arms[arm] = {
            "summary": summary,
            "phases_s": {p: spread(v) for p, v in phases.items()},
            "steps_s": phases,
        }
        roles = [r["hbm_by_role"] for r in measured[arm] if r.get("hbm_by_role")]
        if roles:
            # per window: the step whose GPU peak was highest
            arms[arm]["hbm_by_role"] = {
                w: max((r[w] for r in roles if r[w]), key=lambda x: x["used"])
                for w in ("step", "rollout", "train")
            }

    timed = {r: [a for a in order if role(a) == r] for r in ("native", "strict")}

    def pooled(names_: list[str], phase: str) -> list[float]:
        return [v for a in names_ for v in arms[a]["steps_s"][phase]]

    phases_out: dict[str, Any] = {}
    readback_out: dict[str, Any] = {}
    for p in PHASES:
        native, strict = pooled(timed["native"], p), pooled(timed["strict"], p)
        per_block = []
        for a, b in blocks:
            x, y = arms[a]["steps_s"][p], arms[b]["steps_s"][p]
            ratio = statistics.median(y) / statistics.median(x)
            per_block.append({"native": a, "strict": b, "ratio": ratio, "ranges": compare(x, y)})
        ranges = {str(b["ranges"]) for b in per_block}
        verdict = ranges.pop() if len(ranges) == 1 else "overlap"
        phases_out[p] = {
            "native_s": spread(native),
            "strict_s": spread(strict),
            "native_ms_per_token": 1e3 * statistics.median(native) / tokens,
            "strict_ms_per_token": 1e3 * statistics.median(strict) / tokens,
            "ratio": statistics.median(strict) / statistics.median(native),
            "ratio_of_totals": statistics.fmean(strict) / statistics.fmean(native),
            "blocks": per_block,
            "verdict": "no claim" if verdict == "overlap" else verdict,
        }
        rb = arms[readback_arm]["steps_s"][p]
        ranges_rb = compare(strict, rb)
        readback_out[p] = {
            "ratio": statistics.median(rb) / statistics.median(strict),
            "verdict": "no claim" if ranges_rb == "overlap" else ranges_rb,
        }
    return {
        "schema": SCHEMA,
        "rule": RULE,
        "order": order,
        "readback_arm": readback_arm,
        "fixed_response_len": length,
        "tokens_per_step": tokens,
        "nodes": nodes,
        "gpus": gpus,
        "warmup": warmup,
        "measured_steps_per_arm": len(measured[order[0]]),
        "loss": launches[order[0]].get("loss"),
        "layers": launches[order[0]]["layers"],
        "hardware": launches[order[0]]["hardware"],
        "arms": arms,
        "strict_vs_native": phases_out,
        "readback_vs_strict": readback_out,
    }


def _range(s: dict[str, float]) -> str:
    return f"{s['median']:.1f} ({s['min']:.1f} to {s['max']:.1f})"


def markdown(result: dict[str, Any]) -> str:
    n_blocks = len(result["order"]) // 2
    lines = [
        "| Phase | Native (s) | Strict (s) | Strict / native, pooled | "
        + " | ".join(f"Block {i + 1}" for i in range(n_blocks))
        + " | Result |",
        "| --- |" + " --- |" * (4 + n_blocks),
    ]
    for p, r in result["strict_vs_native"].items():
        blocks = " | ".join(f"{b['ratio']:.2f}" for b in r["blocks"])
        lines.append(
            f"| {TITLES[p]} | {_range(r['native_s'])} | {_range(r['strict_s'])} | "
            f"{r['ratio']:.2f} | {blocks} | {r['verdict']} |"
        )
    lines += ["", "| Phase | Strict with readback / without | Result |", "| --- | --- | --- |"]
    for p, r in result["readback_vs_strict"].items():
        lines.append(f"| {TITLES[p]} | {r['ratio']:.2f} | {r['verdict']} |")
    if all("hbm_by_role" in a for a in result["arms"].values()):
        lines += [
            "",
            "| Arm | Window | Peak GPU (GiB) | Trainer | SGLang | Other | Unattributed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, a in result["arms"].items():
            for window, x in a["hbm_by_role"].items():
                cells = " | ".join(
                    f"{x[k] / 2**30:.1f}"
                    for k in ("used", "trainer", "sglang", "other", "unattributed")
                )
                lines.append(f"| {arm} | {window} | {cells} |")
    return "\n".join(lines) + "\n"


def chart(result: dict[str, Any], path: Path) -> None:
    """Every measured step as a dot, one column per arm in run order, the median as a line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    names = [*result["order"], result["readback_arm"]]
    phases = ("rollout_s", "train_s", "step_s")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, phase in zip(axes, phases):
        for i, arm in enumerate(names):
            values = result["arms"][arm]["steps_s"][phase]
            color = COLORS["readback" if arm == result["readback_arm"] else role(arm)]
            offsets = [i + 0.03 * (k - (len(values) - 1) / 2) for k in range(len(values))]
            ax.plot(offsets, values, "o", color=color, markersize=5, alpha=0.8, mew=0)
            median = statistics.median(values)
            ax.hlines(median, i - 0.3, i + 0.3, color=color, linewidth=2)
            ax.annotate(
                f"{median:.1f}", (i, max(values)), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=8, color="#333333",
            )  # fmt: skip
        ax.set_xticks(range(len(names)), [a.replace("-", "\n", 1) for a in names], fontsize=8)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(0, 1.12 * max(max(result["arms"][x]["steps_s"][phase]) for x in names))
        ax.set_ylabel("s per step")
        ax.set_title(TITLES[phase], loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"Kimi-K3.1 fixture, {result['layers']} layers | {result['nodes']}x"
        f"{result['gpus'] // result['nodes']} {result['hardware']} | "
        f"{result['tokens_per_step']:,} tokens in every step | arms in run order, "
        f"{result['measured_steps_per_arm']} measured steps each, line = median",
        fontsize=10, x=0.01, ha="left",
    )  # fmt: skip
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--launch-dir", type=Path, required=True)
    p.add_argument("--perf-dir", type=Path, required=True)
    p.add_argument("--order", default="native-1,strict-1,native-2,strict-2")
    p.add_argument("--readback-arm", default="strict-readback")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--markdown", type=Path)
    p.add_argument("--chart", type=Path)
    a = p.parse_args()
    order = [x for x in a.order.split(",") if x]
    names = [*order, a.readback_arm]
    launches = {n: json.loads((a.launch_dir / n / "launch.json").read_text()) for n in names}
    rows = {n: report994.read_rows(a.perf_dir / f"{n}-perf.jsonl") for n in names}
    result = build(launches, rows, order, a.readback_arm, a.warmup)
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    table = markdown(result)
    print(table, end="")
    if a.markdown:
        a.markdown.write_text(table)
    if a.chart:
        chart(result, a.chart)


if __name__ == "__main__":
    main()
