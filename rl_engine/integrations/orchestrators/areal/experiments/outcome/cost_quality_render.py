# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Markdown and CSV rendering of the cost-to-quality report (RFC #872, task 21).

``cost_quality.build`` computes; this module only formats: ``REPORT.md``, the #872 summary
table (``issue872-summary-table.md``) and ``per_seed.csv``, ``paired.csv``,
``summary_table.csv``. Scores are shown in points (percent of problems).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_stats as S
from rl_engine.integrations.orchestrators.areal.experiments.outcome import report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality import (
    BREAKDOWN,
    HEADLINE_PHASE,
    TTT_METRICS,
    TTT_SCALE,
    TTT_UNITS,
    SeedRun,
    _seed_key,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

# --------------------------------------------------------------------------- render


def _pt(value: float | None, digits: int = 1, sign: bool = False) -> str:
    if value is None:
        return "n/a"
    scaled = 100 * value
    if round(scaled, digits) == 0:
        scaled = 0.0  # no "-0.0"
    return f"{scaled:+.{digits}f}" if sign else f"{scaled:.{digits}f}"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _ci_pt(block: Mapping[str, Any]) -> str:
    ci = block.get("ci95")
    return "" if not ci else f" [{_pt(ci[0], sign=True)}, {_pt(ci[1], sign=True)}]"


def _ratio_text(block: Mapping[str, Any] | None) -> str:
    if not block or block["mean"] is None:
        if block and block.get("n_excluded"):
            return f"n/a ({block['n_excluded']} seed(s) both censored)"
        return "n/a"
    bounds = block.get("bounds") or []
    bound = ""
    if ">=" in bounds and "<=" not in bounds:
        bound = "≥"
    elif "<=" in bounds and ">=" not in bounds:
        bound = "≤"
    elif bounds:
        bound = "~"
    text = f"×{bound}{block['mean']:.2f}"
    if block.get("ci95"):
        text += f" [{block['ci95'][0]:.2f}, {block['ci95'][1]:.2f}]"
    n = block["n"] + block.get("n_excluded", 0)
    if "n_faster" in block:
        text += f", faster {block['n_faster']}/{n}"
    return text


def _ttt_cell(row: Mapping[str, Any], bench: str, metric: str) -> str:
    block = row["to_target"].get(bench, {}).get(metric)
    if block is None:
        return "n/a (no target)"
    scale, unit = TTT_SCALE[metric], TTT_UNITS[metric]
    digits = 0 if metric == "steps" else (1 if metric == "gpu_hours" else 2)

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v * scale:.{digits}f}"

    median = block["median"]
    text = (fmt(median) + unit) if median is not None else "not reached by most seeds"
    if block["n"] > 1 and block["min"] is not None:
        text += f" (range {fmt(block['min'])}–{fmt(block['max'])})"
    text += f"; {block['n_reached']}/{block['n']} reached"
    cmp = row.get("vs_native")
    if cmp and bench in cmp["cost"]:
        text += f"; {_ratio_text(cmp['cost'][bench][metric])} vs native"
    return text


def _quality_cell(row: Mapping[str, Any], view: ProtocolView, bench: str) -> str:
    final = row["final"][bench]
    text = f"{_pt(final['mean'])}"
    if final.get("sd") is not None:
        text += f" ± {_pt(final['sd'])}"
    cmp = row.get("vs_native")
    if cmp:
        budget = cmp["quality"][bench]["budget"]
        clock = cmp["quality"][bench]["at_ref_clock"]
        text += f" (Δ {_pt(budget['mean'], sign=True)}{_ci_pt(budget)} pt)"
        text += f"; at native time Δ {_pt(clock['mean'], sign=True)} pt"
    return text


def _stability_cell(row: Mapping[str, Any], bench: str) -> str:
    stab = row["stability"]
    failed = len(row["attempts"]["failed_or_cancelled"])
    sd = row["final"][bench]["sd"]
    text = f"{stab['events']} events in {stab['runs_with_events']}/{len(row['runs'])} runs"
    if stab["event_kinds"]:
        text += " (" + ", ".join(stab["event_kinds"]) + ")"
    text += f"; {failed} failed/cancelled or rejected attempt(s)"
    if sd is not None:
        text += f"; seed SD {_pt(sd)} pt"
    return text


def _step_cell(row: Mapping[str, Any], view: ProtocolView) -> str:
    if row["arm"] == view.baseline_arm:
        return f"1.00× ({_num(row['step_time']['mean'], 1)} s)"
    cmp = row.get("vs_native")
    if not cmp or cmp["step_time_ratio"]["mean"] is None:
        return "n/a"
    block = cmp["step_time_ratio"]
    text = f"{block['mean']:.2f}×"
    if block.get("ci95"):
        text += f" [{block['ci95'][0]:.2f}, {block['ci95'][1]:.2f}]"
    return text + f" ({_num(row['step_time']['mean'], 1)} s)"


def summary_table_lines(group: Mapping[str, Any], view: ProtocolView) -> list[str]:
    """The #872 summary table for one group."""

    bench = view.primary
    lines = [
        "| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | "
        "GPU-hours-to-target | Stability | Step time vs native |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in group["arms"]:
        lines.append(
            f"| {row['label']} | {bench} {_quality_cell(row, view, bench)} | "
            f"{_ttt_cell(row, bench, 'steps')} | {_ttt_cell(row, bench, 'hours')} | "
            f"{_ttt_cell(row, bench, 'gpu_hours')} | {_stability_cell(row, bench)} | "
            f"{_step_cell(row, view)} |"
        )
    return lines


def _group_title(group: Mapping[str, Any]) -> str:
    n = len(group["seeds"])
    return f"{group['phase']} ({group['mode']}, {n} seed{'s' if n != 1 else ''})"


def _paired_quality_lines(group: Mapping[str, Any], view: ProtocolView) -> list[str]:
    lines = [
        "| Arm | Benchmark | Margin | Δ final (mean [95 % t]) | per seed | worst | sign-flip p "
        "| eval-noise SE | Δ at native time | within margin |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in group["arms"]:
        cmp = row.get("vs_native")
        if not cmp:
            continue
        noninf = (row.get("verdict") or {}).get("conditions", {}).get("non_inferior", {})
        for bench in view.scored_benchmarks:
            budget = cmp["quality"][bench]["budget"]
            clock = cmp["quality"][bench]["at_ref_clock"]
            seeds = ", ".join(
                f"s{p['seed']} {_pt(p['diff'], sign=True)}" for p in budget["per_seed"]
            )
            within = noninf.get(bench)
            lines.append(
                f"| {row['label']} | {bench} | {_pt(view.margin(bench))} | "
                f"{_pt(budget['mean'], sign=True)}{_ci_pt(budget)} | {seeds} | "
                f"{_pt(budget['min'], sign=True)} | {_num(budget['sign_flip_p'])} | "
                f"{_pt(budget['eval_se_mean'], 2)} | "
                f"{_pt(clock['mean'], sign=True)}{_ci_pt(clock)} | "
                f"{'n/a' if within is None else ('yes' if within else 'no')} |"
            )
    return lines


def _paired_cost_lines(cmps: Sequence[Mapping[str, Any]], view: ProtocolView) -> list[str]:
    lines = [
        "| Arm | vs | Benchmark | Metric | ratio (geo-mean [95 % t]) | per seed |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cmp in cmps:
        for bench, metrics in cmp["cost"].items():
            for metric in TTT_METRICS:
                block = metrics[metric]
                seeds = ", ".join(
                    f"s{p['seed']} "
                    + (
                        "both censored"
                        if p["class"] == S.BOTH_CENSORED
                        else f"{p['bound'] or ''}{_num(p['ratio'])}"
                    )
                    for p in block["per_seed"]
                )
                lines.append(
                    f"| {report.MODE_LABELS.get(cmp['arm'], cmp['arm'])} | "
                    f"{report.MODE_LABELS.get(cmp['ref'], cmp['ref'])} | {bench} | "
                    f"{metric} | {_ratio_text(block)} | {seeds} |"
                )
    return lines


def _breakdown_lines(group: Mapping[str, Any]) -> list[str]:
    head = " | ".join(label for _, label in BREAKDOWN)
    lines = [
        f"| Arm | step s | {head} | other | step time vs native |",
        "|" + " --- |" * (len(BREAKDOWN) + 4),
    ]
    for row in group["arms"]:
        b = row["breakdown"]
        cmp = row.get("vs_native")
        ratio = "1.00×" if cmp is None else _ratio_text(cmp["step_time_ratio"])
        lines.append(
            f"| {row['label']} | {_num(b.get('total'))} | "
            + " | ".join(_num(b.get(key)) for key, _ in BREAKDOWN)
            + f" | {_num(b.get('other'))} | {ratio} |"
        )
    return lines


def _staleness_lines(group: Mapping[str, Any]) -> list[str]:
    lines = [
        "| Arm | lag 0 | lag 1 | lag 2+ | mean lag | max lag "
        "| Δ lag 0 vs native, points (per seed) | same-version mismatch | logp abs diff "
        "| clamp fraction | ratio dev., same version | ratio dev., stale |",
        "|" + " --- |" * 12,
    ]
    for row in group["arms"]:
        st, co = row["staleness"], row["correction"]
        cmp = row.get("vs_native")
        diff = "—"
        if cmp:
            diff = ", ".join(
                f"s{p['seed']} {_pt(p['diff'], sign=True)}" for p in cmp["lag0_diff"]["per_seed"]
            )
            if cmp["staleness_confound_seeds"]:
                diff += " ⚠"
        lines.append(
            f"| {row['label']} | {_num(st['lag0_fraction'], 3)} | {_num(st['lag1_fraction'], 3)} "
            f"| {_num(st['lag2plus_fraction'], 3)} | {_num(st['mean_lag'])} | "
            f"{_num(st['max_lag'], 0)} | {diff} | {_num(co['same_version_mismatch_rate'], 4)} | "
            f"{_num(co['train_infer_logp_abs_diff'], 4)} | {_num(co['behave_filtered_ratio'], 4)}"
            f" | {_num(co['same_version_ratio_abs_dev'], 4)} | "
            f"{_num(co['stale_ratio_abs_dev'], 4)} |"
        )
    return lines


def _seed_lines(group: Mapping[str, Any], runs: Sequence[SeedRun], view: ProtocolView) -> list[str]:
    benches = view.scored_benchmarks
    lines = [
        "| run | arm | seed | "
        + " | ".join(f"final {b}" for b in benches)
        + f" | {view.primary} to target: steps / h / GPU-h / M tok | step s | lag 0 | events |",
        "|" + " --- |" * (len(benches) + 7),
    ]
    members = [
        r for r in runs if r.summary.phase == group["phase"] and r.summary.mode == group["mode"]
    ]
    rank = {arm: i for i, arm in enumerate(report.ARM_ORDER)}
    for run in sorted(members, key=lambda r: (rank.get(str(r.summary.arm), 99), _seed_key(r.seed))):
        ttt = run.to_target.get(view.primary)
        if ttt is None:
            reach = "no target"
        elif ttt["steps"].reached:
            reach = (
                f"{_num(ttt['steps'].value, 0)} / {_num(ttt['hours'].value)} / "
                f"{_num(ttt['gpu_hours'].value, 1)} / "
                f"{_num((ttt['tokens'].value or 0) * 1e-6, 1)}"
            )
        else:
            reach = (
                f"censored (> {_num(ttt['steps'].value, 0)} steps, > {_num(ttt['hours'].value)} h)"
            )
        lines.append(
            f"| {run.run_id} | {run.summary.arm} | {run.seed} | "
            + " | ".join(_pt(run.final.get(b)) for b in benches)
            + f" | {reach} | {_num(run.step_time_s)} | "
            f"{_num(run.staleness.get('lag0_fraction'), 3)} | {len(run.summary.events)} |"
        )
    return lines


def _attempt_lines(built: Mapping[str, Any]) -> list[str]:
    lines = [
        "| run | arm | phase | seed | attempt | status | steps | used | reason |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for a in built["attempts"]:
        status = str(a["status"]) + (f" ({a['stop_note']})" if a.get("stop_note") else "")
        lines.append(
            f"| {a['run_id']} | {a['arm']} | {a['phase']} | {a['seed']} | {a['attempt']} | "
            f"{status} | {a['steps']} | {'yes' if a['role'] == 'analysis' else 'no'} | "
            f"{a['reason']} |"
        )
    return lines


def _verdict_lines(group: Mapping[str, Any], view: ProtocolView) -> list[str]:
    lines = [
        "| Mode | Verdict | Non-inferior | Faster | Reaches target | Strict gate | Matched | "
        "Recommendation |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def flag(value: Any) -> str:
        return "n/a" if value is None else ("yes" if value else "no")

    for row in group["arms"]:
        rec = row["recommendation"]
        result = row.get("verdict")
        if result is None:
            verdict_text = "baseline" if row["arm"] == view.baseline_arm else "—"
            noninf = faster = reach = consistent = matched = "—"
        else:
            verdict_text = f"**{result['verdict']}**"
            if result["verdict"] == "not_worthwhile":
                verdict_text += " (fails: " + "; ".join(result["failed"]) + ")"
            c = result["conditions"]
            noninf = ", ".join(f"{b} {flag(v)}" for b, v in c["non_inferior"].items())
            faster, reach = flag(c["faster"]), flag(c["reaches_target"])
            consistent, matched = flag(c["consistent"]), flag(c["matched"])
        text = f"`{rec['id']}`: {rec['text']}"
        if rec["notes"]:
            text += " " + " ".join(rec["notes"])
        lines.append(
            f"| {row['label']} | {verdict_text} | {noninf} | {faster} | {reach} | "
            f"{consistent} | {matched} | {text} |"
        )
    return lines


def render_markdown(built: Mapping[str, Any], view: ProtocolView) -> str:
    rules = built["rules"]
    lines = [
        "# AReaL × RL-Kernel cost-to-quality report",
        "",
        f"Protocol {built['protocol']} (`{built['protocol_source']}`). Scores in points "
        f"(percent of problems, `{view.eval_grader['id']}`); primary benchmark {view.primary}. "
        f"Final score = mean of the last {view.final_window} evaluations within the step "
        f"budget; time-to-target = first of {view.consecutive} consecutive evaluations at or "
        f"above the target, clock `{built['clock']}`; GPU-hours = clock × all GPUs.",
        "",
        "Paired by seed against native (B0). Differences: mean over seeds with a 95 % "
        "Student-t interval; ratios: geometric mean over seeds with a t interval on the logs; "
        "per-seed values always shown. Censored seeds (target not confirmed) are kept: a "
        "censored arm seed counts as slower (ratio ≥), a seed where only native is censored as "
        "faster (ratio ≤), both censored are excluded and reported. Time-to-target per arm = "
        "median over seeds with censored seeds as +∞.",
        "",
        f"Success criterion (protocol `success`): non-inferior (mean Δ ≥ −margin, no seed below "
        f"−{rules['worst_seed_factor']:g} × margin, on every scored benchmark), faster "
        f"(geo-mean time ratio ≤ {rules['max_ratio']:g} and faster in ≥ "
        f"{rules['min_faster_seeds']} seeds), and reaches the target in as many seeds as "
        f"native. Fewer steps alone are not enough. A verdict also needs comparable runs: the "
        f"strict gate passed, controls and generation settings matched, every evaluation present.",
        "",
    ]
    if built["inferred_layout"]:
        lines += [
            "No `comparison.json`: arms, seeds and attempts inferred from the run records.",
            "",
        ]
    runs = built["_seed_runs"]
    for group in built["groups"]:
        headline = built["headline"] == [group["phase"], group["mode"]]
        lines += [f"## {_group_title(group)}" + (" — headline" if headline else ""), ""]
        if not group["confirmatory"]:
            lines += [
                "Descriptive group: verdicts need the `full_async` phase with frozen targets.",
                "",
            ]
        for bench, target in group["targets"].items():
            note = group["target_notes"].get(bench, "")
            lines.append(f"- target {bench}: {_pt(target)} pt ({note})")
        lines += [
            "",
            "### Summary table (#872)",
            "",
            *summary_table_lines(group, view),
            "",
            "### Verdicts and recommendations",
            "",
            *_verdict_lines(group, view),
            "",
        ]
        if any(row.get("vs_native") for row in group["arms"]):
            cmps = [row["vs_native"] for row in group["arms"] if row.get("vs_native")]
            lines += [
                "### Quality, paired against native",
                "",
                *_paired_quality_lines(group, view),
                "",
                "### Cost to target, paired against native",
                "",
                *_paired_cost_lines(cmps, view),
                "",
            ]
        if group["vs_correction"]:
            lines += [
                "### RL-Kernel arms against native + correction (B0+), descriptive",
                "",
                *_paired_cost_lines(group["vs_correction"], view),
                "",
            ]
            for cmp in group["vs_correction"]:
                q = cmp["quality"][view.primary]["budget"]
                lines.append(
                    f"- {report.MODE_LABELS.get(cmp['arm'], cmp['arm'])} − B0+ final "
                    f"{view.primary}: {_pt(q['mean'], sign=True)}{_ci_pt(q)} pt"
                )
            lines.append("")
        lines += [
            "### Step-time breakdown (s per update, steady state)",
            "",
            *_breakdown_lines(group),
            "",
            "### Realized staleness and correction metrics",
            "",
            *_staleness_lines(group),
            "",
            "### Seeds",
            "",
            *_seed_lines(group, runs, view),
            "",
        ]
    lines += [
        "## All attempts",
        "",
        "Failed, cancelled and superseded attempts stay listed; only the latest completed "
        "attempt of each (phase, arm, seed) enters a statistic.",
        "",
        *_attempt_lines(built),
        "",
    ]
    return "\n".join(lines)


def issue_table(built: Mapping[str, Any], view: ProtocolView) -> str:
    """The #872 summary table of the headline group, ready to paste."""

    if built["headline"] is None:
        return "No runs.\n"
    group = next(g for g in built["groups"] if [g["phase"], g["mode"]] == built["headline"])
    lines = [
        f"{'Full comparison' if group['phase'] == HEADLINE_PHASE else 'Not the full comparison'}"
        f", {_group_title(group)}; {view.primary} in points, paired Δ and "
        "ratios vs native with 95 % t intervals over seeds; time-to-target = median over "
        "seeds (censored = not reached).",
        "",
        *summary_table_lines(group, view),
        "",
    ]
    for row in group["arms"]:
        if row["arm"] == view.baseline_arm:
            continue
        rec = row["recommendation"]
        result = row.get("verdict") or {}
        lines.append(
            f"- **{row['label']}**: {result.get('verdict', '—')}; {rec['text']}"
            + ("" if not rec["notes"] else " " + " ".join(rec["notes"]))
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CSV


def per_seed_rows(built: Mapping[str, Any], view: ProtocolView) -> list[dict[str, Any]]:
    rows = []
    for run in built["_seed_runs"]:
        for bench in view.benchmark_ids:
            row: dict[str, Any] = {
                "run_id": run.run_id,
                "arm": run.summary.arm,
                "phase": run.summary.phase,
                "mode": run.summary.mode,
                "seed": run.seed,
                "benchmark": bench,
                "final": run.final.get(bench),
                "final_eval_se": run.final_se.get(bench),
                "step0": run.summary.step0.get(bench),
            }
            ttt = run.to_target.get(bench)
            row["reached"] = None if ttt is None else ttt["steps"].reached
            for metric in TTT_METRICS:
                row[f"{metric}_to_target"] = (
                    None if ttt is None or not ttt[metric].reached else ttt[metric].value
                )
                row[f"{metric}_at_end"] = run.end[metric]
            row["step_time_s"] = run.step_time_s
            for key, value in run.breakdown.items():
                row[f"breakdown_{key}_s"] = value
            row.update({f"staleness_{k}": v for k, v in run.staleness.items()})
            row.update(run.correction)
            row["stability_events"] = len(run.summary.events)
            rows.append(row)
    return rows


def paired_rows(built: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in built["groups"]:
        cmps = [r["vs_native"] for r in group["arms"] if r.get("vs_native")]
        cmps += group["vs_correction"]
        for cmp in cmps:
            base = {
                "phase": group["phase"],
                "mode": group["mode"],
                "arm": cmp["arm"],
                "ref": cmp["ref"],
            }
            for bench, blocks in cmp["quality"].items():
                for kind, block in blocks.items():
                    for p in block["per_seed"]:
                        rows.append(
                            {
                                **base,
                                "seed": p["seed"],
                                "benchmark": bench,
                                "metric": f"final_{kind}",
                                "arm_value": p["arm"],
                                "ref_value": p["ref"],
                                "diff": p["diff"],
                                "ratio": None,
                                "class": None,
                                "bound": None,
                            }
                        )
            for bench, metrics in cmp["cost"].items():
                for metric, block in metrics.items():
                    for p in block["per_seed"]:
                        rows.append(
                            {
                                **base,
                                "seed": p["seed"],
                                "benchmark": bench,
                                "metric": f"{metric}_to_target",
                                "arm_value": None,
                                "ref_value": None,
                                "diff": None,
                                "ratio": p["ratio"],
                                "class": p["class"],
                                "bound": p["bound"],
                            }
                        )
            for seed, ratio in zip(cmp["paired_seeds"], cmp["step_time_ratio"]["per_seed"]):
                rows.append(
                    {
                        **base,
                        "seed": seed,
                        "benchmark": None,
                        "metric": "step_time",
                        "arm_value": None,
                        "ref_value": None,
                        "diff": None,
                        "ratio": ratio,
                        "class": None,
                        "bound": None,
                    }
                )
    return rows


def summary_rows(built: Mapping[str, Any], view: ProtocolView) -> list[dict[str, Any]]:
    rows = []
    bench = view.primary
    for group in built["groups"]:
        for row in group["arms"]:
            cmp = row.get("vs_native") or {}
            quality = (cmp.get("quality") or {}).get(bench, {})
            cost = (cmp.get("cost") or {}).get(bench, {})
            out: dict[str, Any] = {
                "phase": group["phase"],
                "mode": group["mode"],
                "arm": row["arm"],
                "label": row["label"],
                "n_seeds": len(row["seeds"]),
                "final": row["final"][bench]["mean"],
                "final_sd": row["final"][bench]["sd"],
                "final_diff": quality.get("budget", {}).get("mean"),
                "final_diff_ci95": quality.get("budget", {}).get("ci95"),
                "final_diff_at_native_time": quality.get("at_ref_clock", {}).get("mean"),
            }
            for metric in TTT_METRICS:
                block = row["to_target"].get(bench, {}).get(metric, {})
                out[f"{metric}_to_target_median"] = block.get("median")
                out[f"{metric}_n_reached"] = block.get("n_reached")
                ratio = cost.get(metric, {})
                out[f"{metric}_ratio"] = ratio.get("mean")
                out[f"{metric}_ratio_ci95"] = ratio.get("ci95")
                out[f"{metric}_ratio_bounds"] = ratio.get("bounds")
            out["stability_events"] = row["stability"]["events"]
            out["failed_attempts"] = len(row["attempts"]["failed_or_cancelled"])
            out["step_time_s"] = row["step_time"]["mean"]
            out["step_time_ratio"] = (cmp.get("step_time_ratio") or {}).get("mean")
            out["step_time_ratio_ci95"] = (cmp.get("step_time_ratio") or {}).get("ci95")
            out["verdict"] = (row.get("verdict") or {}).get("verdict")
            out["recommendation"] = row["recommendation"]["id"]
            rows.append(out)
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            )


def jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value
