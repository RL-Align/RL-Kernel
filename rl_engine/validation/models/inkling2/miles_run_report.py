# SPDX-License-Identifier: Apache-2.0
"""INK-55/66/72: turn one recorded Miles GRPO run into the paired-gate report inputs.

The same collector serves the native and the strict arm, so both reports carry the
same field definitions. It reads only files the run wrote:

  train.log          Miles ``step N`` / ``rollout N`` / ``perf N`` metric lines
  gpu_mem*.csv       ``nvidia-smi --query-gpu=timestamp,index,memory.used`` samples
  sglang_metrics*.jsonl  optional: periodic scrapes of each engine's Prometheus counters
  dump/              optional ``--dump-details`` output (policy_loss_debug, rollout_data)
  readback/          optional strict-arm readback: ``*.jsonl``, one line per model forward
                     (``t``, ``side``, ``logical_visits``, ``complete``, ``fallback_free``)

Field definitions:
  bit_mismatches     selected tokens whose FP32 rollout and trainer logprob bit patterns
                     differ (+0.0 vs -0.0 counts as a mismatch, as in INK-59 exports)
  value_mismatches   selected tokens whose values differ (+0.0 == -0.0)
  replay_sha256      SHA-256 of the dumped ``rollout_data/<step>.pt``
  prefill_ms         mean SGLang time-to-first-token in the step window (includes queueing)
  decode_ms          mean SGLang inter-token latency in the step window
  peak_memory_bytes  max whole-GPU memory over all GPUs and samples in the step window
  step window        from the end of the previous step to the end of this one
  fallback_free      strict arm: every readback forward in the step window recorded 48 visits
                     with no fallback (False when the window has no readback line)
  logical_visits     strict arm: fewest visits any readback forward in the window recorded
  contract_agrees    strict arm: every readback forward in the window (trainer and rollout)
                     recorded ``arith`` and ``ptxas`` (``inkling2_strict_env.ptxas_record``),
                     all with one value each; ``arith`` / ``ptxas`` list the values seen

Clocks: ``train.log`` and ``nvidia-smi`` stamp the node's local time, while the SGLang scrapes
and the readback carry epoch seconds (``t``). Pass ``--log-utc-offset`` (e.g. ``+01:00``) when
the nodes do not run on UTC; otherwise every step window is shifted by that offset. A strict
run whose readback lines all fall outside the step windows is refused for that reason.
"""

import argparse
import ast
import collections
import datetime
import glob
import hashlib
import json
import os
import re
from pathlib import Path

LINE = re.compile(
    r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) [^\]]*\]"
    r"[^\n]*?(step|rollout|perf) (\d+): (\{[^\n]*\})"
)
CALL = re.compile(r"rank_(\d+)_call_(\d+)\.pt$")
LATENCY = ("time_to_first_token_seconds", "inter_token_latency_seconds")
PERF_KEYS = (
    "perf/rollout_time",
    "perf/train_time",
    "perf/actor_train_time",
    "perf/log_probs_time",
    "perf/update_weights_time",
    "perf/tokens_per_gpu_per_sec",
    "rollout/truncated_ratio",
)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def parse_utc_offset(text: str) -> float:
    """``Z``, ``+HH:MM``, ``-HHMM`` ... -> seconds the log clock is ahead of UTC."""
    if text in ("Z", "z"):
        return 0.0
    m = re.fullmatch(r"([+-])(\d\d):?(\d\d)", text)
    if not m or int(m[3]) >= 60:
        raise ValueError(f"UTC offset must look like +01:00, got {text!r}")
    return (1 if m[1] == "+" else -1) * (3600 * int(m[2]) + 60 * int(m[3]))


def _utc(text: str, fmt: str, utc_offset: float = 0.0) -> float:
    """Epoch seconds of a stamp written in a clock ``utc_offset`` seconds ahead of UTC."""
    stamp = datetime.datetime.strptime(text, fmt).replace(tzinfo=datetime.timezone.utc)
    return stamp.timestamp() - utc_offset


def parse_train_log(text: str, utc_offset: float = 0.0):
    """Return ({step: merged metrics}, {step: end time}) for steps with a step_time."""
    rows: dict[int, dict] = collections.defaultdict(dict)
    end: dict[int, float] = {}
    for stamp, kind, n, body in LINE.findall(text):
        body = re.sub(r"\b(nan|inf)\b", "None", body.rstrip())
        try:
            values = ast.literal_eval(body)
        except (ValueError, SyntaxError):
            continue
        rows[int(n)].update(values)
        if kind == "perf" and "perf/step_time" in values:
            end[int(n)] = _utc(stamp, "%Y-%m-%d %H:%M:%S.%f", utc_offset)
    return dict(rows), end


def step_windows(rows, end):
    steps = sorted(end)
    if not steps:
        raise ValueError("no completed step in train.log")
    start = {steps[0]: end[steps[0]] - rows[steps[0]]["perf/step_time"]}
    for prev, step in zip(steps, steps[1:]):
        start[step] = end[prev]
    return steps, start


def read_gpu_memory(paths, utc_offset: float = 0.0):
    samples = []
    for path in paths:
        for line in open(path):
            parts = line.split(", ")
            if len(parts) < 3 or not parts[2].endswith("MiB"):
                continue
            t = _utc(parts[0], "%Y/%m/%d %H:%M:%S.%f", utc_offset)
            samples.append((t, int(parts[2].split()[0]) << 20))
    return samples


def read_latency_scrapes(paths, engines: int):
    """One series per scrape file (one file per node): each scrape's cumulative counters
    summed over its engines, keeping only scrapes that reached all ``engines`` of that file."""
    series = []
    for path in paths:
        rows = []
        for line in open(path):
            scrape = json.loads(line)
            agg: collections.Counter = collections.Counter()
            seen = 0
            for value in scrape.values():
                if isinstance(value, dict) and LATENCY[0] + "_sum" in value:
                    agg.update(value)
                    seen += 1
            if seen == engines:
                rows.append((scrape["t"], agg))
        series.append(rows)
    return series


def window_latency(series, start, end):
    """Mean TTFT / ITL in ms over the window, from counter deltas summed over all series."""
    delta = collections.Counter()
    for scrapes in series:
        before = [agg for t, agg in scrapes if t <= start + 1]
        inside = [agg for t, agg in scrapes if start - 5 <= t <= end + 25]
        if not before or not inside:
            return None, None
        delta.update(inside[-1])
        delta.subtract(before[-1])
    out = []
    for key in LATENCY:
        count = delta[key + "_count"]
        out.append(1e3 * delta[key + "_sum"] / count if count > 0 else None)
    return tuple(out)


def read_readback(root: Path):
    """All readback lines under ``root`` (one JSON object per model forward)."""
    lines = []
    for path in sorted(glob.glob(str(root / "**" / "*.jsonl"), recursive=True)):
        for line in open(path):
            if line.strip():
                lines.append(json.loads(line))
    return lines


def step_provenance(lines, steps, start, end):
    """Per logged step: the strict visit/fallback evidence of the forwards in its window."""
    out = {}
    for step in steps:
        inside = [x for x in lines if start[step] < x["t"] <= end[step]]
        out[step] = {
            "fallback_free": bool(inside)
            and all(x["complete"] and x["fallback_free"] for x in inside),
            "logical_visits": min((x["logical_visits"] for x in inside), default=0),
            "readback_forwards": len(inside),
            "readback_sides": sorted({x["side"] for x in inside}),
            "fallbacks": sorted({f for x in inside for f in x.get("fallbacks", ())}),
            **_contract(inside),
        }
    return out


def _contract(lines):
    """One arithmetic contract and one ptxas choice across every forward of the window."""
    arith = {x.get("arith") for x in lines}
    ptxas = {json.dumps(x.get("ptxas"), sort_keys=True) for x in lines}
    complete = bool(lines) and all("arith" in x and "ptxas" in x for x in lines)
    return {
        "contract_agrees": complete and len(arith) == 1 and len(ptxas) == 1,
        "arith": sorted(a for a in arith if a is not None),
        "ptxas": [json.loads(p) for p in sorted(ptxas)],
    }


def dump_step_metrics(dump: Path, steps, rows):
    """Per-step selected-token counts from ``--dump-details``; calls are grouped per step."""
    import torch

    files = collections.defaultdict(list)
    for path in glob.glob(str(dump / "policy_loss_debug" / "rank_*_call_*.pt")):
        match = CALL.search(path)
        if match is not None:
            files[int(match.group(2))].append(path)
    calls = sorted(files)
    if not calls or len(calls) % len(steps):
        raise ValueError("dump calls do not divide evenly into the logged steps")
    per_step = len(calls) // len(steps)
    out = []
    for i, step in enumerate(steps):
        tokens = values = bits = 0
        paths = [p for c in calls[i * per_step : (i + 1) * per_step] for p in files[c]]
        for path in paths:
            for sample in torch.load(path, weights_only=False, map_location="cpu")["samples"]:
                mask = sample["local_loss_mask"].bool().flatten()
                train = sample["old_log_probs"].flatten()[mask].float()
                rollout = sample["rollout_log_probs"].flatten()[mask].float()
                tokens += train.numel()
                values += int((train != rollout).sum())
                bits += int((train.view(torch.int32) != rollout.view(torch.int32)).sum())
        replay = dump / "rollout_data" / f"{step}.pt"
        out.append(
            {
                "step": i + 1,
                "log_step": step,
                "selected_tokens": tokens,
                "bit_mismatches": bits,
                "value_mismatches": values,
                "replay_sha256": sha256_file(replay) if replay.exists() else None,
                "loss": rows[step]["train/loss"],
                "reward": rows[step]["rollout/raw_reward"],
                "kl": rows[step]["train/train_rollout_kl"],
                "dump_files": len(paths),
            }
        )
    return out


def collect(
    run: Path,
    identity: dict,
    *,
    warmup: int = 1,
    dump: Path | None = None,
    engines: int | None = None,
    samples_per_step: int = 256,
    readback: Path | None = None,
    utc_offset: float = 0.0,
):
    """Return (performance report, e2e report or None) for one run directory.

    ``utc_offset``: seconds the clock of ``train.log`` / ``gpu_mem*.csv`` is ahead of UTC.
    """
    rows, end = parse_train_log((run / "train.log").read_text(errors="replace"), utc_offset)
    steps, start = step_windows(rows, end)
    memory = read_gpu_memory(sorted(glob.glob(str(run / "gpu_mem*.csv"))), utc_offset)
    scrape_files = sorted(glob.glob(str(run / "sglang_metrics*.jsonl")))
    if engines is None:  # engines split evenly over the per-node scrape files
        engines = identity["gpu_count"] // identity["rollout_tp"] // max(len(scrape_files), 1)
    series = read_latency_scrapes(scrape_files, engines)
    meta = {
        **identity,
        "capture_mode": "real-weight",
        "steps": len(steps),
        "warmup_steps": warmup,
        "log_utc_offset_seconds": utc_offset,
    }
    samples = []
    for step in steps[warmup:]:
        prefill, decode = window_latency(series, start[step], end[step])
        peak = max((b for t, b in memory if start[step] <= t <= end[step]), default=None)
        samples.append(
            {
                "step": step,
                "generated_tokens": int(
                    round(rows[step]["rollout/response_lengths"] * samples_per_step)
                ),
                "step_seconds": rows[step]["perf/step_time"],
                "prefill_ms": prefill,
                "decode_ms": decode,
                "peak_memory_bytes": peak,
                **{k: rows[step].get(k) for k in PERF_KEYS},
            }
        )
    missing = [
        s["step"]
        for s in samples
        if None in (s["prefill_ms"], s["decode_ms"], s["peak_memory_bytes"])
    ]
    perf = {**meta, "samples": samples, "missing_latency_or_memory_steps": missing}
    e2e = None if dump is None else {**meta, "step_metrics": dump_step_metrics(dump, steps, rows)}
    if readback is not None:
        lines = read_readback(readback)
        provenance = step_provenance(lines, steps, start, end)
        if lines and not any(p["readback_forwards"] for p in provenance.values()):
            raise ValueError(
                f"none of the {len(lines)} readback lines falls in a step window: the train.log"
                " stamps are probably local time; pass --log-utc-offset"
            )
        perf["provenance"] = [{"step": step, **provenance[step]} for step in steps]
        if e2e is not None:
            for row in e2e["step_metrics"]:
                row.update(provenance[row["log_step"]])
    return perf, e2e


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output prefix, e.g. reports/native_100")
    p.add_argument("--mode", choices=("native", "strict"), required=True)
    p.add_argument("--platform", choices=("cuda", "rocm"), required=True)
    p.add_argument("--hardware", required=True)
    p.add_argument("--gpu-count", type=int, required=True)
    p.add_argument("--ep", type=int, required=True)
    p.add_argument("--rollout-tp", type=int, default=1)
    p.add_argument("--miles-revision", required=True)
    p.add_argument("--sglang-revision", required=True)
    p.add_argument("--checkpoint-sha256", required=True, help="digest of the BF16 tensor-hash list")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--recipe", type=Path, required=True, help="the launch script that was run")
    p.add_argument("--dump", type=Path)
    p.add_argument("--readback", type=Path, help="strict arm: readback directory")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--engines", type=int, help="SGLang engines per scrape file (default: all)")
    p.add_argument(
        "--log-utc-offset",
        default="+00:00",
        help="UTC offset of the train.log / nvidia-smi clock, e.g. +01:00 (default: UTC)",
    )
    a = p.parse_args()
    identity = dict(
        mode=a.mode,
        platform=a.platform,
        hardware=a.hardware,
        gpu_count=a.gpu_count,
        ep=a.ep,
        rollout_tp=a.rollout_tp,
        precision="bf16-dequant",
        miles_revision=a.miles_revision,
        sglang_revision=a.sglang_revision,
        checkpoint_sha256=a.checkpoint_sha256,
        dataset_sha256=sha256_file(a.dataset),
        recipe_sha256=sha256_file(a.recipe),
    )
    perf, e2e = collect(
        a.run,
        identity,
        warmup=a.warmup,
        dump=a.dump,
        engines=a.engines,
        readback=a.readback,
        utc_offset=parse_utc_offset(a.log_utc_offset),
    )
    os.makedirs(a.out.parent, exist_ok=True)
    Path(f"{a.out}_perf.json").write_text(json.dumps(perf, indent=1))
    if e2e is not None:
        Path(f"{a.out}_e2e.json").write_text(json.dumps(e2e, indent=1))
    print(
        json.dumps(
            {
                "steps": perf["steps"],
                "missing": perf["missing_latency_or_memory_steps"],
                "e2e": e2e is not None,
            }
        )
    )


if __name__ == "__main__":
    main()
