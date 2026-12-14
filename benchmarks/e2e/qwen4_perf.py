# SPDX-License-Identifier: Apache-2.0
"""Compare paired Qwen4 CUDA GRPO runs. See benchmarks/README.md for collection."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair


def measure_step(step, metrics, requests, peak_bytes):
    """Collect final vLLM RequestOutputs and one peak allocation per CUDA rank."""
    return complete_step(step, metrics, [measure_request(r) for r in requests], peak_bytes)


def measure_request(request):
    """Extract the request before verl converts it to TokenOutput."""
    stats = request.metrics
    if not request.finished or len(request.outputs) != 1 or stats is None:
        raise ValueError("need a finished single-output request with vLLM metrics")
    if stats.num_preemptions or stats.is_corrupted:
        raise ValueError("invalid or preempted request")
    # These three timestamps share the engine core's monotonic clock.
    # arrival_time and TTFT include queueing and use a different clock.
    prompt = json.dumps(list(request.prompt_token_ids)).encode()
    return {
        "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
        "prompt_tokens": len(request.prompt_token_ids),
        "output_tokens": len(request.outputs[0].token_ids),
        "prefill_s": stats.first_token_ts - stats.scheduled_ts,
        "decode_s": stats.last_token_ts - stats.first_token_ts,
    }


def complete_step(step, metrics, samples, peak_bytes):
    """Join server timings to global metrics after verl stops the step timer."""
    return {
        "step": step,
        "tokens": metrics["perf/total_num_tokens"],
        "seconds": metrics["perf/time_per_step"],
        "peak_bytes": list(peak_bytes),
        "requests": samples,
    }


def _positive(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected positive finite {field}")
    return value


def _workload(step, num_gpus):
    if type(step["step"]) is not int or type(step["tokens"]) is not int or not step["requests"]:
        raise ValueError("missing GRPO tokens or requests")
    _positive(step["tokens"], "tokens")
    _positive(step["seconds"], "step time")
    if len(step["peak_bytes"]) != num_gpus:
        raise ValueError("missing rank memory")
    for peak in step["peak_bytes"]:
        _positive(peak, "peak bytes")
    workload = []
    for req in step["requests"]:
        n, m = req["prompt_tokens"], req["output_tokens"]
        if type(n) is not int or type(m) is not int or n < 1 or m < 2:
            raise ValueError("need at least one prompt and two output tokens per request")
        _positive(req["prefill_s"], "prefill")
        _positive(req["decode_s"], "decode")
        if not re.fullmatch("[0-9a-f]{64}", req["prompt_sha256"]):
            raise ValueError("invalid prompt digest")
        workload.append((req["prompt_sha256"], n, m))
    if sum(n + m for _, n, m in workload) != step["tokens"]:
        raise ValueError("incomplete step: request and verl token totals differ")
    return step["step"], step["tokens"], sorted(workload)


def _summary(steps):
    seconds = math.fsum(s["seconds"] for s in steps)
    requests = [req for step in steps for req in step["requests"]]
    return {
        "steps": len(steps),
        "tokens_per_s": sum(s["tokens"] for s in steps) / seconds,
        "grpo_steps_per_s": len(steps) / seconds,
        "median_step_s": median(s["seconds"] for s in steps),
        "median_prefill_ms": 1000 * median(r["prefill_s"] for r in requests),
        "median_decode_ms": 1000 * median(r["decode_s"] for r in requests),
        "median_decode_ms_per_token": 1000
        * median(r["decode_s"] / (r["output_tokens"] - 1) for r in requests),
        "peak_allocated_gib": max(max(s["peak_bytes"]) for s in steps) / 2**30,
    }


def compare(native, rlk, *, warmup=0):
    """Match the entire run, including warmup. Keep parity independent of throughput."""
    if (native["engine"], rlk["engine"]) != ("veomni", "rlkernel"):
        raise ValueError("expected veomni and rlkernel runs in that order")
    config = native["config"]
    for field in ("gpus", "revisions", "layout", "sampling", "grpo", "environment"):
        if not config.get(field):
            raise ValueError(f"missing {field}")
    if not isinstance(config["gpus"], list) or config != rlk["config"]:
        raise ValueError("unmatched run configuration")
    profile = PrecisionPair.from_dict(config["precision"])
    profile.check_gate(release=True)
    if profile.backend != "cuda" or config["r3"] is not True or config["mtp"] is not False:
        raise ValueError("expected CUDA R3 with MTP off")
    a, b = native["steps"], rlk["steps"]
    if type(warmup) is not int or not 0 <= warmup < len(a) or len(a) != len(b):
        raise ValueError("need paired steps after warmup")
    count = len(config["gpus"])
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if type(left["step"]) is not int or left["step"] != a[0]["step"] + i:
            raise ValueError("expected consecutive GRPO steps")
        if _workload(left, count) != _workload(right, count):
            raise ValueError(f"workload mismatch at GRPO step {left['step']}")
    baseline = _summary(a[warmup:])
    candidate = _summary(b[warmup:])
    return {
        "config": config,
        "warmup": warmup,
        "veomni": baseline,
        "rlkernel": candidate,
        "throughput_ratio": candidate["tokens_per_s"] / baseline["tokens_per_s"],
        "peak_delta_gib": candidate["peak_allocated_gib"] - baseline["peak_allocated_gib"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("rlkernel", type=Path)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    report = compare(
        json.loads(args.native.read_text()),
        json.loads(args.rlkernel.read_text()),
        warmup=args.warmup,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
