# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the h3_sigma_schedule operator (RFC #420).

Operator-only microbenchmark: builds sigma grids for N in {25, 50, 1000,
1000000} x shift in {3.0, 12.0} on two paths of the PyTorch reference:

* path A — grid built on CPU, outputs stay on CPU;
* path B — grid built on CPU, sigmas and timesteps moved to the target GPU
  via the operator's ``device`` argument (what ``get_op`` serves on every
  platform: build + host-to-device copy).

Timing semantics (deliberately conservative): **per-call end-to-end host
wall latency**. Each call is timed individually with ``time.perf_counter``
around the whole ``op()`` call — including Python dispatch and host
allocations — and, for path B, one ``torch.cuda.synchronize()`` before
starting each sample (so prior async work cannot leak into the window) and
one after the call (so the call's device work is complete before the clock
stops). Reported per case: raw per-call samples, mean, median, standard
deviation, min, and max. The median is the headline number; mean and raw
samples are recorded so outliers stay visible. No CUDA events are used,
because they cannot see the host-side part of the call. Timed samples start
only after per-case warmup. The benchmark calls the op class directly
(registry bypassed for timing); registry-entry identity and correctness are
pinned by tests/runtime/ and tests/reference/minimax_h3/.

Path B needs only torch and a device, so it is measured on every GPU host;
without any CUDA/HIP device (``torch.cuda.is_available()`` false) it is
skipped. The script runs from an uninstalled checkout (it bootstraps the
repository root onto ``sys.path``).

N=1000000 is a dedup stress case, not a typical workload. No model,
checkpoint, or tokenizer is loaded.

Example:

    python benchmarks/models/benchmark_h3_sigma_schedule.py --samples 100
    CUDA_VISIBLE_DEVICES=0 python benchmarks/models/benchmark_h3_sigma_schedule.py \
        --samples 100 --json /tmp/h3_sigma_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # uninstalled checkout

import torch  # noqa: E402

_SIZES = [25, 50, 1000, 1000000]
_SHIFTS = [3.0, 12.0]


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _time_calls(call, samples: int, *, device_sync: bool) -> dict:
    """Per-call end-to-end host wall latency; raw samples plus summary stats."""

    raw_ms: list[float] = []
    for _ in range(samples):
        if device_sync:
            torch.cuda.synchronize()  # no prior async work leaks into this window
        start = time.perf_counter()
        call()
        if device_sync:
            torch.cuda.synchronize()  # the call's device work is done before stop
        raw_ms.append((time.perf_counter() - start) * 1e3)
    return {
        "samples_raw_ms": [round(value, 6) for value in raw_ms],
        "mean_ms": statistics.fmean(raw_ms),
        "median_ms": statistics.median(raw_ms),
        "stdev_ms": statistics.stdev(raw_ms) if len(raw_ms) > 1 else 0.0,
        "min_ms": min(raw_ms),
        "max_ms": max(raw_ms),
    }


def _reference_op():
    from rl_engine.reference.minimax_h3.sigma_schedule import NativeH3SigmaScheduleOp

    return NativeH3SigmaScheduleOp()


def _time_reference(samples: int, warmup: int, *, device) -> dict[str, dict]:
    # Path A when device is None (outputs stay on CPU); path B when device is
    # "cuda" (same CPU build, then sigmas/timesteps moved by the operator).
    op = _reference_op()
    results = {}
    for n in _SIZES:
        for shift in _SHIFTS:
            for _ in range(warmup):
                op(n, shift=shift, device=device)
            if device is not None:
                torch.cuda.synchronize()
            call = partial(op, n, shift=shift, device=device)
            results[f"N={n},shift={shift:g}"] = _time_calls(
                call, samples, device_sync=device is not None
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=_positive_int, default=100)
    parser.add_argument("--warmup", type=_positive_int, default=5)
    parser.add_argument("--json", default=None, help="optional output path")
    args = parser.parse_args(argv)

    has_gpu = torch.cuda.is_available()
    report: dict = {
        "operator": "h3_sigma_schedule",
        "timing": (
            "per-call end-to-end host wall latency; the GPU path syncs before each "
            "sample and after each call"
        ),
        "entry": "direct op construction; registry bypassed for timing (identity pinned by tests)",
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0) if has_gpu else "cpu-only",
        "n_gpu_devices": torch.cuda.device_count() if has_gpu else 0,
        "samples": args.samples,
        "warmup": args.warmup,
        "sizes": _SIZES,
        "shifts": _SHIFTS,
        "stress_case_note": "N=1000000 is a dedup stress case, not a typical H3 workload",
    }

    print(
        f"path A (reference, cpu build, cpu outputs): {args.samples} calls x {_SIZES} x {_SHIFTS}"
    )
    report["path_a_reference_cpu"] = _time_reference(args.samples, args.warmup, device=None)

    if not has_gpu:
        skip = "no CUDA/HIP device (torch.cuda.is_available() is False)"
        report["path_b_reference_cpu_build_then_copy_to_gpu"] = {"skipped": skip}
        print("path B: skipped — no CUDA/HIP device in this process")
    else:
        print(f"path B (reference, cpu build, outputs moved to gpu): {args.samples} calls")
        report["path_b_reference_cpu_build_then_copy_to_gpu"] = _time_reference(
            args.samples, args.warmup, device="cuda"
        )

    for section in (
        "path_a_reference_cpu",
        "path_b_reference_cpu_build_then_copy_to_gpu",
    ):
        for key, value in report[section].items():
            if isinstance(value, dict) and "median_ms" in value:
                print(f"{section:>44s} {key:>20s}: {value['median_ms']:.4f} ms/call (median)")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
