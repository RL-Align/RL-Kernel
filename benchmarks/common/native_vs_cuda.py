# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared parts of the benchmarks that time a public CUDA operator against its native reference."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from tabulate import tabulate

from benchmarks.common.profiler import PerformanceProfiler
from rl_engine.validation.common import summarize_kernel_drift

MODES = ("forward", "backward", "forward_backward")
REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_shape(value: str, expected: str, ndim: int | None = None) -> tuple[int, ...]:
    try:
        shape = tuple(int(dim) for dim in value.split("x"))
        if len(shape) != (ndim or len(shape)) or any(dim <= 0 for dim in shape):
            raise ValueError
        return shape
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"shapes must contain positive {expected}") from exc


def compare_bitwise(labels, expected, actual) -> dict:
    """Require equal shape, dtype and bytes (including signed zeros) for every labelled tensor."""
    accuracy = {}
    for label, reference, result in zip(labels, expected, actual, strict=True):
        if result.shape != reference.shape or result.dtype != reference.dtype:
            raise AssertionError(f"{label} shape or dtype differs from the eager reference")
        if not torch.equal(
            result.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)
        ):
            raise AssertionError(f"{label} differs from the eager reference")
        accuracy[label] = {
            "bitwise_equal": True,
            "max_abs_error": summarize_kernel_drift(result, reference)["max_abs_error"],
        }
    return accuracy


def _measure(profiler, fn, numel):
    # Use per-invocation CUDA events from the shared timer. The workload returns
    # None so an earlier output does not stay live.
    _, median_ms, std_ms = profiler._time_kernel(fn)
    if not math.isfinite(median_ms) or median_ms <= 0:
        raise RuntimeError(f"invalid accelerator-event latency: {median_ms}")
    profiler._sync()
    baseline = torch.cuda.memory_allocated(profiler.device)
    torch.cuda.reset_peak_memory_stats(profiler.device)
    fn()
    profiler._sync()
    peak = torch.cuda.max_memory_allocated(profiler.device)
    return {
        "elements_per_sec": numel * 1000 / median_ms,
        "median_ms": median_ms,
        "peak_extra_mib": (peak - baseline) / 1024**2,
        "peak_vram_gb": peak / 1024**3,
        "std_ms": std_ms,
    }


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            command, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _environment(module: str, args, target) -> dict:
    command = [sys.executable, "-m", module, "--device", args.device, "--dtypes", *args.dtypes]
    command += ["--shapes", *("x".join(map(str, shape)) for shape in args.shapes)]
    for flag in ("warmup", "repeat", "seed", "output_dir"):
        command += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
    return {
        "architecture": target.architecture,
        "command": shlex.join(command),
        "compute_capability": target.compute_capability,
        "device": str(torch.device(args.device)),
        "driver": _command_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
        "git_tracked_changes": _command_output(
            ["git", "status", "--porcelain", "--untracked-files=no"]
        ),
        "gpu": target.name,
        "limitations": [
            "Synthetic resident tensors; input generation and transfers are outside timing",
            "CPU scheduling and concurrent GPU work can affect measurements",
            "Operator API latency only; no full H3 or cross-GPU performance claim",
        ],
        "repeat": args.repeat,
        "runtime": torch.version.cuda,
        "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "total_memory_gib": target.total_memory_gb,
        "warmup": args.warmup,
    }


def add_arguments(parser, *, dtypes, default_dtypes, shape, default_shapes, warmup, repeat, name):
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtypes", nargs="+", choices=dtypes, default=default_dtypes)
    parser.add_argument("--shapes", nargs="+", type=shape, default=list(map(shape, default_shapes)))
    parser.add_argument("--warmup", type=int, default=warmup)
    parser.add_argument("--repeat", type=int, default=repeat)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmarks") / name)
    return parser


def run(args, *, module, make_ops, native_method, kernels, methodology, make_case) -> dict:
    """Check and time every (dtype, shape, mode).

    ``make_ops()`` returns the native and the CUDA operator. ``make_case(native, candidate,
    dtype_name, shape, generator)`` checks the accuracy and returns it with the element count,
    ``workload(op, mode)`` and further row fields.
    """
    if args.warmup < 0 or args.repeat < 1:
        raise ValueError("warmup must be non-negative and repeat must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("This benchmark requires an NVIDIA CUDA GPU; no fallback is timed")
    with torch.cuda.device(device):
        profiler = PerformanceProfiler(device=device, warmup=args.warmup, repeat=args.repeat)
        native, candidate = make_ops()
        reference = getattr(native, native_method)
        report = {
            "backends": {
                name: {
                    "actual_backend": backend,
                    "fallback": False,
                    "kernel_id": kernel_id,
                    "requested_backend": backend,
                    "wrapper": f"{type(op).__module__}.{type(op).__qualname__}",
                }
                for name, backend, op, kernel_id in (
                    ("cuda", "cuda", candidate, kernels),
                    (
                        "native",
                        "pytorch",
                        native,
                        f"{reference.__module__}.{reference.__qualname__}",
                    ),
                )
            },
            "environment": _environment(module, args, profiler.gpu_info),
            "methodology": methodology,
            "results": [],
        }
        for dtype_name in args.dtypes:
            for shape in args.shapes:
                generator = torch.Generator(device=device).manual_seed(args.seed)
                accuracy, numel, workload, fields = make_case(
                    native, candidate, dtype_name, shape, generator
                )
                for mode in MODES:
                    measurements = {}
                    for name, op in (("native", native), ("cuda", candidate)):
                        fn = workload(op, mode)
                        measurements[name] = _measure(profiler, fn, numel)
                        del fn  # Release any retained graph before the next path.
                    row = {
                        "accuracy": accuracy,
                        "cuda": measurements["cuda"],
                        "dtype": dtype_name,
                        "mode": mode,
                        "native": measurements["native"],
                        "numel": numel,
                        "shape": list(shape),
                        "speedup": measurements["native"]["median_ms"]
                        / measurements["cuda"]["median_ms"],
                        "status": "pass",
                        **fields,
                    }
                    report["results"].append(row)
                    print(f"{dtype_name} {shape} {mode}: {row['speedup']:.2f}x", flush=True)
                del workload  # Release this shape's tensors before the next one is built.
    return report


def markdown(report: dict, *, title, shape_header, inputs, timing, extra_note, contents) -> str:
    """Render the saved measurements without recomputing or filtering results."""
    env = report["environment"]
    rows = [
        (
            result["dtype"],
            "x".join(map(str, result["shape"])),
            result["mode"],
            result["native"]["median_ms"],
            result["cuda"]["median_ms"],
            f"{result['speedup']:.2f}x",
            result["native"]["peak_extra_mib"],
            result["cuda"]["peak_extra_mib"],
            result["status"],
        )
        for result in report["results"]
    ]
    headers = ("Dtype", shape_header, "Mode", "Native ms", "CUDA ms", "Speedup")
    headers += ("Native extra MiB", "CUDA extra MiB", "Status")
    driver = (env["driver"] or "unavailable").replace("\n", "; ")
    sections = [
        f"# {title}",
        f"{env['gpu']} ({env['architecture']}, compute capability {env['compute_capability']}); "
        f"driver {driver}, CUDA {env['runtime']}, PyTorch {env['torch']}. "
        f"Commit: `{env['git_commit'] or 'unavailable'}`.",
        f"PerformanceProfiler CUDA-event medians; {env['warmup']} warmups and "
        f"{env['repeat']} measured calls per backend. Seed {env['seed']}; contiguous inputs"
        f"{inputs}",
        f"{timing} Speedup is eager PyTorch / CUDA; below 1 means CUDA is slower.",
        "Extra peak MiB excludes inputs and any prebuilt graph. Status pass means the "
        f"workload completed after accuracy checks.{extra_note}",
        tabulate(
            rows,
            headers=headers,
            tablefmt="github",
            floatfmt=("", "", "", ".6f", ".6f", "", ".3f", ".3f", ""),
        ),
        "Reproduce from the repository root after building the CUDA extension:",
        f"```bash\n{env['command']}\n```",
        "\n".join(f"- {item}." for item in env["limitations"]),
        f"[results.json](results.json) includes {contents}, accuracy, timing standard deviation, "
        "elements/s, extra peak MiB and total peak allocated GiB (PyTorch allocations, not "
        "reserved memory or device usage).",
    ]
    return "\n\n".join(sections) + "\n"


def write_report(args, report: dict, text: str) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Reports saved to {args.output_dir}")
