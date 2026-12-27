# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark softcapped logprob with automatic or pinned forward schedules."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.profiler import GPUTargetInfo, PerformanceProfiler  # noqa: E402
from rl_engine.contracts.numerical import load_contract, resolve_tolerance  # noqa: E402
from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING  # noqa: E402
from rl_engine.contracts.operators.softcapped_selected_logprob import (  # noqa: E402
    TILE_SIZE,
    validate_inputs,
)
from rl_engine.reference.logprob.softcapped_selected_logprob import (  # noqa: E402
    NativeSoftcappedSelectedLogprobOp,
)

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
MODES = ("forward", "backward", "forward_backward")
DEFAULT_SHAPES = ("1x1025", "1x262144", "16x262144", "128x262144", "1024x262144")
WIDE_ROWS = (1, 16, 128, 512, 1024, 1025, 2048, 4096, 8192, 16384, 32768, 65536)
# Bound temporary FP32 tensors in data generation and validation to 1 GiB each.
CHECK_ELEMENTS = 1 << 28


def _original_logprob(logits, token_ids, *, softcap):
    """Keep the original eager log_softmax and autograd for timing and FP32 comparisons."""
    validate_inputs(logits, token_ids, softcap)
    divisor = torch.tensor(softcap, device=logits.device, dtype=torch.float32)
    scores = softcap * torch.tanh(logits.to(torch.float32) / divisor)
    return torch.log_softmax(scores, dim=-1).gather(1, token_ids[:, None]).squeeze(1)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _shape(value: str) -> tuple[int, int]:
    try:
        rows, vocab = map(int, value.split("x"))
        if rows <= 0 or vocab <= 0:
            raise ValueError
        return rows, vocab
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shape must be positive MxV, e.g. 16x262144") from exc


def _make_workload(op, logits, token_ids, upstream, mode, *, softcap: float):
    """Prepare inputs/graphs outside timing; discard results without accumulating .grad."""
    if mode == "forward":

        @torch.no_grad()
        def forward():
            op(logits, token_ids, softcap=softcap)

        return forward

    leaf = logits.detach().requires_grad_(True)
    if mode == "backward":
        output = op(leaf, token_ids, softcap=softcap)

        def backward():
            torch.autograd.grad(output, leaf, grad_outputs=upstream, retain_graph=True)

        return backward
    if mode == "forward_backward":

        def forward_backward():
            torch.autograd.grad(op(leaf, token_ids, softcap=softcap), leaf, grad_outputs=upstream)

        return forward_backward
    raise ValueError(f"unknown mode: {mode}")


def _validation_rows(shape):
    """Keep the entire vocabulary together even when a single row exceeds the budget."""
    return min(shape[0], max(1, CHECK_ELEMENTS // shape[1]))


def _make_logits(shape, dtype, device, generator):
    """Generate FP32 samples in row batches, then round to the requested storage dtype."""
    logits = torch.empty(shape, dtype=dtype, device=device)
    for batch in logits.split(_validation_rows(shape)):
        samples = torch.randn(batch.shape, device=device, dtype=torch.float32, generator=generator)
        batch.copy_(samples.mul_(30.0))
        del samples
    return logits


def _check_accuracy(reference_op, candidate, logits, token_ids, upstream, **options):
    """Check every row without retaining full-size gradients for multiple implementations."""
    rows = _validation_rows(logits.shape)
    errors = {}
    for start in range(0, logits.shape[0], rows):
        batch = slice(start, start + rows)
        current = _check_batch(
            reference_op, candidate, logits[batch], token_ids[batch], upstream[batch], **options
        )
        for label, result in current.items():
            if label not in errors or result["max_abs_error"] > errors[label]["max_abs_error"]:
                errors[label] = result
    return errors


def _check_batch(
    reference_op,
    candidate,
    logits,
    token_ids,
    upstream,
    *,
    softcap: float,
    strategy_candidates=(),
    check_saved_statistics=False,
):
    """Check FP32 accuracy and compare any additional schedules bit for bit."""

    def evaluate(op, values, *, capture_statistics=False):
        leaf = values.detach().requires_grad_(True)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            output = op(leaf, token_ids, softcap=softcap)
            results = {"output": output.detach()}
            if capture_statistics:
                _, _, row_max, log_sum = output.grad_fn.saved_tensors
                results.update(row_max=row_max.detach(), log_sum_exp_shifted=log_sum.detach())
            results["gradient"] = torch.autograd.grad(output, leaf, upstream.float())[0]
        return results

    def check_inference(op, expected, name):
        for context in (torch.no_grad(), torch.inference_mode()):
            with context:
                inferred = op(logits, token_ids, softcap=softcap)
            _assert_same_bits(inferred, expected, f"{name} training/inference output")

    # Promote only the reference so its gradient stays FP32 on the same quantized inputs.
    expected = evaluate(reference_op, logits.float())
    actual = evaluate(candidate, logits, capture_statistics=check_saved_statistics)
    errors = {}
    contract = load_contract()
    for label, judgment, dtype, shape in (
        ("output", "forward_accuracy", torch.float32, logits.shape[:1]),
        ("gradient", "gradient_accuracy", logits.dtype, logits.shape),
    ):
        result, reference = actual[label], expected[label]
        if result.shape != shape or result.dtype != dtype:
            raise AssertionError(
                f"{label}: expected {shape} {dtype}, got {result.shape} {result.dtype}"
            )
        tolerance = resolve_tolerance(contract, judgment=judgment, op_class="logprob", dtype=dtype)
        result = result.float()
        torch.testing.assert_close(result, reference, atol=tolerance.atol, rtol=tolerance.rtol)
        errors[label] = {
            "max_abs_error": (result - reference).abs().max().item(),
            "atol": tolerance.atol,
            "rtol": tolerance.rtol,
        }

    check_inference(candidate, actual["output"], "candidate")
    for name, op in strategy_candidates:
        other = evaluate(op, logits, capture_statistics=check_saved_statistics)
        for label, gold in actual.items():
            _assert_same_bits(other[label], gold, f"{name} {label}")
        check_inference(op, other["output"], name)
    return errors


def _assert_same_bits(actual, expected, label):
    """Compare all bytes without rounding; singleton strided views need a copy."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"Shape or dtype mismatch: {label}")
    actual = actual.detach().clone(memory_format=torch.contiguous_format).view(torch.uint8)
    expected = expected.detach().clone(memory_format=torch.contiguous_format).view(torch.uint8)
    if not torch.equal(actual, expected):
        raise AssertionError(f"Bitwise mismatch: {label}")


def _case_plan(args):
    providers = ["original", "native", "triton"]
    compare = args.compare_strategies and any(mode != "backward" for mode in args.modes)
    if compare:
        providers.extend(("row", "parallel"))
    cases = len(args.dtypes) * len(args.shapes)
    per_case = sum(3 if mode == "backward" else len(providers) for mode in args.modes)
    return {
        "softcap": args.softcap,
        "dtypes": args.dtypes,
        "shapes": [list(shape) for shape in args.shapes],
        "modes": args.modes,
        "case_count": cases,
        "measurement_count": cases * len(args.modes),
        "compare_forward_strategies": compare,
        "forward_timing_rounds": args.rounds if compare else 1,
        "comparison_providers": providers,
        "provider_measurement_count": cases * per_case,
    }


def _measure(profiler, fn):
    """Use the shared event timer, then measure allocation in a separate call."""
    _, median_ms, std_ms = profiler._time_kernel(fn)
    if not math.isfinite(median_ms) or median_ms <= 0:
        raise RuntimeError(f"invalid accelerator-event latency: {median_ms}")
    # Inputs and any retained backward graph are already part of the baseline.
    # fn returns None, so outputs do not remain live between invocations.
    profiler._sync()
    baseline = torch.cuda.memory_allocated(profiler.device)
    torch.cuda.reset_peak_memory_stats(profiler.device)
    fn()
    profiler._sync()
    peak = torch.cuda.max_memory_allocated(profiler.device) - baseline
    return {"median_ms": median_ms, "std_ms": std_ms, "peak_extra_mib": peak / 1024**2}


def _measure_providers(profiler, providers, logits, ids, upstream, *, softcap, mode, rounds=None):
    """Measure once by default. For schedule comparisons, rotate the providers each round."""
    samples = {name: [] for name, _ in providers}
    measurements = {}
    count = rounds or 1
    for index in range(count):
        start = index * len(providers) // count
        for position, (name, op) in enumerate(providers[start:] + providers[:start]):
            if name in measurements:
                continue
            try:
                # The retained graph lives only for this call, including on OOM.
                sample = _measure(
                    profiler, _make_workload(op, logits, ids, upstream, mode, softcap=softcap)
                )
            except torch.cuda.OutOfMemoryError:
                measurements[name] = {"status": "oom"}
                continue
            if rounds is not None:
                sample.update(round=index, position=position)
            samples[name].append(sample)
    for name, round_samples in samples.items():
        if name in measurements:
            continue
        if rounds is None:
            measurements[name] = round_samples[0]
            continue
        deviations = [sample["std_ms"] for sample in round_samples if sample["std_ms"] is not None]
        times = [sample["median_ms"] for sample in round_samples]
        measurements[name] = {
            "median_ms": statistics.median(times),
            "std_ms": max(deviations) if deviations else None,
            "peak_extra_mib": max(sample["peak_extra_mib"] for sample in round_samples),
            "round_spread_ratio": max(times) / min(times),
            "rounds": round_samples,
        }
    return measurements


def _command_output(command):
    try:
        return subprocess.check_output(
            command, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _environment(device, args, triton_version, block_v, target: GPUTargetInfo):
    """Record this benchmark's settings and the profiler's CUDA or ROCm target."""
    props = torch.cuda.get_device_properties(device)
    is_rocm = target.backend == "rocm"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "triton": triton_version,
        "backend": target.backend,
        "runtime": target.driver_version,
        "gpu": props.name,
        "architecture": target.architecture,
        "compute_capability": None if is_rocm else list(torch.cuda.get_device_capability(device)),
        "gpu_name_driver": _command_output(
            ["rocm-smi", "--showproductname", "--showdriverversion"]
            if is_rocm
            else ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        ),
        "device": str(device),
        "total_memory_gib": props.total_memory / 1024**3,
        "multiprocessors": props.multi_processor_count,
        "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status": _command_output(["git", "status", "--short"]),
        "block_v": block_v,
        "reduction_tree": DEFAULT_ORDERING.value,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "seed": args.seed,
        "layout": "contiguous",
        "timer": (
            f"PerformanceProfiler {'HIP' if is_rocm else 'CUDA'} events; "
            "median and sample standard deviation"
        ),
        "operator": "softcapped_selected_logprob",
        "softcap": args.softcap,
        "baseline": "Original PyTorch with FP32 device-tensor division and FP32 log_softmax",
        "speedup_baseline": "original",
        "native": "NativeSoftcappedSelectedLogprobOp with ordered sums and explicit backward",
        "candidate": "TritonSoftcappedSelectedLogprobOp with automatic forward selection",
        "triton_arithmetic": "FP32 whole-row maximum shift; ordered tile sums",
        "cache_policy": "reused contiguous inputs, no explicit eviction",
        "scope": "Input validation, allocation and autograd dispatch without graph capture",
        "backward": "Random FP32 upstream gradient; prebuilt retained graph; no forward timing",
        "memory": "Extra peak allocated MiB per call; excludes inputs and any prebuilt graph",
    }


def _ratio(numerator, denominator):
    if "median_ms" not in numerator or "median_ms" not in denominator:
        return None
    return numerator["median_ms"] / denominator["median_ms"]


def _speedup(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}x"


def _markdown(report):
    def metric(provider, field="median_ms", digits=6):
        return "OOM" if provider.get("status") == "oom" else f"{provider[field]:.{digits}f}"

    env = report["environment"]
    lines = [
        "# Softcapped selected logprob benchmark",
        "",
        f"GPU: {env['gpu']}; PyTorch: {env['torch']}; Triton: {env['triton']}; "
        f"{env['backend']} runtime: {env['runtime']}.",
        f"Status: {'complete' if report['complete'] else 'incomplete'}; "
        f"{len(report['results'])}/{report['case_plan']['measurement_count']} measurements.",
        f"Softcap: {env['softcap']}. "
        f"Warmup: {env['warmup']}; measured repetitions: {env['repeat']}; seed: {env['seed']}.",
        "",
        "Original uses FP32 log_softmax and autograd. Native uses the same ordered sums and "
        "explicit backward as Triton. Both PyTorch paths use an FP32 device-tensor divisor.",
        "Triton uses automatic strategy selection with no torch.compile or CUDA Graph capture.",
        "Speedup = Original / Triton. Median event times exclude setup, accuracy checks and JIT. "
        "Extra peak memory excludes inputs and retained graphs. See JSON for errors and variation.",
        "Accuracy checks cover all rows in batches. Timings use full inputs. "
        "OOM marks insufficient memory for a provider. N/A means a ratio is unavailable.",
        "",
        "| Input | Shape | Triton strategy | Mode | Original ms | Native ms | Triton ms | "
        "Speedup | Original extra MiB | Native extra MiB | Triton extra MiB |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        original, native, triton = row["original"], row["native"], row["triton"]
        lines.append(
            f"| {row['dtype']} | {'x'.join(map(str, row['shape']))} | "
            f"{row['triton_strategy']} | {row['mode']} | {metric(original)} | "
            f"{metric(native)} | {metric(triton)} | {_speedup(row['speedup'])} | "
            f"{metric(original, 'peak_extra_mib', 2)} | "
            f"{metric(native, 'peak_extra_mib', 2)} | {metric(triton, 'peak_extra_mib', 2)} |"
        )
    comparisons = [row for row in report["results"] if "strategy_comparison" in row]
    if comparisons:
        lines.extend(
            [
                "",
                "## Forward schedule tuning",
                "",
                "Medians across rotated rounds. Both schedules share the backward kernel.",
                "",
                "| Input | Shape | Mode | AUTO | ROW ms | PARALLEL ms | Best | AUTO / best |",
                "| --- | --- | --- | --- | ---: | ---: | --- | ---: |",
            ]
        )
        for row in comparisons:
            comparison = row["strategy_comparison"]
            pinned = comparison["providers"]
            lines.append(
                f"| {row['dtype']} | {'x'.join(map(str, row['shape']))} | {row['mode']} | "
                f"{row['triton_strategy']} | {metric(pinned['row'])} | "
                f"{metric(pinned['parallel'])} | {comparison['best_explicit'] or 'N/A'} | "
                f"{_speedup(comparison['auto_over_best_explicit'], 3)} |"
            )
    return "\n".join(lines) + "\n"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--softcap", type=_positive_float, required=True)
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument(
        "--shapes", nargs="+", type=_shape, default=list(map(_shape, DEFAULT_SHAPES))
    )
    shapes.add_argument(
        "--wide",
        dest="shapes",
        action="store_const",
        const=[(1, 1025), *((rows, 262144) for rows in WIDE_ROWS)],
        help="Include the tail probe and Gemma inputs up to 65,536 rows (64 GiB FP32 logits)",
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--warmup", type=_positive_int, default=10)
    parser.add_argument("--repeat", type=_positive_int, default=50)
    parser.add_argument("--seed", type=int, default=415)
    parser.add_argument(
        "--compare-strategies",
        action="store_true",
        help="Time ROW and PARALLEL alongside Original, Native and AUTO in forward modes",
    )
    parser.add_argument("--rounds", type=_positive_int, default=5, help="Rotated comparison rounds")
    parser.add_argument(
        "--list-cases", action="store_true", help="Print the plan without a GPU run"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/softcapped-selected-logprob")
    )
    return parser


def run_benchmark(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "This benchmark requires an NVIDIA CUDA or AMD ROCm GPU; no CPU fallback is timed"
        )
    # Delay GPU imports so --help and --list-cases also work on CPU-only hosts.
    import triton

    from rl_engine.backends.shared.triton.logprob import softcapped_selected_logprob as core
    from rl_engine.validation.common.softcapped_selected_logprob import FixedScheduleLogprob

    with torch.cuda.device(device):
        profiler = PerformanceProfiler(device=device, warmup=args.warmup, repeat=args.repeat)
        native = NativeSoftcappedSelectedLogprobOp()
        candidate = core.TritonSoftcappedSelectedLogprobOp()
        schedules = [
            ("row", FixedScheduleLogprob(parallel=False)),
            ("parallel", FixedScheduleLogprob(parallel=True)),
        ]
        baselines = [("original", _original_logprob), ("native", native), ("triton", candidate)]
        env = _environment(device, args, triton.__version__, TILE_SIZE, profiler.gpu_info)
        report = {
            "environment": env,
            "case_plan": _case_plan(args),
            "complete": False,
            "results": [],
        }
        _write_report(report, args.output_dir)
        cases = product(args.dtypes, args.shapes)
        for index, (dtype_name, shape) in enumerate(cases, 1):
            print(
                f"Case {index}/{report['case_plan']['case_count']}: {dtype_name} {shape}",
                flush=True,
            )
            generator = torch.Generator(device=device).manual_seed(args.seed)
            logits = _make_logits(shape, DTYPES[dtype_name], device, generator)
            ids = torch.randint(shape[1], (shape[0],), device=device, generator=generator)
            upstream = torch.randn(
                shape[0], device=device, generator=generator, dtype=torch.float32
            )
            native_accuracy = _check_accuracy(
                _original_logprob, native, logits, ids, upstream, softcap=args.softcap
            )
            accuracy = _check_accuracy(
                _original_logprob,
                candidate,
                logits,
                ids,
                upstream,
                softcap=args.softcap,
                strategy_candidates=schedules,
                check_saved_statistics=True,
            )
            # Descriptive metadata only: the timed Op still selects its strategy itself.
            strategy = "parallel" if core._use_parallel(*shape) else "row"
            for mode in args.modes:
                compare = args.compare_strategies and mode != "backward"
                measurements = _measure_providers(
                    profiler,
                    baselines + schedules if compare else baselines,
                    logits,
                    ids,
                    upstream,
                    softcap=args.softcap,
                    mode=mode,
                    rounds=args.rounds if compare else None,
                )
                row = {
                    "dtype": dtype_name,
                    "shape": list(shape),
                    "mode": mode,
                    "triton_strategy": strategy,
                    "accuracy": accuracy,
                    "native_accuracy": native_accuracy,
                    "validation_batch_rows": _validation_rows(shape),
                    "train_inference_bitwise": True,
                    "strategy_bitwise": [name for name, _ in schedules],
                    "saved_statistics_bitwise": True,
                    "original": measurements["original"],
                    "native": measurements["native"],
                    "triton": measurements["triton"],
                    "speedup": _ratio(measurements["original"], measurements["triton"]),
                }
                if compare:
                    pinned = {name: measurements[name] for name, _ in schedules}
                    best = None
                    if all("median_ms" in sample for sample in pinned.values()):
                        best = min(pinned, key=lambda name: pinned[name]["median_ms"])
                    row["strategy_comparison"] = {
                        "providers": pinned,
                        "best_explicit": best,
                        "auto_over_best_explicit": (
                            _ratio(measurements["triton"], pinned[best]) if best else None
                        ),
                    }
                report["results"].append(row)
                # Retain completed cases on interruption; disk I/O is outside timing.
                _write_report(report, args.output_dir)
                oom = [
                    name for name, sample in measurements.items() if sample.get("status") == "oom"
                ]
                note = f" (OOM: {', '.join(oom)})" if oom else ""
                print(
                    f"{dtype_name} {shape} {mode} ({strategy}): {_speedup(row['speedup'])}{note}",
                    flush=True,
                )
            del logits, ids, upstream
        report["complete"] = True
        _write_report(report, args.output_dir)
    return report


def _write_report(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    pending = json_path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(json_path)
    (output_dir / "report.md").write_text(_markdown(report), encoding="utf-8")


def main():
    args = build_arg_parser().parse_args()
    print(json.dumps(_case_plan(args), indent=2), flush=True)
    if args.list_cases:
        return
    report = run_benchmark(args)
    print(_markdown(report))
    print(f"Reports saved to {args.output_dir}")


if __name__ == "__main__":
    main()
