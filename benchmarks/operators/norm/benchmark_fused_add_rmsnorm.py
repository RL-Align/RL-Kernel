# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare the eager Nemotron formula, ordered PyTorch and Triton on one GPU."""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.profiler import PerformanceProfiler  # noqa: E402
from rl_engine.reference.norm.fused_add_rmsnorm import NativeFusedAddRMSNormOp  # noqa: E402

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
_MODES = ("forward", "backward", "forward_backward")
_DEFAULT_SHAPES = [(1, 2688), (32, 2688), (8192, 2688), (16384, 2688), (65536, 2688)]


def _original_nemotron(x, residual, weight, *, eps=1e-5):
    """Eager timing baseline with the model's mean and automatic differentiation."""
    updated = x + residual
    values = updated.to(torch.float32)
    mean_square = values.square().mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(mean_square + eps)
    return (normalized * weight.to(torch.float32)).to(updated.dtype), updated


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _shape(value):
    try:
        rows, cols = map(int, value.split("x"))
        if rows <= 0 or cols <= 0:
            raise ValueError
        return rows, cols
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shape must be positive MxD, e.g. 16384x2688") from exc


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtypes", nargs="+", choices=tuple(_DTYPES), default=list(_DTYPES))
    parser.add_argument("--shapes", nargs="+", type=_shape, default=_DEFAULT_SHAPES)
    parser.add_argument("--modes", nargs="+", choices=_MODES, default=list(_MODES))
    parser.add_argument("--warmup", type=_positive_int, default=10)
    parser.add_argument("--repeat", type=_positive_int, default=50)
    parser.add_argument("--seed", type=int, default=434)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/benchmarks/fused-add-rmsnorm")
    )
    parser.add_argument("--list-cases", "--dry-run", action="store_true")
    args = parser.parse_args(argv)
    # Remove duplicate CLI entries while preserving the requested order.
    args.dtypes = list(dict.fromkeys(args.dtypes))
    args.shapes = list(dict.fromkeys(args.shapes))
    args.modes = list(dict.fromkeys(args.modes))
    return args


def _case_plan(args):
    case_count = len(args.dtypes) * len(args.shapes)
    return {
        "dtypes": args.dtypes,
        "shapes": [list(shape) for shape in args.shapes],
        "modes": args.modes,
        "case_count": case_count,
        # One record contains all three timings for a given shape, dtype and mode.
        "measurement_count": case_count * len(args.modes),
    }


def _make_workload(op, inputs, upstream, mode):
    """Keep inputs/graphs alive, but do not retain timed returns between repetitions."""
    if mode == "forward":

        @torch.no_grad()
        def forward():
            op(*inputs)

        return forward

    leaves = tuple(value.detach().requires_grad_(True) for value in inputs)
    if mode == "backward":
        outputs = op(*leaves)

        def backward():
            torch.autograd.grad(
                outputs=outputs, inputs=leaves, grad_outputs=upstream, retain_graph=True
            )

        return backward
    if mode == "forward_backward":

        def combined():
            torch.autograd.grad(outputs=op(*leaves), inputs=leaves, grad_outputs=upstream)

        return combined
    raise ValueError(f"Unknown mode: {mode}")


def _check_accuracy(native, candidate, inputs, upstream):
    """Compare both outputs and all three gradients with ordered PyTorch before timing."""

    def evaluate(op):
        leaves = tuple(value.detach().requires_grad_(True) for value in inputs)
        y, updated_residual = op(*leaves)
        grad_x, grad_residual, grad_weight = torch.autograd.grad(
            outputs=(y, updated_residual), inputs=leaves, grad_outputs=upstream
        )
        return {
            "y": y.detach(),
            "updated_residual": updated_residual.detach(),
            "grad_x": grad_x,
            "grad_residual": grad_residual,
            "grad_weight": grad_weight,
        }

    expected = evaluate(native)
    actual = evaluate(candidate)
    x, residual, weight = inputs
    output_dtype = torch.result_type(x, residual)
    checks = (
        ("y", x.shape, output_dtype),
        ("updated_residual", x.shape, output_dtype),
        ("grad_x", x.shape, x.dtype),
        ("grad_residual", residual.shape, residual.dtype),
        ("grad_weight", weight.shape, weight.dtype),
    )
    errors = {}
    for label, shape, dtype in checks:
        result = actual[label]
        reference = expected[label]
        if any(t.shape != shape or t.dtype != dtype for t in (result, reference)):
            raise AssertionError(f"{label}: expected shape {shape} and dtype {dtype}")
        max_error = (result.float() - reference.float()).abs().max().item()
        if not math.isfinite(max_error) or not torch.equal(
            result.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)
        ):
            raise AssertionError(f"{label}: ordered PyTorch and Triton differ (max {max_error})")
        errors[label] = {"max_abs_error": max_error, "bitwise": True}
    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            inference_y, inference_residual = candidate(*inputs)
        for label, inferred in (("y", inference_y), ("updated_residual", inference_residual)):
            training = actual[label]
            if (
                training.shape != inferred.shape
                or training.dtype != inferred.dtype
                or not torch.equal(training.view(torch.uint8), inferred.view(torch.uint8))
            ):
                raise AssertionError(f"{label}: training/inference mismatch")
    return errors


def _measure(profiler, fn):
    _, median_ms, std_ms = profiler._time_kernel(fn)
    if not math.isfinite(median_ms) or median_ms <= 0:
        raise RuntimeError(f"Invalid measured latency: {median_ms}")
    profiler._sync()
    baseline = torch.cuda.memory_allocated(profiler.device)
    torch.cuda.reset_peak_memory_stats(profiler.device)
    fn()
    profiler._sync()
    extra = torch.cuda.max_memory_allocated(profiler.device) - baseline
    return {"median_ms": median_ms, "std_ms": std_ms, "peak_extra_mib": extra / 1024**2}


def _report(payload):
    env, config, plan = payload["environment"], payload["config"], payload["case_plan"]
    lines = [
        "# Fused add RMSNorm benchmark",
        "",
        f"GPU: {env['gpu']}; PyTorch: {env['torch']}; Triton: {env['triton']}; "
        f"{env['backend']} runtime: {env['runtime']}.",
        f"Status: {'complete' if payload['complete'] else 'incomplete'}; "
        f"{len(payload['results'])}/{plan['measurement_count']} comparisons.",
        f"Warmup: {config['warmup']}; measured repetitions: {config['repeat']}; "
        f"seed: {config['seed']}.",
        "",
        "Original uses the eager Nemotron formula with mean and autograd. "
        "Native uses the same ordered reductions and explicit backward as Triton. "
        "Activations, residuals, outputs and upstream gradients use the listed dtype. "
        "The weight is FP32 and eps=1e-5. No torch.compile or CUDA Graph timing.",
        "",
        "The shared PerformanceProfiler accelerator-event timer reports median latency "
        "and sample standard deviation. Timings include public wrapper allocation and "
        "autograd dispatch. Input generation, accuracy checks and JIT compilation are "
        "outside timing. The profiler releases unused allocator "
        "cache before timing, without explicit GPU data-cache eviction. Small cases can "
        "be dominated by host dispatch gaps.",
        "",
        "Forward uses no_grad. Backward reuses a prebuilt graph; forward+backward builds "
        "a fresh graph per call. Extra peak allocation excludes inputs and prebuilt graphs. "
        "Speedup = Original / Triton. Values below 1 mean Triton was slower.",
        "",
        "Before timing, Native and Triton must agree bitwise on both outputs and all three "
        "gradients with random upstreams. Triton must also return identical bytes in "
        "grad-enabled, no_grad and inference_mode calls. Original is a timing baseline only.",
        "",
        "| Input | Shape | Mode | Original ms | Native ms | Triton ms | "
        "Speedup | Original extra MiB | Native extra MiB | Triton extra MiB |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in payload["results"]:
        original, native, triton = result["original"], result["native"], result["triton"]
        shape = "x".join(map(str, result["shape"]))
        lines.append(
            f"| {result['dtype']} | {shape} | {result['mode']} | "
            f"{original['median_ms']:.6f} | {native['median_ms']:.6f} | "
            f"{triton['median_ms']:.6f} | {result['speedup']:.2f}x | "
            f"{original['peak_extra_mib']:.2f} | "
            f"{native['peak_extra_mib']:.2f} | {triton['peak_extra_mib']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _save(payload, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(_report(payload), encoding="utf-8")


def run_benchmark(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires a CUDA or ROCm GPU")
    import triton

    from rl_engine.backends.shared.triton.norm.fused_add_rmsnorm import TritonFusedAddRMSNormOp

    native, candidate = NativeFusedAddRMSNormOp(), TritonFusedAddRMSNormOp()
    providers = (("original", _original_nemotron), ("native", native), ("triton", candidate))
    with torch.cuda.device(device):
        device = torch.device("cuda", torch.cuda.current_device())
        profiler = PerformanceProfiler(device=device, warmup=args.warmup, repeat=args.repeat)
        target = profiler.gpu_info
        payload = {
            "complete": False,
            "environment": {
                "python": platform.python_version(),
                "gpu": target.name,
                "torch": torch.__version__,
                "triton": triton.__version__,
                "backend": target.backend,
                "runtime": target.driver_version,
                "architecture": target.architecture,
                "device": str(device),
                "total_memory_gib": target.total_memory_gb,
            },
            "config": {
                **vars(args),
                "shapes": [list(shape) for shape in args.shapes],
                "output_dir": str(args.output_dir),
                "speedup_baseline": "original",
            },
            "case_plan": _case_plan(args),
            "results": [],
        }
        _save(payload, args.output_dir)
        for dtype_name in args.dtypes:
            for shape in args.shapes:
                print(f"Checking {dtype_name} {shape} before timing...", flush=True)
                torch.manual_seed(args.seed)
                x = torch.randn(shape, device=device, dtype=_DTYPES[dtype_name])
                residual = torch.randn_like(x)
                weight = torch.randn(shape[-1], device=device, dtype=torch.float32)
                inputs = (x, residual, weight)
                upstream = tuple(torch.randn_like(x) for _ in range(2))
                errors = _check_accuracy(native, candidate, inputs, upstream)
                for mode in args.modes:
                    measured = {}
                    for name, op in providers:
                        fn = _make_workload(op, inputs, upstream, mode)
                        measured[name] = _measure(profiler, fn)
                        del fn
                    speedup = measured["original"]["median_ms"] / measured["triton"]["median_ms"]
                    payload["results"].append(
                        {
                            "dtype": dtype_name,
                            "shape": list(shape),
                            "mode": mode,
                            "errors": errors,
                            "train_inference_bitwise": True,
                            "speedup": speedup,
                            **measured,
                        }
                    )
                    _save(payload, args.output_dir)
                    print(f"{dtype_name} {shape} {mode}: {speedup:.2f}x", flush=True)
                del inputs, upstream, x, residual, weight
        if len(payload["results"]) != payload["case_plan"]["measurement_count"]:
            raise RuntimeError("Incomplete benchmark sweep")
        payload["complete"] = True
        _save(payload, args.output_dir)
        print(f"Reports saved to {args.output_dir}", flush=True)
        return payload


def main(argv=None):
    args = _parse_args(argv)
    print(json.dumps(_case_plan(args), indent=2))
    if not args.list_cases:
        run_benchmark(args)


if __name__ == "__main__":
    main()
