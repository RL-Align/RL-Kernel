# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Run explicit GPU backends, model-size correctness, traces and timing.

Usage: python -m tools.validation.operators.check_lm_head_softcap_logprob
The SM90 profile requires both GPU backends and all SM90 tests.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CAP = 20.0
MULTIPLIER = 0.19611613513818404
HIDDEN = 6656
VOCAB = 202048
BENCHMARK_ROUNDS = 3
BENCHMARK_SAMPLES = 10
BENCHMARK_WARMUP_SECONDS = 1.0
FORWARD_MAX_ABS = 2e-3
GRADIENT_NORMALIZED_RMS = 0.02


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_platform(profile, cuda_available, hip_version, capability):
    require(cuda_available and not hip_version, "An NVIDIA CUDA device is required")
    expected = (9, 0) if profile == "h100" else (8, 0)
    require(tuple(capability) == expected, f"{profile} requires SM{expected[0]}{expected[1]}")


def _passed_status(capability, traces):
    major, minor = capability
    backend_scope = "dual_backend" if "cuda" in traces else "triton_only"
    return f"passed_sm{major}{minor}_{backend_scope}"


def inspect_junit(path, profile):
    cases = ET.parse(path).getroot().findall(".//testcase")
    require(bool(cases), "pytest produced no test cases")
    skipped = []
    passed_names = set()
    passed_families = {}
    for case in cases:
        name = case.get("name", "")
        require(
            case.find("failure") is None and case.find("error") is None, f"pytest failed: {name}"
        )
        skip = case.find("skipped")
        if skip is not None:
            reason = skip.get("message", "")
            require(
                profile == "a100" and name.startswith("test_cuda_") and "SM90 device" in reason,
                f"Unexpected skipped test: {name}: {reason}",
            )
            skipped.append(name)
        else:
            passed_names.add(name)
            family = name.split("[")[0]
            passed_families[family] = passed_families.get(family, 0) + 1
    required = {
        "test_triton_forward_matches_fp64_and_backward": 4,
        "test_triton_jit_smoke": 1,
        "test_triton_shared_backward_direct_empty_and_mismatched_rows": 1,
        "test_triton_launches_on_input_device": 1,
        "test_triton_concentrated_target_gradient": 5,
        "test_gpu_shared_backward_crosses_row_and_vocab_tiles": 4,
        "test_triton_batch_invariance": 1,
        "test_triton_autocast_noncontiguous_and_empty_backward": 1,
        "test_triton_backward_batch_position_invariance": 4,
        "test_gpu_model_facing_registry_entry": 1,
        "test_triton_backward_reprojection_matches_forward_on_cancellation": 1,
    }
    if profile == "h100":
        required.update(
            {
                "test_cuda_triton_strict_equal_and_batch_invariance": 10,
                "test_cuda_forward_matches_reference": 1,
                "test_cuda_concentrated_target_gradient": 5,
                "test_cuda_rejects_ragged_d": 1,
                "test_cuda_wrapper_preserves_target_range_error": 1,
                "test_cuda_rejects_missing_backward_backend": 1,
                "test_cuda_non_default_stream_ordering": 1,
                "test_cuda_binding_rejects_target_before_int32_narrowing": 1,
                "test_cuda_accepts_contiguous_unaligned_views": 1,
                "test_cuda_backward_batch_position_invariance": 4,
                "test_cuda_binding_rejects_invalid_scalars": 1,
                "test_cuda_backward_reprojection_matches_forward_on_cancellation": 1,
            }
        )
    for family, minimum in required.items():
        require(
            passed_families.get(family, 0) >= minimum,
            f"Missing required GPU tests: {family} (need {minimum})",
        )
    require(
        "test_partials_and_autograd_reject_out_of_range_targets[cuda]" in passed_names,
        "Missing required GPU target-range test",
    )
    return {
        "passed": len(cases) - len(skipped),
        "skipped_sm90": skipped,
        "passed_families": {name: passed_families[name] for name in required},
    }


def error_metrics(actual, expected):
    # The model's weight gradient has 1.3B elements; avoid full-size FP64 temporaries.
    require(actual.shape == expected.shape and actual.numel() > 0, "Invalid metric inputs")
    actual, expected = actual.detach().reshape(-1), expected.detach().reshape(-1)
    delta_sq = torch.zeros((), dtype=torch.float64, device=expected.device)
    ref_sq = torch.zeros_like(delta_sq)
    maximum = torch.zeros_like(delta_sq)
    for start in range(0, actual.numel(), 1 << 20):
        a = actual[start : start + (1 << 20)].double()
        b = expected[start : start + (1 << 20)].double()
        delta = a - b
        delta_sq += delta.square().sum()
        ref_sq += b.square().sum()
        maximum = torch.maximum(maximum, delta.abs().max())
    result = {
        "max_abs": maximum.item(),
        "normalized_rms": (delta_sq.sqrt() / ref_sq.sqrt().clamp_min(1e-12)).item(),
    }
    require(all(torch.isfinite(torch.tensor(v)) for v in result.values()), "Nonfinite error")
    return result


def native_fp32(hidden, weight, target, **_):
    """Unfused FP32 formula baseline; not the BF16 Transformers execution path."""
    with torch.autocast("cuda", enabled=False):
        logits = torch.nn.functional.linear(hidden.float(), weight.float())
        z = CAP * torch.tanh((logits * MULTIPLIER) / CAP)
        return torch.log_softmax(z, -1).gather(1, target[:, None]).squeeze(1)


def native_bf16(hidden, weight, target, **_):
    """Unfused BF16 projection/transform baseline with FP32 log-softmax."""
    with torch.autocast("cuda", enabled=False):
        logits = torch.nn.functional.linear(hidden, weight)
        z = CAP * torch.tanh((logits * MULTIPLIER) / CAP)
        return torch.log_softmax(z.float(), -1).gather(1, target[:, None]).squeeze(1)


def fp64_vjp(hidden, weight, target, upstream, *, preserve_bf16_stores=True, vocab_chunk=8192):
    """Keep the full log-odds reduction, but only promote one weight slice at a time."""
    if vocab_chunk <= 0:
        raise ValueError("vocab_chunk must be positive")
    h = hidden.detach().double()
    w = weight.detach()
    # Only three rows at full Muse shape. Keeping their scores together preserves
    # the dense normalization and the autograd VJP through all five BF16 stores.
    logits = h.new_empty((h.size(0), w.size(0)))
    for start in range(0, w.size(0), vocab_chunk):
        cols = slice(start, start + vocab_chunk)
        torch.mm(h, w[cols].double().T, out=logits[:, cols])
    logits.requires_grad_()
    if preserve_bf16_stores:
        projected = logits.to(torch.bfloat16)
        scaled = projected * MULTIPLIER
        normalized = scaled / CAP
        z = (torch.tanh(normalized) * CAP).double()
    else:
        z = CAP * torch.tanh((logits * MULTIPLIER) / CAP)
    target_col = target[:, None]
    selected = z.gather(1, target_col).squeeze(1)
    if z.size(1) == 1:
        out = selected * 0
    else:
        # Keep the non-target mass separate when the selected probability is near one.
        others = z.scatter(1, target_col, float("-inf"))
        log_odds = torch.logsumexp(others, dim=-1) - selected
        out = -torch.logaddexp(torch.zeros_like(log_odds), log_odds)
    (dlogits,) = torch.autograd.grad(out, logits, upstream.double())

    # For logits = h @ w.T, each vocabulary slice owns its dW rows and contributes to dH.
    dh = torch.zeros_like(h)
    dw = h.new_empty(w.shape)
    for start in range(0, w.size(0), vocab_chunk):
        cols = slice(start, start + vocab_chunk)
        grad = dlogits[:, cols]
        dh.addmm_(grad, w[cols].double())
        torch.mm(grad.T, h, out=dw[cols])
    return out.detach(), dh, dw


def model_correctness(ops, hidden, weight, target, results):
    h = hidden[:3].detach().requires_grad_()
    w = weight.detach().requires_grad_()
    ids = target[:3]
    upstream = torch.tensor([-0.75, 0.25, 1.0], device="cuda")
    reference = fp64_vjp(h, w, ids, upstream)
    previous_output = None
    previous_gradients = None
    for name, op in ops.items():
        out = op(h, w, ids, cap=CAP, multiplier=MULTIPLIER)
        dh, dw = torch.autograd.grad(out, (h, w), upstream)
        metrics = [error_metrics(a, b) for a, b in zip((out, dh, dw), reference, strict=True)]
        results[name] = {"forward": metrics[0], "dhidden": metrics[1], "dweight": metrics[2]}
        require(
            metrics[0]["max_abs"] <= FORWARD_MAX_ABS, f"{name}: forward FP64 error: {metrics[0]}"
        )
        require(
            all(m["normalized_rms"] <= GRADIENT_NORMALIZED_RMS for m in metrics[1:]),
            f"{name}: gradient FP64 error: {metrics[1:]}",
        )
        if previous_output is not None:
            require(
                torch.equal(out.view(torch.int32), previous_output.view(torch.int32)),
                "CUDA/Triton model-size outputs differ bitwise",
            )
        if previous_gradients is not None:
            for label, actual, expected in zip(
                ("dhidden", "dweight"), (dh, dw), previous_gradients, strict=True
            ):
                require(
                    torch.equal(
                        actual.contiguous().view(torch.uint8),
                        expected.contiguous().view(torch.uint8),
                    ),
                    f"CUDA/Triton model-size {label} differs bitwise",
                )
            for values in results.values():
                values["cross_backend_gradient_bitwise"] = "passed"
        previous_gradients = (dh.detach(), dw.detach())
        previous_output = out.detach()
        with torch.no_grad():
            repeat = op(h, w, ids, cap=CAP, multiplier=MULTIPLIER)
            alone = op(h[1:2], w, ids[1:2], cap=CAP, multiplier=MULTIPLIER)
            perm = torch.tensor([2, 0, 1], device="cuda")
            moved = op(h[perm], w, ids[perm], cap=CAP, multiplier=MULTIPLIER)
        with torch.inference_mode():
            inference = op(h, w, ids, cap=CAP, multiplier=MULTIPLIER)
        require(
            torch.equal(out.view(torch.int32), repeat.view(torch.int32))
            and torch.equal(out.view(torch.int32), inference.view(torch.int32))
            and torch.equal(out[1:2].view(torch.int32), alone.view(torch.int32))
            and torch.equal(out[perm].view(torch.int32), moved.view(torch.int32)),
            f"{name}: repeat, inference or batch invariance failed",
        )
        results[name]["forward_invariance"] = "passed"
        del out, dh, dw
    del reference, previous_gradients
    # Retain the WS1 unrounded mathematical diagnostic separately; do not hide BF16 error
    # by replacing the only oracle. No Muse-specific hard threshold is published yet.
    reference = fp64_vjp(h, w, ids, upstream, preserve_bf16_stores=False)
    for name, op in ops.items():
        out = op(h, w, ids, cap=CAP, multiplier=MULTIPLIER)
        dh, dw = torch.autograd.grad(out, (h, w), upstream)
        results[name]["unrounded_fp64_diagnostic"] = {
            label: error_metrics(actual, expected)
            for label, actual, expected in zip(
                ("forward", "dhidden", "dweight"), (out, dh, dw), reference, strict=True
            )
        }
        del out, dh, dw
    return results


def summarize_timings(rounds):
    require(bool(rounds), "Invalid empty benchmark")
    for row in rounds:
        count = len(row["gpu_ms"])
        require(count > 0, "Invalid empty timing round")
        for key in ("gpu_ms", "wall_ms", "extra_peak_bytes", "peak_bytes"):
            values = row[key]
            require(len(values) == count, "Invalid sample counts")
            require(
                all(math.isfinite(v) and (v > 0 if key.endswith("ms") else v >= 0) for v in values),
                f"Invalid {key} samples",
            )
    gpu = [v for row in rounds for v in row["gpu_ms"]]
    wall = [v for row in rounds for v in row["wall_ms"]]
    medians = [statistics.median(row["gpu_ms"]) for row in rounds]
    return {
        "gpu_ms_median": statistics.median(gpu),
        "wall_ms_median": statistics.median(wall),
        "gpu_round_median_min": min(medians),
        "gpu_round_median_max": max(medians),
        "extra_peak_allocated_bytes": max(v for row in rounds for v in row["extra_peak_bytes"]),
        "peak_allocated_bytes": max(v for row in rounds for v in row["peak_bytes"]),
        "samples": len(gpu),
        "rounds": rounds,
    }


def benchmark(op, hidden, weight, target, mode):
    h = hidden.detach().requires_grad_(mode != "forward")
    w = weight.detach().requires_grad_(mode != "forward")
    upstream = torch.ones(h.shape[0], device=h.device)

    def execute(out):
        if mode == "forward":
            with torch.no_grad():
                return op(h, w, target, cap=CAP, multiplier=MULTIPLIER)
        if mode == "forward_backward":
            out = op(h, w, target, cap=CAP, multiplier=MULTIPLIER)
        return torch.autograd.grad(out, (h, w), upstream)

    def sample():
        out = op(h, w, target, cap=CAP, multiplier=MULTIPLIER) if mode == "backward" else None
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        result = execute(out)
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter() - wall_start) * 1000
        peak = torch.cuda.max_memory_allocated()
        require(peak >= baseline, "Invalid peak memory baseline; refusing to clamp it to zero")
        values = (start.elapsed_time(end), wall_ms, peak - baseline, peak)
        del result, out
        return values

    rounds = []
    gc_enabled = gc.isenabled()
    try:
        gc.disable()
        for _ in range(BENCHMARK_ROUNDS):
            # Reclaim stale graphs before warming up; no collector runs inside a timed call.
            gc.collect()
            start_warmup = time.perf_counter()
            while time.perf_counter() - start_warmup < BENCHMARK_WARMUP_SECONDS:
                out = (
                    op(h, w, target, cap=CAP, multiplier=MULTIPLIER) if mode == "backward" else None
                )
                _ = execute(out)
                torch.cuda.synchronize()
                del _, out
            row = {"gpu_ms": [], "wall_ms": [], "extra_peak_bytes": [], "peak_bytes": []}
            for _ in range(BENCHMARK_SAMPLES):
                for key, value in zip(row, sample(), strict=True):
                    row[key].append(value)
            rounds.append(row)
    finally:
        if gc_enabled:
            gc.enable()
    return summarize_timings(rounds)


def backend_trace(name, op, hidden, weight, target, output):
    h, w = hidden.detach().requires_grad_(), weight.detach().requires_grad_()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        out = op(h, w, target, cap=CAP, multiplier=MULTIPLIER)
        torch.autograd.grad(out, (h, w), torch.ones_like(out))
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output / f"trace-{name}.json"))
    kernels = sorted(
        {
            event.name
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        }
    )
    expected = (
        "fused_softcap_linear_logp_sm90_kernel" if name == "cuda" else "_softcap_partial_kernel"
    )
    require(any(expected in kernel for kernel in kernels), f"Missing actual {name} kernel trace")
    require(
        any("_det_gemm_fp32_kernel" in kernel for kernel in kernels),
        "Missing reused backward GEMM kernel trace",
    )
    return {
        "forward": name,
        "backward": "shared_triton_gemm_pytorch_epilogue",
        "gpu_kernels": kernels,
    }


def source_identity():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()

    files = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    digest = hashlib.sha256()
    for name in sorted(set(files)):
        path = ROOT / name
        if path.is_file() and path.suffix in {".py", ".pyi", ".cu", ".cuh", ".cpp", ".toml"}:
            digest.update(name.encode() + b"\0" + path.read_bytes())
    return {
        "head": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "source_sha256": digest.hexdigest(),
    }


def render_report(report):
    """Render measured results, including incomplete runs, without inventing acceptance."""
    environment = report.get("environment", {})
    title = "# LM-head softcap logprob validation"
    status = report["status"]
    if environment.get("gpu") and environment.get("capability"):
        major, minor = environment["capability"]
        title += f" — {environment['gpu']} (SM{major}{minor})"
        if status in {"passed_h100_dual_backend", "passed_a100_triton_only"} and report.get(
            "traces"
        ):
            # Older reports named their status after the CLI profile.
            status = _passed_status(environment["capability"], report["traces"])
    lines = [
        title,
        "",
        f"Status: **{status}**; CLI profile: `{report['profile']}`",
        f"Last stage: {report.get('stage', 'not started')}",
        "",
        "Local validation only; this is not maintainer approval or full RFC acceptance.",
        f"Precision: {report.get('precision_contract', 'not recorded')}",
        f"Acceptance: {report.get('acceptance_scope', 'not recorded')}",
        "",
    ]
    if "error" in report:
        lines += [f"Error: {report['error']}", "Completed rows below are partial results.", ""]
    lines += ["## Environment and reproduction", ""]
    if environment:
        lines += ["```json", json.dumps(environment, indent=2), "```", ""]
    else:
        lines += ["GPU environment: not available (see preflight error).", ""]
    lines += [
        "Run from the same source checkout, using a new output directory:",
        "```bash",
        shlex.join(
            [
                "bash",
                "tools/validation/operators/run_lm_head_softcap_logprob.sh",
                report["profile"],
                "artifacts/lmhead-rerun",
            ]
        ),
        "```",
        "",
    ]
    if "command" in report:
        lines += ["Recorded invocation:", "```text", shlex.join(report["command"]), "```", ""]
    lines += ["## Correctness and invariance", ""]
    if "local_gates" in report:
        lines += [
            f"Local thresholds (not upstream approval): `{json.dumps(report['local_gates'])}`",
            "",
        ]
    suite = report.get("pytest")
    if suite:
        lines += [
            f"pytest: {suite['passed']} passed; {len(suite['skipped_sm90'])} SM90-only skips."
        ]
        for name, count in suite.get("passed_families", {}).items():
            lines.append(f"- {name}: {count}")
        if suite["skipped_sm90"]:
            lines += ["", "Skipped: " + ", ".join(suite["skipped_sm90"])]
        lines += ["", "See pytest.log and pytest.xml for per-case results.", ""]
    else:
        lines += ["Required GPU suite: not completed successfully.", ""]
    if report["profile"] == "a100":
        lines += ["CUDA/Triton cross-backend parity: not evaluated by the Triton-only profile.", ""]
    correctness = report.get("correctness", {})
    if correctness:
        lines += [
            f"Workload: `{json.dumps(report.get('model_shape', {}), sort_keys=True)}`",
            "",
            "| Backend | Reference | Quantity | Max abs | Normalized RMS |",
            "| --- | --- | --- | ---: | ---: |",
        ]
        for name, values in correctness.items():
            for oracle, data in (
                ("Model-semantic", values),
                ("Unrounded FP64 (diagnostic)", values.get("unrounded_fp64_diagnostic", {})),
            ):
                for quantity in ("forward", "dhidden", "dweight"):
                    if quantity in data:
                        m = data[quantity]
                        lines.append(
                            f"| {name} | {oracle} | {quantity} | {m['max_abs']:.6g} | "
                            f"{m['normalized_rms']:.6g} |"
                        )
        if any(v.get("cross_backend_gradient_bitwise") == "passed" for v in correctness.values()):
            lines += ["", "Model-size CUDA/Triton dhidden and dweight: byte-equal."]
        lines += [
            "",
            "Model-semantic checks preserve the five BF16 stores. Unrounded FP64 errors",
            "are reported separately; their presence does not mean an upstream tolerance passed.",
            "",
        ]
    else:
        lines += ["Not measured: model-size forward/gradient errors.", ""]
    lines += [
        "## Performance and memory",
        "",
        "Primary baseline: native_bf16, with BF16 projection/epilogue and FP32 logprob.",
        "native_fp32 is a separate unrounded diagnostic baseline, not equivalent precision.",
        "Ratios are baseline GPU median / candidate GPU median; below 1x means slower.",
        "Round ranges are observed median ranges, not confidence intervals or speed guarantees.",
        "",
    ]
    rows = report.get("benchmarks", [])
    if rows:
        lookup = {(r["backend"], r["N"], r["mode"]): r for r in rows}
        lines += [
            "| Backend | N | Mode | GPU ms | Wall ms | GPU round range ms | "
            "vs BF16 | vs FP32 | Extra peak MiB |",
            "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
        for row in rows:
            ratios = []
            for baseline in ("native_bf16", "native_fp32"):
                base = lookup.get((baseline, row["N"], row["mode"]))
                ratios.append(
                    f"{base['gpu_ms_median'] / row['gpu_ms_median']:.3f}x"
                    if base and row["gpu_ms_median"] > 0
                    else "n/a"
                )
            lines.append(
                f"| {row['backend']} | {row['N']} | {row['mode']} | {row['gpu_ms_median']:.3f} | "
                f"{row['wall_ms_median']:.3f} | {row['gpu_round_median_min']:.3f}–"
                f"{row['gpu_round_median_max']:.3f} | "
                f"{ratios[0]} | {ratios[1]} | {row['extra_peak_allocated_bytes'] / 2**20:.3f} |"
            )
        lines += [
            "",
            "Extra peak is allocated tensor memory above the pre-call baseline, "
            "not total GPU memory.",
            "Backward-only excludes graph construction time and its already-live buffers.",
            "Raw samples, per-round data and absolute allocation peaks are in report.json.",
            "",
        ]
    else:
        lines += ["Not measured: timings, speedups and memory.", ""]
    lines += ["## Backend evidence", ""]
    traces = report.get("traces", {})
    for name, trace in traces.items():
        lines.append(
            f"- {name}: forward={trace['forward']}; backward={trace['backward']}; "
            f"[trace](trace-{name}.json)"
        )
    if not traces:
        lines.append("No completed GPU trace.")
    return "\n".join(lines) + "\n"


def run(args, report):
    report["stage"] = "preflight"
    available = torch.cuda.is_available()
    capability = torch.cuda.get_device_capability() if available else ()
    if available and not torch.version.hip:
        report["environment"] = {"gpu": torch.cuda.get_device_name(), "capability": capability}
    check_platform(args.profile, available, torch.version.hip, capability)
    import triton

    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    require(
        os.getenv("KERNEL_ALIGN_USE_FAST_MATH", "").strip().lower()
        not in {"1", "true", "yes", "on"},
        "strict softcap validation requires KERNEL_ALIGN_USE_FAST_MATH disabled",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    ops = {"triton": TritonSoftcapLinearLogpOp()}
    if args.profile == "h100":
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

        ops["cuda"] = CudaSoftcapLinearLogpOp()
    report["environment"] = {
        **report["environment"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "total_memory": torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
        "source": source_identity(),
        "command": sys.argv,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "fast_math": os.environ.get("KERNEL_ALIGN_USE_FAST_MATH", "unset"),
        "seed": 501,
        "input_dtype": "bfloat16",
        "output_dtype": "float32",
        "weight_scale": 0.05,
        "benchmark_rounds": BENCHMARK_ROUNDS,
        "samples_per_round": BENCHMARK_SAMPLES,
        "warmup_seconds_per_round": BENCHMARK_WARMUP_SECONDS,
    }
    if args.profile == "h100":
        from rl_engine.backends.extension import _C

        binary = Path(_C.__file__).resolve()
        report["environment"]["extension"] = {
            "path": str(binary),
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        }
    report["stage"] = "pytest"
    junit = args.output / "pytest.xml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/ops/logprob/test_softcap_linear_logp.py",
        "-q",
        f"--junitxml={junit}",
    ]
    print("Running:", " ".join(command), flush=True)
    with (args.output / "pytest.log").open("w") as log:
        test_env = os.environ.copy()
        test_env.pop("PYTEST_ADDOPTS", None)
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=test_env
        )
    require(completed.returncode == 0, f"pytest failed; see {args.output / 'pytest.log'}")
    report["pytest"] = inspect_junit(junit, args.profile)
    report["stage"] = "correctness"
    print("Checking full Muse shapes and gradients...", flush=True)
    generator = torch.Generator(device="cuda").manual_seed(501)
    hidden = torch.randn(128, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(VOCAB, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    weight.mul_(0.05)
    target = torch.randint(VOCAB, (128,), generator=generator, device="cuda")
    report["model_shape"] = {
        "D": HIDDEN,
        "V": VOCAB,
        "correctness_N": 3,
        "cap": CAP,
        "multiplier": MULTIPLIER,
    }
    report["correctness"] = {}
    model_correctness(ops, hidden, weight, target, report["correctness"])
    report["stage"] = "traces"
    report["traces"] = {}
    for name, op in ops.items():
        report["traces"][name] = backend_trace(
            name, op, hidden[:3], weight, target[:3], args.output
        )
    report["stage"] = "benchmarks"
    report["benchmarks"] = []
    for n in (1, 16, 128):
        for name, op in {**ops, "native_fp32": native_fp32, "native_bf16": native_bf16}.items():
            for mode in ("forward", "backward", "forward_backward"):
                print(f"Benchmark {name} N={n} {mode}", flush=True)
                timing = benchmark(op, hidden[:n], weight, target[:n], mode)
                report["benchmarks"].append({"backend": name, "N": n, "mode": mode, **timing})
    report["status"] = _passed_status(capability, report["traces"])
    report["stage"] = "complete"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("h100", "a100"), default="h100")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts") / datetime.now(timezone.utc).strftime("lmhead-%Y%m%d-%H%M%S"),
    )
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "failed",
        "profile": args.profile,
        "precision_contract": "bf16-target-excluded-v3; #558 pinned forward stores; FP32 logprob",
        "acceptance_scope": "local semantic gates; unrounded FP64 errors reported separately",
        "performance_gate": "report_only; no speedup claim",
        "local_gates": {
            "forward_max_abs": FORWARD_MAX_ABS,
            "gradient_normalized_rms": GRADIENT_NORMALIZED_RMS,
        },
        "command": [
            sys.executable,
            "-m",
            "tools.validation.operators.check_lm_head_softcap_logprob",
            *(sys.argv[1:] if argv is None else argv),
        ],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    started = time.perf_counter()
    try:
        run(args, report)
    except KeyboardInterrupt:
        report["error"] = "Interrupted by user"
        return 130
    except Exception as exc:
        report["error"] = str(exc)
        traceback.print_exc()
        return 1
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        (args.output / "report.md").write_text(render_report(report))
        print(f"{report['status']}: {args.output / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
