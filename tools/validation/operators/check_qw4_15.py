# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run the gated WS1 checker with a portable fixture and a same-run trace."""

import argparse
import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path

import torch

from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.validation.operators.op_checks import run_operator_suite
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value):
    if not isinstance(value, torch.Tensor):
        return value
    data = value.resolve_neg().contiguous().view(torch.uint8).numpy().tobytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def _require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="This checks one fixture. Full qualification requires the locked batch gates.",
    )
    parser.add_argument("--backend", required=True, choices=("pytorch", "cuda", "triton"))
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--tokens", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    artifacts = (
        "fixture.pt",
        "candidate.pt",
        "gold.pt",
        "checker.json",
        "trace.json",
        "manifest.json",
    )
    _require(
        not any((args.out / name).exists() or (args.out / name).is_symlink() for name in artifacts),
        f"{args.out}: replay artifacts already exist; use a fresh output directory",
    )
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    device = torch.device("cpu" if args.backend == "pytorch" else "cuda")
    if device.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA or ROCm device unavailable")
        _require(bool(torch.version.hip) == (args.backend == "triton"), "Runtime/backend mismatch")
    opts = argparse.Namespace(
        op="gdn_gated_rmsnorm",
        candidate=args.backend,
        arch_key=None,
        batch=1,
        seq=args.tokens,
        n_heads=32,
        head_dim=128,
        seed=123,
        eps=1e-6,
    )
    cpu_case = make_operator_case(opts, dtype, torch.device("cpu"))
    if args.fixture:
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    else:
        dy = torch.randn(cpu_case.inputs["x"].shape, generator=torch.Generator().manual_seed(123))
        fixture = dict(cpu_case.inputs, dy=dy.to(dtype))
    _require(
        isinstance(fixture, dict) and fixture.keys() == {*cpu_case.inputs, "dy"},
        "Invalid replay fixture fields",
    )
    for name in ("x", "z", "weight", "dy"):
        expected = cpu_case.inputs["x" if name == "dy" else name]
        value = fixture[name]
        _require(
            isinstance(value, torch.Tensor)
            and value.shape == expected.shape
            and value.dtype == dtype,
            f"Invalid fixture {name}: expected {expected.shape} and {dtype}",
        )
    torch.save(fixture, args.out / "fixture.pt")

    candidate = make_candidate(opts)
    op = candidate.fn
    from rl_engine.runtime.registry import kernel_registry

    dispatched = kernel_registry.get_op(opts.op, device=device)
    _require(type(dispatched) is type(op), "Explicit candidate differs from public dispatch")
    expected = ("rmsnorm_gated_fwd_kernel", "rmsnorm_gated_bwd_dx_kernel")
    native = None
    if args.backend == "cuda":
        ext = op.provider._C
        symbols = (
            "rmsnorm_gated_forward",
            "rmsnorm_gated_backward_dx",
            "reduce_rows_fp32_left_fold",
        )
        _require(
            getattr(ext, "rmsnorm_gated_api_version", None) == 3
            and all(hasattr(ext, symbol) for symbol in symbols),
            "CUDA replay requires gated ABI 3 and native forward, dX and ordered fold symbols",
        )
        native = {
            "path": ext.__file__,
            "sha256": _sha(Path(ext.__file__)),
            "abi": ext.rmsnorm_gated_api_version,
            "symbols": symbols,
        }
        expected += ("reduce_rows_fp32_left_fold",)
    elif args.backend == "triton":
        expected += ("_rmsnorm_gated_dw_fold",)

    observed = {}
    observed_gold = {}

    def capture(fn, values):
        def wrapped(**inputs):
            y = fn(**inputs)
            values["y"] = y.detach()
            for name in cpu_case.grad_input_names:
                inputs[name].register_hook(
                    lambda grad, name=name: values.update({name: grad.detach()})
                )
            return y

        return wrapped

    case = replace(
        cpu_case,
        inputs={
            key: fixture[key].to(device) if isinstance(fixture[key], torch.Tensor) else fixture[key]
            for key in cpu_case.inputs
        },
        grad_outputs=(fixture["dy"].to(device),),
        gold_fn=capture(cpu_case.gold_fn, observed_gold),
    )
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        # Finish device setup and fixture transfers before starting the trace.
        torch.cuda.synchronize(device)

    reset_backward_runtime()
    with torch.profiler.profile(activities=activities) as profile:
        with torch.profiler.record_function("qw4-15-ws1"):
            report = run_operator_suite(
                opts.op,
                candidates=[replace(candidate, fn=capture(op, observed))],
                cases=[case],
                check_grad=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()

    checker = args.out / "checker.json"
    trace = args.out / "trace.json"
    checker.write_text(json.dumps(report.to_dict(), indent=2, default=str) + "\n")
    profile.export_chrome_trace(str(trace))
    _require(
        observed.keys() == observed_gold.keys() == {"y", "x", "z", "weight"},
        "Missing candidate or gold outputs/gradients",
    )
    torch.save({name: value.cpu() for name, value in observed.items()}, args.out / "candidate.pt")
    gold_values = {name: value.cpu() for name, value in observed_gold.items()}
    torch.save(gold_values, args.out / "gold.pt")
    try:
        trace_events = json.loads(trace.read_text())["traceEvents"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise SystemExit(f"Invalid profiler trace {trace}: {exc}") from exc
    kernels = [
        {
            "name": event["name"],
            "stream": event["args"].get("stream"),
            "correlation": event["args"].get("correlation"),
            "duration_us": event["dur"],
        }
        for event in trace_events
        if event.get("cat") == "kernel"
    ]
    runtime = snapshot_backward_runtime().get("rms_norm_gated")
    _require(runtime is not None, "Missing gated backward runtime record")
    matched = (
        {name: [kernel for kernel in kernels if name in kernel["name"]] for name in expected}
        if device.type == "cuda"
        else {}
    )
    streams = {event["stream"] for matches in matched.values() for event in matches}
    trace_verified = device.type == "cpu" or (
        all(len(matches) == 1 for matches in matched.values())
        and len(streams) == 1
        and None not in streams
        and all(
            event["correlation"] is not None for matches in matched.values() for event in matches
        )
    )
    expected_fold = "reduce_rows_fp32" if device.type == "cpu" else expected[-1]
    fold_verified = any(
        kernel_id.endswith("." + expected_fold) for kernel_id in runtime["kernel_ids"]
    )
    provider_verified = (
        runtime["family"] == args.backend
        and runtime["execution_count"] == 1
        and fold_verified
        and trace_verified
    )
    manifest = {
        "scope": "single_fixture_replay",
        "requested_provider": args.backend,
        "actual_provider": runtime["family"],
        "provider_class": type(op).__name__,
        "native_extension": native,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "device": str(torch.cuda.get_device_properties(device)) if device.type == "cuda" else "cpu",
        "gold_source_sha256": _sha(Path(inspect.getfile(cpu_case.gold_fn))),
        "gold_tensors": {key: _digest(value) for key, value in gold_values.items()},
        "inputs": {key: _digest(value) for key, value in fixture.items()},
        "checker_sha256": _sha(checker),
        "execution_trace_sha256": _sha(trace),
        "backward_runtime": runtime,
        "kernels": matched,
        "stream_handle": (
            torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        ),
        "fallback": False if provider_verified else "unverified",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _require(provider_verified, "Gated backward provider or trace provenance did not verify")
    _require(report.passed, f"WS1 replay failed; see {checker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
