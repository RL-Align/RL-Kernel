#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-67 isolated P5 expert probe. CPU by default. No model downloads or provisioning."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import-time diagnostics must also stay out of the JSON stream.
with redirect_stdout(sys.stderr):
    from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
    from rl_engine.moe.contract import tensor_sha256
    from rl_engine.moe.oracle import routed_expert_forward
    from rl_engine.validation.models.qwen4_lowbit_expert import (
        _prepare_expert,
        compare_expert_weights,
        compare_sm90_expert,
    )


def _fixtures():
    # This exact case exercises the P5 clamp, requantization and zero row.
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    x[1].zero_()
    yield "exact", (
        x,
        torch.full((256, 128), 0.125, dtype=torch.bfloat16),
        torch.full((128, 128), 1 / 128, dtype=torch.bfloat16),
    )

    # Same seeded inputs as the CPU weight-storage experiment in the guide.
    h = OFFICIAL_FINGERPRINT["hidden_size"]
    f = OFFICIAL_FINGERPRINT["moe_intermediate_size"]
    rng = torch.Generator().manual_seed(923)
    yield "qwen4_width", (
        torch.randn(8, h, generator=rng).bfloat16(),
        (torch.randn(2 * f, h, generator=rng) / h**0.5).bfloat16(),
        (torch.randn(h, f, generator=rng) / f**0.5).bfloat16(),
    )


def _host(report):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("CUDA is unavailable. Use a CUDA PyTorch build on one H100 or H200.")
    capability = torch.cuda.get_device_capability()
    report.update(gpu=torch.cuda.get_device_name(), capability=list(capability))
    if capability != (9, 0):
        raise RuntimeError("P5 requires an SM90 device (compute capability 9.0)")


def _provider_info():
    # Avoid importing any optional CUDA backends in CPU and pre-build modes.
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    return Sm90FusedMoeMlp().provenance()


def _cpu_case(inputs, exact):
    batch = _prepare_expert(*inputs)
    reference, _ = routed_expert_forward(batch)
    if not torch.isfinite(reference).all():
        raise ValueError("non-finite CPU oracle result")
    if exact and not torch.equal(reference.view(torch.int16), (batch.x * 96).view(torch.int16)):
        raise ValueError("unexpected P5 oracle output for the exact fixture")
    result = {"reference_sha256": tensor_sha256(reference)}
    if not exact:
        result["weight_storage"] = compare_expert_weights(*inputs)
    return result


def _run(report):
    mode = report["mode"]
    if mode != "cpu":
        _host(report)
        if mode == "host":
            report["nvcc"] = shutil.which("nvcc")
            if not report["nvcc"]:
                raise RuntimeError("nvcc missing from PATH. Use a CUDA development image to build.")
            return
        # Check the compiled symbols before constructing any fixtures. No fallback or skip.
        report["provider"] = _provider_info()
        torch.cuda.reset_peak_memory_stats()

    report["cases"] = {}
    for name, inputs in _fixtures():
        x, _, down = inputs
        case = {
            "rows": x.shape[0],
            "hidden": x.shape[1],
            "ffn": down.shape[1],
            "input_sha256": {
                key: tensor_sha256(t)
                for key, t in zip(("x", "gate_up", "down"), inputs, strict=True)
            },
        }
        report["cases"][name] = case
        if mode == "cpu":
            case.update(_cpu_case(inputs, name == "exact"))
        else:
            case.update(compare_sm90_expert(*inputs))
            if name == "exact" and case["changed_bf16_words"]:
                case["status"] = "mismatch"
                raise ValueError("SM90 differs from the P5 oracle on the exact fixture")
        case["status"] = "exact_match" if name == "exact" else "diagnostic"
    if mode == "sm90":
        torch.cuda.synchronize()
        report["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved()


def _revision():
    if (ROOT / ".git").exists() and shutil.which("git"):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    revision = ROOT / "SOURCE_REVISION"
    return revision.read_text(encoding="utf-8").strip() if revision.is_file() else None


def _run_isolated(report):
    with ExitStack() as stack:
        # An existing engine handler keeps the stream it was initialized with.
        for handler in logging.getLogger("RL-Kernel").handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
                stack.callback(handler.setStream, sys.stdout)
                handler.setStream(sys.stderr)
        stack.enter_context(redirect_stdout(sys.stderr))
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        _run(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["cpu", "host", "sm90"],
        default="cpu",
        help="cpu runs the serial oracle, host checks CUDA and nvcc, sm90 runs the built kernel",
    )
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file")
    args = parser.parse_args(argv)
    metadata = {
        "mode": args.mode,
        "comparison_only": True,
        "release_gate": False,
        "synthetic": True,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "seed": 923,
    }
    report = metadata.copy()
    try:
        report["revision"] = _revision()
        _run_isolated(report)
        report["status"] = "completed"
    except (
        RuntimeError,
        TypeError,
        ValueError,
        ImportError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        report.update(status="failed", error=str(exc))
    try:
        encoded = json.dumps(report, allow_nan=False, indent=2)
    except (TypeError, ValueError) as exc:
        # Drop invalid measurements rather than serializing NaN or stringifying tensors.
        report = dict(metadata, status="failed", error=f"Cannot encode report: {exc}")
        encoded = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        try:
            args.output.write_text(encoded + "\n", encoding="utf-8")
        except OSError as exc:
            report.update(status="failed", error=f"Cannot write report: {exc}")
            encoded = json.dumps(report, allow_nan=False, indent=2)
    print(encoded)
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
