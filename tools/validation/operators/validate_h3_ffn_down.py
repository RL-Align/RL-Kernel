#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fail-closed H3 GPU qualification with JSON evidence and performance samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import traceback
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from rl_engine.backends import extension as base  # noqa: E402
from rl_engine.contracts.numerical import load_contract  # noqa: E402
from rl_engine.ops.gemm.h3_ffn_down import (  # noqa: E402
    H3_CHECKPOINT_REVISION,
    H3_DOWN_BACKEND,
    H3_FFN_DIM,
    H3_HIDDEN_DIM,
    H3_LEGACY_DOWN_BACKEND,
    H3_MAX_ROWS,
    H3FFNDownGemmOp,
    _require_backend,
    _weight_gradient,
)
from rl_engine.validation.operators.h3_projection_validation import comparison  # noqa: E402
from tools.validation.operators.validate_h3_projections import (  # noqa: E402
    add_checks,
    check_and_time,
)
from tools.validation.operators.validate_h3_projections import (  # noqa: E402
    make_inputs as make_projection_inputs,
)
from tools.validation.operators.validate_h3_projections import sha256, timed  # noqa: E402


def command(args):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()


def provenance(args):
    contract_path = ROOT / "rl_engine/contracts/profiles/precision/ws1.json"
    result = {
        "git_commit": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--porcelain"]),
        "git_diff_sha256": hashlib.sha256(command(["git", "diff", "HEAD"]).encode()).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_hip": torch.version.hip,
        "contract_version": load_contract()["version"],
        "contract_sha256": sha256(contract_path),
        "checkpoint_revision": H3_CHECKPOINT_REVISION,
        "args": vars(args),
        "environment": {
            name: os.getenv(name)
            for name in (
                "KERNEL_ALIGN_USE_FAST_MATH",
                "KERNEL_ALIGN_DET_GEMM_SM90",
                "RL_KERNEL_DET_GEMM_BACKEND",
                "CUBLAS_WORKSPACE_CONFIG",
                "CUBLASLT_WORKSPACE_SIZE",
                "TORCH_CUDA_ARCH_LIST",
            )
        },
        "source_hashes": {},
        "build_flags_verified_at_runtime": False,
    }
    for name in (
        "csrc/cuda/gemm/det_gemm_kernel.cu",
        "csrc/cuda/gemm/det_gemm_tma.cuh",
        "rl_engine/ops/gemm/h3_ffn_down.py",
        "rl_engine/backends/shared/triton/gemm/h3_down_fp32_backend.py",
        "rl_engine/backends/shared/triton/gemm/det_gemm.py",
        "rl_engine/reference/gemm/h3_projections.py",
        "rl_engine/validation/operators/h3_projection_validation.py",
        "rl_engine/ops/autograd/canonical_backward.py",
        "rl_engine/ops/autograd/backward_runtime.py",
        "rl_engine/backends/extension.py",
        "rl_engine/contracts/numerical.py",
        "rl_engine/runtime/registry.py",
        "tools/validation/operators/validate_h3_ffn_down.py",
        "tools/validation/operators/validate_h3_projections.py",
    ):
        result["source_hashes"][name] = sha256(ROOT / name)
    if base._EXT_AVAILABLE:
        result["extension_sha256"] = sha256(base._C.__file__)
    if args.build_log:
        result["build_log_sha256"] = sha256(args.build_log)
    return result


def vllm_comparison(x, w, dy, reference, repeats):
    """Optional forward and explicit VJP prior-art probe, without a vLLM install.

    This probe is not an autograd integration or a weight-gradient chunking claim.
    """
    result = {"status": "running", "checks": [], "benchmarks": {}}
    try:
        import triton

        from benchmarks.layers.vllm_batch_invariant_matmul import (
            VLLM_BATCH_INVARIANT_SOURCE_SHA,
            matmul_config_metadata,
            matmul_persistent,
        )

        result.update(
            source_commit=VLLM_BATCH_INVARIANT_SOURCE_SHA,
            triton_version=triton.__version__,
            source_sha256=sha256(ROOT / "benchmarks/layers/vllm_batch_invariant_matmul.py"),
            configs_sha256=sha256(ROOT / "benchmarks/layers/vllm_batch_invariant_configs.py"),
        )
        pairs = ((x, w.t()), (dy, w), (dy.t(), x))
        result["configs"] = [
            matmul_config_metadata(a.shape[0], b.shape[1], a.shape[1], a.dtype) for a, b in pairs
        ]
        actual = tuple(matmul_persistent(a, b) for a, b in pairs)
        add_checks(result, actual, reference, "fp32_reference", accuracy=True)
        for i, (a, b) in enumerate(pairs):
            result["benchmarks"][("forward", "dx", "dw")[i]] = timed(
                lambda a=a, b=b: matmul_persistent(a, b), repeats
            )
            if i < 2:
                chunked = torch.cat(
                    [matmul_persistent(a[lo : lo + 31], b) for lo in range(0, a.shape[0], 31)]
                )
                judgment = "forward_invariance" if i == 0 else "gradient_invariance"
                for name, value, expected in (
                    ("chunk31", chunked, actual[i]),
                    ("singleton", matmul_persistent(a[:1], b), actual[i][:1]),
                ):
                    check = comparison(value, expected, judgment)
                    check.update(tensor=("y", "dx")[i], transform=name)
                    result["checks"].append(check)
        result["status"] = (
            "passed_probe" if all(row["passed"] for row in result["checks"]) else "failed_probe"
        )
        result["qualification"] = "partial_prior_art_probe_only"
    except Exception:
        result["status"] = "error"
        result["error"] = traceback.format_exc()
    return result


def run_case(x, w, dy, label, repeats, *, compare_vllm=False, backend=H3_DOWN_BACKEND):
    case = check_and_time(
        H3FFNDownGemmOp(backend=backend),
        x,
        w,
        dy,
        label,
        repeats,
        extension=_require_backend(x.device, backend),
        weight_gradient=_weight_gradient,
        weight_gradient_name="candidate_dw_reducer_only",
        max_rows=H3_MAX_ROWS,
        vllm_probe=partial(vllm_comparison, x, w, dy, repeats=repeats) if compare_vllm else None,
    )
    del case["inapplicable_transforms"]  # not part of this report schema
    return case


def make_inputs(rows, family, seed):
    return make_projection_inputs(rows, family, seed, H3_FFN_DIM, H3_HIDDEN_DIM)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1,31,32,33,127,128,129,256,513,1024,2048,4096")
    parser.add_argument("--families", default="random,swiglu_like,cancellation")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--output", required=True)
    parser.add_argument("--build-log")
    parser.add_argument(
        "--backend", choices=(H3_DOWN_BACKEND, H3_LEGACY_DOWN_BACKEND), default=H3_DOWN_BACKEND
    )
    parser.add_argument(
        "--compare-vllm",
        action="store_true",
        help="probe the repository's pinned vLLM Triton matrix kernel",
    )
    parser.add_argument(
        "--fixture", help="local weights_only torch file with x/weight/grad_output/metadata"
    )
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "h3-down-qualification-v2",
        "backend": args.backend,
        "status": "running",
        "cases": [],
        "acceptance_complete": False,
        "scope": "one CUDA device, eager, operator-only; no TP or full-model acceptance",
    }
    exit_code = 2

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    try:
        report["provenance"] = provenance(args)
        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise RuntimeError("an NVIDIA SM90 GPU is required; CPU runs are not GPU acceptance")
        rows = [int(value) for value in args.rows.split(",")]
        families = args.families.split(",")
        if not rows or any(not 1 <= value <= H3_MAX_ROWS for value in rows):
            raise ValueError("rows must be in [1,32768]")
        if args.repeats <= 0 or not set(families) <= {"random", "swiglu_like", "cancellation"}:
            raise ValueError("invalid repeats or input family")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        report["provenance"].update(
            device=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()),
            candidate_tf32_enabled=torch.backends.cuda.matmul.allow_tf32,
            reference_tf32_enabled=False,
            torch_baseline_bf16_reduced_precision_reduction=(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            nvidia_smi=command(
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            ),
        )
        _require_backend(torch.device("cuda"), args.backend)
        save()
        for family in families:
            for count in rows:
                values = make_inputs(count, family, args.seed)
                case = run_case(
                    *values,
                    family,
                    args.repeats,
                    compare_vllm=args.compare_vllm,
                    backend=args.backend,
                )
                report["cases"].append(case)
                save()
                probe = (
                    f"; vLLM probe {case['vllm_comparison']['status']}" if args.compare_vllm else ""
                )
                result_name = "candidate " if args.compare_vllm else ""
                print(
                    f"{family} M={count}: {result_name}"
                    f"{'PASS' if case['passed'] else 'FAIL'}{probe}",
                    flush=True,
                )
                del values, case
        if args.fixture:
            fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
            metadata = fixture["metadata"]
            if metadata.get("checkpoint_revision") != H3_CHECKPOINT_REVISION:
                raise ValueError("fixture checkpoint revision does not match the H3 contract")
            if not metadata.get("weight_key") or not metadata.get("activation_source"):
                raise ValueError("fixture must declare weight_key and activation_source")
            if metadata.get("activation_kind") not in {"captured", "synthetic"}:
                raise ValueError("fixture activation_kind must be captured or synthetic")
            # Metadata must remain serializable even on a later validation failure.
            json.dumps(metadata, allow_nan=False)
            report["fixture"] = {
                "sha256": sha256(args.fixture),
                "metadata": metadata,
                # A file hash and self-declared label do not attest capture provenance.
                "activation_provenance_verified": False,
            }
            values = [fixture[key].to("cuda") for key in ("x", "weight", "grad_output")]
            if any(value.dtype != torch.bfloat16 for value in values):
                raise TypeError("fixture tensors must already be quantized BF16")
            values[0] = values[0].reshape(-1, 14336)
            values[2] = values[2].reshape(-1, 5376)
            report["cases"].append(
                run_case(
                    *values,
                    "checkpoint_fixture",
                    args.repeats,
                    compare_vllm=args.compare_vllm,
                    backend=args.backend,
                )
            )
        candidate_passed = all(case["passed"] for case in report["cases"])
        probe_passed = True
        if args.compare_vllm:
            probe_statuses = [
                case.get("vllm_comparison", {}).get("status") for case in report["cases"]
            ]
            probe_passed = bool(probe_statuses) and all(
                status == "passed_probe" for status in probe_statuses
            )
            if probe_passed:
                report["vllm_probe_status"] = "passed_probe"
            elif any(status not in ("passed_probe", "failed_probe") for status in probe_statuses):
                report["vllm_probe_status"] = "error"
            else:
                report["vllm_probe_status"] = "failed_probe"
            report["candidate_checks_passed"] = candidate_passed
        passed = candidate_passed and probe_passed
        report["status"] = "passed" if passed else "failed"
        report["acceptance_complete"] = False
        report["remaining_acceptance"] = [
            "maintainer review of arithmetic contract and covered matrix",
            "independent build/environment repeat and prior-art performance decision",
        ]
        if not args.fixture:
            report["remaining_acceptance"].append("real checkpoint weights and captured inputs")
        elif report["fixture"]["metadata"]["activation_kind"] != "captured":
            report["remaining_acceptance"].append("real captured SwiGLU activations")
        else:
            report["remaining_acceptance"].append(
                "independent verification of captured SwiGLU activation provenance"
            )
        if not args.build_log and args.backend == H3_LEGACY_DOWN_BACKEND:
            report["remaining_acceptance"].append("auditable no-fast-math extension build log")
        exit_code = 0 if passed else 1
    except Exception:
        report["status"] = "error"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr)
    finally:
        save()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
