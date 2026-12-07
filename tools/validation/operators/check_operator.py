#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_engine.validation.operators import run_operator_suite  # noqa: E402
from rl_engine.validation.operators.operator_inputs import (  # noqa: E402
    DEFAULT_ATTN_OUT_DIM,
    DEFAULT_HIDDEN,
)
from rl_engine.validation.operators.operator_specs import (  # noqa: E402
    make_candidate,
    make_operator_case,
    operator_names,
)


def _parse_dtype(value: str) -> torch.dtype:
    normalized = value.lower()
    if normalized in {"fp32", "float32"}:
        return torch.float32
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"unsupported dtype: {value}")


def _npu_available() -> bool:
    """torch.npu only exists after torch_npu is imported; probe defensively."""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _select_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _npu_available():
            return torch.device("npu")
        return torch.device("cpu")
    if value == "npu" and not _npu_available():
        raise RuntimeError("--device npu was requested, but no Ascend NPU is available")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available")
    if device.type == "npu":
        # torch.npu only exists after torch_npu is imported (mirrors the
        # defensive probe in rl_engine.platforms.device).
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "--device npu was requested, but torch_npu is not installed"
            ) from exc
        if not torch.npu.is_available():
            raise RuntimeError("--device npu was requested, but no NPU is available")
    return device


def _summarize(report: Any) -> None:
    print(
        f"suite={report.suite_name} passed={report.passed} pass_rate={report.pass_rate:.4f} "
        f"validation_scope={report.validation_scope} "
        f"reference_baselines_passed={report.reference_baselines_passed}"
    )
    for candidate, role in [
        *((candidate, "candidate") for candidate in report.candidates),
        *((baseline, "reference_baseline") for baseline in report.reference_baselines),
    ]:
        print(
            f"{role}={candidate.candidate_name} requested_backend={candidate.backend} "
            f"passed={candidate.passed} pass_rate={candidate.pass_rate:.4f}"
        )
        for case in candidate.cases:
            trace = case.backend_trace or {}
            actual = trace.get("actual_backend") or "unknown"
            fallback = trace.get("fallback")
            if fallback is None:
                fallback = "unknown"
            reason = trace.get("fallback_reason")
            print(
                f"  case={case.case_name} actual_backend={actual} fallback={fallback}"
                + (f" fallback_reason={reason}" if reason else "")
            )
            for output in case.outputs:
                label = f" {output.message}" if output.message else ""
                print(
                    f"  case={case.case_name} output={output.output_index}{label} "
                    f"shape={output.shape} dtype={output.candidate_dtype} "
                    f"max_abs={output.max_abs_error:.8e} "
                    f"mean_abs={output.mean_abs_error:.8e} "
                    f"max_rel={output.max_rel_error:.8e} "
                    f"tol=(atol={output.atol:.3e}, rtol={output.rtol:.3e}) "
                    f"passed={output.passed}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an operator candidate against a PyTorch gold path."
    )
    parser.add_argument("--op", choices=operator_names(), default="logp")
    parser.add_argument(
        "--candidate",
        default="pytorch",
        help="Candidate backend to validate, for example pytorch, cuda, cuda-sm90, triton, ascend.",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help=(
            "Run only a registered reference baseline; "
            "exit success is plumbing, not qualification."
        ),
    )
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=257)
    parser.add_argument("--input-mode", choices=("random", "constant"), default="random")
    parser.add_argument("--constant-value", type=float, default=0.25)
    parser.add_argument("--token-value", type=int, default=0)
    parser.add_argument("--normalized-dim", type=int)
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--k-dim", type=int, default=4096)
    parser.add_argument("--n-dim", type=int, default=4096)
    parser.add_argument("--theta", type=float, default=1.0e6)
    parser.add_argument("--eps", type=float, default=1.0e-6)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--arch-key",
        default=None,
        help="Optional tolerance override key, for example sm90. Defaults to contract.default.",
    )
    parser.add_argument(
        "--check-grad", action="store_true", help="Also compare gradients for supported inputs."
    )
    # Defaults to random because it catches bugs hidden by output.sum().backward().
    parser.add_argument(
        "--grad-mode",
        choices=("ones", "random"),
        default="random",
        help="Upstream gradient mode used with --check-grad.",
    )
    parser.add_argument("--grad-seed", type=int, default=123, help="Seed for --grad-mode random.")
    parser.add_argument(
        "--json", action="store_true", help="Print the full structured report as JSON."
    )
    args = parser.parse_args()
    if args.op in ("latent_normalize", "latent_denormalize") and args.dtype == "fp16":
        parser.error(f"{args.op} supports only --dtype fp32 or bf16")
    if args.normalized_dim is None:
        args.normalized_dim = (
            DEFAULT_ATTN_OUT_DIM if args.op == "attn_out_bias_gemm" else DEFAULT_HIDDEN
        )
    return args


def main() -> None:
    args = parse_args()
    dtype = _parse_dtype(args.dtype)
    device = _select_device(args.device)
    candidate = make_candidate(args, observe_backend=True)
    if args.reference_only and not candidate.reference_baseline:
        raise SystemExit("--reference-only requires a registered reference baseline")
    case = make_operator_case(args, dtype, device)
    report = run_operator_suite(
        args.op,
        candidates=[candidate],
        cases=[case],
        check_grad=args.check_grad,
        grad_mode=args.grad_mode,
        grad_seed=args.grad_seed,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        _summarize(report)

    passed = report.reference_baselines_passed if args.reference_only else report.passed
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
