# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the complete PyTorch and Triton MoE dispatch plans on a single GPU."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import fields

import torch

from rl_engine.ops.moe.dispatch_plan import MoEDispatchPlan, MoEDispatchPlanOp
from rl_engine.reference.moe.dispatch_plan import PyTorchMoEDispatchPlanOp


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {number}")
    return number


def build_arg_parser() -> argparse.ArgumentParser:
    """Use 256 experts and 8 slots per token for Qwen3.6-35B-A3B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tokens", type=_positive, nargs="+", default=[1, 32, 512, 4096])
    parser.add_argument("--experts", type=_positive, default=256)
    parser.add_argument("--top-k", type=_positive, default=8)
    parser.add_argument("--warmup", type=_positive, default=10)
    parser.add_argument("--repeat", type=_positive, default=50)
    parser.add_argument("--seed", type=int, default=642)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without a GPU.")
    return parser


def _make_ids(tokens: int, top_k: int, experts: torch.Tensor, routing: str) -> torch.Tensor:
    """Balance consecutive routes across E experts or send every token to the same K."""
    if routing == "skewed":
        return experts[:top_k].expand(tokens, top_k).contiguous()
    if routing == "balanced":
        positions = torch.arange(tokens * top_k, device=experts.device)
        return experts[positions % experts.numel()].view(tokens, top_k)
    raise ValueError(f"unknown routing pattern {routing!r}")


def _check_exact(expected: MoEDispatchPlan, actual: MoEDispatchPlan) -> None:
    """Compare integer tensors directly, including indices beyond the exact FP32 range."""
    for field in fields(expected):
        left = getattr(expected, field.name)
        right = getattr(actual, field.name)
        if left.dtype != right.dtype or left.device != right.device or not torch.equal(left, right):
            raise RuntimeError(f"dispatch plan mismatch in {field.name}")


def _measure(
    ops: dict[str, MoEDispatchPlanOp], ids: torch.Tensor, args: argparse.Namespace
) -> dict:
    """Include validation and sorting in every call. Alternate the first backend per round."""
    results: dict[str, dict[str, float | int | None]] = {}
    samples: dict[str, list[float]] = {name: [] for name in ops}
    for name, op in ops.items():
        for _ in range(args.warmup):
            op(ids, args.experts)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        op(ids, args.experts)
        torch.cuda.synchronize()
        results[name] = {"peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline}

    names = list(ops)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(args.repeat):
        for name in names:
            start.record()
            ops[name](ids, args.experts)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0)
        names.reverse()
    for name, times in samples.items():
        results[name]["median_us"] = statistics.median(times)
        results[name]["std_us"] = statistics.stdev(times) if args.repeat > 1 else None
    return results


@torch.inference_mode()
def run_benchmark(args: argparse.Namespace) -> dict:
    """Time explicit implementations only after all six plan tensors agree."""
    if args.top_k > args.experts:
        raise ValueError(f"cannot select {args.top_k} distinct experts from {args.experts}")
    patterns = ["balanced", "skewed"]
    report = {"settings": vars(args), "routing": patterns, "measured": False}
    if args.dry_run:
        return report
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("timing requires a real CUDA or ROCm GPU")

    from rl_engine.backends.shared.triton.moe.dispatch_plan import TritonMoEDispatchPlanOp

    reference = PyTorchMoEDispatchPlanOp()
    candidate = TritonMoEDispatchPlanOp()
    ops = {"pytorch": reference, "triton": candidate}
    generator = torch.Generator().manual_seed(args.seed)
    experts = torch.randperm(args.experts, generator=generator).to(device)
    results = []
    with torch.cuda.device(device):
        for tokens in args.tokens:
            for pattern in patterns:
                ids = _make_ids(tokens, args.top_k, experts, pattern)
                _check_exact(reference(ids, args.experts), candidate(ids, args.experts))
                stats = _measure(ops, ids, args)
                ratio = stats["pytorch"]["median_us"] / stats["triton"]["median_us"]
                results.append(
                    {"tokens": tokens, "routing": pattern, "pytorch_over_triton": ratio, **stats}
                )
    report.update(
        measured=True,
        gpu=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
        results=results,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark(build_arg_parser().parse_args()), indent=2))
