# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare fixed-slot combine on PyTorch and Triton with the same shuffled input."""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from rl_engine.ops.moe.fixed_slot_combine import TOP_K, FixedSlotCombineOp
from rl_engine.reference.moe.fixed_slot_combine import PyTorchFixedSlotCombineOp
from rl_engine.validation.operators.operator_inputs import make_operator_inputs

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {number}")
    return number


def build_arg_parser() -> argparse.ArgumentParser:
    """Default to the Qwen3.6-35B-A3B hidden width and eight logical router slots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=_DTYPES, default="bf16")
    parser.add_argument(
        "--tokens",
        type=_positive_int,
        nargs="+",
        default=[1, 32, 512, 4096, 8192, 16384, 32768],
        help="Token counts per combine call on this device, before expanding the eight slots.",
    )
    parser.add_argument("--hidden", type=_positive_int, default=2048)
    parser.add_argument("--warmup", type=_positive_int, default=10)
    parser.add_argument("--repeat", type=_positive_int, default=50)
    parser.add_argument("--seed", type=int, default=642)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without a GPU.")
    return parser


def _check_outputs(
    reference: FixedSlotCombineOp, candidate: FixedSlotCombineOp, inputs: dict[str, torch.Tensor]
) -> None:
    """Require the output layout, device and stored bits to match before timing."""
    expected = reference(**inputs)
    actual = candidate(**inputs)
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.device != expected.device
        or not actual.is_contiguous()
        or not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    ):
        raise RuntimeError("fixed_slot_combine failed the bitwise output check")


def _measure(
    ops: dict[str, FixedSlotCombineOp],
    inputs: dict[str, torch.Tensor],
    warmup: int,
    repeat: int,
) -> dict:
    """Alternate launch order and time forward including row bounds checks and preparation."""
    names = list(ops)
    samples: dict[str, list[float]] = {name: [] for name in names}
    results: dict[str, dict[str, float | int | None]] = {}
    for name, op in ops.items():
        for _ in range(warmup):
            op(**inputs)
        torch.cuda.synchronize()
        # Count the output and temporaries for one warm call, excluding resident inputs.
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        op(**inputs)
        torch.cuda.synchronize()
        results[name] = {"peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline}

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeat):
        for name in names:
            start.record()
            ops[name](**inputs)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0)
        names.reverse()

    for name, times in samples.items():
        results[name]["median_us"] = statistics.median(times)
        results[name]["std_us"] = statistics.stdev(times) if repeat > 1 else None
    return results


@torch.inference_mode()
def run_benchmark(args: argparse.Namespace) -> dict:
    """Benchmark both explicit implementations on one CUDA or ROCm device."""
    report = {
        "measured": False,
        "settings": vars(args),
        "shapes": [[tokens, TOP_K, args.hidden] for tokens in args.tokens],
    }
    if args.dry_run:
        return report
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("timing requires a real CUDA or ROCm GPU")

    import triton

    from rl_engine.backends.shared.triton.moe.fixed_slot_combine import TritonFixedSlotCombineOp

    reference = PyTorchFixedSlotCombineOp()
    candidate = TritonFixedSlotCombineOp()
    ops = {"pytorch": reference, "triton": candidate}
    results = []
    with torch.cuda.device(device):
        for tokens in args.tokens:
            config = argparse.Namespace(
                batch=1, seq=tokens, normalized_dim=args.hidden, seed=args.seed
            )
            inputs = make_operator_inputs("fixed_slot_combine", config, _DTYPES[args.dtype], device)
            _check_outputs(reference, candidate, inputs)
            timings = _measure(ops, inputs, args.warmup, args.repeat)
            ratio = timings["pytorch"]["median_us"] / timings["triton"]["median_us"]
            results.append({"tokens": tokens, "pytorch_over_triton": ratio, **timings})
    report.update(
        measured=True,
        gpu=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
        triton_version=triton.__version__,
        cuda_version=torch.version.cuda,
        hip_version=torch.version.hip,
        results=results,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark(build_arg_parser().parse_args()), indent=2))
