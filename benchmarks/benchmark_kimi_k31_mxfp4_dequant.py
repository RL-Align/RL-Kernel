# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure Kimi K3.1 BF16 weight dequantization and a CUDA copy roof on Hopper."""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from rl_engine.moe.mx_format import MXTensor, mx_dequantize
from rl_engine.ops.moe.mxfp4_weight_dequant import (
    K31MXFP4WeightContract,
    mxfp4_dequant_provenance,
    mxfp4_dequant_weight,
    validate_k31_mxfp4_weight_pair,
)

_MIB = 2**20


def _measure(
    call: Callable[[], torch.Tensor], flush: Callable[[], None], warmups: int, samples: int
) -> dict[str, Any]:
    for _ in range(warmups):
        call()
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        flush()
        start.record()
        output = call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del output
    return {
        "median_ms": statistics.median(times),
        "sample_ms": times,
        "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline_bytes,
    }


def _measure_case(
    projection: str,
    shape: tuple[int, int, int],
    generator: torch.Generator,
    flush: Callable[[], None],
    warmups: int,
    samples: int,
) -> dict[str, Any]:
    experts, n, k = shape
    torch.cuda.empty_cache()
    packed = torch.randint(
        0, 256, (experts, n, k // 2), device="cuda", dtype=torch.uint8, generator=generator
    )
    scales = torch.randint(
        116,
        130,
        (experts, n, k // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    weight = validate_k31_mxfp4_weight_pair(packed, scales)
    mx_weight = MXTensor(packed, scales, "e2m1", shape)

    def strict() -> torch.Tensor:
        return mxfp4_dequant_weight(weight)

    def reference() -> torch.Tensor:
        return mx_dequantize(mx_weight).to(torch.bfloat16)

    actual = strict()
    expected = reference()
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError(f"BF16 bit mismatch for {projection} {shape}")
    traffic = packed.nbytes + scales.nbytes + actual.nbytes
    del actual, expected
    case = {
        "projection": projection,
        "shape": shape,
        "logical_read_write_bytes": traffic,
        "raw_bit_differences": 0,
        "strict": _measure(strict, flush, warmups, samples),
        "pytorch": _measure(reference, flush, warmups, samples),
    }
    return case


def run(warmups: int, samples: int, seed: int) -> dict[str, Any]:
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        raise SystemExit("NVIDIA Hopper SM90 is required")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    # Each copy buffer alone exceeds Hopper L2. Separate copies before each
    # sample evict resident benchmark inputs, including the one-expert cases.
    copy_src = torch.empty(256 * _MIB, dtype=torch.uint8, device="cuda").random_(
        generator=generator
    )
    copy_dst = torch.empty_like(copy_src)

    def flush() -> None:
        copy_dst.copy_(copy_src)

    def copy() -> torch.Tensor:
        return copy_dst.copy_(copy_src)

    roof = _measure(copy, flush, warmups, samples)
    roof["read_write_bytes"] = 2 * copy_src.nbytes
    roof["bandwidth_tbps"] = roof["read_write_bytes"] / (roof["median_ms"] * 1e9)
    cases = []
    schema = K31MXFP4WeightContract()
    for projection in ("w1/w3", "w2"):
        n, k = schema.logical_shape("w1" if projection == "w1/w3" else "w2")
        for experts in (1, 16, 64, 112):
            case = _measure_case(projection, (experts, n, k), generator, flush, warmups, samples)
            # Only the single-pass strict kernel has this traffic model.
            # PyTorch materializes FP32 intermediates before its BF16 cast.
            measurement = case["strict"]
            measurement["effective_tbps"] = case["logical_read_write_bytes"] / (
                measurement["median_ms"] * 1e9
            )
            measurement["percent_of_copy_roof"] = (
                100 * measurement["effective_tbps"] / roof["bandwidth_tbps"]
            )
            cases.append(case)
            print(
                f"{projection:5s} E={experts:3d}: "
                f"{case['strict']['median_ms']:.4f} ms, "
                f"{case['strict']['effective_tbps']:.3f} TB/s "
                f"({case['strict']['percent_of_copy_roof']:.1f}% of copy roof)",
                flush=True,
            )
    return {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "node": socket.gethostname(),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "warmups": warmups,
        "samples": samples,
        "seed": seed,
        "provenance": mxfp4_dequant_provenance(),
        "copy_roof": roof,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=92410)
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0:
        parser.error("samples must be positive and warmups non-negative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.warmups, args.samples, args.seed)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Copy roof {result['copy_roof']['bandwidth_tbps']:.3f} TB/s")


if __name__ == "__main__":
    main()
