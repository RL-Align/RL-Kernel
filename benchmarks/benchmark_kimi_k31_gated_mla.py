# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Synchronized forward latency and allocator peaks for full Kimi-K3.1 Gated MLA."""

import argparse
import json
import os
import socket
import statistics
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton

from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract
from rl_engine.ops.attention.gated_mla import (
    gated_mla_output_gate_proj,
    gated_mla_provenance,
    gated_mla_qkv_proj,
)
from rl_engine.reference.attention.gated_mla import (
    fp32_reference_mode,
    gated_mla_output_gate_proj_native,
    gated_mla_qkv_proj_native,
)

_TOKEN_COUNTS = (1, 8, 64, 512, 2048, 4096)


def _measure(run, warmup, samples):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(samples)
    ]
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for start, end in events:
        start.record()
        outputs = run()
        end.record()
        del outputs
    torch.cuda.synchronize()
    durations = [start.elapsed_time(end) for start, end in events]
    peak = torch.cuda.max_memory_allocated()
    return {
        "median_ms": statistics.median(durations),
        "min_ms": min(durations),
        "max_ms": max(durations),
        "samples_ms": durations,
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak,
        "incremental_peak_allocated_bytes": peak - baseline,
    }


@torch.inference_mode()
def benchmark(args):
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("benchmark requires NVIDIA CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("benchmark requires Hopper SM90")
    c = GatedMLAProjectionContract.kimi_k31()
    weights = [
        torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        for shape in c.weight_shapes().values()
    ]
    torch.manual_seed(92414)
    for weight in weights:
        if weight.ndim == 1:
            weight.fill_(1)
        else:
            weight.normal_(std=weight.shape[1] ** -0.5)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "node": socket.gethostname(),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "slurm_step_id": os.getenv("SLURM_STEP_ID"),
        "shared_gpu": args.shared_gpu,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "geometry": asdict(c),
        "strict_profile": gated_mla_provenance(c),
        "method": (
            "Eager inference forward through both projections with supplied latent_out. "
            "CUDA events time each paired call after warmup, followed by device synchronization. "
            "Peak memory is PyTorch live allocated bytes; inputs, latent and weights are resident."
        ),
        "warmup": args.warmup,
        "samples": args.samples,
        "cases": [],
    }
    for tokens in args.tokens:
        x = torch.randn((tokens, c.hidden_size), device="cuda", dtype=torch.bfloat16)
        latent = torch.randn(
            (tokens, c.num_attention_heads, c.kv_lora_rank), device="cuda", dtype=torch.bfloat16
        )

        def strict(x=x, latent=latent):
            return gated_mla_qkv_proj(x, *weights[:6], contract=c), gated_mla_output_gate_proj(
                x, latent, *weights[5:], contract=c
            )

        def native(x=x, latent=latent):
            return gated_mla_qkv_proj_native(
                x, *weights[:6], contract=c
            ), gated_mla_output_gate_proj_native(x, latent, *weights[5:], contract=c)

        with fp32_reference_mode():
            row = {
                "tokens": tokens,
                "workload": "decode" if tokens <= 64 else "prefill",
                "strict": _measure(strict, args.warmup, args.samples),
                "native": _measure(native, args.warmup, args.samples),
            }
        report["cases"].append(row)
        print(
            f"T={tokens:<4} strict {row['strict']['median_ms']:.3f} ms  "
            f"native {row['native']['median_ms']:.3f} ms",
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=_TOKEN_COUNTS)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--shared-gpu", action="store_true", help="Record GPU sharing in the report"
    )
    args = parser.parse_args()
    if min(args.tokens) <= 0 or args.warmup < 1 or args.samples < 1:
        parser.error("tokens, warmup, and samples must be positive")
    report = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
