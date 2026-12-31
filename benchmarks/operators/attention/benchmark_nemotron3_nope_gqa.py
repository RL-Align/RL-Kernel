# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired Hopper measurements of strict NoPE and PyTorch Flash SDPA."""

import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.ops.attention.nope_gqa import nope_gqa_attention


def measure(functions, warmup, repeats):
    for _ in range(warmup):
        for fn in functions.values():
            fn()
    torch.cuda.synchronize()
    samples = {key: [] for key in functions}
    memory = {key: 0 for key in functions}
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(repeats):
        for name in list(functions)[:: 1 if i % 2 == 0 else -1]:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start.record()
            functions[name]()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop))
            memory[name] = max(memory[name], torch.cuda.max_memory_allocated() - base)
    return {
        key: {
            "median_ms": statistics.median(values),
            "p95_ms": sorted(values)[math.ceil(0.95 * repeats) - 1],
            "peak_extra_bytes": memory[key],
            "samples_ms": values,
        }
        for key, values in samples.items()
    }


def run_case(mode, batch, length, warmup, repeats):
    training = mode == "training"
    sq = 1 if mode == "decode" else length

    def make(size, heads):
        return (
            torch.randn(batch, size, heads, 128, device="cuda", dtype=torch.bfloat16)
            .transpose(1, 2)
            .requires_grad_(training)
        )

    q, k, v = make(sq, 32), make(length, 2), make(length, 2)
    grad = torch.randn_like(q) if training else None

    def strict():
        result = nope_gqa_attention(q, k, v)
        if training:
            torch.autograd.grad(result.out, (q, k, v), grad)
        return result

    def native():
        # A one-token query sees the full KV prefix. SDPA's causal flag is upper-left.
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=mode != "decode", enable_gqa=True
        )
        if training:
            torch.autograd.grad(y, (q, k, v), grad)
        return y

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        details = strict().provenance
        timings = measure({"strict": strict, "native": native}, warmup, repeats)
    for result in timings.values():
        result["tokens_per_second"] = batch * sq * 1000 / result["median_ms"]
    return {
        "mode": mode,
        "batch": batch,
        "kv_length": length,
        "strict_backend": details["attention_backend"],
        "fa_source": details["fa_api_source"],
        "fa_version": details["fa_package_version"],
        "strict_over_native": timings["strict"]["median_ms"] / timings["native"]["median_ms"],
        **timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1:
        parser.error("warmup and repeats must be positive")
    torch.manual_seed(434)
    workloads = [
        ("decode", batch, length) for batch in (1, 8, 32, 64, 128) for length in (512, 2048, 8192)
    ]
    workloads += [("prefill", 1, n) for n in (128, 512, 2048, 4096)]
    workloads += [("training", 1, n) for n in (1024, 2048, 4096)]
    report = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scope": "Projected BF16 Q/K/V, dense logical prefixes, training includes backward",
        "native": "torch.nn.attention.SDPBackend.FLASH_ATTENTION",
        "cases": [],
    }
    for case in workloads:
        row = run_case(*case, args.warmup, args.repeats)
        print(case, row["strict_over_native"], flush=True)
        report["cases"].append(row)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
