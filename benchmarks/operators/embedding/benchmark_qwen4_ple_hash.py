# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Measure the Qwen4 PLE hash in isolation with identical inputs across devices."""

import argparse
import json
import tempfile
import time
from functools import partial
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch

from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

_VOCAB_SIZE = 248320
_EOS = 248044
_SEED = 92310
_CASES = (
    ("decode-1", (1,)),
    ("decode-16", (1,) * 16),
    ("decode-128", (1,) * 128),
    ("prefill-2048", (2048,)),
    ("prefill-ragged-8192", (0, 17, 509, 1024, 13, 1517, 2048, 3064)),
)


def _inputs(name, lengths):
    generator = torch.Generator().manual_seed(_SEED)
    prefix = 2 if name.startswith("decode") else 0
    requests = [
        torch.randint(_VOCAB_SIZE, (prefix + length,), generator=generator) for length in lengths
    ]
    ids = torch.cat([request[prefix:] for request in requests])
    offsets = torch.tensor(list(accumulate(lengths, initial=0)))
    history = (
        torch.stack([request[:prefix] for request in requests])
        if prefix
        else torch.full((len(lengths), 2), _EOS)
    )
    return ids, offsets, history


def _launches(run, device):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        run()
        torch.cuda.synchronize(device)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        profile.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    launches = sum(event.get("cat") == "kernel" for event in events)
    if launches == 0:
        raise RuntimeError("Profiler recorded no device kernels for ple_ngram_hash")
    return launches


def _measure(run, device, warmup, groups, iterations):
    for _ in range(warmup):
        run()
    gpu = device.type == "cuda"
    gpu_ms, wall_ms = [], []
    peak = launches = None
    if gpu:
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    for _ in range(groups):
        if gpu:
            start.record()
        start_wall = time.perf_counter()
        for _ in range(iterations):
            run()
        if gpu:
            end.record()
            end.synchronize()
            gpu_ms.append(start.elapsed_time(end) / iterations)
        wall_ms.append((time.perf_counter() - start_wall) * 1000 / iterations)
    if gpu:
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        run()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        launches = _launches(run, device)
    return {
        "latency_ms": median(gpu_ms or wall_ms),
        "event_group_ms_per_call": gpu_ms,
        "wall_group_ms_per_call": wall_ms,
        "peak_incremental_gpu_bytes": peak,
        "device_kernel_launches": launches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=100, help="calls per timing group")
    args = parser.parse_args()
    if min(args.warmup, args.groups, args.iterations) < 1:
        parser.error("warmup, groups and iterations must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("a CUDA or ROCm PyTorch device is required for --device cuda")
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        properties = torch.cuda.get_device_properties(device)
        device_name = properties.name
        architecture = (
            properties.gcnArchName
            if torch.version.hip
            else f"sm{properties.major}{properties.minor}"
        )
    else:
        device_name, architecture = "CPU", None
    config = {
        "vocab_size": _VOCAB_SIZE,
        "eos_token_id": _EOS,
        "ngram_vocab_size_base": 10_000_000,
        "ple_layer_index": 0,
    }
    cpu_layout = PleHashLayout.from_config(**config)
    layout = (
        cpu_layout if device.type == "cpu" else PleHashLayout.from_config(**config, device=device)
    )
    results = []
    for name, lengths in _CASES:
        inputs = _inputs(name, lengths)
        expected = ple_ngram_hash(*inputs, cpu_layout)
        assert expected.shape == (sum(lengths), 16) and expected.is_contiguous()
        assert ((0 <= expected) & (expected < 160_003_086)).all()
        run = partial(ple_ngram_hash, *(tensor.to(device) for tensor in inputs), layout)
        torch.testing.assert_close(run().cpu(), expected, rtol=0, atol=0)
        metrics = _measure(run, device, args.warmup, args.groups, args.iterations)
        results.append(
            {
                "case": name,
                "batch_size": len(lengths),
                "tokens": sum(lengths),
                "request_lengths": lengths,
                "tokens_per_second": sum(lengths) * 1000 / metrics["latency_ms"],
                **metrics,
            }
        )
    print(
        json.dumps(
            {
                **vars(args),
                "seed": _SEED,
                "device_name": device_name,
                "architecture": architecture,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "hip": torch.version.hip,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
