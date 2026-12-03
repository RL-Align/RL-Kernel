# SPDX-License-Identifier: Apache-2.0
"""Measure BF16 Qwen3.6 projections on one Hopper GPU.

Run from the repository root with
python -m benchmarks.operators.embedding.benchmark_qwen36_lm_head --csv results.csv
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp
from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp


def measure(run, warmup, repeats):
    for _ in range(warmup):
        result = run()
        torch.cuda.synchronize()
        del result
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(repeats):
        start.record()
        result = run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del result

    # Separate pass. Keep inputs (and the saved graph for backward) resident.
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    torch.cuda.synchronize()
    post = torch.cuda.memory_allocated()
    return dict(
        median_ms=statistics.median(times),
        baseline_bytes=baseline,
        absolute_peak_bytes=peak,
        incremental_peak_bytes=peak - baseline,
        post_release_bytes=post,
    )


def benchmark(layer, x, w, phase, warmup, repeats):
    if phase == "backward":
        x, w = x.detach().requires_grad_(), w.detach().requires_grad_()
        output = layer(x, w)
        dy = torch.randn_like(output)
        return measure(
            lambda: torch.autograd.grad(output, (x, w), dy, retain_graph=True), warmup, repeats
        )
    with torch.no_grad():
        return measure(lambda: layer(x, w), warmup, repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmup and repeats must be positive")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("benchmark requires SM90")
    torch.manual_seed(64217)
    root = Path(__file__).resolve().parents[3]
    model = json.loads((root / "configs/models/qwen3_6_35b_a3b.json").read_text())
    spec = model["model_identity"]["config_fingerprint"]
    vocab, h = spec["vocab_size"], spec["hidden_size"]
    layers = {
        "sm90": SM90LMHeadOp().forward,
        "triton": TritonLMHeadOp().forward,
        "native": F.linear,
    }
    shapes = {"decode": (1, 8), "prefill": (64, 512, 4096), "backward": (16, 64, 512)}
    with args.csv.open("w", newline="") as stream:
        writer = None
        for v in (vocab, vocab // 4, vocab // 8):
            w = torch.randn((v, h), device="cuda", dtype=torch.bfloat16)
            for phase, sizes in shapes.items():
                for m in sizes:
                    x = torch.randn_like(w[:m])
                    for name, layer in layers.items():
                        stats = benchmark(layer, x, w, phase, args.warmup, args.repeats)
                        row = dict(phase=phase, m=m, h=h, v=v, backend=name, **stats)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        print(f"{phase} M={m} V={v} {name} {stats['median_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
