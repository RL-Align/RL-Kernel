"""Measure selected-token projection forward on one H100 and plot recorded samples."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

SHAPES = ((32, 1024, 32768), (128, 1024, 32768), (128, 1024, 163840))
WARMUP = 8
REPEATS = 30


def measure():
    import torch
    import triton

    from rl_engine.backends.extension import _EXT_AVAILABLE
    from rl_engine.backends.shared.triton.logprob.linear_logp import TritonLinearLogpOp
    from rl_engine.reference.logprob.linear_logp import NativeLinearLogpOp

    gpu = torch.cuda.get_device_name()
    if torch.version.hip or torch.cuda.device_count() != 1 or "H100" not in gpu:
        raise RuntimeError("Expose exactly one H100 to this probe")
    torch.manual_seed(924)
    rows = []
    with torch.inference_mode():
        for tokens, hidden, vocab in SHAPES:
            x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda") * hidden**-0.5
            ids = torch.randint(vocab, (tokens,), device="cuda")
            for name, op in (("Native", NativeLinearLogpOp()), ("Triton", TritonLinearLogpOp())):
                for _ in range(WARMUP):
                    op(x, w, ids)
                torch.cuda.synchronize()
                samples = []
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                for _ in range(REPEATS):
                    start.record()
                    op(x, w, ids)
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
                op(x, w, ids)
                torch.cuda.synchronize()
                rows.append({
                    "backend": name, "shape": [tokens, hidden, vocab], "batch_size": 1,
                    "latency_ms": samples, "baseline_allocated_bytes": baseline,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                })
            del x, w, ids
    return {
        "scope": "single-device selected-token projection forward, generated BF16 inputs",
        "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
        "triton": triton.__version__, "binary_extension": _EXT_AVAILABLE,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "base_revision": subprocess.check_output(
            ["git", "merge-base", "HEAD", "origin/test-kimi-k31"], text=True
        ).strip(),
        "dtype": "bfloat16", "seed": 924, "warmup": WARMUP, "repeats": REPEATS,
        "clock": "synchronized CUDA events", "memory": "PyTorch allocator peak after cache reset",
        "rows": rows,
    }


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    x = range(len(rows) // 2)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for title, ax in zip(
        ("Median latency (ms)", "Throughput (k tokens/s)", "Speedup vs Native (×)",
         "PyTorch allocator peak (MiB)"), axes.flat
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(list(x), ["×".join(map(str, r["shape"])) for r in rows[::2]])
    for i, (name, color) in enumerate((("Native", "#526b80"), ("Triton", "#16847c"))):
        arm = rows[i::2]
        positions = [j + (i - 0.5) * 0.32 for j in x]
        median = [statistics.median(r["latency_ms"]) for r in arm]
        values = [
            median, [r["shape"][0] / ms for r, ms in zip(arm, median)],
            [statistics.median(r["latency_ms"]) / ms for r, ms in zip(rows[::2], median)],
            [r["peak_reserved_bytes"] / 2**20 for r in arm],
        ]
        for ax, metric in zip(axes.flat, values):
            ax.bar(positions, metric, 0.32, color=color, label=name)
        axes[1, 1].bar(positions, [r["peak_allocated_bytes"] / 2**20 for r in arm],
                       0.32, color=color, hatch="///", edgecolor="white")
    axes[0, 0].legend(frameon=False)
    axes[1, 1].set_xlabel("Hatched = allocated; full bar = reserved")
    fig.suptitle(
        f'{result["gpu"]} | CUDA {result["cuda"]} | PyTorch {result["torch"]} | Triton {result["triton"]}\n'
        'Selected-token projection forward | BF16 | batch 1 | shape = tokens × hidden × vocab'
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        result = json.loads(args.data.read_text())
    else:
        result = measure()
        with args.data.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    plot(result, args.figure)


if __name__ == "__main__":
    main()
