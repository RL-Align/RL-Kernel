"""Measure selected-token projection forward on one H100 and plot recorded samples."""

import argparse
import json
import math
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

    if torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one H100 to this probe")
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu:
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
        # Missing remote-tracking refs must not discard completed GPU measurements.
        "base_revision": subprocess.run(
            ["git", "merge-base", "HEAD", "origin/test-kimi-k31"],
            text=True, capture_output=True, check=False,
        ).stdout.strip() or None,
        "dtype": "bfloat16", "seed": 924, "warmup": WARMUP, "repeats": REPEATS,
        "clock": "synchronized CUDA events", "memory": "PyTorch allocator peak after cache reset",
        "rows": rows,
    }


def indexed_rows(result):
    """Index actual measurements by backend and shape, independent of JSON row order."""
    if not isinstance(result, dict) or not isinstance(result.get("rows"), list):
        raise ValueError("Missing measurement rows")
    indexed = {}
    for row in result["rows"]:
        if not isinstance(row, dict) or row.get("backend") not in ("Native", "Triton"):
            raise ValueError("Unknown measurement backend")
        shape = row.get("shape")
        if (not isinstance(shape, list) or len(shape) != 3
                or any(type(x) is not int or x <= 0 for x in shape)):
            raise ValueError("Invalid benchmark shape")
        key = (row["backend"], tuple(shape))
        if key in indexed:
            raise ValueError("Duplicate backend/shape measurement")
        times = row.get("latency_ms")
        if (not isinstance(times, list) or not times
                or any(type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0
                       for ms in times)):
            raise ValueError("Invalid measured latency samples")
        for field in ("peak_allocated_bytes", "peak_reserved_bytes"):
            value = row.get(field)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {field}")
        indexed[key] = row
    shapes = sorted({shape for (_, shape) in indexed})
    if not shapes or any((name, shape) not in indexed
                         for shape in shapes for name in ("Native", "Triton")):
        raise ValueError("Both Native and Triton measurements required for every shape")
    return shapes, indexed


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes, indexed = indexed_rows(result)
    x = range(len(shapes))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for title, ax in zip(
        ("Median latency (ms)", "Throughput (k tokens/s)", "Speedup vs Native (×)",
         "PyTorch allocator peak (MiB)"), axes.flat
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(list(x), ["×".join(map(str, shape)) for shape in shapes])
    native_medians = {
        shape: statistics.median(indexed["Native", shape]["latency_ms"])
        for shape in shapes
    }
    for i, (name, color) in enumerate((("Native", "#526b80"), ("Triton", "#16847c"))):
        arm = [indexed[name, shape] for shape in shapes]
        positions = [j + (i - 0.5) * 0.32 for j in x]
        medians = [statistics.median(r["latency_ms"]) for r in arm]
        values = [
            medians,
            [shape[0] / ms for shape, ms in zip(shapes, medians)],
            [native_medians[shape] / ms for shape, ms in zip(shapes, medians)],
            [r["peak_reserved_bytes"] / 2**20 for r in arm],
        ]
        for ax, metric in zip(axes.flat, values):
            ax.bar(positions, metric, 0.32, color=color, label=name)
        axes[1, 1].bar(
            positions, [r["peak_allocated_bytes"] / 2**20 for r in arm],
            0.32, color=color, hatch="///", edgecolor="white",
        )
    axes[0, 0].legend(frameon=False)
    axes[1, 1].set_xlabel("Hatched = allocated; full bar = reserved")
    fig.suptitle(
        f'{result["gpu"]} | CUDA {result["cuda"]} | PyTorch {result["torch"]} | '
        f'Triton {result["triton"]}\n'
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
        result = json.loads(args.data.read_text(encoding="utf-8"))
    else:
        result = measure()
        with args.data.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    plot(result, args.figure)


if __name__ == "__main__":
    main()
