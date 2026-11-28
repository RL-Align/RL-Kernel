# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm Ascend backend benchmark (forward and backward).

Follows the RL-Kernel shared protocol: >=30 warmup iterations, >=100 measured
iterations, P50/P95 latency, per-iteration synchronize, and a native
(torch.nn.functional.rms_norm / equivalent autograd) reference measured in the
same process and with the same harness.

Examples (always under the shared NPU lock for valid numbers):

    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
      'cd /opt/atomgit/rlk-wt-rmsnorm && python3 \
       benchmarks/operators/norm/benchmark_rmsnorm_ascend.py \
       --shapes 140x4096 270x4096 4096x4096 --dtype bf16 \
       --json /opt/atomgit/rlk-opt/results/rmsnorm/bench_baseline_bf16.json'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Script execution puts the benchmark directory (not the worktree) first on
# sys.path; refuse to silently measure the shared editable install instead of
# this worktree (run with PYTHONPATH=$PWD from the worktree root).
import rl_engine  # noqa: E402

_root = Path.cwd().resolve()
if not Path(rl_engine.__file__).resolve().is_relative_to(_root):
    raise SystemExit(
        f"rl_engine imported from {rl_engine.__file__}, not from {_root}; "
        "run with PYTHONPATH=$PWD from the worktree root"
    )


def _shapes(values: list[str]) -> list[tuple[int, int]]:
    out = []
    for value in values:
        rows, hidden = value.lower().split("x")
        out.append((int(rows), int(hidden)))
    return out


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    count = len(ordered)

    def pick(q: float) -> float:
        index = min(count - 1, max(0, round(q * (count - 1))))
        return ordered[index]

    return {
        "mean": sum(ordered) / count,
        "p50": pick(0.50),
        "p95": pick(0.95),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _timed_wall(fn, warmup: int, iters: int, sync) -> list[float]:
    for _ in range(warmup):
        fn()
    sync()
    samples: list[float] = []
    for _ in range(iters):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def _timed_event(fn, warmup: int, iters: int, sync, device) -> list[float]:
    """Per-iteration device elapsed time (distribution cross-check)."""
    for _ in range(warmup):
        fn()
    sync()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for index in range(iters):
        starts[index].record()
        fn()
        ends[index].record()
    sync()
    return [starts[index].elapsed_time(ends[index]) for index in range(iters)]


def _timed_event_batch(fn, warmup: int, iters: int, sync, device) -> float:
    """Protocol primary metric: one event pair around ``iters`` queued calls.

    Returns average milliseconds per call. Keeping the calls inside a single
    event pair amortizes event/launch overhead without a per-call sync.
    """
    for _ in range(warmup):
        fn()
    sync()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    sync()
    return start.elapsed_time(end) / float(iters)


def _peak_mb(fn, warmup: int = 10) -> float:
    torch.npu.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    return torch.npu.max_memory_allocated() / (1024.0 * 1024.0)


def _measure(fn, args, sync, device) -> dict:
    """Run the full warmup+measurement block ``repeats`` times."""
    repeats = []
    for _ in range(args.repeats):
        wall = _timed_wall(fn, args.warmup, args.iters, sync)
        event = _timed_event(fn, args.warmup, args.iters, sync, device)
        batch_ms = _timed_event_batch(fn, args.warmup, args.iters, sync, device)
        repeats.append(
            {
                "wall": _percentiles(wall),
                "event": _percentiles(event),
                "event_batch_ms": batch_ms,
            }
        )
    batch = sorted(item["event_batch_ms"] for item in repeats)
    walls = sorted(item["wall"]["p50"] for item in repeats)
    events = sorted(item["event"]["p50"] for item in repeats)

    def median(values: list[float]) -> float:
        return values[len(values) // 2]

    def p95(values: list[float]) -> float:
        index = min(len(values) - 1, round(0.95 * (len(values) - 1)))
        return values[index]

    summary = {
        # Primary: protocol batch device-event timing (ms/call, per round).
        "p50": median(batch),
        "p95": p95(batch),
        "event_batch_rounds_ms": batch,
        # Secondary: per-iteration wall clock (sync every call).
        "wall_p50": median(walls),
        "wall_p95": p95(walls),
        # Tertiary: per-iteration device events (distribution).
        "event_p50": median(events),
        "event_p95": p95(events),
        "spread_pct": (
            0.0 if batch[0] == 0.0 else 100.0 * (batch[-1] - batch[0]) / batch[0]
        ),
    }
    return {"summary": summary, "repeats": repeats}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["140x4096", "270x4096", "4096x4096", "140x5120", "137x4095"],
        help="rowsxhidden list",
    )
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--json", type=str, default="")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--skip-end-to-end", action="store_true")
    args = parser.parse_args()

    if not torch.npu.is_available():
        raise SystemExit("NPU unavailable")
    torch_npu = __import__("torch_npu")  # noqa: F401  (registers the npu device)
    device = torch.device("npu:0")

    from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        args.dtype
    ]
    eps = 1e-6
    sync = torch.npu.synchronize
    op = RMSNormAscendOp()

    payload: dict = {
        "device": "npu:0",
        "device_name": torch.npu.get_device_name(0),
        "dtype": args.dtype,
        "warmup": args.warmup,
        "iters": args.iters,
        "repeats": args.repeats,
        "seed": args.seed,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "shapes": [],
    }

    for rows, hidden in _shapes(args.shapes):
        gen = torch.Generator(device="cpu").manual_seed(args.seed + rows * 131 + hidden)
        x_cpu = torch.randn((rows, hidden), generator=gen, dtype=torch.float32)
        w_cpu = torch.randn((hidden,), generator=gen, dtype=torch.float32)
        dy_cpu = torch.randn((rows, hidden), generator=gen, dtype=torch.float32)
        x_base = x_cpu.to(device=device, dtype=dtype)
        w_base = w_cpu.to(device=device, dtype=dtype)
        dy = dy_cpu.to(device=device, dtype=dtype)

        record: dict = {"rows": rows, "hidden": hidden, "phases": {}}

        def make_inputs():
            return (
                x_base.detach().clone().requires_grad_(True),
                w_base.detach().clone().requires_grad_(True),
            )

        x_f, w_f = make_inputs()
        y_graph = None
        if not args.skip_end_to_end:
            def ascend_step():
                x, w = make_inputs()
                y = op(x, w, eps=eps)
                torch.autograd.grad(y, (x, w), dy)

            record["phases"]["step_ascend"] = _measure(ascend_step, args, sync, device)
            record["phases"]["step_ascend"]["peak_mb"] = _peak_mb(ascend_step)

        # Forward-only (no autograd graph).
        x_nograd = x_base.detach()
        w_nograd = w_base.detach()

        def ascend_fwd():
            return op(x_nograd, w_nograd, eps=eps)

        record["phases"]["fwd_ascend"] = _measure(ascend_fwd, args, sync, device)
        record["phases"]["fwd_ascend"]["peak_mb"] = _peak_mb(ascend_fwd)

        # Backward-only: one retained graph, fresh grad tensors per iteration.
        x_b, w_b = make_inputs()
        y_retain = op(x_b, w_b, eps=eps)

        def ascend_bwd():
            return torch.autograd.grad(y_retain, (x_b, w_b), dy, retain_graph=True)

        record["phases"]["bwd_ascend"] = _measure(ascend_bwd, args, sync, device)
        record["phases"]["bwd_ascend"]["peak_mb"] = _peak_mb(ascend_bwd)
        del y_retain, x_b, w_b

        if not args.skip_native:
            def native_fwd():
                return F.rms_norm(x_nograd, (hidden,), w_nograd, eps)

            record["phases"]["fwd_native"] = _measure(native_fwd, args, sync, device)
            record["phases"]["fwd_native"]["peak_mb"] = _peak_mb(native_fwd)

            x_n, w_n = make_inputs()
            y_native = F.rms_norm(x_n, (hidden,), w_n, eps)

            def native_bwd():
                return torch.autograd.grad(y_native, (x_n, w_n), dy, retain_graph=True)

            record["phases"]["bwd_native"] = _measure(native_bwd, args, sync, device)
            record["phases"]["bwd_native"]["peak_mb"] = _peak_mb(native_bwd)
            del y_native, x_n, w_n

            if not args.skip_end_to_end:
                def native_step():
                    x, w = make_inputs()
                    y = F.rms_norm(x, (hidden,), w, eps)
                    torch.autograd.grad(y, (x, w), dy)

                record["phases"]["step_native"] = _measure(native_step, args, sync, device)
                record["phases"]["step_native"]["peak_mb"] = _peak_mb(native_step)

        payload["shapes"].append(record)
        del x_base, w_base, dy, x_f, w_f, x_nograd, w_nograd
        torch.npu.empty_cache()
        fwd_ms = record["phases"]["fwd_ascend"]["summary"]["p50"]
        bwd_ms = record["phases"]["bwd_ascend"]["summary"]["p50"]
        print(
            f"[{rows}x{hidden} {args.dtype}] fwd_asc={fwd_ms:.4f} ms "
            f"bwd_asc={bwd_ms:.4f} ms",
            flush=True,
        )

    text = json.dumps(payload, indent=2)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text)
        print(f"wrote {args.json}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
