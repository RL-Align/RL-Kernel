# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Long-sequence online LogP forward. Run with python -m and --plan-only on CPU."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from benchmarks.operators.suite.benchmark_rl_kernels import _time_ms
from rl_engine.backends.cuda.logprob.online_memory import estimate_online_logp_memory
from rl_engine.reference.definitions import selected_logprobs_reference

# Bound the two live FP32 matrices to 64 MiB in total, except for very wide rows.
_REFERENCE_ELEMENTS = 1 << 23


def _reference(logits, ids, stride):
    rows, vocab = logits.shape
    chunk = max(1, _REFERENCE_ELEMENTS // vocab)
    result = torch.zeros(rows, device=logits.device, dtype=torch.float32)
    for start in range(0, rows, chunk * stride):
        section = slice(start, start + chunk * stride, stride)
        result[section] = selected_logprobs_reference(logits[section], ids[section])
    return result


def _measure(args, rows, stride, dtype):
    from rl_engine.backends.cuda.logprob.logp import FusedLogpGenericOp

    op = FusedLogpGenericOp()
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    shape = (args.vocab, rows) if args.strided else (rows, args.vocab)
    logits = torch.randn(shape, dtype=dtype, device=device, generator=generator)
    if args.strided:
        logits = logits.T
    ids = torch.randint(args.vocab, (rows,), generator=generator, device=device)
    indices = torch.arange(0, rows, stride, device=device) if stride > 1 else None

    def run():
        if indices is None:
            return op.online_fp32(logits, ids)
        return op.online_indexed_fp32(logits, ids, indices)

    # Measure one call. Timing repetitions may keep a previous output alive.
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    expected = _reference(logits, ids, stride)
    error = (actual - expected).abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    if indices is not None:
        skipped = torch.arange(rows, device=device) % stride != 0
        if torch.count_nonzero(actual[skipped]).item():
            raise AssertionError("indexed LogP wrote a nonzero value to a skipped row")
    del actual, expected
    _, ms = _time_ms(run, device, warmup=args.warmup, repeat=args.repeat)
    return dict(candidate_peak_delta_bytes=peak, max_abs_error=error, median_ms=ms)


def _case(args, rows, stride):
    dtype = getattr(torch, args.dtype)
    plan = estimate_online_logp_memory(
        rows,
        args.vocab,
        dtype,
        indexed_rows=(rows + stride - 1) // stride if stride > 1 else None,
        logits_contiguous=not args.strided or min(rows, args.vocab) == 1,
        headroom_bytes=args.headroom_mib << 20,
    )
    record = dict(
        rows=rows,
        vocab=args.vocab,
        dtype=args.dtype,
        stride=stride,
        strided=args.strided,
        seed=args.seed,
        warmup=args.warmup,
        repeat=args.repeat,
        torch_version=torch.__version__,
        candidate="online_fp32" if stride == 1 else "online_indexed_fp32",
        **asdict(plan),
        total_bytes=plan.total_bytes,
    )
    try:
        if args.budget_mib is not None:
            plan.check_budget(args.budget_mib << 20)
        if args.plan_only:
            return dict(record, status="planned")
        torch.cuda.empty_cache()
        record.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        free, _ = torch.cuda.mem_get_info()
        record["free_bytes"] = free
        plan.check_budget(free)
        return dict(record, status="pass", **_measure(args, rows, stride, dtype))
    except torch.cuda.OutOfMemoryError as exc:
        return dict(record, status="oom", reason=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384, 32768])
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--strided", action="store_true", help="Transpose the logits input")
    parser.add_argument("--headroom-mib", type=int, default=256)
    parser.add_argument("--budget-mib", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Write JSON Lines")
    args = parser.parse_args()
    if not args.plan_only and not torch.cuda.is_available():
        parser.error("CUDA required for measurement, use --plan-only for estimates")
    if min(args.lengths) < 1 or args.vocab < 1 or args.warmup < 0 or args.repeat < 1:
        parser.error("lengths, vocab and repeat must be positive and warmup nonnegative")
    if args.headroom_mib < 0 or (args.budget_mib is not None and args.budget_mib < 0):
        parser.error("memory budget and headroom must be nonnegative")
    records = []
    for rows in args.lengths:
        for stride in (1, 4):
            record = _case(args, rows, stride)
            print(json.dumps(record), flush=True)
            records.append(record)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if any(r["status"] == "oom" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
