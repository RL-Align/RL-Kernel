# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check standalone and hybrid Nemotron-3 CP with one process per GPU."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.distributed.nemotron3_fixture import (
    MIXER_PARAMS,
    SCHEDULE,
    assert_bits,
    chain,
    check_chain,
    join,
    mixer_slice,
    parameters,
    run_chain,
    sample,
    shard,
)
from rl_engine.contracts.operators.mamba2_cp import HybridCPTopologySpec, Mamba2CPContract
from rl_engine.distributed.algorithms.nemotron3_cp import Nemotron3CP


def groups(tp, cp):
    """The global rank order is [replica, context, tensor]."""
    world, rank = dist.get_world_size(), dist.get_rank()
    if world % (tp * cp):
        raise ValueError("need a whole number of TP x CP groups")
    cp_group = tp_group = None
    for start in range(0, world, tp * cp):
        for t in range(tp):
            ranks = list(range(start + t, start + tp * cp, tp))
            group = dist.new_group(ranks)
            if rank in ranks:
                cp_group = group
        if tp > 1:
            for c in range(cp):
                ranks = list(range(start + c * tp, start + (c + 1) * tp))
                group = dist.new_group(ranks)
                if rank in ranks:
                    tp_group = group
    return HybridCPTopologySpec(cp, tp, rank % tp), cp_group, tp_group


def isolate(cp, tp_group, weights, kind, length, *, batch=1):
    """Build an operator VJP over shared data and an unsharded reference."""
    from rl_engine.ops.attention.nope_gqa import nope_gqa_attention
    from rl_engine.ops.ssm.mamba2_ssd import mamba2_ssd_mixer

    mamba = kind == "mamba"
    x = sample(batch, length, 10304 if mamba else 4608, scale=0.4)
    grad = sample(batch, length, 4096, scale=0.01)
    lo, hi = cp.plan.bounds(cp.transport.rank)
    names = MIXER_PARAMS if mamba else ()
    params = [weights[k] for k in names]
    local = [mixer_slice(k, weights[k], cp.plan.topology) for k in names]

    def run(direct=False):
        lane = None if direct else tp_group
        source = x if direct else x[:, lo:hi]
        inputs = [v.detach().requires_grad_() for v in (source, *(params if direct else local))]
        if mamba:
            z, features, b, c, dt = [
                shard(t, lane) for t in inputs[0].split((4096, 4096, 1024, 1024, 64), dim=-1)
            ]
            mix = mamba2_ssd_mixer if direct else cp.mixer
            y = mix(z, torch.cat((features, b, c), dim=-1), dt, *inputs[1:])
            aux = ()
        else:
            q, k, v = [
                shard(t, lane).unflatten(-1, (-1, 128)).transpose(1, 2)
                for t in inputs[0].split((4096, 256, 256), dim=-1)
            ]
            if direct:
                result = nope_gqa_attention(q, k, v)
                y, lse = result.out, result.lse
            else:
                y, lse = cp.attention(q, k, v)
            y = y.transpose(1, 2).flatten(2)
            aux = (join(lse.transpose(1, 2).contiguous(), lane),)
        y = join(y, lane)
        dx, *dw = torch.autograd.grad(y, inputs, grad if direct else grad[:, lo:hi])
        return (y.detach(), dx, *aux), dw

    expected, refs = run(True)
    actual, observed = run()
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert_bits(a, b[:, lo:hi], f"{kind} output {i}")
    for key, a, b in zip(names, observed, refs, strict=True):
        assert_bits(a, mixer_slice(key, b, cp.plan.topology), f"{kind} d{key}")
    return run


def summarize(samples):
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "samples_ms": samples,
    }


def timing(cp, fn, warmup, repeats):
    """Record the slowest rank. Reductions here concern elapsed time only."""
    breakdown = {}
    times = []
    peak = 0
    for iteration in range(-warmup, repeats):
        cp.transport.events.clear()
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start.record()
        fn()
        end.record()
        end.synchronize()
        duration = start.elapsed_time(end)
        if iteration >= 0:
            peak = max(peak, torch.cuda.max_memory_allocated() - base)
            times.append(duration)
            for key, elapsed in cp.transport.timings().items():
                breakdown.setdefault(key, []).append(elapsed)
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, (times, breakdown, peak))
    result = summarize([max(items) for items in zip(*(pair[0] for pair in rows), strict=True)])
    result["peak_extra_bytes"] = max(r[2] for r in rows)
    result["tokens_per_second"] = cp.plan.offsets[-1] * 1e3 / result["median_ms"]
    result["max_rank_median_stream_ms"] = {
        k: max(statistics.median(d[k]) for _, d, _ in rows if k in d)
        for k in sorted({key for _, d, _ in rows for key in d})
    }
    return result


def qualify_hybrid(cp, tp_group, weights, length, schedule):
    tokens = sample(1, length, 2688, scale=0.65)
    upstream = sample(1, length, scale=0.015625, fp32=True)
    target = run_chain(cp, tokens, weights, upstream, direct=True, schedule=schedule)
    result = run_chain(cp, tokens, weights, upstream, tp_group, schedule=schedule)
    check_chain(cp, weights, result, target)
    lo, hi = cp.plan.bounds(cp.transport.rank)
    with torch.inference_mode():
        local = {k: mixer_slice(k, w, cp.plan.topology) for k, w in weights.items()}
        rollout, _ = chain(cp, tokens[:, lo:hi], local, tp_group, schedule=schedule)
        assert_bits(rollout, result[0]["logprob"], "rollout vs training logprobs")
    return {
        "pattern": schedule,
        "selected_tokens": length,
        "activation_outputs": len(target[0]),
        "gradient_tensors": len(target[1]),
        "parameter_tensors": len(weights),
        "logprobs_and_gradients_bitwise_equal": True,
        "inference_forward_bitwise_equal": True,
    }


def qualify_packed(cp, weights):
    """Two unequal requests have distinct origins and independent state chains."""
    from rl_engine.distributed.algorithms.nemotron3_cp import packed_mixer
    from rl_engine.ops.ssm.mamba2_ssd import mamba2_ssd_mixer

    topology = cp.plan.topology
    if topology.tp_size != 1:
        raise ValueError("the packed fixture uses TP1")
    other = Nemotron3CP(
        Mamba2CPContract.from_length(1000, topology), device="cuda", group=cp.transport.group
    )
    plans = (cp, other)
    lengths = [plan.plan.offsets[-1] for plan in plans]
    windows = []
    offset = 0
    for item, n in zip(plans, lengths, strict=True):
        lo, hi = item.plan.bounds(item.transport.rank)
        windows.append(slice(offset + lo, offset + hi))
        offset += n

    def local(tensor):
        return torch.cat([tensor[window] for window in windows])

    data = sample(offset, 10304, scale=0.45)
    grad = sample(offset, 4096, scale=0.01)
    keys = torch.tensor([[19, 0], [7, 0]], device="cuda", dtype=torch.int64)
    params = tuple(weights[k].detach().requires_grad_() for k in MIXER_PARAMS)
    source = data.detach().requires_grad_()
    full = mamba2_ssd_mixer(
        *source.split((4096, 6144, 64), -1),
        *params,
        logical_keys=keys,
        cu_seqlens=(0, lengths[0], offset),
    )
    ref_x, *ref_weights = torch.autograd.grad(full, (source, *params), grad)
    part = local(data).detach().requires_grad_()
    packed = packed_mixer(plans, *part.split((4096, 6144, 64), -1), *params, logical_keys=keys)
    dx, *dw = torch.autograd.grad(packed, (part, *params), local(grad))
    assert_bits(packed, local(full), "packed request outputs")
    assert_bits(dx, local(ref_x), "packed request input gradients")
    for name, a, b in zip(MIXER_PARAMS, dw, ref_weights, strict=True):
        assert_bits(a, b, f"packed d{name}")
    return {"lengths": lengths, "bitwise_equal": True}


def evaluate(args):
    from rl_engine import _C

    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.manual_seed(434)
    devices = [None] * world
    dist.all_gather_object(devices, torch.cuda.get_device_name())
    if world not in (2, 4):
        raise ValueError("launch either two or four ranks")
    if os.environ.get("RL_KERNEL_DET_GEMM_BACKEND") != "sm90":
        raise ValueError("set RL_KERNEL_DET_GEMM_BACKEND=sm90 for explicit strict projections")
    topo = [(1, 2)] if world == 2 else [(1, 2), (1, 4), (2, 2)]
    weights = parameters()
    report = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "devices": devices,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "nccl": list(torch.cuda.nccl.version()),
        "triton": importlib.metadata.version("triton"),
        "vllm": importlib.metadata.version("vllm"),
        "device_capabilities": [*torch.cuda.get_device_capability()],
        "local_world_size": int(os.environ["LOCAL_WORLD_SIZE"]),
        "seed": 434,
        "input_dtype": "bfloat16",
        "extension_sha256": hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(f)
                for f in (
                    "csrc/cuda/gemm/det_gemm_kernel.cu",
                    "rl_engine/contracts/operators/mamba2.py",
                    "rl_engine/contracts/operators/mamba2_cp.py",
                    "rl_engine/contracts/operators/nope_gqa.py",
                    "rl_engine/backends/cuda/attention/nope_gqa.py",
                    "rl_engine/backends/shared/triton/ssm/mamba2_ssd.py",
                    "rl_engine/backends/shared/triton/ssm/pointwise.py",
                    "rl_engine/backends/shared/triton/ssm/ssd_scan.py",
                    "rl_engine/backends/shared/triton/ssm/ssd_backward.py",
                    "rl_engine/ops/ssm/mamba2_ssd.py",
                    "rl_engine/ops/attention/nope_gqa.py",
                    "rl_engine/distributed/algorithms/nemotron3_cp.py",
                    "rl_engine/backends/cuda/ssm/cp_comm.py",
                    "benchmarks/distributed/nemotron3_fixture.py",
                    "benchmarks/distributed/benchmark_nemotron3_cp.py",
                )
            ]
        },
        "world_size": world,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scope": "Synthetic weights. Replicated projections, SSD and attention head TP.",
        "expert_parallel_size": 1,
        "router": "nemotron-router-sm90-v3",
        "gemm": "rlkernel.det_gemm.sm90.v1",
        "logprob": "BatchInvariantLogpSM90Op",
        "cases": [],
    }
    for tp, degree in topo:
        spec, group, lanes = groups(tp, degree)
        for length in args.lengths:
            plan = Mamba2CPContract.from_length(length, spec)
            cp = Nemotron3CP(plan, device="cuda", group=group, measure=True)
            case = {
                "length": length,
                "provenance": cp.provenance(),
                "replicas": world // (tp * degree),
            }
            for name in ("mamba", "attention"):
                fn = isolate(cp, lanes, weights, name, length)
                results = timing(cp, fn, args.warmup, args.repeats)

                def direct_step(run=fn):
                    return run(True)

                results["reference_tp1_cp1"] = timing(cp, direct_step, args.warmup, args.repeats)
                results["bitwise_equal"] = True
                case[name] = results
                del fn
            if tp == 1 and length == args.lengths[0]:
                case["packed"] = qualify_packed(cp, weights)
            case["hybrid"] = qualify_hybrid(cp, lanes, weights, length, "ME*")
            if args.tied_schedule and length == args.lengths[0]:
                case["tied_schedule"] = qualify_hybrid(cp, lanes, weights, length, SCHEDULE)
            dist.barrier()
            report["cases"].append(case)
            if rank == 0:
                print("passed", tp, degree, length, flush=True)
                args.out.parent.mkdir(exist_ok=True, parents=True)
                args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[512, 550, 1000, 1024, 2048, 4096]
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--tied-schedule",
        action="store_true",
        help="also repeat the M/E/* weights in the 52-layer order at the first length",
    )
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("expected positive warmup and repeat counts")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        evaluate(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
