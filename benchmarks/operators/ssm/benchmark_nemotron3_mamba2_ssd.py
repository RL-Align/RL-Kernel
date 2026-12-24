# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired projected-input benchmarks for Nemotron-3-Nano on Hopper."""

import argparse
import json
import math
import statistics
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch

from rl_engine.contracts.operators.mamba2 import Mamba2SSDContract, Mamba2StateCacheSpec
from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache, mamba2_ssd_mixer

PROFILE = Mamba2SSDContract()


def data(batch, length, training=False):
    def rand(*sizes, fp32=False, offset=0.0):
        values = torch.randn(*sizes, device="cuda") * 0.25 + offset
        return (values if fp32 else values.bfloat16()).requires_grad_(training)

    inner, c, h = PROFILE.split
    return (
        rand(batch, length, inner + c + h),
        rand(c, 4),
        rand(c),
        rand(h, fp32=True, offset=-2.5),
        rand(h, fp32=True),
        rand(h, fp32=True, offset=1),
        rand(inner, offset=1),
    )


def norm(y, z, gamma):
    from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn

    return rmsnorm_fn(
        y.reshape_as(z),
        gamma,
        None,
        z=z,
        eps=PROFILE.epsilon,
        group_size=512,
        norm_before_gate=False,
    )


def training_pair(length, profile):
    from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined

    args = data(1, length, True)
    packed, w, b, db, a, d, gamma = args
    grad = torch.randn_like(packed[:, :, : PROFILE.inner])

    def strict():
        y = mamba2_ssd_mixer(*packed.split(PROFILE.split, -1), *args[1:], contract=profile)
        return torch.autograd.grad(y, args, grad)

    def native():
        y = mamba_split_conv1d_scan_combined(
            packed,
            w,
            b,
            db,
            -a.exp(),
            d,
            128,
            rmsnorm_weight=gamma,
            rmsnorm_eps=PROFILE.epsilon,
            headdim=64,
            ngroups=8,
            norm_before_gate=False,
        )
        return torch.autograd.grad(y, args, grad)

    return strict, native


def prefill_pair(length, profile):
    from causal_conv1d import causal_conv1d_fn
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

    packed, *weights = data(1, length)
    w, b, db, a, d, gamma = weights
    cache = Mamba2StateCache(Mamba2StateCacheSpec(1, profile), device="cuda")

    def strict():
        return cache.append(*packed.split(PROFILE.split, -1), *weights, slots=[0])

    def native():
        z, xbc, dt = packed.split(PROFILE.split, -1)
        mixed = causal_conv1d_fn(xbc.transpose(1, 2), w, b, activation="silu").transpose(1, 2)
        x, bb, cc = mixed.split((4096, 1024, 1024), -1)
        y, final = mamba_chunk_scan_combined(
            x.reshape(1, length, 64, 64),
            dt,
            -a.exp(),
            bb.reshape(1, length, 8, 128),
            cc.reshape(1, length, 8, 128),
            128,
            D=d,
            dt_bias=db,
            dt_softplus=True,
            return_final_states=True,
        )
        return norm(y, z, gamma), final.float(), xbc[:, -3:].transpose(1, 2).contiguous()

    return strict, native, lambda: cache.reset([0])


def decode_pair(batch, profile):
    from causal_conv1d import causal_conv1d_update
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update

    packed, *weights = data(batch, 128)
    w, b, db, a, d, gamma = weights
    steps = [x.split(PROFILE.split, -1) for x in packed.unbind(1)]
    slots = tuple(range(batch))
    cache = Mamba2StateCache(Mamba2StateCacheSpec(batch, profile), device="cuda")
    state = torch.zeros_like(cache.ssm_state)
    history = torch.zeros_like(cache.conv_state)

    def strict(i):
        return cache.append(*(x[:, None] for x in steps[i]), *weights, slots=slots)

    def native(i):
        z, xbc, dt = steps[i]
        v = causal_conv1d_update(xbc, history, w, b, activation="silu")
        x, bb, cc = v.split((4096, 1024, 1024), -1)
        y = selective_state_update(
            state,
            x.reshape(batch, 64, 64),
            dt[..., None].expand(-1, -1, 64),
            (-a.exp())[:, None, None].expand(-1, 64, 128),
            bb.reshape(batch, 8, 128),
            cc.reshape(batch, 8, 128),
            d[:, None].expand(-1, 64),
            dt_bias=db[:, None].expand(-1, 64),
            dt_softplus=True,
        )
        return norm(y, z, gamma)

    def reset():
        cache.reset(slots)
        state.zero_()
        history.zero_()

    return strict, native, reset


def stats(times, tokens):
    med = statistics.median(times)
    return {
        "median_ms": med,
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "tokens_per_second": tokens * 1000 / med,
        "samples_ms": times,
    }


def measure(mode, batch, length, warmup, repeats, profile=PROFILE):
    if mode == "decode":
        strict, native, reset = decode_pair(batch, profile)
    elif mode == "prefill":
        strict, native, reset = prefill_pair(length, profile)
    else:
        strict, native = training_pair(length, profile)
        reset = None
    work = (("strict", strict), ("native", native))
    samples = {name: [] for name, _ in work}
    peaks = {name: 0 for name, _ in work}
    count = 128 if mode == "decode" else 1
    events = [torch.cuda.Event(enable_timing=True) for _ in range(count + 1)]
    for rep in range(-warmup, repeats):
        for name, fn in work[:: 1 if rep % 2 == 0 else -1]:
            if reset is not None:
                reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            events[0].record()
            for i in range(count):
                result = fn(i) if mode == "decode" else fn()
                events[i + 1].record()
            events[-1].synchronize()
            peak = torch.cuda.max_memory_allocated() - start
            if rep < 0:
                values = result if isinstance(result, tuple) else (result,)
                if not all(torch.isfinite(x).all() for x in values):
                    raise RuntimeError(f"nonfinite {name} {mode}")
            else:
                samples[name].append([events[i].elapsed_time(events[i + 1]) for i in range(count)])
                peaks[name] = max(peaks[name], peak)
            del result
    row = {"mode": mode, "batch": batch, "length": length}
    for name, times in samples.items():
        tokens = batch if mode == "decode" else batch * length
        metrics = stats([statistics.mean(t) for t in times], tokens)
        metrics["peak_extra_bytes"] = peaks[name]
        if mode == "decode":
            metrics["offsets"] = {str(j): stats([t[j] for t in times], batch) for j in (0, 63, 127)}
            metrics["median_ms_by_position"] = [
                statistics.median(t[j] for t in times) for j in range(count)
            ]
        row[name] = metrics
    row["strict_over_native"] = row["strict"]["median_ms"] / row["native"]["median_ms"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conv-compute-dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    profile = Mamba2SSDContract(conv_compute_dtype=getattr(torch, args.conv_compute_dtype))
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    torch.manual_seed(434)
    report = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "versions": {p: version(p) for p in ("mamba-ssm", "causal-conv1d", "triton")},
        "profile": profile.provenance(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scope": "BF16 projected inputs, mutable inference states, training includes backward",
        "decode": "Mean per token over a fresh 128-step cycle. Reset outside timed region.",
        "native": {
            "decode": "causal_conv1d_update + selective_state_update + rmsnorm_fn",
            "prefill": "causal_conv1d_fn + mamba_chunk_scan_combined + rmsnorm_fn",
            "training": "mamba_split_conv1d_scan_combined",
        },
        "cases": [],
    }
    cases = [("decode", b, 128) for b in (1, 8, 32, 64, 128)]
    cases += [("prefill", 1, t) for t in (128, 512, 2048, 4096)]
    cases += [("training", 1, t) for t in (2048, 4096, 8192)]
    for case in cases:
        row = measure(*case, args.warmup, args.repeats, profile)
        print(case, row["strict_over_native"], flush=True)
        report["cases"].append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
