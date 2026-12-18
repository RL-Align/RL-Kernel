# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stage-level paired timing. Report wall time, enqueue time and CUDA event intervals."""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from benchmarks.operators.embedding.qualify_qwen4_ple import controlled, fixture
from rl_engine.kernels.ops.cuda.engram.qwen4_ple import (
    ple_conv_cuda,
    _forward,
    ple_forward_cuda,
    ple_gate_cuda,
    ple_lookup_cuda,
)
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLEWeights,
    dilated_conv,
    lookup_rows,
    ple_forward,
    ple_gate_reference,
)


def paired(cases, warmup, samples):
    timings = {k: [] for k in cases}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(warmup + samples):
        order = list(cases)
        for key in order[i % len(order) :] + order[: i % len(order)]:
            fn = cases[key]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start.record()
            before = time.perf_counter_ns()
            result = fn()
            submitted = time.perf_counter_ns()
            end.record()
            end.synchronize()
            done = time.perf_counter_ns()
            if i >= warmup:
                timings[key].append(
                    dict(
                        wall_us=(done - before) / 1000,
                        submit_us=(submitted - before) / 1000,
                        event_us=start.elapsed_time(end) * 1000,
                        peak_bytes=torch.cuda.max_memory_allocated() - base,
                    )
                )
            del result
    return {
        k: dict(samples=v, median={m: statistics.median(row[m] for row in v) for m in v[0]})
        for k, v in timings.items()
    }


def weight_grad(dy, embed, *, direct_store, strided, tile=None):
    """Benchmark only. Keep the shared FP32 dot and its fixed reduction order."""
    from rl_engine.backends.shared.triton.gemm import det_gemm as gemm

    a = dy.t()
    if not strided:
        a = a.contiguous()
    m, k = a.shape
    n = embed.shape[1]
    if not k:
        return embed.new_zeros((m, n))
    if max(m * n, m * k, k * n) >= 2**31 or not embed.is_contiguous():
        raise ValueError("expected contiguous embedding and int32-safe GEMM sizes")
    if not dy.is_contiguous():
        a = a.contiguous()
    dtype = torch.bfloat16 if direct_store else torch.float32
    out = torch.empty((m, n), device=a.device, dtype=dtype)
    bm, bn = tile or (gemm._BLOCK_M, gemm._BLOCK_N)
    grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
    gemm._det_gemm_fp32_kernel[grid](
        a,
        embed,
        out,
        m,
        n,
        k,
        *a.stride(),
        *embed.stride(),
        *out.stride(),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=gemm._BLOCK_K,
        PROMOTE_INPUTS=True,
    )
    return out.bfloat16()


def require_same_bytes(name, actual, reference):
    for i, (a, b) in enumerate(zip(actual, reference, strict=True)):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        ):
            raise AssertionError(f"{name} tensor {i} differs from wide baseline")


def projection_trials(
    embed, wk, wv, build_graph, vjp, baseline, warmup, samples, *, seed=92311, tiles=()
):
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32
    from rl_engine.kernels.ops.cuda.engram import qwen4_ple as ple

    rng = torch.Generator(device=embed.device).manual_seed(seed)
    grads = tuple(
        torch.randn(embed.shape[0], w.shape[0], device=embed.device, generator=rng)
        for w in (wk, wv)
    )

    def both(fn):
        return tuple(fn(g, embed) for g in grads)

    def old(g, e):
        return _triton_gemm_fp32(g.t(), e).bfloat16()

    def graph_for(fn):
        class Trial(ple._WideProjection):
            @staticmethod
            def backward(ctx, dy):
                return None, fn(dy, ctx.saved_tensors[0])

        # Bind the candidate only while constructing this retained graph.
        with patch.object(ple, "_WideProjection", Trial):
            return build_graph()

    isolated = {"wide": lambda: both(old)}
    old_graph = graph_for(old)
    pipelines = {"wide": lambda: vjp(old_graph), "integrated": lambda: vjp(baseline)}
    isolated["integrated"] = lambda: both(ple._wide_weight_grad)
    expected = both(old)
    reference = vjp(old_graph)
    require_same_bytes("integrated", isolated["integrated"](), expected)
    require_same_bytes("integrated", baseline, old_graph)
    require_same_bytes("integrated", vjp(baseline), reference)
    variants = {
        "store": partial(weight_grad, direct_store=True, strided=False),
        "stride": partial(weight_grad, direct_store=False, strided=True),
        "both": partial(weight_grad, direct_store=True, strided=True),
    }
    for m, n in tiles:
        for stride in (False, True):
            label = f"tile_{m}x{n}" + ("_stride" if stride else "")
            variants[label] = partial(weight_grad, direct_store=True, strided=stride, tile=(m, n))
    for name, fn in variants.items():
        require_same_bytes(name, both(fn), expected)
        graph = graph_for(fn)
        require_same_bytes(name, graph, baseline)
        require_same_bytes(name, vjp(graph), reference)
        isolated[name] = lambda f=fn: both(f)
        pipelines[name] = lambda y=graph: vjp(y)
    del expected, reference
    return dict(
        weight_grads=paired(isolated, warmup, samples),
        full_backward=paired(pipelines, warmup, samples),
    )


def profile(t, warmup, samples, trace):
    from rl_engine.backends.shared.triton.embedding.qwen4_ple_lookup import launch
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _project_frozen

    table, ids, params = fixture("cuda", t, 2048, 92311)
    x, wk, wv, nk, nq, nc, w, s = [u.requires_grad_() for u in params]
    weights = PLEWeights(table, wk, wv, nk, nq, nc, w)
    lengths = (t,)

    def lookup():
        return lookup_rows(table, ids, device=x.device)

    def project(a, det):
        if det:
            return (
                _project_frozen(a, wk).reshape_as(x),
                _project_frozen(a, wv),
            )
        return F.linear(a, wk).reshape_as(x), F.linear(a, wv)

    def hybrid():
        a = lookup()
        key, value = project(a, True)
        g, n = ple_gate_reference(key, value, x, nk, nq, nc)
        y, h = dilated_conv(n, w, lengths, state=s)
        return x + (g + y), h

    full = {
        "wide": lambda: ple_forward_cuda(x, ids, weights, lengths, state=s),
        "native": lambda: ple_forward(x, ids, weights, lengths, state=s),
        "tree_eager": hybrid,
        "candidate": lambda: _forward(x, ids, weights, lengths, state=s, wide=False),
    }
    with torch.no_grad():
        embed = lookup()
        scratch = torch.empty_like(embed)
        k, v = project(embed, True)
        # Snapshot for fixed-weight inference only. Rebuild after every weight
        # update. No persistent cache and no changes to the training path.
        packed = torch.cat((wk, wv), dim=0).t().contiguous()

        def packed_projection():
            kv = _project_frozen(embed, packed.t())
            return (
                kv[:, : wk.shape[0]].reshape_as(x).contiguous(),
                kv[:, wk.shape[0] :].contiguous(),
            )

        def packed_forward():
            from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_lookup_cuda

            a = ple_lookup_cuda(table, ids)
            kv = _project_frozen(a, packed.t())
            key = kv[:, : wk.shape[0]].reshape_as(x)
            value = kv[:, wk.shape[0] :]
            g, norm = ple_gate_cuda(key, value, x, nk, nq, nc)
            y, hist = ple_conv_cuda(norm, w, lengths, state=s)
            return x + (g + y), hist

        for outputs, reference in (
            (packed_projection(), (k, v)),
            (packed_forward(), full["candidate"]()),
        ):
            for a, b in zip(outputs, reference, strict=True):
                if (
                    a.shape != b.shape
                    or a.dtype != b.dtype
                    or not torch.equal(
                        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
                    )
                ):
                    raise RuntimeError("packed tree projection changed bytes")
        _, n = ple_gate_reference(k, v, x, nk, nq, nc)
        launch(table, ids, scratch)
        if not torch.equal(scratch.view(torch.int16), embed.view(torch.int16)):
            raise RuntimeError("raw gather mismatch")
        stages = {
            "lookup_native": lookup,
            "lookup_checked": lambda: ple_lookup_cuda(table, ids),
            "lookup_preallocated": lambda: launch(table, ids, scratch),
            "bounds_sync": lambda: (int(ids.min()), int(ids.max())),
            "allocate_embedding": lambda: torch.empty_like(embed),
            "empty_control": lambda: None,
            "offset_upload": lambda: torch.tensor([0, t], device=x.device, dtype=torch.int64),
            "projection_native": lambda: project(embed, False),
            "projection_tree": lambda: project(embed, True),
            "gate_native": lambda: ple_gate_reference(k, v, x, nk, nq, nc),
            "gate_cuda": lambda: ple_gate_cuda(k, v, x, nk, nq, nc),
            "conv_native": lambda: dilated_conv(n, w, lengths, state=s),
            "conv_cuda": lambda: ple_conv_cuda(n, w, lengths, state=s),
        }
        stages["projection_packed"] = packed_projection
        stages["pack_weights"] = lambda: torch.cat((wk, wv), dim=0).t().contiguous()
        forward = paired({**full, "packed_inference": packed_forward}, warmup, samples)
        components = paired(stages, warmup, samples)
        if trace:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                profile_memory=True,
            ) as prof:
                for name, fn in {**stages, **full}.items():
                    with torch.profiler.record_function(name):
                        fn()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace))
    graphs = {k: fn() for k, fn in full.items()}
    dy = tuple(torch.ones_like(u) for u in graphs["candidate"])

    def vjp(outputs):
        return torch.autograd.grad(outputs, (x, wk, wv, nk, nq, nc, w, s), dy, retain_graph=True)

    backward = paired({k: lambda y=y: vjp(y) for k, y in graphs.items()}, warmup, samples)
    trials = projection_trials(embed, wk, wv, full["wide"], vjp, graphs["wide"], warmup, samples)
    return dict(tokens=t, forward=forward, stages=components, backward=backward, trials=trials)


def sweep(directory, warmup, samples):
    """Use independent, nonuniform cotangents for both outputs and history."""
    for seed in range(92314, 92317):
        for t in (1, 16, 63, 65, 128, 512, 2048):
            sweep_case(directory, warmup, samples, seed, t)


def sweep_case(directory, warmup, samples, seed, t):
    table, ids, params = fixture("cuda", t, 2048, seed)
    x, wk, wv, nk, nq, nc, w, state = [u.requires_grad_() for u in params]
    weights = PLEWeights(table, wk, wv, nk, nq, nc, w)
    lengths = (t // 2, t - t // 2)
    state = state.detach().repeat(2, 1, 1, 1).requires_grad_()
    mask = torch.arange(t, device="cuda") % 5 != 3
    embed = ple_lookup_cuda(table, ids)

    def build():
        return ple_forward_cuda(x, ids, weights, lengths, state=state, mask=mask)

    baseline = build()
    rng = torch.Generator(device="cuda").manual_seed(seed + 101)
    dy = tuple(torch.randn(y.shape, device="cuda", generator=rng).bfloat16() for y in baseline)

    def vjp(outputs):
        return torch.autograd.grad(
            outputs, (x, wk, wv, nk, nq, nc, w, state), dy, retain_graph=True
        )

    tiles = [(32, 64), (32, 32)]
    report = projection_trials(
        embed, wk, wv, build, vjp, baseline, warmup, samples, seed=seed, tiles=tiles
    )
    report.update(tokens=t, seed=seed, samples=samples, warmup=warmup)
    (directory / f"sweep-{seed}-{t}.json").write_text(json.dumps(report))
    print(
        seed,
        t,
        {k: round(v["median"]["wall_us"]) for k, v in report["full_backward"].items()},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 16, 128, 512, 2048])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.warmup < 1 or args.samples < 1:
        parser.error("positive tokens, warmups and samples required")
    args.directory.mkdir(parents=True, exist_ok=True)
    with controlled("cuda"):
        if args.sweep:
            return sweep(args.directory, args.warmup, args.samples)
        for t in args.tokens:
            trace = args.directory / "trace-t16.json" if t == 16 else None
            report = profile(t, args.warmup, args.samples, trace)
            report.update(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                seed=92311,
                warmup=args.warmup,
                samples=args.samples,
            )
            (args.directory / f"profile-t{t}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(t, {k: v["median"]["wall_us"] for k, v in report["forward"].items()}, flush=True)


if __name__ == "__main__":
    main()
