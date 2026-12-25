# SPDX-License-Identifier: Apache-2.0
"""Compare TP against unsharded F3/F4 and projections, optionally including F2."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.collectives import create_deterministic_collective
from rl_engine.distributed.algorithms.kv_head_layout import KVHeadLayout
from rl_engine.models.muse_glimmer.dense_gemm import dense_gemm
from rl_engine.models.muse_glimmer.kv_head_replication import project_qkvg
from rl_engine.ops.attention.gated_attention import (
    global_gated_attention,
    global_gated_attention_paged,
    packed_attention_stack,
    write_kv_cache,
)
from rl_engine.ops.attention.local_gated_attention import (
    LocalKVCache,
    local_gated_attention,
    local_gated_attention_paged,
)


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape)
    neq = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item()
    if neq or not a.isfinite().all():
        raise AssertionError(
            f"{what}: {neq} different bytes, max={float((a.float() - b.float()).abs().max())}"
        )


def split(a, layout, kv=False, dim=1):
    if kv:
        return a.narrow(dim, layout.kv_start, layout.kv_heads).contiguous()
    return a.chunk(layout.tp, dim)[layout.rank].contiguous()


def measure(label, fn, *, trace=False):
    """Median of 10 slowest-rank sample times, excluding warmup and trace."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(10):
        dist.barrier(device_ids=[torch.cuda.current_device()])
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    metrics = torch.tensor([*samples, peak], device="cuda")
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        import statistics

        print(
            f"BENCH {label} median_ms={statistics.median(metrics[:-1].tolist()):.4f} "
            f"peak_MiB={metrics[-1].item():.2f}",
            flush=True,
        )
    if trace:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fn()
            torch.cuda.synchronize()
        if dist.get_rank() == 0:
            names = {
                ev.name for ev in prof.events() if ev.device_type == torch.autograd.DeviceType.CUDA
            }
            selected = [
                name
                for name in sorted(names)
                if any(
                    token in name.lower()
                    for token in (
                        "softcap",
                        "_fwd",
                        "fwd_",
                        "gemm_fp32",
                        "bwd_",
                        "collective",
                        "gated_attention",
                    )
                )
            ]
            print(f"TRACE {label}", [name[:155] for name in selected], flush=True)


def trace_training(layout, output):
    """Capture one complete forward and VJP per backend and attention kind."""
    import json
    from collections import Counter
    from pathlib import Path

    n = 2048
    torch.manual_seed(9271 + layout.rank)
    q, k, v, g = [
        torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)
        for h in (layout.q_heads, layout.kv_heads, layout.kv_heads, layout.q_heads)
    ]
    # All physical copies of a KV head must see identical activation values.
    torch.manual_seed(1221 + layout.kv_start)
    k.normal_()
    v.normal_()
    inputs = tuple(t.requires_grad_() for t in (q, k, v, g.flatten(1)))
    dy = torch.randn_like(inputs[-1])
    cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    mode = "subgroup" if layout.replica_collective is not None else "tp"
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities):
        q.detach().clone()
        torch.cuda.synchronize()

    for op in (global_gated_attention, local_gated_attention):
        for backend in ("cuda", "triton"):
            name = f"tp{layout.tp}-{mode}-{op.__name__}-{backend}"

            def step(op=op, backend=backend):
                y = op(*inputs, cu, n, layout=layout, backend=backend)
                return (y, *torch.autograd.grad(y, inputs, dy))

            for _ in range(3):
                expected = step()
            dist.barrier(device_ids=[torch.cuda.current_device()])
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=activities) as prof:
                with torch.profiler.record_function(name):
                    result = step()
                    torch.cuda.synchronize()
            for a, b in zip(result, expected, strict=True):
                same(a, b, name)
            counts = Counter(
                e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
            )
            reports = [None] * layout.tp
            dist.all_gather_object(reports, dict(counts))
            if layout.rank == 0:
                if output:
                    directory = Path(output)
                    directory.mkdir(parents=True, exist_ok=True)
                    prof.export_chrome_trace(str(directory / (name + ".json.gz")))
                    (directory / (name + ".events.json")).write_text(json.dumps(reports, indent=1))
                selected = {
                    k[:120]: v
                    for k, v in counts.items()
                    if any(key in k for key in ("fwd_", "bwd_", "deterministic_"))
                }
                print("TRACE", name, selected, flush=True)
            for report in reports:
                for kernel in ("fwd_monolithic", "bwd_dkdv_partial", "bwd_combine"):
                    assert any(kernel in key for key in report), (name, kernel)


def packed(layout, local):
    from rl_engine.contracts.operators.gated_attention import LOCAL_WINDOW, TAU
    from rl_engine.reference.attention.gated_attention import gated_attention_fp64, judge_tensor
    from tests.ops.attention.test_global_gated_attention_gpu import _inputs

    *full, dy, cu = _inputs([3, 0, 65], seed=2)
    ref = [t.double().requires_grad_() for t in full]
    gold = gated_attention_fp64(*ref, cu, window=LOCAL_WINDOW if local else None)
    grads = torch.autograd.grad(gold, ref, dy.double())
    args = [split(t, layout, i in (1, 2)).requires_grad_() for i, t in enumerate(full)]
    op = local_gated_attention if local else global_gated_attention
    for backend in ("cuda", "triton"):

        def run(inputs, offsets, upstream, backend=backend):
            y = op(*inputs, offsets, 65, layout=layout, backend=backend)
            return y, *torch.autograd.grad(y, inputs, split(upstream, layout))

        got = run(args, cu, dy)
        # Reusing a caller-owned tensor (including alias writes) cannot edit
        # an in-flight microbatch. The next stack must see the new contents.
        source = cu.clone()
        with packed_attention_stack(source, 65, layout=layout, backend=backend) as attend:
            first = attend(*args, local=not local)
            source[1:3].zero_()
            last = attend(*args, local=local)
        assert first.shape == last.shape
        stack = (last, *torch.autograd.grad(last, args, split(dy, layout)))
        for out, expected in zip(stack, got, strict=True):
            same(out, expected, "stack vs single")
        try:
            with packed_attention_stack(source, 65, layout=layout, backend=backend):
                pass
        except ValueError:
            pass
        else:
            raise AssertionError("stale stack boundaries")
        try:
            attend(*args, local=local)
        except RuntimeError:
            pass
        else:
            raise AssertionError("reused a closed stack")
        single = run([t[3:] for t in args], cu.new_tensor([0, 65]), dy[3:])
        for i, (name, value, expected, alone) in enumerate(
            zip(("y", "dq", "dk", "dv", "dgate"), got, (gold, *grads), single, strict=True)
        ):
            same(value[3:], alone, "batch " + name)
            kv = i in (2, 3)
            heads = layout.kv_heads if kv else layout.q_heads
            verdict = judge_tensor(
                name, value.detach(), split(expected.detach(), layout, kv), cu, heads, TAU[name]
            )
            assert verdict.ok, verdict
        if layout.rank == 0:
            print(
                f"PASS {backend} local={local} packed batch and FP64 y,dq,dk,dv,dgate", flush=True
            )
    # Train just Q and gate. Skipping dKV communication must not change dQ.
    q, k, v, g = args
    y = op(q, k.detach(), v.detach(), g, cu, 65, layout=layout, backend="triton")
    dq, dg = torch.autograd.grad(y, (q, g), split(dy, layout))
    same(dq, got[1], "frozen KV dQ")
    same(dg, got[4], "frozen KV dGate")
    if layout.tp > 1:
        # Fail one rank only. A successful subsequent VJP demonstrates that
        # no rank skipped a handshake or entered an unmatched reduction.
        for case in ("layer", "limit", "q", "k", "v", "gate", "backend", "no_q", "no_k", "no_cu"):
            offsets = cu
            bad = list(args)
            opts = dict(backend="cuda", layout=layout)
            limit = 65
            if layout.rank == 0:
                if case == "layer":
                    if local:
                        opts["layer_kind"] = "full_attention"
                    else:
                        opts["rope"] = True
                elif case == "limit":
                    limit = float("inf")
                elif case == "no_cu":
                    offsets = None
                elif case in ("no_q", "no_k"):
                    bad[int(case == "no_k")] = None
                elif case == "backend":
                    opts["backend"] = "invalid"
                else:
                    i = ("q", "k", "v", "gate").index(case)
                    t = bad[i]
                    bad[i] = t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)
            try:
                op(*bad, offsets, limit, **opts)
            except ValueError as exc:
                assert "invalid or inconsistent KV" in str(exc)
            else:
                raise AssertionError("missed one-rank error " + case)
        recovered = run(args, cu, dy, backend="cuda")
        for a, b in zip(recovered, got, strict=True):
            same(a, b, "VJP after one-rank errors")
        if layout.rank == 0:
            print("PASS ten one-rank failures and recovery VJP", flush=True)
        for case in ("missing", "offset", "count", "kind", "mask", "shape", "grad"):
            changed = layout.rank == 0
            packed_cu = cu.clone()
            if case == "missing" and changed:
                packed_cu = None
            if case == "offset" and changed:
                packed_cu[1] -= 1
            try:
                with packed_attention_stack(packed_cu, 65, layout=layout, backend="cuda") as attend:
                    if case == "count" and changed:
                        attend(*args, local=True)
                    key = k.detach() if case == "mask" and changed else k
                    query = q[:-1] if case == "shape" and changed else q
                    with torch.set_grad_enabled(not (case == "grad" and changed)):
                        attend(query, key, v, g, local=case == "kind" and changed)
            except ValueError:
                pass
            else:
                raise AssertionError("inconsistent attention stack accepted: " + case)
        # Reject a wrong endpoint even when every rank supplies the same
        # wrong value. Exercise a one-rank disagreement in the same slot.
        for start, end in ((1, 68), (0, 67), (0, 68 + int(layout.rank == 0))):
            try:
                op(*args, cu.new_tensor([start, end]), 68, layout=layout, backend="cuda")
            except ValueError:
                pass
            else:
                raise AssertionError("invalid single sequence accepted")
        # Both inputs are locally legal. Check either side of the inline boundary.
        for count in (32, 33):
            invalid = torch.cat((cu.new_zeros(count - len(cu)), cu))
            if layout.rank == 0:
                invalid[-3] -= 1
            try:
                op(*args, invalid, 65, layout=layout, backend="cuda")
            except ValueError:
                pass
            else:
                raise AssertionError("inconsistent packed offsets accepted")
    if layout.rank == 0:
        print("PASS frozen KV and packed boundary checks", flush=True)
        print("PASS stack snapshots, gradients and transcript", flush=True)


@torch.no_grad()
def ring(layout):
    n = 4098
    torch.manual_seed(501)
    full = [
        torch.randn(n, *shape, device="cuda", dtype=torch.bfloat16)
        for shape in [(32, 128), (2, 128), (2, 128), (4096,)]
    ]
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    ref = split(local_gated_attention(*full, cu, n, backend="cuda"), layout)
    args = [split(t, layout, i in (1, 2)) for i, t in enumerate(full)]
    for backend in ("cuda", "triton"):
        cache = LocalKVCache(device=full[0].device, backend=backend, max_append=1024, layout=layout)
        start = 0
        for end in (1024, 2047, 2048, 2049, 3073, 4097, 4098):
            got = cache.append(*(a[start:end] for a in args))
            same(got, ref[start:end], "ring")
            start = end
        if layout.rank == 0:
            print(f"PASS {backend} ring 2047/2048/2049/4098", flush=True)


@torch.no_grad()
def benchmark(layout, trace):
    import torch.nn.functional as F

    # Both masks are causal at exactly 2048 tokens.
    n = 2048
    q, k, v, g = [
        torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)
        for h in (layout.q_heads, layout.kv_heads, layout.kv_heads, layout.q_heads)
    ]
    g = g.flatten(1)
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")

    def native():
        out = F.scaled_dot_product_attention(
            *(a.transpose(0, 1)[None] for a in (q, k, v)), is_causal=True, enable_gqa=True
        )
        return out[0].transpose(0, 1).flatten(1) * g.sigmoid()

    if layout.replica_collective is not None:
        from rl_engine.contracts.operators.gated_attention import SM_SCALE

        dk, dv = k.float(), v.float()

        def native_fold():
            packed = torch.stack((dk, dv))
            dist.all_reduce(packed, group=layout.replica_collective.group)
            return (packed[0] * SM_SCALE).bfloat16(), packed[1].bfloat16()

        measure("native dKV NCCL T=2048", native_fold)
        measure("strict dKV replica tree T=2048", lambda: layout.finish_dkv(dk, dv))

    measure("native SDPA T=2048 fwd", native)
    for op in (global_gated_attention, local_gated_attention):
        for backend in ("cuda", "triton"):

            def step(op=op, backend=backend):
                return op(q, k, v, g, cu, n, backend=backend, layout=layout)

            measure(f"{backend} {op.__name__} T=2048 fwd", step, trace=trace)


def attention(layout, local, length):
    torch.manual_seed(501 + length)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    full = [
        torch.randn(length, *shape, **opts, requires_grad=True)
        for shape in [(32, 128), (2, 128), (2, 128), (4096,)]
    ]
    dy = torch.randn_like(full[3])
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    op = local_gated_attention if local else global_gated_attention
    paged = local_gated_attention_paged if local else global_gated_attention_paged
    y = op(*full, cu, length, backend="cuda")
    grad = torch.autograd.grad(y, full, dy)
    want = split(y, layout)
    q, k, v, g = [
        split(t.detach(), layout, i in (1, 2)).requires_grad_() for i, t in enumerate(full)
    ]
    for backend in ("cuda", "triton"):
        got = op(q, k, v, g, cu, length, backend=backend, layout=layout)
        same(got, want, "y")
        grads = torch.autograd.grad(got, (q, k, v, g), split(dy, layout))
        for i, (a, b) in enumerate(zip(grads, grad, strict=True)):
            same(a, split(b, layout, i in (1, 2)), ("dq", "dk", "dv", "dgate")[i])
        with torch.no_grad():
            pages = (length + 15) // 16
            kc = torch.zeros((pages + 1, 16, layout.kv_heads, 128), **opts)
            vc = torch.zeros_like(kc)
            slots = torch.arange(length, device="cuda")
            write_kv_cache(k, v, kc, vc, slots, backend=backend, layout=layout)
            for a, b in [(kc, k), (vc, v)]:
                same(a.flatten(0, 1)[:length], b, "cache")
                assert a.flatten(0, 1)[length:].count_nonzero() == 0
            table = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :]
            for n in (length, 1):
                result = paged(
                    q[-n:],
                    g[-n:],
                    kc,
                    vc,
                    cu_seqlens_q=torch.tensor([0, n], dtype=torch.int32, device="cuda"),
                    block_table=table,
                    seq_lens=cu[1:],
                    max_seqlen_q=n,
                    backend=backend,
                    layout=layout,
                )
                same(result, want[-n:], "paged")
        if layout.rank == 0:
            print(
                f"PASS TP{layout.tp} {backend} local={local} tokens={length} "
                "y,dq,dk,dv,dgate,cache,prefill,decode",
                flush=True,
            )


def projected(layout, local, n=16, *, with_f2=False):
    torch.manual_seed(962)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(n, 6656, **opts, requires_grad=True)
    weights = [
        (torch.randn(width, 6656, **opts) * 0.01).requires_grad_()
        for width in (4096, 256, 256, 4096)
    ]
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    dy = torch.randn(n, 4096, **opts)
    if with_f2:
        # Optional integration with the F2 PR. The standalone check compares
        # the same raw projected Q and K on both sides of the TP boundary.
        from importlib import import_module

        qknorm = import_module("rl_engine.ops.rope.qknorm_scaled_rope").qknorm_scaled_rope
        rope = ()
        if local:
            table = import_module("rl_engine.ops.rope.rope_table").build_shared_rope_table
            rope = (torch.arange(n, device="cuda"), *table(n))
    op = local_gated_attention if local else global_gated_attention

    def attend(q, k, v, g, layout, backend):
        if with_f2:
            q, k = qknorm(q, k, *rope, is_local=local, backend=backend)
        return op(q, k, v, g, cu, n, layout=layout, backend=backend)

    # Explicit WS1 trace. Autograd through four independent linear calls would
    # let the engine choose its own addition order and round dX in BF16.
    xs = [x.detach().requires_grad_() for _ in weights]
    outs = [dense_gemm(h, w, backend="cuda") for h, w in zip(xs, weights, strict=True)]
    full = [t.view(n, -1, 128) if i < 3 else t for i, t in enumerate(outs)]
    y = attend(*full, None, "cuda")
    ref = torch.autograd.grad(y, (*xs, *weights), dy)
    gx = ref[0].float()
    for lane in ref[1:4]:
        gx = gx + lane.float()

    def shard(t, i, storage):
        if i in (1, 2) and storage == "kv_replicated":
            return split(t.view(2, 128, -1), layout, True, dim=0).flatten(0, 1)
        return split(t, layout, dim=0)

    for storage in ("column", "kv_replicated"):
        shards = [shard(w.detach(), i, storage).requires_grad_() for i, w in enumerate(weights)]
        if layout.tp > 1 and n == 16:
            for case in ("x", "weight", "weights", "count"):
                hidden, bad = x, list(shards)
                if layout.rank == 0:
                    if case == "x":
                        hidden = None
                    elif case == "weight":
                        bad[1] = None
                    elif case == "weights":
                        bad = None
                    else:
                        bad.pop()
                try:
                    project_qkvg(hidden, bad, layout=layout, kv_storage=storage, backend="cuda")
                except ValueError as exc:
                    assert "invalid or inconsistent KV" in str(exc)
                else:
                    raise AssertionError("missed invalid projection input " + case)
            if layout.rank == 0:
                print(f"PASS {storage} four one-rank projection failures", flush=True)
        for backend in ("cuda", "triton"):
            tensors = project_qkvg(x, shards, layout=layout, kv_storage=storage, backend=backend)
            for i, (a, b) in enumerate(zip(tensors, full, strict=True)):
                same(a, split(b, layout, i in (1, 2)), "projection")
            got = attend(*tensors, layout, backend)
            same(got, split(y, layout), "projected y")
            dx, *dw = torch.autograd.grad(got, (x, *shards), split(dy, layout))
            same(dx, gx.bfloat16(), "dX")
            for i, (a, b) in enumerate(zip(dw, ref[4:], strict=True)):
                same(a, shard(b, i, storage), f"dW{i}")
            with torch.no_grad():
                rollout = project_qkvg(
                    x, shards, layout=layout, kv_storage=storage, backend=backend
                )
                for a, b in zip(rollout, tensors, strict=True):
                    same(a, b, "rollout")
            if layout.rank == 0:
                print(
                    f"PASS TP{layout.tp} {backend} {storage} local={local} T={n} "
                    f"projected y,rollout,dX,dW(q,k,v,gate) F2={with_f2}",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--with-f2",
        action="store_true",
        help="Also apply F2 QK norm and local RoPE in the projection checks",
    )
    p.add_argument("--full", action="store_true")
    p.add_argument("--subgroup", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument(
        "--trace-dir", help="Save rank 0 training traces and kernel counts for all ranks"
    )
    p.add_argument("--long", action="store_true")
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=200))
    try:
        comm = create_deterministic_collective()
        sub = None
        if args.subgroup and comm.world_size >= 4:
            copies = comm.world_size // 2
            for start in (0, copies):
                ranks = list(range(start, start + copies))
                group = dist.new_group(ranks)
                if comm.rank in ranks:
                    sub = create_deterministic_collective(group=group)
        layout = KVHeadLayout(comm, sub)
        if comm.rank == 0:
            import triton

            print(
                torch.cuda.get_device_name(),
                torch.__version__,
                triton.__version__,
                layout.provenance(),
                flush=True,
            )
        attention(layout, False, 65)
        attention(layout, True, 513)
        packed(layout, False)
        packed(layout, True)
        if args.full:
            attention(layout, True, 2049)
            projected(layout, False, with_f2=args.with_f2)
            projected(layout, True, with_f2=args.with_f2)
            ring(layout)
        if args.long:
            projected(layout, True, 1261, with_f2=args.with_f2)
        if args.bench:
            benchmark(layout, args.trace)
        if args.trace or args.trace_dir:
            trace_training(layout, args.trace_dir)
        if sub is not None:
            sub.close()
        comm.close()
    except Exception:
        # Report the failing rank even if a peer is still inside an IPC kernel.
        import traceback

        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()
