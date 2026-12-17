# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node 8 tools/validation/models/museglimmer_vocab_tp.py"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.collectives import create_deterministic_collective
from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import (
    CAP,
    MULT,
    PADDED,
    VOCAB,
    vocab_parallel_softcap_logp,
)


def check(a, b, name):
    assert a.shape == b.shape and a.dtype == b.dtype, name
    different = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item()
    if different or not a.isfinite().all():
        raise AssertionError(
            f"{name}: {different} byte mismatches, max={float((a.float() - b.float()).abs().max())}"
        )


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


def native(h, w, ids, lo):
    from rl_engine.reference.logprob.softcap_linear_logp import softcap_transform

    scores = softcap_transform(h @ w.T, CAP, MULT).float()
    pos = ids - lo
    selected = scores.gather(1, pos.clamp(0, len(w) - 1)[:, None]).flatten()
    selected.masked_fill_((pos < 0) | (pos >= len(w)), 0)
    maximum = scores.amax(1)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    sums = (scores - maximum[:, None]).exp().sum(1)
    pair = torch.stack((sums, selected))
    dist.all_reduce(pair)
    return pair[1] - maximum - pair[0].log()


def oracle(comm, h, w, local, ids, lo, hi):
    from tools.validation.operators.check_lm_head_softcap_logprob import (
        FORWARD_MAX_ABS,
        GRADIENT_NORMALIZED_RMS,
        error_metrics,
        fp64_vjp,
    )

    h, ids = h[:3], ids[:3]
    dy = torch.tensor([-0.75, 0.25, 1.0], device=h.device)
    expected = fp64_vjp(h, w, ids, dy)
    got = vocab_parallel_softcap_logp(h, local, ids, collective=comm, backend="triton")
    dx, dw = torch.autograd.grad(got, (h, local), dy)
    metrics = [
        error_metrics(a, b)
        for a, b in zip((got, dx, dw[: hi - lo]), (*expected[:2], expected[2][lo:hi]), strict=True)
    ]
    worst = torch.tensor(
        [metrics[0]["max_abs"], metrics[1]["normalized_rms"], metrics[2]["normalized_rms"]],
        device=h.device,
        dtype=torch.double,
    )
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    assert worst[0] <= FORWARD_MAX_ABS and worst[1:].max() <= GRADIENT_NORMALIZED_RMS, worst
    if comm.rank == 0:
        print("PASS FP64 max|logp|,relative dH,worst shard dW", worst.tolist(), flush=True)


def run(comm, n, d, dominant=False, bench=False, trace=False):
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    tp, rank = comm.world_size, comm.rank
    width = PADDED // tp
    torch.manual_seed(501 + n)
    device = torch.device("cuda", torch.cuda.current_device())
    opts = dict(device=device, dtype=torch.bfloat16)
    h = torch.randn(n, d, **opts)
    w = torch.randn(VOCAB, d, **opts) / (d**0.5)
    edge = [0, VOCAB - 1, 16383, 16384] + [r * width + i for r in range(1, tp) for i in (-1, 0)]
    ids = torch.tensor((edge * (1 + n // len(edge)))[:n], device=device, dtype=torch.long)
    dy = torch.randn(n, device=device)
    if dominant:
        h.zero_()
        h[:, 0] = 1
        w.zero_()
        w[:, 0] = -65
        w[-1, 0] = 65
        ids.fill_(VOCAB - 1)
        dy.fill_(1)
    lo, hi = rank * width, min(VOCAB, (rank + 1) * width)
    local = torch.full((width, d), float("nan"), **opts)
    local[: hi - lo].copy_(w[lo:hi])
    local.requires_grad_()
    h.requires_grad_()
    w.requires_grad_()
    ref = (
        CudaSoftcapLinearLogpOp()
        if torch.cuda.get_device_capability()[0] == 9
        else TritonSoftcapLinearLogpOp()
    )
    want = ref(h, w, ids, cap=CAP, multiplier=MULT)
    gh, gw = torch.autograd.grad(want, (h, w), dy)
    if dominant:
        assert -0.00004 < want[0].item() < -0.00003 and gw[-1, 0].item() != 0
    for backend in ["cuda", "triton"] if torch.cuda.get_device_capability()[0] == 9 else ["triton"]:
        got = vocab_parallel_softcap_logp(h, local, ids, collective=comm, backend=backend)
        dx, dw = torch.autograd.grad(got, (h, local), dy)
        check(got, want, "logp")
        check(dx, gh, "dHidden")
        check(dw[: hi - lo], gw[lo:hi], "dWeight")
        assert torch.count_nonzero(dw[hi - lo :]) == 0
        if tp > 1 and n in (19, 257, 513):
            repeat = vocab_parallel_softcap_logp(
                h, local, ids, collective=comm, backend=backend, cache_projection=False
            )
            rh, rw = torch.autograd.grad(repeat, (h, local), dy)
            check(repeat, got, "recomputed logp")
            check(rh, dx, "recomputed dHidden")
            check(rw, dw, "recomputed dWeight")
            del rh, rw, repeat
        if n == 257 and d == 6656 and tp == 8:
            mixed = vocab_parallel_softcap_logp(
                h, local, ids, collective=comm, backend=backend, cache_projection=rank != 0
            )
            mh, mw = torch.autograd.grad(mixed, (h, local), dy)
            check(mixed, got, "mixed cache logp")
            check(mh, dx, "mixed cache dHidden")
            check(mw, dw, "mixed cache dWeight")
            del mh, mw, mixed
        if n == 19:
            with torch.inference_mode():
                for sl in (slice(0, 1), slice(1, None)):
                    check(
                        vocab_parallel_softcap_logp(
                            h[sl], local, ids[sl], collective=comm, backend=backend
                        ),
                        want[sl],
                        "rollout split",
                    )
            only_x = vocab_parallel_softcap_logp(
                h, local.detach(), ids, collective=comm, backend=backend
            )
            check(torch.autograd.grad(only_x, h, dy)[0], gh, "frozen LM head")
            only_w = vocab_parallel_softcap_logp(
                h.detach(), local, ids, collective=comm, backend=backend
            )
            check(torch.autograd.grad(only_w, local, dy)[0], dw, "frozen hidden")
        if bench:

            def step(backend=backend):
                with torch.no_grad():
                    return vocab_parallel_softcap_logp(
                        h, local, ids, collective=comm, backend=backend
                    )

            measure(f"{backend} T={n} D={d} fwd", step, trace=trace)
        if rank == 0:
            print(
                f"PASS TP{tp} {backend} T={n} D={d} dominant={dominant} logp/dH/dW byte-exact",
                flush=True,
            )
    if bench:
        with torch.no_grad():
            measure(f"native T={n} D={d} fwd", lambda: native(h, local[: hi - lo], ids, lo))
    if d == 6656 and n == 32:
        oracle(comm, h, w, local, ids, lo, hi)
    if n == 513:
        for size in (64, 65, 256, 257, 320, 321):
            rows = slice(0, size * 2, 2) if size <= 257 else slice(0, size)
            strided = ids[rows].int().repeat_interleave(2)[::2]
            with torch.no_grad():
                check(
                    vocab_parallel_softcap_logp(
                        h[rows], local, strided, collective=comm, backend="triton"
                    ),
                    want[rows],
                    "inline boundary",
                )
        if tp > 1:
            # Crossing the inline threshold must fail on every rank before
            # any rank chooses a variable-sized collective.
            boundary = 320 if tp == 8 else 256
            size = boundary if rank == 0 else boundary + 1
            try:
                vocab_parallel_softcap_logp(
                    h[:size], local, ids[:size], collective=comm, backend="triton"
                )
            except ValueError:
                pass
            else:
                raise AssertionError("unequal row counts accepted")
        if rank == 0:
            print("PASS int32 inline boundary and row-count checks", flush=True)
    if n in (1, 19, 257, 513) and tp > 1:
        inconsistent = ids.clone()
        if rank == 0:
            inconsistent[-1] = (inconsistent[-1] + 1) % VOCAB
        try:
            vocab_parallel_softcap_logp(h, local, inconsistent, collective=comm, backend="triton")
        except ValueError:
            pass
        else:
            raise AssertionError("inconsistent targets accepted")
    bad = ids.clone()
    if n and rank == 0:
        bad[0] = 2**32 if n == 19 else VOCAB
    if n:
        try:
            vocab_parallel_softcap_logp(h, local, bad, collective=comm, backend="triton")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid global target accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        comm = create_deterministic_collective()
        if comm.rank == 0:
            import triton

            print(
                torch.cuda.get_device_name(),
                torch.__version__,
                triton.__version__,
                comm.backend_id,
                flush=True,
            )
        for n, d in [(19, 64), (257, 32), (513, 32), (0, 32)]:
            run(comm, n, d)
        run(comm, 1, 32, True)
        if args.full:
            run(comm, 32, 6656, bench=args.bench, trace=args.trace)
        if args.long:
            run(comm, 257, 6656)
            if comm.world_size == 8:
                for n in (1, 320, 321):
                    run(comm, n, 6656)
        comm.close()
    except Exception:
        # Report the failing rank even if a peer is still inside an IPC kernel.
        import traceback

        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()
