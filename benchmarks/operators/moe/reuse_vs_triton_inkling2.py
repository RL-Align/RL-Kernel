# SPDX-License-Identifier: Apache-2.0
"""INK-56 reuse path (``torch._grouped_mm``) vs the Triton kernels.

The model runs its BF16 expert GEMMs on ``torch._grouped_mm``, and on SM100
also the dense forward/dX (SM90 keeps the Triton kernel for them, which is
faster there).  The dense weight gradient stays on the Triton kernel.
This script records why (sections 1-3) and what it costs (section 4).

1. Batch invariance of the one-group ``torch._grouped_mm`` used for the BF16
   dense layers (forward and dX; the prior-art runner's sweep), and dW
   determinism.
2. Dense BF16 weight gradient: ``torch._grouped_mm`` (one pass over M) vs the
   Triton kernel (>= 1024-row chunks summed in order): bit equality, relative
   error of each against float64, share of differing elements, largest
   difference in BF16 ulps.
3. Expert GEMMs with skewed routing (one hot expert): bit equality.
4. Speed and peak memory, forward + backward through autograd: the MoE layer
   (``routed_expert_mlp``, EP1, and grouped gate/up + down on EP8-local rows)
   and the dense layers (``fast_linear``).  "reuse" forces every BF16 GEMM
   it can onto ``torch._grouped_mm`` on any architecture (the model's path,
   except that on SM90 the model runs the dense layers as in "triton");
   "triton" forces every GEMM onto the Triton kernels.

Prints one JSON line per row and writes them to ``--out``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from unittest import mock

import torch

from benchmarks.operators.moe.prior_art_inkling2_moe import _dense_batch, bi_check, sweep_sizes
from rl_engine.backends.shared.triton.moe import inkling2_moe as k
from rl_engine.models.inkling2 import dense_linear as dl
from rl_engine.models.inkling2 import moe_triton as moe

DEV, BF16 = "cuda", torch.bfloat16
D, F, E, TOP_K = 2304, 1152, 128, 8
DENSE = [
    ("wq", 2304, 3072),
    ("wk", 2304, 1024),
    ("wr", 2304, 384),
    ("sink", 2304, 24),
    ("sconv_proj", 2304, 32),
    ("wo", 3072, 2304),
    ("ctrl_down", 4608, 64),
    ("ctrl_gain", 64, 2304),
]


def one(m: int) -> torch.Tensor:
    return torch.full((1,), m, dtype=torch.int32, device=DEV)


def ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    ia = a.contiguous().view(torch.int16).int()
    ib = b.contiguous().view(torch.int16).int()
    # same-sign BF16 values: ulp distance = integer distance
    same = (ia >= 0) == (ib >= 0)
    d = (ia - ib).abs()
    return int(d[same].max()) if same.any() else -1


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).norm() / ref.norm()).item()


def bi_section(emit, max_rows: int) -> None:
    gen = torch.Generator(device=DEV).manual_seed(11)
    for name, kk, n in (("wq", 2304, 3072), ("wo", 3072, 2304), ("sink", 2304, 24)):
        w = (torch.randn(n, kk, device=DEV, generator=gen) / kk**0.5).bfloat16()
        for direction, width, fn in (
            (
                "fwd",
                kk,
                lambda a, w=w: torch._grouped_mm(a, w.t().unsqueeze(0), offs=one(a.shape[0])),
            ),
            ("dX", n, lambda g, w=w: torch._grouped_mm(g, w.unsqueeze(0), offs=one(g.shape[0]))),
        ):
            probe = (torch.randn(8, width, device=DEV, generator=gen) * 0.5).bfloat16()

            def make(extra, position, seed, probe=probe):
                return _dense_batch(probe, extra, position, seed)

            emit(
                {
                    "section": "bi",
                    "gemm": f"{name}_{direction}",
                    **bi_check("torch._grouped_mm one group", fn, make, sweep_sizes(max_rows)),
                }
            )
        x = (torch.randn(16384, kk, device=DEV, generator=gen) * 0.5).bfloat16()
        g = torch.randn(16384, n, device=DEV, generator=gen).bfloat16()
        first = torch._grouped_mm(g.t(), x, offs=one(16384))
        same = all(
            torch.equal(first, torch._grouped_mm(g.t(), x, offs=one(16384))) for _ in range(2)
        )
        emit(
            {
                "section": "bi",
                "gemm": f"{name}_dW",
                "check": "determinism",
                "name": "torch._grouped_mm one group",
                "runs": 3,
                "bitwise": same,
            }
        )


def dense_dw_section(emit) -> None:
    gen = torch.Generator(device=DEV).manual_seed(12)
    for name, kk, n in DENSE:
        for m in (1024, 1025, 4096, 16384, 65536):
            x = (torch.randn(m, kk, device=DEV, generator=gen) * 0.5).bfloat16()
            g = (torch.randn(m, n, device=DEV, generator=gen) * 0.1).bfloat16()
            ours = k.grouped_wgrad(g, x, None, out_dtype=BF16)[0]
            reuse = torch._grouped_mm(g.t(), x, offs=one(m))[0]
            ref = g.double().t() @ x.double()
            diff = ours != reuse
            emit(
                {
                    "section": "dense_dw",
                    "layer": name,
                    "m": m,
                    "bitwise_equal": bool(not diff.any()),
                    "differing_fraction": diff.float().mean().item(),
                    "max_ulp_diff": ulps(ours, reuse),
                    "ours_rel_err": rel(ours, ref),
                    "reuse_rel_err": rel(reuse, ref),
                    "ours_fp32_rel_err": rel(
                        k.grouped_wgrad(g, x, None, out_dtype=torch.float32)[0], ref
                    ),
                }
            )
            del x, g, ref
            torch.cuda.empty_cache()


def skew_section(emit) -> None:
    gen = torch.Generator(device=DEV).manual_seed(13)
    w13 = (torch.randn(E, 2 * F, D, device=DEV, generator=gen) * 0.02).bfloat16()
    w2 = (torch.randn(E, D, F, device=DEV, generator=gen) * 0.02).bfloat16()
    for hot_rows in (2047, 2048, 2049, 20000, 65536):
        tail = torch.randint(1, E, (4096,), device=DEV, generator=gen)
        ids = torch.cat([torch.zeros(hot_rows, dtype=torch.long, device=DEV), tail])
        ids = ids[torch.randperm(ids.numel(), device=DEV, generator=gen)]
        plan = moe.plan_routes(ids.view(-1, 1), E)
        rows, offs = plan.num_rows, plan.expert_offsets
        o = offs[1:].contiguous()
        x = (torch.randn(rows, D, device=DEV, generator=gen) * 0.5).bfloat16()
        h = (torch.randn(rows, F, device=DEV, generator=gen) * 0.5).bfloat16()
        dy = torch.randn(rows, D, device=DEV, generator=gen).bfloat16()
        dpre = torch.randn(rows, 2 * F, device=DEV, generator=gen).bfloat16()
        sched = plan.schedule
        emit(
            {
                "section": "skew",
                "hot_expert_rows": hot_rows,
                "rows": rows,
                "gate_up_fwd": bool(
                    torch.equal(
                        torch._grouped_mm(x, w13.transpose(1, 2), offs=o),
                        k.grouped_gemm(x, w13, sched, rows),
                    )
                ),
                "down_dx": bool(
                    torch.equal(
                        torch._grouped_mm(dy, w2, offs=o),
                        k.grouped_gemm(dy, w2, sched, rows, weight_layout="kn"),
                    )
                ),
                "dw2": bool(
                    torch.equal(
                        torch._grouped_mm(dy.t(), h, offs=o),
                        k.grouped_wgrad(dy, h, offs, out_dtype=BF16),
                    )
                ),
                "dw13": bool(
                    torch.equal(
                        torch._grouped_mm(dpre.t(), x, offs=o),
                        k.grouped_wgrad(dpre, x, offs, out_dtype=BF16),
                    )
                ),
            }
        )
        torch.cuda.empty_cache()


def _all_triton(on: bool):
    """``on``: every expert and dense GEMM on the Triton kernels (the pre-reuse
    path).  Otherwise every BF16 GEMM that ``torch._grouped_mm`` supports runs on
    it, also the dense layers on SM90, where the model keeps the Triton kernel."""
    stack = contextlib.ExitStack()
    if on:
        stack.enter_context(mock.patch.object(moe, "_use_grouped_mm", lambda *t: False))
        stack.enter_context(mock.patch.object(dl, "_use_grouped_mm", lambda *t: False))
    else:
        stack.enter_context(mock.patch.object(dl, "_use_grouped_mm", dl._grouped_mm_supports))
    return stack


def _timed(fn, iters: int) -> tuple[float, float]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    samples = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    return statistics.median(samples), (torch.cuda.max_memory_allocated() - base) / 2**20


def speed_section(emit, iters: int) -> None:
    gen = torch.Generator(device=DEV).manual_seed(14)
    w13 = (torch.randn(E, 2, F, D, device=DEV, generator=gen) * 0.02).bfloat16().requires_grad_()
    w2 = (torch.randn(E, D, F, device=DEV, generator=gen) * 0.02).bfloat16().requires_grad_()
    for tokens in (1024, 4096, 16384):
        x = (torch.randn(tokens, D, device=DEV, generator=gen) * 0.5).bfloat16().requires_grad_()
        ids = torch.rand(tokens, E, device=DEV, generator=gen).topk(TOP_K, dim=-1).indices
        plan = moe.plan_routes(ids, E)
        dy = torch.randn(plan.num_rows, D, device=DEV, generator=gen).bfloat16()

        def step():
            x.grad = w13.grad = w2.grad = None
            out, _ = moe.routed_expert_mlp(x, ids, w13, w2, plan=plan)
            out.backward(dy)

        row = {"section": "speed", "case": f"MoE EP1 T={tokens}"}
        for name in ("triton", "reuse"):
            with _all_triton(name == "triton"):
                row[f"{name}_fwd_bwd_ms"], row[f"{name}_peak_mib"] = _timed(step, iters)
        emit(row)
    # EP8-local: 16 experts, rows already grouped
    for tokens in (4096, 16384):
        rows_per_rank = tokens * TOP_K
        experts = E // 8
        counts = torch.full((experts,), rows_per_rank // experts, device=DEV)
        offs = torch.zeros(experts + 1, dtype=torch.int32, device=DEV)
        offs[1:] = counts.cumsum(0)
        xs = (
            (torch.randn(rows_per_rank, D, device=DEV, generator=gen) * 0.5)
            .bfloat16()
            .requires_grad_()
        )
        w13l = w13.detach()[:experts].clone().requires_grad_()
        w2l = w2.detach()[:experts].clone().requires_grad_()
        dy = torch.randn(rows_per_rank, D, device=DEV, generator=gen).bfloat16()
        sched = moe.expert_block_schedule(offs, rows_per_rank)

        def step_ep():
            xs.grad = w13l.grad = w2l.grad = None
            h = moe.grouped_gate_up_act(xs, w13l, offs, schedule=sched)
            moe.grouped_down(h, w2l, offs, schedule=sched).backward(dy)

        row = {"section": "speed", "case": f"MoE EP8 rank T={tokens}"}
        for name in ("triton", "reuse"):
            with _all_triton(name == "triton"):
                row[f"{name}_fwd_bwd_ms"], row[f"{name}_peak_mib"] = _timed(step_ep, iters)
        emit(row)
        torch.cuda.empty_cache()
    for name, kk, n in DENSE:
        w = (torch.randn(n, kk, device=DEV, generator=gen) / kk**0.5).bfloat16().requires_grad_()
        for tokens in (1024, 4096, 16384):
            x = (
                (torch.randn(tokens, kk, device=DEV, generator=gen) * 0.5)
                .bfloat16()
                .requires_grad_()
            )
            dy = torch.randn(tokens, n, device=DEV, generator=gen).bfloat16()

            def dstep():
                x.grad = w.grad = None
                dl.fast_linear(x, w).backward(dy)

            row = {"section": "speed", "case": f"dense {name} T={tokens}"}
            for impl in ("triton", "reuse"):
                with _all_triton(impl == "triton"):
                    row[f"{impl}_fwd_bwd_ms"], row[f"{impl}_peak_mib"] = _timed(dstep, iters)
            emit(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-dense-rows", type=int, default=16384)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", default="inkling2_reuse_vs_triton.jsonl")
    args = parser.parse_args()
    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        print(json.dumps(row), flush=True)

    emit(
        {
            "section": "header",
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "moe_contract": moe.ARITHMETIC_CONTRACT,
            "linear_kernel_id": dl.FAST_LINEAR_KERNEL_ID,
        }
    )
    bi_section(emit, args.max_dense_rows)
    dense_dw_section(emit)
    skew_section(emit)
    speed_section(emit, args.iters)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
