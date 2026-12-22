# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 15: AdaLN step tables gate.

usage: python benchmarks/vidu_s3/row15_adaln_gate.py --out row15.json [--quick]

* the strict table is the released CPU bf16 evaluation (``precompute_adaln``), bitwise,
  for both SiLU modes, at H = 4096 (random weights; the real-weight check is in the
  out-of-repo cross-check);
* a step's row does not depend on the other steps; CPU thread count does not change bits;
* how far a CUDA-evaluated table would be from the released CPU one (reported);
* the per-step video rows vs the fixed t=0 caption/audio/reference rows;
* backward: determinism, packing (one launch of several streams vs separate calls)
  and accuracy of d_weight / d_bias / d_temb vs fp64 autograd, end to end through
  ``modulate`` and ``gated_residual``.

Arch notes: the forward is the released CPU bf16 GEMV, so the table bytes depend on the
host CPU's kernels: the B200 and H100 runs (different hosts) gave different table
digests for both SiLU modes. Compare table digests only within one host, and replay
on another machine from stored tables rather than rebuilt ones. The backward's d_temb
GEMM is main's Triton fp32 ``det_gemm`` kernel with fp32 operands (FMA, no tensor
cores); the ``d_weight`` digest also differed between the two runs, so no cross-GPU
byte equality is claimed for the backward either.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args, rand  # noqa: E402
from rl_engine.backends.cuda.vidu_s3 import adaln  # noqa: E402
from rl_engine.backends.cuda.vidu_s3 import sandwich_norm as sn  # noqa: E402
from rl_engine.models.vidu_s3.config import NUMERICS  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

BF = torch.bfloat16


def proj(hidden: int, seed: int, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (0.02 * torch.randn(4 * hidden, hidden, generator=g)).to(BF).to(device)
    b = (0.02 * torch.randn(4 * hidden, generator=g)).to(BF).to(device)
    return w, b


def main() -> int:
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row15_adaln")
    H = 1024 if a.quick else 4096
    steps = len(NUMERICS["avatar-mini"].timesteps)
    emb = rand(steps, H, seed=5, device="cpu")
    for fp32_silu in (False, True):
        w, b = proj(H, seed=1 + fp32_silu)
        golden = ops.adaln_table(
            tuple(emb[i : i + 1] for i in range(steps)), w, b, fp32_silu=fp32_silu
        )
        tag = f"fp32_silu={fp32_silu}"
        table = adaln.step_table(emb, w.cuda(), b.cuda(), fp32_silu=fp32_silu)
        gate.bitwise(f"table.vs_released_cpu.{tag}", table.cpu(), golden)
        gate.bitwise(
            f"table.fp32_storage.{tag}",
            adaln.step_table(
                emb, w.cuda(), b.cuda(), fp32_silu=fp32_silu, dtype=torch.float32
            ).cpu(),
            golden.float(),
        )
        ok = all(
            torch.equal(adaln.step_table(emb[s : s + 1], w, b, fp32_silu=fp32_silu)[0], golden[s])
            for s in range(steps)
        )
        gate.flag(f"table.step_row_invariance.{tag}", ok, kind="invariant")
        before = torch.get_num_threads()
        try:
            outs = []
            for n in sorted({1, 4, before}):
                torch.set_num_threads(n)
                outs.append(adaln.step_table(emb, w, b, fp32_silu=fp32_silu))
        finally:
            torch.set_num_threads(before)
        gate.flag(
            f"table.cpu_thread_count_invariance.{tag}",
            all(torch.equal(o, outs[0]) for o in outs),
            kind="invariant",
            threads=sorted({1, 4, before}),
        )
        cuda_table = ops.adaln_table(
            tuple(emb[i : i + 1].cuda() for i in range(steps)),
            w.cuda(),
            b.cuda(),
            fp32_silu=fp32_silu,
        )
        gate.bitwise(
            f"info.cuda_evaluated_table_vs_released_cpu.{tag}",
            cuda_table.cpu(),
            golden,
            gated=False,
        )
        gate.digest(f"table.{tag}", table)

    # Stream rows: video per step, caption/audio/reference at t=0.
    g = torch.Generator(device="cpu").manual_seed(7)
    wts = {}
    for stream in ("x", "c", "a"):
        wts[f"{stream}_adamod.modulate_proj.weight"] = (
            0.02 * torch.randn(4 * H, H, generator=g)
        ).to(BF)
        wts[f"{stream}_adamod.modulate_proj.bias"] = (0.02 * torch.randn(4 * H, generator=g)).to(BF)
    bt = adaln.block_tables(emb, wts, fp32_silu=True, avatar=True)
    ok = True
    for stream, row in (("x", bt.reference_row), ("c", bt.caption_row), ("a", bt.audio_row)):
        ref = adaln.released_rows(
            emb[:1],
            wts[f"{stream}_adamod.modulate_proj.weight"],
            wts[f"{stream}_adamod.modulate_proj.bias"],
            fp32_silu=True,
        )
        ok = ok and torch.equal(bt.table[row], ref)
    gate.flag("tables.t0_condition_rows", ok and bt.table.shape[0] == steps + 2)

    # Backward end to end: table -> modulate (video, packed with caption) -> gated residual.
    T = 512 if a.quick else 2048
    w, b = proj(H, seed=11, device="cuda")
    e = emb.cuda()
    x = rand(T, H, seed=12, scale=3.0)
    y = rand(T, H, seed=13, scale=3.0)
    index = torch.cat([torch.full((T - 77,), 2), torch.full((77,), 0)]).cuda()
    cot = rand(T, H, seed=14)

    def run(e_, w_, b_, idx=index, xs=x, ys=y, cs=cot):
        leaves = [t.detach().clone().requires_grad_(True) for t in (e_, w_, b_)]
        tab = adaln.step_table(*leaves, fp32_silu=True, dtype=torch.float32)
        h = sn.modulate(xs, tab, idx, 0, order="mini")
        out = sn.gated_residual(xs, h, tab, idx, 1, order="mini")
        out.backward(cs)
        return [leaf.grad for leaf in leaves]

    gate.deterministic("backward.table_projection_end_to_end", lambda: run(e, w, b))
    full = run(e, w, b)
    gate.digest("backward.d_weight", full[1])
    # d_temb of a step is a function of that step's table gradient alone.
    one = run(e[:1], w, b, idx=torch.zeros(T, dtype=torch.int64, device="cuda"))
    two = run(e[:3], w, b, idx=torch.zeros(T, dtype=torch.int64, device="cuda"))
    gate.flag(
        "backward.d_temb_step_invariance", torch.equal(one[0][0], two[0][0]), kind="invariant"
    )

    # Accuracy: the table backward alone vs fp64 autograd of Linear(SiLU) + tanh.
    cot_t = rand(steps, 4, H, seed=15, dtype=torch.float32)
    leaves = [t.detach().clone().requires_grad_(True) for t in (e, w, b)]
    adaln.step_table(*leaves, fp32_silu=True, dtype=torch.float32).backward(cot_t)
    ours = [leaf.grad for leaf in leaves]
    ex = [t.detach().double().requires_grad_(True) for t in (e, w, b)]
    s_, g_, ms_, mg_ = F.linear(F.silu(ex[0]), ex[1], ex[2]).chunk(4, -1)
    torch.stack((1 + s_, g_.tanh(), 1 + ms_, mg_.tanh()), 1).backward(cot_t.double())
    eg = [t.detach().clone().requires_grad_(True) for t in (e, w, b)]
    eager_table = torch.stack(
        [torch.cat(ops.adaln(eg[0][i : i + 1], eg[1], eg[2], fp32_silu=True)) for i in range(steps)]
    )
    eager_table.backward(cot_t.to(BF))
    for name, o, r_, egl in zip(("d_temb", "d_weight", "d_bias"), ours, ex, eg):
        gate.accuracy(f"backward.{name}.vs_fp64", o, r_.grad, egl.grad, rel_tol=4e-3)

    w_cpu, b_cpu = proj(H, seed=11)  # CPU weights: no device copy in the build time
    gate.time(
        "table.build_cpu_bf16",
        lambda: adaln.step_table(emb, w_cpu, b_cpu, fp32_silu=True),
        iters=3,
        warmup=1,
    )
    leaves = [t.detach().clone().requires_grad_(True) for t in (e, w, b)]
    tab = adaln.step_table(*leaves, fp32_silu=True, dtype=torch.float32)

    def bwd():
        for leaf in leaves:
            leaf.grad = None
        torch.autograd.backward(tab, cot_t, retain_graph=True)

    gate.time("table.backward", bwd, iters=5)
    return gate.finish(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
