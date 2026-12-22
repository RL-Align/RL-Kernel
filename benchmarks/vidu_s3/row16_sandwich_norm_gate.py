# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 rows 16 + 15 (fused forms): strict sandwich RMSNorm gate.

usage: python benchmarks/vidu_s3/row16_sandwich_norm_gate.py --out row16.json [--quick]

Checks, for both statistic orders (``pro`` = ``square().mean()``, ``mini`` =
``F.rms_norm``), at Vidu geometry (H = 4096):

``mini`` reuses the released eager norm and eager autograd for ``dx``/``dy``. ``pro``'s
norm is ours in both directions (row-local kernels), and so are both table gradients. The
gate is also the batch-invariance measurement behind that split:

* forward bitwise vs the eager golden (``rl_engine.reference.vidu_s3.ops``) for norm,
  ``norm(x) * scale`` and ``x + norm(y) * gate``; below 16 rows eager ``pro`` adds in
  another order, so the golden is run on a 16+-row batch there;
* ``pro``'s fp32 statistic: independent of the row count for ours (gated), not for eager
  (reported), and bitwise eager's at 16 rows or more. A bf16 output hides most of its
  one-ulp changes, so comparing outputs alone misses them;
* a dense sweep: every sub-batch of 1..64 rows (and 300) at three offsets vs the full
  batch, forward and ``dy``, both orders, for ours (gated) and for the eager released
  expressions (reported: eager ``pro`` ``dy`` is not batch-invariant);
* ``mini`` ``dx``/``dy`` bitwise eager autograd; batch, position, packing invariance;
* backward determinism, table-gradient packing invariance;
* backward accuracy vs fp64 autograd, against eager bf16 autograd's error (the table
  gradient is where they differ);
* forward/backward time vs eager.

Arch notes: ``mini``'s norm and ``dx``/``dy`` are PyTorch's eager kernels, whose launch
configuration PyTorch picks per device, so the gate checks equality with eager and batch
invariance on the GPU it runs on. ``pro``'s two norm kernels and the table-gradient fold
are Triton without tensor cores and a compile-time reduction shape; their digests should
match across GPUs for the same inputs and Triton build.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args, rand  # noqa: E402
from rl_engine.backends.cuda.vidu_s3 import sandwich_norm as sn  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

H = 4096
BF = torch.bfloat16


def table(rows: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.empty(rows, 4, H)
    t[:, 0::2] = 1 + 0.1 * torch.randn(rows, 2, H, generator=g)
    t[:, 1::2] = torch.tanh(0.5 * torch.randn(rows, 2, H, generator=g))
    return t.to(BF).cuda()


def grads(fn, cot, *tensors):
    leaves = [t.detach().clone().requires_grad_(True) for t in tensors]
    out = fn(*leaves)
    out.backward(cot)
    return [leaf.grad for leaf in leaves]


def sweep(fn, x, y, cot) -> list:
    """Sub-batches of 1..64 and 300 rows at three offsets vs the full batch: fwd and dy."""
    big = x.shape[0]
    full_fwd = fn(x, y)
    full_dy = grads(lambda y_: fn(x, y_), cot, y)[0]
    bad = []
    for m in list(range(1, 65)) + [300]:
        for st in (0, 5, big - m):
            sl = slice(st, st + m)
            if not torch.equal(fn(x[sl], y[sl]), full_fwd[sl]):
                bad.append(("fwd", m, st))
            xs = x[sl]
            if not torch.equal(grads(lambda y_: fn(xs, y_), cot[sl], y[sl])[0], full_dy[sl]):
                bad.append(("dy", m, st))
    return bad


def main() -> int:
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row16_sandwich_norm")
    big = 1024 if a.quick else 3072
    sizes = (1, 7, 8, 15, 16, 25, 77, 1024) + (() if a.quick else (3072,))
    tbl = table(4)
    for order in ("pro", "mini"):
        w32 = order == "mini"
        for n in sizes:
            x, y = rand(n, H, seed=n, scale=3.0), rand(n, H, seed=n + 7, scale=3.0)
            if n >= 16:
                gold_x, gold_y = x, y
            else:
                pad_x, pad_y = rand(16, H, seed=99, scale=3.0), rand(16, H, seed=98, scale=3.0)
                gold_x, gold_y = torch.cat((x, pad_x)), torch.cat((y, pad_y))
            ref_n = ops.rms_norm(gold_x, None, weight_in_fp32=w32)[:n]
            ref_m = ops.modulate(gold_x, tbl[2, 0], weight_in_fp32=w32)[:n]
            ref_g = ops.gated_residual(gold_x, gold_y, tbl[3, 1], weight_in_fp32=w32)[:n]
            tag = f"{order}.T{n}" + ("" if n >= 16 else "(golden on 16+ rows)")
            gate.bitwise(f"norm.{tag}", sn.rms_norm(x, order=order), ref_n)
            gate.bitwise(f"modulate.{tag}", sn.modulate(x, tbl, 2, 0, order=order), ref_m)
            gate.bitwise(
                f"gated_residual.{tag}", sn.gated_residual(x, y, tbl, 3, 1, order=order), ref_g
            )
        # Invariance + packing (forward).
        x, y = rand(big, H, seed=1, scale=3.0), rand(big, H, seed=2, scale=3.0)
        cot = rand(big, H, seed=3)

        def strict(x_, y_, order=order):
            return sn.gated_residual(x_, y_, tbl, 2, 1, order=order)

        def eager(x_, y_, w32=w32):
            return ops.gated_residual(x_, y_, tbl[2, 1], weight_in_fp32=w32)

        for tag, fn, gated in (("strict", strict, True), ("eager_prior_art", eager, False)):
            bad = sweep(fn, x, y, cot)
            gate.flag(
                f"{tag}.batch_invariance_sweep.{order}",
                not bad,
                kind="invariant",
                gated=gated,
                cases=65 * 3 * 2,
                failing=len(bad),
                first=bad[:6],
            )
        if order == "pro":
            # The fp32 statistic itself: bf16 outputs hide most of its one-ulp changes.
            def eager_rstd(v):
                return torch.rsqrt(v.float().square().mean(-1, keepdim=True) + 1e-6)

            slices = [(i, m) for m in [*range(1, 65), 300] for i in (0, 5, big - m)]
            for tag, fn, gated in (
                ("strict", lambda v: sn.pro_norm(v)[1], True),
                ("eager_prior_art", eager_rstd, False),
            ):
                whole = fn(x)
                bad = [
                    (i, m) for i, m in slices if not torch.equal(fn(x[i : i + m]), whole[i : i + m])
                ]
                gate.flag(
                    f"{tag}.statistic_row_invariance.pro",
                    not bad,
                    kind="invariant",
                    gated=gated,
                    cases=len(slices),
                    failing=len(bad),
                    first=bad[:6],
                )
            gate.bitwise("pro.statistic_vs_eager", sn.pro_norm(x)[1], eager_rstd(x))
        full = sn.rms_norm(x, order=order)
        ok = all(
            torch.equal(sn.rms_norm(x[i : i + 1], order=order), full[i : i + 1])
            for i in (0, 1, big // 2, big - 1)
        )
        ok = ok and torch.equal(sn.rms_norm(x[3:40], order=order), full[3:40])
        gate.flag(f"forward.row_invariance.{order}", ok, kind="invariant")
        parts = ((big - 102, 2), (25, 3), (77, 0))
        index = torch.cat([torch.full((m,), r, dtype=torch.int64) for m, r in parts]).cuda()
        packed = sn.gated_residual(x, y, tbl, index, 1, order=order)
        start, ok = 0, True
        for m, r in parts:
            alone = sn.gated_residual(
                x[start : start + m], y[start : start + m], tbl, r, 1, order=order
            )
            ok = ok and torch.equal(packed[start : start + m], alone)
            start += m
        gate.flag(f"forward.packing_invariance.{order}", ok, kind="invariant")
        gate.digest(f"gated_residual.{order}.T{big}", packed)

        # Backward.
        t32 = tbl.float()

        def f_g(x_, y_, t_):
            return sn.gated_residual(x_, y_, t_, index, 1, order=order)

        def f_m(x_, t_):
            return sn.modulate(x_, t_, index, 0, order=order)

        gate.deterministic(f"backward.gated_residual.{order}", lambda: grads(f_g, cot, x, y, t32))
        gate.deterministic(f"backward.modulate.{order}", lambda: grads(f_m, cot, x, t32))
        g_full = grads(f_g, cot, x, y, t32)
        gate.digest(f"backward.dy.{order}.T{big}", g_full[1])
        gate.digest(f"backward.dtable.{order}.T{big}", g_full[2])
        ok = True
        for i in (0, big // 3, big - 1):
            gi = grads(
                lambda x_, y_, t_: sn.gated_residual(x_, y_, t_, index[i : i + 1], 1, order=order),
                cot[i : i + 1],
                x[i : i + 1],
                y[i : i + 1],
                t32,
            )
            ok = (
                ok
                and torch.equal(gi[1], g_full[1][i : i + 1])
                and torch.equal(gi[0], g_full[0][i : i + 1])
            )
        gate.flag(f"backward.row_invariance.{order}", ok, kind="invariant")
        start, ok = 0, True
        for m, r in parts:
            sl = slice(start, start + m)
            gi = grads(
                lambda x_, y_, t_: sn.gated_residual(x_, y_, t_, r, 1, order=order),
                cot[sl],
                x[sl],
                y[sl],
                t32,
            )
            ok = ok and torch.equal(gi[2][r, 1], g_full[2][r, 1])
            start += m
        gate.flag(f"backward.dtable_packing_invariance.{order}", ok, kind="invariant")

        # Accuracy vs fp64 autograd (exact arithmetic of the same function).
        n_acc = 256
        xs, ys, cs, idx = x[:n_acc], y[:n_acc], cot[:n_acc], index[:n_acc]

        def exact(x_, y_, t_):
            nrm = y_ * torch.rsqrt(y_.square().mean(-1, keepdim=True) + 1e-6)
            return x_ + nrm * t_[idx, 1]

        ours = grads(
            lambda x_, y_, t_: sn.gated_residual(x_, y_, t_, idx, 1, order=order), cs, xs, ys, t32
        )
        ref = grads(exact, cs.double(), xs.double(), ys.double(), t32.double())
        eager = grads(
            lambda x_, y_, t_: ops.gated_residual(x_, y_, t_[idx, 1], weight_in_fp32=w32),
            cs,
            xs,
            ys,
            tbl,
        )
        # mini reuses eager autograd for dx/dy; pro has its own row-local backward.
        gate.bitwise(f"backward.dx_is_eager_autograd.{order}", ours[0], eager[0], gated=w32)
        gate.bitwise(f"backward.dy_is_eager_autograd.{order}", ours[1], eager[1], gated=w32)
        for name, o, r_, e in zip(("dx", "dy", "dtable"), ours, ref, eager):
            gate.accuracy(f"backward.{name}.vs_fp64.{order}", o, r_, e, rel_tol=1e-5)

        # Timing.
        gate.time(
            f"fwd.gated_residual.strict.{order}.T{big}",
            lambda: sn.gated_residual(x, y, tbl, 2, 1, order=order),
        )
        gate.time(
            f"fwd.gated_residual.eager.{order}.T{big}",
            lambda: ops.gated_residual(x, y, tbl[2, 1], weight_in_fp32=w32),
        )
        gate.time(
            f"fwd.modulate.strict.{order}.T{big}", lambda: sn.modulate(x, tbl, 2, 0, order=order)
        )
        gate.time(
            f"fwd.modulate.eager.{order}.T{big}",
            lambda: ops.modulate(x, tbl[2, 0], weight_in_fp32=w32),
        )
        # Same work as the eager arm: one table row broadcast over the stream.
        gate.time(
            f"fwd+bwd.gated_residual.strict.{order}.T{big}",
            lambda: grads(
                lambda x_, y_, t_: sn.gated_residual(x_, y_, t_, 2, 1, order=order), cot, x, y, t32
            ),
            iters=5,
        )
        gate.time(
            f"fwd+bwd.gated_residual.eager.{order}.T{big}",
            lambda: grads(
                lambda x_, y_, t_: ops.gated_residual(x_, y_, t_[2, 1], weight_in_fp32=w32),
                cot,
                x,
                y,
                tbl,
            ),
            iters=5,
        )
    return gate.finish(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
