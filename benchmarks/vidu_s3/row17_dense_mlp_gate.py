# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 17: strict dense GELU / SwiGLU MLP + unmerged LoRA gate.

usage: python benchmarks/vidu_s3/row17_dense_mlp_gate.py --out row17.json [--quick]

* the activations are PyTorch's eager ops (reuse); their fp32 VJPs are bitwise eager
  autograd of ``F.gelu`` and ``silu(gate32) * up32``;
* ``gemm="torch"`` (cuBLAS + the same activations) bitwise vs the golden MLPs at the
  released geometry: Pro 4096 -> 24576 (block 0) and 4096 -> 16320 (conditions),
  Mini 4096 -> 2 x 10880;
* ``gemm="tma"``, ``"tc"`` and ``"ieee"``: row/batch invariance (1 row, a slice, the batch),
  determinism, accuracy vs fp64 (sampled rows) against cuBLAS bf16's error;
* LoRA r = 64 on fc1 and fc2: zero-B equals the base, backward determinism and
  token invariance, gradient accuracy vs fp64 autograd;
* forward and forward+backward time: tma / tc / ieee / eager cuBLAS.

Arch notes: digests are compared only within one GPU type. Measured between B200
and H100: the ``tc`` forward digests matched (3 of 3), while every ``ieee`` digest
and every LoRA ``dA`` digest (computed on the ``ieee`` path) differed. Neither mode
is claimed to give equal bytes across GPUs.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args, rand  # noqa: E402
from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

BF = torch.bfloat16
GOLDEN = {"gelu": ops.gelu_mlp, "swiglu": ops.swiglu_mlp}


def weight(n, k, seed):
    return rand(n, k, seed=seed, scale=1 / math.sqrt(k))


def exact_mlp(kind, x, w1, w2, l1=None, l2=None):
    x, w1, w2 = x.double(), w1.double(), w2.double()
    h = F.linear(x, w1)
    if l1 is not None:
        h = h + l1[2] * F.linear(F.linear(x, l1[0]), l1[1])
    if kind == "gelu":
        a = F.gelu(h)
    else:
        g, u = h.chunk(2, -1)
        a = F.silu(g) * u
    o = F.linear(a, w2)
    if l2 is not None:
        o = o + l2[2] * F.linear(F.linear(a, l2[0]), l2[1])
    return o


def eager_act(kind, h):
    """The released activation: GELU in bf16, or the SwiGLU product formed in fp32."""
    if kind == "gelu":
        return F.gelu(h)
    gate, up = h.chunk(2, -1)
    return (F.silu(gate.float()) * up.float()).to(BF)


def main() -> int:
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row17_dense_mlp")
    K = 4096
    configs = [
        ("pro.block0", "gelu", 6144 if a.quick else 24576, 1024 if a.quick else 3072),
        ("pro.condition", "gelu", 16320, 77),
        ("mini", "swiglu", 2 * 10880, 1024 if a.quick else 3072),
    ]
    # Activations.
    h = rand(4096, 4096, seed=0, scale=3.0)
    h[0, :8] = torch.tensor([-5.3, -3.2, -1.0029, -1.003, 0.0, -0.0, 1.0029, 4.0]).to(BF)
    for kind in ("gelu", "swiglu"):
        hh = h.clone().requires_grad_(True)
        y = dm.gelu(hh) if kind == "gelu" else dm.swiglu(hh)
        d = rand(*y.shape, seed=9)
        (ref,) = torch.autograd.grad(y, hh, d)
        # eager rounds the fp32 VJP to the bf16 leaf; ours keeps it fp32.
        gate.bitwise(f"act.{kind}.vjp_vs_eager_autograd", dm._act_bwd(kind, d, h).to(BF), ref)

    for name, kind, width, T in configs:
        ff = width // 2 if kind == "swiglu" else width
        w1, w2 = weight(width, K, seed=1), weight(K, ff, seed=2)
        x = rand(T, K, seed=3)
        with torch.no_grad():
            gold = GOLDEN[kind](x, w1, w2)
            gate.bitwise(
                f"{name}.gemm=torch.vs_golden.T{T}",
                dm.dense_mlp(x, w1, w2, kind=kind, gemm="torch"),
                gold,
            )
        for gemm in ("tma", "tc", "ieee"):
            out = dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm)
            ok = torch.equal(dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm), out)
            gate.flag(f"{name}.{gemm}.forward_deterministic", ok, kind="deterministic")
            ok = all(
                torch.equal(dm.dense_mlp(x[sl], w1, w2, kind=kind, gemm=gemm), out[sl])
                for sl in (slice(0, 1), slice(T - 1, T), slice(7, min(T, 70)))
            )
            gate.flag(f"{name}.{gemm}.batch_invariance", ok, kind="invariant")
            gate.digest(f"{name}.{gemm}.T{T}", out)
            rows = slice(0, 16)
            exact = exact_mlp(kind, x[rows], w1, w2)
            gate.accuracy(
                f"{name}.{gemm}.forward.vs_fp64", out[rows], exact, gold[rows], rel_tol=5e-3
            )
            gate.time(
                f"{name}.fwd.{gemm}.T{T}",
                lambda: dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm),
                iters=5,
            )
        gate.time(f"{name}.fwd.eager_cublas.T{T}", lambda: GOLDEN[kind](x, w1, w2), iters=5)

        # LoRA.
        r = 64
        l1 = dm.LoRA(weight(r, K, 10), weight(width, r, 11), 0.5)
        l2 = dm.LoRA(weight(r, ff, 12), weight(K, r, 13), 0.5)
        for gemm in ("tma", "tc"):
            zero = dm.dense_mlp(
                x,
                w1,
                w2,
                kind=kind,
                gemm=gemm,
                lora1=dm.LoRA(l1.a, torch.zeros_like(l1.b), 0.5),
                lora2=dm.LoRA(l2.a, torch.zeros_like(l2.b), 0.5),
            )
            base = dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm)
            gate.bitwise(f"{name}.{gemm}.lora.zero_B_is_base", zero, base)
        cot = rand(T, K, seed=14)
        for gemm in ("tma", "tc", "ieee") if T <= 1024 or not a.quick else ("tma", "tc"):

            def run(xs=x, cs=cot, gemm=gemm):
                leaves = [
                    t.detach().clone().requires_grad_(True) for t in (xs, l1.a, l1.b, l2.a, l2.b)
                ]
                out = dm.dense_mlp(
                    leaves[0],
                    w1,
                    w2,
                    kind=kind,
                    gemm=gemm,
                    lora1=dm.LoRA(leaves[1], leaves[2], 0.5),
                    lora2=dm.LoRA(leaves[3], leaves[4], 0.5),
                )
                out.backward(cs)
                return [out] + [leaf.grad for leaf in leaves]

            gate.deterministic(f"{name}.{gemm}.lora_backward", run)
            full = run()
            part = run(x[5:21], cot[5:21])
            gate.flag(
                f"{name}.{gemm}.lora_dx_token_invariance",
                torch.equal(part[1], full[1][5:21]) and torch.equal(part[0], full[0][5:21]),
                kind="invariant",
            )
            gate.digest(f"{name}.{gemm}.lora.dA1", full[2])
            # Accuracy on a token subset (LoRA grads sum over tokens: compare the same subset).
            sub = slice(0, 64)
            ours = run(x[sub], cot[sub])
            ex = [
                t.detach().double().requires_grad_(True) for t in (x[sub], l1.a, l1.b, l2.a, l2.b)
            ]
            exact_mlp(kind, ex[0], w1, w2, (ex[1], ex[2], 0.5), (ex[3], ex[4], 0.5)).backward(
                cot[sub].double()
            )
            eg = [t.detach().clone().requires_grad_(True) for t in (x[sub], l1.a, l1.b, l2.a, l2.b)]
            hh = F.linear(eg[0], w1) + 0.5 * F.linear(F.linear(eg[0], eg[1]), eg[2])
            act = eager_act(kind, hh)
            (F.linear(act, w2) + 0.5 * F.linear(F.linear(act, eg[3]), eg[4])).backward(cot[sub])
            for gname, o, e_, b_ in zip(("dx", "dA1", "dB1", "dA2", "dB2"), ours[1:], ex, eg):
                gate.accuracy(
                    f"{name}.{gemm}.lora.{gname}.vs_fp64", o, e_.grad, b_.grad, rel_tol=5e-3
                )
            gate.time(f"{name}.fwd+bwd.lora.{gemm}.T{T}", run, iters=3, warmup=1)

        def eager_fb(xs=x, cs=cot):
            leaves = [t.detach().clone().requires_grad_(True) for t in (xs, l1.a, l1.b, l2.a, l2.b)]
            hh = F.linear(leaves[0], w1) + 0.5 * F.linear(F.linear(leaves[0], leaves[1]), leaves[2])
            act = eager_act(kind, hh)
            (F.linear(act, w2) + 0.5 * F.linear(F.linear(act, leaves[3]), leaves[4])).backward(cs)

        gate.time(f"{name}.fwd+bwd.lora.eager_cublas.T{T}", eager_fb, iters=3, warmup=1)
        torch.cuda.empty_cache()
    return gate.finish(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
