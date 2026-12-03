# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check that the DSv4.1 ROCm MoE block output does not depend on the expert-parallel size.

Every rank builds the same full weights (fixed seed; 384 experts, top-6, sqrt-softplus
scoring, routed scaling 1.5) and keeps its expert slice; the same global batch is split over
the ranks with uneven sizes (including empty ranks and decode-like single tokens). The
EP = R outputs and input gradients, gathered on rank 0, must equal byte for byte the EP = 1
block (``moe_rocm.Dsv41MoE``) run on the whole batch with all experts. Scored and
hash-routed layers; two runs each (run to run).

With ``--lora`` both blocks carry the same LoRA adapters (routed fc1 / fc2, shared expert
fc1 / fc2). Outputs must still match byte for byte. Input gradients must be the same run to
run and match EP = 1 to rounding (relative L2 < 1e-3): the adapters' FP32 backward GEMMs
(``torch.mm``) may pick their kernel from the row count, so a row's dX depends on how many
rows share the call, and EP changes that count. The routed adapters' gradients (summed over
the EP group inside the backward) must match the EP = 1 gradients to the same tolerance.

``--static`` runs the forward-only static exchange (``Dsv41MoE.ep_static_tokens``, the
rollout's): outputs must match EP = 1 byte for byte.

Unlike the CUDA V4 script on ``main`` there is no ``--graph`` option: the decode graphs are
not ready on this branch.

Usage (ROCm, RCCL through the ``nccl`` backend):
    torchrun --nproc-per-node 8 scripts/check_dsv41_moe_ep_rocm.py [--lora] [--static]
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist

from rl_engine.backends.rocm.gemm.dsv41_bf16_linear import Bf16Linear
from rl_engine.models.deepseek_v41.lora_rocm import LoraAdapter, MoeLora
from rl_engine.models.deepseek_v41.moe_rocm import Bf16SharedExpert, Dsv41MoE, Dsv41Router
from rl_engine.moe.mx_format import MXTensor, mx_quantize

E, SCALE, VOCAB = 384, 1.5, 4096
TOL = 1e-3  # LoRA dX and adapter gradients vs EP = 1 (relative L2)


def _weights(hidden, ffn, shared_ffn, device):
    g = torch.Generator(device=device).manual_seed(1234)
    gate = (torch.randn(E, hidden, generator=g, device=device) / hidden**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device=device) * 0.05
    tid2eid = torch.randint(0, E, (VOCAB, 6), generator=g, device=device, dtype=torch.int32)
    w1 = mx_quantize(
        torch.randn(E, 2 * ffn, hidden, generator=g, device=device) / hidden**0.5, "e2m1"
    )
    w2 = mx_quantize(torch.randn(E, hidden, ffn, generator=g, device=device) / ffn**0.5, "e2m1")
    s1 = (torch.randn(2 * shared_ffn, hidden, generator=g, device=device) / hidden**0.5).bfloat16()
    s2 = (torch.randn(hidden, shared_ffn, generator=g, device=device) / shared_ffn**0.5).bfloat16()
    return gate, bias, tid2eid, w1, w2, s1, s2


def _slice(t, lo, hi):
    return MXTensor(
        t.codes[lo:hi].contiguous(),
        t.scales[lo:hi].contiguous(),
        t.elem_format,
        (hi - lo, *t.shape[1:]),
    )


def _cases(world):
    g = torch.Generator().manual_seed(world)
    yield "uneven", [int(v) for v in torch.randint(0, 97, (world,), generator=g)]
    yield "decode", [1] * world
    yield "one-rank", [0] * (world - 1) + [300]
    yield "empty-first", [0] + [64] * (world - 1)


def _bits(t):
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.dtype.itemsize]
    return t.contiguous().view(view)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--shared-ffn", type=int, default=256)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--static", action="store_true", help="static exchange (forward)")
    args = parser.parse_args()
    args.forward_only |= args.static

    # Bind the device before the process group, so RCCL / NCCL use this rank's GPU.
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda")
    if E % world:
        raise SystemExit(f"{E} experts do not split over {world} ranks")
    gate, bias, tid2eid, w1, w2, s1, s2 = _weights(args.hidden, args.ffn, args.shared_ffn, dev)
    local = E // world
    lo, hi = rank * local, (rank + 1) * local
    group = dist.new_group(list(range(world)))

    def make_lora():
        if not args.lora:
            return None
        h, f, fs = args.hidden, args.ffn, args.shared_ffn
        lora = MoeLora(
            fc1=LoraAdapter.init(h, 2 * f, 16, 32, device=dev, seed=11, zero_b=False),
            fc2=LoraAdapter.init(f, h, 16, 32, device=dev, seed=12, zero_b=False),
            shared_fc1=LoraAdapter.init(h, 2 * fs, 16, 32, device=dev, seed=13, zero_b=False),
            shared_fc2=LoraAdapter.init(fs, h, 16, 32, device=dev, seed=14, zero_b=False),
        )
        for _, ad in lora.adapters():
            ad.a.requires_grad_(True)
            ad.b.requires_grad_(True)
        return lora

    def block(hash_layer, ep):
        router = Dsv41Router(
            gate,
            bias=None if hash_layer else bias,
            tid2eid=tid2eid if hash_layer else None,
            routed_scaling_factor=SCALE,
        )
        shared = Bf16SharedExpert(Bf16Linear(s1, True), Bf16Linear(s2, True))
        if ep:
            return Dsv41MoE(
                router,
                _slice(w1, lo, hi),
                _slice(w2, lo, hi),
                shared,
                ep_group=group,
                lora=make_lora(),
            )
        return Dsv41MoE(router, w1, w2, shared, lora=make_lora())

    ok = True
    backward = not args.forward_only
    for hash_layer in (False, True):
        ep_moe = block(hash_layer, True)
        ref_moe = block(hash_layer, False) if rank == 0 else None
        for name, sizes in _cases(world):
            n = sum(sizes)
            g = torch.Generator(device=dev).manual_seed(n + 7)
            x = torch.randn(n, args.hidden, generator=g, device=dev).bfloat16()
            res = torch.randn(n, args.hidden, generator=g, device=dev).bfloat16()
            ids = torch.randint(0, VOCAB, (n,), generator=g, device=dev)
            dout = torch.randn(n, args.hidden, generator=g, device=dev).bfloat16()
            a = sum(sizes[:rank])
            b = a + sizes[rank]

            def gather(t, sizes=sizes):
                pad = torch.zeros(max(sizes), args.hidden, dtype=t.dtype, device=dev)
                pad[: t.shape[0]] = t
                parts = [torch.empty_like(pad) for _ in range(world)]
                dist.all_gather(parts, pad, group=group)
                return torch.cat([parts[r][: sizes[r]] for r in range(world)])

            def routed_grads(moe):
                if moe.lora is None:
                    return []
                out = []
                for lname in ("fc1", "fc2"):
                    ad = getattr(moe.lora, lname)
                    out += [ad.a.grad.float().clone(), ad.b.grad.float().clone()]
                    ad.a.grad = ad.b.grad = None
                for lname in ("shared_fc1", "shared_fc2"):
                    ad = getattr(moe.lora, lname)
                    ad.a.grad = ad.b.grad = None
                return out

            outs, grads, lgrads = [], [], []
            if args.static:
                # Slack over the largest rank: padding rows on every rank.
                ep_moe.ep_static_tokens = max(sizes) + 3
            for _ in range(2):
                if args.static:
                    with torch.no_grad():
                        y = ep_moe.forward(x[a:b], res[a:b].contiguous(), ids[a:b].contiguous())
                    outs.append(gather(y))
                    continue
                xr = x[a:b].clone().requires_grad_(True)
                y = ep_moe.forward(xr, res[a:b].contiguous(), ids[a:b].contiguous())
                if backward:
                    y.backward(dout[a:b].contiguous())
                    grads.append(gather(xr.grad))
                    lgrads.append(routed_grads(ep_moe))
                outs.append(gather(y.detach()))
            if rank == 0:
                xf = x.clone().requires_grad_(True)
                ref = ref_moe.forward(xf, res, ids)
                same = _same(outs[0], ref)
                rerun = _same(outs[0], outs[1])
                gsame = grerun = lclose = True
                grel = lerr = 0.0
                if backward:
                    ref.backward(dout)
                    gsame = _same(grads[0], xf.grad)
                    grerun = _same(grads[0], grads[1]) and all(
                        _same(p, q) for p, q in zip(lgrads[0], lgrads[1], strict=True)
                    )
                    grel = _rel(grads[0], xf.grad)
                    for got, want in zip(lgrads[0], routed_grads(ref_moe), strict=True):
                        lerr = max(lerr, _rel(got, want))
                    lclose = lerr < TOL
                # Without LoRA dX is batch-invariant: byte equal to EP = 1.
                gok = gsame if not args.lora else (gsame or grel < TOL)
                good = same and rerun and gok and grerun and lclose
                ok &= good
                diff = (outs[0].float() - ref.float()).abs().max().item() if n else 0.0
                kind = "hash" if hash_layer else "scored"
                bwd = (
                    f", dx vs EP1 {'same' if gsame else f'DIFFERS rel {grel:.1e}'}"
                    f", dx run-to-run {'same' if grerun else 'DIFFERS'}"
                    if backward
                    else ""
                )
                if backward and args.lora:
                    bwd += f", LoRA grads rel {lerr:.1e}"
                mode = " static" if args.static else ""
                print(
                    f"EP={world}{mode} {kind:6} {name:11} sizes={sizes} "
                    f"{'PASS' if good else 'FAIL'} (max |diff| {diff:.3g}, "
                    f"run-to-run {'same' if rerun else 'DIFFERS'}{bwd})",
                    flush=True,
                )
    flag = torch.tensor([1 if ok else 0], device=dev)
    dist.broadcast(flag, 0)
    torch.cuda.synchronize()
    dist.destroy_process_group()
    if rank == 0:
        print("ALL EP CHECKS PASS" if flag.item() else "EP CHECKS FAILED", flush=True)
    return 0 if flag.item() else 1


if __name__ == "__main__":
    sys.exit(main())
